import json
from unittest.mock import Mock, patch

import pytest

from mhxy.core.records import latest_trade, local_time, migrate_records, price_book, save_trade
from mhxy.task import paoshang as ps


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "ROOT", tmp_path)
    monkeypatch.setattr("mhxy.core.diagnostics.ROOT", tmp_path)
    monkeypatch.setattr(ps, "time", lambda: 120)
    return tmp_path / "mhxy/data"


def test_partial_prices(logs):
    task = Mock(ticket_id="test")
    task._quote.side_effect = [2764, TimeoutError()]
    with patch.object(ps, "shop_origin", return_value=(0, 0)), pytest.raises(TimeoutError):
        ps.Task._quotes(task, {"纸钱": 0, "夜明珠": 1}, "diyu.merchant")
    folder = logs / "prices"
    assert not price_book(folder, 120, ps.SECOND_REFRESH)
    path = folder / "latest.json"
    assert json.loads(path.read_text("utf8"))[ps.period(120)]["地府"]["地府商人"]["商品"]["纸钱"]["单价"] == 2764
    task._quote.reset_mock(side_effect=True)
    task._quote.return_value = 8000
    with patch.object(ps, "shop_origin", return_value=(0, 0)):
        assert ps.Task._quotes(task, {"纸钱": 0, "夜明珠": 1}, "diyu.merchant") == {"纸钱": 2764, "夜明珠": 8000}
    task._quote.assert_called_once_with("夜明珠", 1, origin=(0, 0))
    ps.record_price("test", "diyu.merchant", "纸钱", 2700)
    ps.record_price("test", "diyu.merchant", "纸钱", 2000, True)
    ps.record_price("test", "diyu.goods_merchant", "纸钱", 2750)
    latest = json.loads(path.read_text("utf8"))[ps.period(120)]["地府"]
    assert latest["地府商人"]["商品"]["纸钱"]["单价"] == 2700
    assert latest["地府商人"]["商品"]["纸钱"]["回收价"]["二刷后"]["价格"] == 2000
    assert latest["地府货商"]["商品"]["纸钱"]["单价"] == 2750
    assert len(next((folder / "history").glob("*.jsonl")).read_text("utf8").splitlines()) == 5


def restart():
    task = Mock()
    task.require_map.return_value = "大唐国境"
    task._resume.side_effect = lambda: ps.Task._resume(task)
    task._buy_goods.side_effect = lambda scene: ps.Task._buy_goods(task, scene)
    task._sell_goods.side_effect = lambda *args: ps.Task._sell_goods(task, *args)
    task._has_ticket.return_value = True
    task.npc_vision.captcha.return_value = False
    task._ticket_active.return_value = True
    return task


def test_resume_initializes_ticket_without_game_actions(logs):
    task = ps.Task.__new__(ps.Task)
    task.npc_vision = Mock()
    assert task._resume() == {}
    assert len(task.ticket_id) == 32
    save_trade(logs / "trades", 100, "test", "核对", 银票=1059, 持货={"纸钱": 16})
    state = task._resume()
    assert state["票号"] == "test" and state["持货"] == {"纸钱": 16}
    assert task.ticket_id == "test"
    assert not task.npc_vision.mock_calls


def test_restart_at_shop_rechecks_cargo_before_choosing_route(logs):
    task = restart()
    task._resume_window.side_effect = lambda state: ps.Task._resume_window(task, state)
    task.npc_vision.detect.return_value = [{"name": "交易窗口"}]
    task._shop_state.return_value = 1072, {"纸钱": (16, 16)}
    task._sell_goods.side_effect = lambda *_: save_trade(
        logs / "trades", 121, task.ticket_id, "核对", 银票=150000, 持货={})
    with patch.object(ps, "shop_origin", return_value=(0, 0)):
        ps.Task.run(task)
    task._shop_state.assert_called_once_with(None)
    task._close_shop.assert_called_once()
    task._sell_goods.assert_called_once_with("大唐国境", {"纸钱": 16})
    task._buy_goods.assert_not_called()
    task._buy.assert_not_called()


@pytest.mark.parametrize("name", ["地图窗口", "对话窗口", "未知窗口"])
def test_restart_closes_only_identified_windows(name):
    task = restart()
    task.npc_vision.detect.return_value = [{"name": name}]
    with patch.object(ps, "locate_tab", return_value="panel"):
        if name == "未知窗口":
            with pytest.raises(RuntimeError, match="未发送"):
                ps.Task._resume_window(task, {})
        else:
            ps.Task._resume_window(task, {})
    assert task.walker.close_map.call_count == int(name == "地图窗口")
    assert task.select.call_count == int(name == "对话窗口")
    if name == "对话窗口":
        task._dialog.assert_called_once_with("路过啦")
    task._buy.assert_not_called()
    task._close_shop.assert_not_called()


def test_resume(logs):
    folder = logs / "trades"
    save_trade(folder, 100, "test", "核对", 银票=42000, 持货={})
    task = restart()
    assert task._resume()["银票"] == 42000
    task._open_shop.assert_not_called()
    save_trade(folder, 102, "test", "买入", 商人ID="diyu.merchant", 商品="纸钱",
               单价=2558, 成交前银票=42000, 银票=1072)
    save_trade(folder, 110, "test", "过图", 地图="大唐国境")
    with pytest.raises(RuntimeError, match="均未变化"):
        ps.Task.run(task)
    task._market.assert_called_once_with("beiju", None)
    state = latest_trade(folder)
    assert state["持货"] == {"纸钱": 16}
    assert state["银票"] == 1072 and state["下一站"] == "北俱芦洲"
    task._open_shop.assert_not_called()
    task._shop_state.assert_not_called()
    task._close_shop.assert_not_called()


def test_direct_sale(logs):
    save_trade(logs / "trades", 100, "test", "核对", 银票=1072, 持货={"纸钱": 16})
    for pid, price in [("beiju.merchant", 4900), ("beiju.goods_merchant", 5500)]:
        ps.record_price("test", pid, "纸钱", price, True)
    task = Mock(ticket_id="test")
    task._shop.side_effect = lambda *a, **kw: ps.Task._shop(task, *a, **kw)
    task._shop_state.return_value = 1072, {"纸钱": (16, 16)}
    task._sell.return_value = 89072
    ps.Task._market(task, "beiju", None)
    task._open_shop.assert_called_once_with("beiju.goods_merchant")
    task._close_shop.assert_not_called()
    task._quote.assert_not_called()
    assert task._sell.call_args.args[2]["纸钱"]["单价"] == 5500
    assert not price_book(logs / "prices", 720, ps.SECOND_REFRESH, selling=True)


@pytest.mark.parametrize("known", [True, False])
def test_switch_to_sale_in_open_shop(logs, known):
    task = Mock(ticket_id="test")
    task._market.side_effect = lambda *a, **kw: ps.Task._market(task, *a, **kw)
    task._shop.side_effect = lambda *a, **kw: ps.Task._shop(task, *a, **kw)
    task._open_shop.return_value = {"佛珠": 0}
    task._shop_state.return_value = 1072, {"香油": (5, 3)}
    task._quote.return_value = 5100
    task._sell.return_value = 16372
    ps.record_price("test", "changan.merchant", "香油", 4500, True)
    if known:
        ps.record_price("test", "changan.goods_merchant", "香油", 5100, True)

    assert ps.Task._market(task, "changan", "傲来国") is None
    task._open_shop.assert_called_once_with("changan.goods_merchant")
    task._shop_state.assert_called_once_with("changan.goods_merchant")
    task._close_shop.assert_not_called()
    task._purchase.assert_not_called()
    task._quotes.assert_not_called()
    if known:
        task._quote.assert_not_called()
    else:
        task._quote.assert_called_once_with("香油", 5, selling=True)
    assert task._sell.call_args.args[2]["香油"]["商人"] == "长安货商"


def test_sell_buy_return_and_reach_goal(logs):
    task = restart()
    folder = logs / "trades"
    save_trade(folder, 100, "test", "核对", 银票=1072, 持货={"纸钱": 16})
    task.require_map.side_effect = ["大唐国境", "北俱芦洲", "傲来国", "长寿村"]
    events = []

    def market(key, destination):
        events.append((key, destination))
        cash, cargo = [(80000, {}), (2000, {"盐": 13}), (150000, {})][len(events)-1]
        save_trade(folder, 120, "test", "核对", 银票=cash, 持货=cargo)

    task._market.side_effect = market
    ps.Task.run(task)
    assert events == [("beiju", None), ("aolai", "长寿村"), ("changshou", None)]
    task._submit_ticket.assert_called_once()
    task._receive_ticket.assert_not_called()


def test_first_normal_visit_refreshes_cached_holdings(logs):
    task = restart()
    folder = logs / "trades"
    save_trade(folder, 100, "test", "核对", 银票=42000, 持货={})
    task._market.side_effect = lambda *a, **kw: ps.Task._market(task, *a, **kw)
    task._shop.side_effect = lambda *a, **kw: ps.Task._shop(task, *a, **kw)
    task._open_shop.return_value = {"纸钱": 2}

    def check(shop):
        save_trade(folder, 120, "test", "行囊核对", 银票=1072, 持货={"佛珠": 7})
        return 1072, {"佛珠": (16, 7)}

    task._shop_state.side_effect = check
    task._sell_goods.side_effect = lambda *_: save_trade(
        folder, 121, "test", "行囊核对", 银票=150000, 持货={})
    ps.Task.run(task)
    task._submit_ticket.assert_called_once()
    task._open_shop.assert_called_once()
    assert task._open_shop.call_args.args[0].startswith("diyu.")
    task._shop_state.assert_called_once()
    task._sell_goods.assert_called_once_with("大唐国境", {"佛珠": 7})
    task._buy.assert_not_called()
    state = latest_trade(folder)
    assert "待确认交易" not in state and state["银票"] == 150000


def test_empty_beiju_does_not_sell_or_repeat(logs):
    task = restart()
    task.require_map.return_value = "北俱芦洲"
    task._market.return_value = {}
    ps.Task.run(task)
    task._market.assert_called_once_with("aolai", "长寿村")
    task._sell_goods.assert_not_called()


@pytest.mark.parametrize("now,prices,expected", [
    (120, {"盐": 5499}, "傲来国"),
    (120, {"盐": 5500}, "长寿村"),
    (120, {"盐": 6001, "蜡烛": 1900}, "傲来国"),
    (120, {"盐": 6001, "蜡烛": 2100}, "长寿村"),
    (519, {"酒": 4200}, "长寿村"),
    (520, {"酒": 4200}, "傲来国"),
])
def test_after_beiju_uses_prices_and_big_refresh_only(now, prices, expected):
    assert ps.after_beiju(now, {"aolai.merchant": {"买价": prices}}) == expected


def test_pass_aolai_read_only_then_go_changshou(logs):
    task = Mock(ticket_id="test")
    task._sample_aolai.side_effect = lambda: ps.Task._sample_aolai(task)
    save_trade(logs / "trades", 100, "test", "核对", 银票=1200, 持货={"纸钱": 15})
    task._open_shop.return_value = {"盐": 0, "酒": 1}
    task._quotes.return_value = {"盐": 6500, "酒": 4200}
    with patch.object(ps.Navigator, "_transfer") as move:
        ps.Task._transfer(task, {"from": "aolai.huaguo_entrance"}, "花果山")
        move.assert_called_once()
    task._open_shop.assert_called_once_with("aolai.merchant", passing=True)
    assert task._quotes.call_args.kwargs["fresh"]
    task._close_shop.assert_called_once()
    task._shop_state.assert_not_called()
    task._buy.assert_not_called()
    task._sell.assert_not_called()
    assert latest_trade(logs / "trades")["持货"] == {"纸钱": 15}
    assert ps.purchase_route("北俱芦洲") == [("changshou", "傲来国")]
    with patch.object(ps, "time", return_value=612):
        assert ps.purchase_route("北俱芦洲") == [("aolai", "长寿村")]


def test_survey_crossing_refresh_is_not_a_complete_shelf(logs, monkeypatch):
    task = Mock(ticket_id="test")
    save_trade(logs / "trades", 100, "test", "核对", 银票=1200, 持货={"纸钱": 15})
    task._open_shop.return_value = {"盐": 0}

    def quote(*args, **kwargs):
        monkeypatch.setattr(ps, "time", lambda: 612)
        return {"盐": 6500}

    task._quotes.side_effect = quote
    task.npc_vision.captcha.return_value = False
    with patch.object(ps, "shop_origin", return_value=None):
        ps.Task._sample_aolai(task)
    assert task._close_shop.call_count == 2
    assert not price_book(logs / "prices", 120, ps.SECOND_REFRESH)
    assert price_book(logs / "prices", 612, ps.SECOND_REFRESH)["aolai.merchant"]["买价"] == {"盐": 6500}


def test_changan_over_limit_then_purchase_diyu_without_empty_departure(logs):
    task = Mock(ticket_id="test")
    task._market.side_effect = lambda *a: ps.Task._market(task, *a)
    task._purchase.side_effect = lambda *a: ps.Task._purchase(task, *a)
    task._shop.side_effect = [(prices, 42000, {}, {}, {}, {item: i for i, item in enumerate(prices)})
                              for prices in ({"佛珠": 7200}, {"佛珠": 7100},
                                             {"首饰": 4200, "纸钱": 2950}, {"首饰": 3600, "纸钱": 2900})]
    task._quote.return_value = 3600
    task._buy.return_value = 2400
    assert ps.Task._buy_goods(task, "长安城")
    assert [call.args for call in task._market.call_args_list] == [("changan", "傲来国"), ("diyu", "北俱芦洲")]
    task._buy.assert_called_once()
    assert task._buy.call_args.args[:2] == ("diyu.goods_merchant", "首饰")
    assert ps.sale_market({"首饰": 6}) == "beiju"


def test_still_survey_near_big_refresh_and_wait_after_return(logs, monkeypatch):
    task = Mock(ticket_id="test")
    save_trade(logs / "trades", 530, "test", "核对", 银票=1200, 持货={"纸钱": 15})
    monkeypatch.setattr(ps, "time", lambda: 540)
    task._open_shop.return_value = {"酒": 0}
    task._quotes.return_value = {"酒": 4200}
    ps.Task._sample_aolai(task)
    task._open_shop.assert_called_once()
    task._close_shop.assert_called_once()
    save_trade(logs / "trades", 560, "test", "核对", 银票=80000, 持货={})
    monkeypatch.setattr(ps, "time", lambda: 560)
    task.goto.side_effect = lambda *a, **kw: monkeypatch.setattr(ps, "time", lambda: 600)
    task.sleep.side_effect = lambda seconds: monkeypatch.setattr(ps, "time", lambda: 600 + seconds)
    task._market.return_value = None
    assert ps.Task._buy_goods(task, "北俱芦洲")
    task.sleep.assert_called_once_with(12)
    task._market.assert_called_once_with("aolai", "长寿村")


def test_submission_timeout_keeps_last_real_balance(logs):
    folder = logs / "trades"
    save_trade(folder, 100, "test", "核对", 银票=150000, 持货={})
    task = restart()
    task.ticket_id = "test"
    task.in_map.return_value = True
    task._ticket_active.side_effect = TimeoutError()
    task.interact.side_effect = lambda pid, check, *a, **kw: check()
    with pytest.raises(TimeoutError):
        ps.Task._submit_ticket(task)
    task._click_once.assert_called_once_with(task._dialog.return_value, "给我些任务")
    assert latest_trade(folder)["操作"] == "核对"
    assert latest_trade(folder)["银票"] == 150000


def test_resume_unsold_cargo_at_market_when_tracker_misses_ticket(logs):
    save_trade(logs / "trades", 100, "test", "行囊核对", 银票=2544, 持货={"扇子": None}, 地图="傲来国")
    task = restart()
    task.require_map.return_value = "傲来国"
    task._ticket_active.return_value = False
    task._market.side_effect = TimeoutError("商人未确认")
    with pytest.raises(TimeoutError):
        ps.Task.run(task)
    task._market.assert_called_once_with("aolai", None)
    task.goto.assert_not_called()
    task._receive_ticket.assert_not_called()
    task._buy_goods.assert_not_called()
    assert latest_trade(logs / "trades")["持货"] == {"扇子": None}


def test_restart_uses_current_ticket_status_for_legacy_record(logs):
    folder = logs / "trades"
    save_trade(folder, 100, "test", "交票待确认", 银票=150000, 持货={})
    task = restart()
    task.in_map.return_value = True
    task._ticket_active.return_value = False
    task._buy_goods.side_effect = None
    task._buy_goods.return_value = False
    ps.Task.run(task)
    task.npc_vision.captcha.assert_not_called()
    task._wait.assert_not_called()
    task._submit_ticket.assert_not_called()
    task._receive_ticket.assert_called_once()
    assert [call.args[0] for call in task._set_tracker.call_args_list] == [True, True, False]
    task._click_once.assert_not_called()
    state = latest_trade(folder)
    assert state["操作"] == "已交票"
    assert state["银票"] is None and state["持货"] == {} and state["下一站"] is None
    assert ps.resume_trade(folder, 121) == {}


def test_submission_requires_visible_tracker_and_stable_absence(logs):
    task = restart()
    task.ticket_id = "test"
    task.in_map.return_value = True
    title = ps.Box(520, 110, 50, 15, name="任务追踪")
    active = ps.Box(490, 145, 60, 15, name="白虎任务")
    other = ps.Box(490, 145, 60, 15, name="签到答题")
    task.ocr.side_effect = [[], [title], [title, other], [title, active], [title, other], [title, other]]
    task.npc_vision.captcha.side_effect = [True] + [False] * 6

    def wait(check, *args, **kwargs):
        for _ in range(6):
            assert not check()
        return check()

    task._wait.side_effect = wait
    task._read_ticket = ps.Task._read_ticket.__get__(task)
    task._ticket_active = ps.Task._ticket_active.__get__(task)
    assert ps.Task._submit_ticket(task)
    task._click_once.assert_called_once()
    assert latest_trade(logs / "trades")["操作"] == "已交票"



def test_data_migration_and_history_fallback(tmp_path):
    old = tmp_path / "mhxy/logs/trades"
    old.mkdir(parents=True)
    daily = old / "2026-12-26.jsonl"
    daily.write_text(json.dumps({"操作": "买入", "商品": "纸钱"}) + chr(10), encoding="utf8")
    folder = migrate_records(tmp_path, "trades")
    assert latest_trade(folder)["持货"] == {"纸钱": None}
    assert not old.exists()
    old.mkdir()
    daily.write_text("conflict", encoding="utf8")
    migrate_records(tmp_path, "trades")
    assert daily.read_text("utf8") == "conflict"
    assert latest_trade(folder)["持货"] == {"纸钱": None}


def test_latest_keeps_other_maps_in_same_cycle(logs):
    folder = logs / "prices"
    for key, scene, item, price in [("diyu", "地府", "纸钱", 3000), ("changan", "长安城", "佛珠", 6100),
                                    ("diyu", "地府", "纸钱", 2800)]:
        ps.save_price(folder, 120, "test", key + ".merchant", scene, scene + "商人", item, price, False, None)
    assert ps.shelf_prices(folder, "diyu.merchant", 120) == {"纸钱": 2800}
    assert ps.shelf_prices(folder, "changan.merchant", 120) == {"佛珠": 6100}


def test_price_cycle_migrates_old_snapshot_and_expires(logs):
    from datetime import datetime
    after = datetime(2026, 12, 28, 10, 20, 10).timestamp()
    before = after - 1
    folder = logs / "prices"
    folder.mkdir(parents=True)
    path = folder / "latest.json"
    old = {"diyu.merchant": {"地图": "地府", "商人": "地府商人", "买价": {
        "纸钱": {"大刷": ps.period(before), "单价": 2800},
        "首饰": {"大刷": ps.period(before - 600), "单价": 3200}}}}
    path.write_text(json.dumps(old), encoding="utf8")
    assert ps.shelf_prices(folder, "diyu.merchant", before) == {"纸钱": 2800}
    with patch.object(ps, "time", return_value=before):
        ps.record_price("test", "changan.merchant", "佛珠", 6000)
    maps = json.loads(path.read_text("utf8"))[ps.period(before)]
    assert set(maps) == {"地府", "长安城"}
    assert maps["地府"]["地府商人"]["商品"]["纸钱"]["单价"] == 2800
    assert not ps.shelf_prices(folder, "diyu.merchant", after)
    with patch.object(ps, "time", return_value=after):
        ps.record_price("test", "diyu.merchant", "纸钱", 2600)
    assert list(json.loads(path.read_text("utf8"))) == [ps.period(after)]
    assert ps.shelf_prices(folder, "diyu.merchant", after) == {"纸钱": 2600}
    assert price_book(folder, before, ps.SECOND_REFRESH) == {}
    assert sum(len(p.read_text("utf8").splitlines()) for p in (folder / "history").glob("*.jsonl")) == 2


def test_grouped_snapshot_keeps_sell_only_goods_out_of_shelf(logs):
    folder = logs / "prices"
    folder.mkdir(parents=True)
    pid = "diyu.merchant"
    old = {ps.period(120): {"地府": {"地府商人": {
        "商人ID": pid, "买价": {"纸钱": {"单价": 2800, "记录时间": local_time(100)}},
        "卖价": {"香油": {"单价": 4300, "记录时间": local_time(110)}}}}}}
    path = folder / "latest.json"
    path.write_text(json.dumps(old), encoding="utf8")
    ps.record_price("test", pid, "纸钱", 2300, True)
    items = json.loads(path.read_text("utf8"))[ps.period(120)]["地府"]["地府商人"]["商品"]
    assert "单价" not in items["香油"]
    assert items["香油"]["回收价"]["时间未知"]["价格"] == 4300
    assert "单价时间" not in items["纸钱"]
    assert items["纸钱"]["回收价"]["二刷后"]["价格"] == 2300
    assert ps.shelf_prices(folder, pid, 120) == {"纸钱": 2800}


def test_repurchase_quotes_keep_both_stages(logs):
    folder = logs / "prices"
    pid = "diyu.merchant"
    for stamp, price in [(82, 2200), (83, 2300), (84, 2350)]:
        ps.save_price(folder, stamp, "test", pid, "地府", "地府商人", "纸钱", price, True, "01:23")
    items = json.loads((folder / "latest.json").read_text("utf8"))[ps.period(84)]["地府"]["地府商人"]["商品"]
    assert items["纸钱"]["回收价"]["二刷前"]["价格"] == 2200
    assert items["纸钱"]["回收价"]["二刷后"]["价格"] == 2350
    assert price_book(folder, 84, "01:23", selling=True)[pid]["卖价"] == {"纸钱": 2350}


def test_cache_reads_only_once_and_tracks_writes(logs):
    from mhxy.core import records

    prices, trades = logs / "prices", logs / "trades"
    pid = "diyu.merchant"
    ps.record_price("test", pid, "纸钱", 2800, True)
    save_trade(trades, 120, "test", "核对", 银票=1072, 持货={"纸钱": 16})
    records._snapshot.cache_clear()
    records._history.cache_clear()
    with patch.object(records.json, "loads", wraps=json.loads) as parse:
        for _ in range(10):
            assert latest_trade(trades)["持货"].pop("纸钱") == 16
            assert records.cycle_prices(prices, ps.period(120)).pop("地府")
            assert price_book(prices, 120, ps.SECOND_REFRESH, selling=True)[pid]["卖价"].pop("纸钱") == 2800
        assert parse.call_count == 2
        ps.record_price("test", pid, "纸钱", 3000, True)
        save_trade(trades, 121, "test", "核对", 银票=2000)
        assert latest_trade(trades)["银票"] == 2000
        assert price_book(prices, 120, ps.SECOND_REFRESH, selling=True)[pid]["卖价"]["纸钱"] == 3000
        assert parse.call_count == 2


def test_cache_external_edits_and_failed_write(logs):
    from pathlib import Path

    folder = logs / "trades"
    save_trade(folder, 120, "test", "核对", 银票=42000)
    with patch.object(Path, "replace", side_effect=OSError("failed")), pytest.raises(OSError):
        save_trade(folder, 121, "test", "核对", 银票=1072)
    assert latest_trade(folder)["银票"] == 42000
    (folder / "latest.json").write_text(json.dumps({"记录时间": "external", "银票": 1}), encoding="utf8")
    assert latest_trade(folder)["银票"] == 1
    (folder / "latest.json").unlink()
    assert latest_trade(folder)["银票"] == 42000

    prices = logs / "prices"
    ps.record_price("test", "diyu.merchant", "纸钱", 2800, True)
    assert price_book(prices, 120, ps.SECOND_REFRESH, selling=True)
    next((prices / "history").glob("*.jsonl")).write_text("", encoding="utf8")
    assert price_book(prices, 120, ps.SECOND_REFRESH, selling=True)
    (prices / "latest.json").unlink()
    assert not price_book(prices, 120, ps.SECOND_REFRESH, selling=True)


@pytest.mark.parametrize("seen", [{}, {"盐": (17, None)}])
def test_same_balance_preserves_missing_cargo(logs, seen):
    folder = logs / "trades"
    cargo = {"盐": 6, "蜡烛": 1}
    save_trade(folder, 100, "test", "行囊核对", 银票=1194, 持货=cargo)
    task = Mock(ticket_id="test")
    task._wait.return_value = 1194, seen
    with pytest.raises(ps.InteractionTimeout, match="银票未变"):
        ps.Task._shop_state(task, "changshou.merchant")
    assert latest_trade(folder)["持货"] == cargo


@pytest.mark.parametrize("counts,expected", [((16, 16), 16), ((1, 16), None), ((None, None), None)])
def test_bag_count_optional(logs, counts, expected):
    task = Mock(ticket_id="test")
    task._wait.side_effect = lambda check, *a, **kw: check() or check()
    task.current_map.return_value = "地府"
    with patch.object(ps, "shop_origin", return_value=(0, 0)), patch.object(ps, "shop_numbers", return_value=(1072, {})), patch.object(
            ps, "cargo_slots", side_effect=[{"纸钱": (16, n)} for n in counts]):
        cash, cargo = ps.Task._shop_state(task, None)
    assert cash == 1072 and cargo == {"纸钱": (16, expected)}
    state = latest_trade(logs / "trades")
    assert state["持货"] == {"纸钱": expected}
    assert ps.sale_market(state["持货"]) == "beiju"
    offer = ps.best_sale({"商人": {"纸钱": 3000}, "货商": {"纸钱": 3500}}, "纸钱", expected)
    assert offer.merchant == "货商"
    assert offer.total == (56000 if expected else None)


@pytest.mark.parametrize("item", ["佛珠", "扇子", "武器", "棉布"])
def test_changan_goods_resume_to_aolai(logs, item):
    task = Mock(ticket_id="test")
    assert ps.purchase_route("长安城")[0] == ("changan", "傲来国")
    ps.Task._sell_goods(task, "北俱芦洲", {item: None})
    task._market.assert_called_once_with("aolai", None)
    assert latest_trade(logs / "trades")["下一站"] == "傲来国"


@pytest.mark.parametrize("opened", [True, False])
def test_tracker_toggle_only_once(opened):
    task = Mock()
    task.frame = ps.np.zeros((480, 640, 3), ps.np.uint8)
    task.executor.method.origin = (622, 261)
    task.npc_vision.captcha.return_value = False
    with patch("mhxy.core.window_close.tracker_open", side_effect=[None, not opened, opened]):
        ps.Task._set_tracker(task, opened)
        ps.Task._set_tracker(task, opened)
    task._click_once.assert_called_once()
    assert task.executor.method.bot.hardware.move_verified.call_count == int(opened)


@pytest.mark.parametrize("direction", [False, True, None])
def test_tracker_rechecks_after_crowded_stalls_and_lost_cursor(direction):
    from mhxy.core.vision import stalls_visible

    task = Mock()
    task.executor.method.origin = (622, 261)
    task.npc_vision.captcha.return_value = False
    task.npc_vision.detect.return_value = []
    task.frame = ps.np.zeros((480, 640, 3), ps.np.uint8)
    task.frame[120:220, 320:500] = (190, 200, 240)
    assert not stalls_visible(task.frame)
    for y in (125, 147, 169):
        task.frame[y:y+12, 330:410:2] = (230, 100, 30)
    assert stalls_visible(task.frame)
    task.executor.method.bot.hardware.move_verified.side_effect = ps.TargetChanged("未点击")
    with patch("mhxy.core.window_close.tracker_open", side_effect=[None, None, direction]):
        ps.Task._set_tracker(task, True)
    task.executor.interaction.press_alt_h.assert_called_once()
    assert task._click_once.call_count == int(direction is False)


def test_unknown_tracker_does_not_click():
    task = Mock()
    task.npc_vision.captcha.return_value = False
    with patch("mhxy.core.window_close.tracker_open", return_value=None):
        ps.Task._set_tracker(task, False)
    task._click_once.assert_not_called()


def test_old_cargo_survives_transfer_without_old_cash(logs):
    folder = logs / "trades"
    save_trade(folder, 100, "test", "核对", 银票=150000, 持货={"纸钱": None})
    with patch.object(ps, "time", return_value=4000):
        state = ps.Task._resume(restart())
    assert state["银票"] is None
    assert ps.sale_market(state["持货"]) == "beiju"
    save_trade(folder, 4001, "test", "过图", 地图="大唐国境")
    assert latest_trade(folder)["银票"] is None
    assert latest_trade(folder)["持货"] == {"纸钱": None}


def test_complete_shelf_after_restart(logs):
    from mhxy.core import records

    folder = logs / "prices"
    records.save_shop(folder, 120, 票号="test", 大刷=ps.period(120), 二刷设置=ps.SECOND_REFRESH,
                      阶段="二刷后", 地图="地府", 商人ID="diyu.merchant", 商人="地府商人",
                      库存={"纸钱": 40}, 买价={"纸钱": 2800}, 卖价={"布": 4000})
    records._snapshot.cache_clear()
    with patch.object(records, "_daily_prices", side_effect=AssertionError):
        shop = price_book(folder, 120, ps.SECOND_REFRESH)["diyu.merchant"]
        assert shop["买价"] == {"纸钱": 2800}
        assert "库存" not in shop
        latest = records.cycle_prices(folder, ps.period(120))["地府"]["地府商人"]
        assert set(latest) == {"商人ID", "商品"}
        assert latest["商品"]["纸钱"] == {"单价": 2800}
        assert shop["卖价"] == {"布": 4000}
        assert not price_book(folder, 120, "05:00", selling=True)


@pytest.mark.parametrize("scene,target", [("傲来国", "长寿村"), ("长寿村", "傲来国")])
def test_local_purchase_and_sale_route(scene, target):
    from mhxy.core.navigator import plan_route
    for item in ps.REFERENCE_PRICES[scene]:
        assert ps.WORLD.scene(ps.sale_market({item: None}))["name"] == target
    (market, destination), = ps.purchase_route(scene)
    assert destination == target
    assert ps.WORLD.market_pair(market)
    assert plan_route(scene, target, carrying_ticket=True, allowed=ps.Task.routes)[-1][0] == target


def test_sell_then_restock_locally_until_ticket_goal(logs):
    folder = logs / "trades"
    save_trade(folder, 100, "test", "行囊核对", 银票=2544, 持货={"扇子": 12})
    task = restart()
    task.require_map.side_effect = ["傲来国", "傲来国", "傲来国", "长寿村", "长寿村", "傲来国"]
    visits = []
    states = iter([(50000, {}), (2000, {"盐": 8}), (90000, {}),
                   (3000, {"鹿茸": 12}), (ps.TICKET_GOAL, {})])

    def visit(market, destination):
        visits.append((market, destination))
        cash, cargo = next(states)
        save_trade(folder, 120, "test", "行囊核对", 银票=cash, 持货=cargo)

    task._market.side_effect = visit
    ps.Task.run(task)
    assert visits == [("aolai", None), ("aolai", "长寿村"), ("changshou", None),
                      ("changshou", "傲来国"), ("aolai", None)]
    task._submit_ticket.assert_called_once()


def test_replan_only_before_trade(logs):
    save_trade(logs / "trades", 100, "test", "核对", 持货={"纸钱": 2}, 银票=1059)
    task = restart()
    task.npc_vision.detect.return_value = []
    task._sell_goods.side_effect = [ps.NavigationBlocked("未到"), ps.NavigationBlocked("仍未到")]
    with patch.object(ps, "locate_tab", return_value=None), pytest.raises(ps.NavigationBlocked, match="仍未到"):
        ps.Task.run(task)
    assert task._sell_goods.call_count == 2
    task._buy_goods.assert_not_called()

    task._sell_goods.reset_mock()
    task._sell_goods.side_effect = ps.InteractionTimeout("成交未确认")
    with pytest.raises(ps.InteractionTimeout, match="成交未确认"):
        ps.Task.run(task)
    task._sell_goods.assert_called_once()


def test_priority_salt_one_shop(logs):
    task = Mock(ticket_id="test")
    task._shop.return_value = ({"盐": 5400}, 19 * 5400, {}, {}, {}, {"盐": 0})
    task._quote.return_value = 5400
    task._buy.return_value = 0
    ps.Task._market(task, "aolai", "长寿村")
    task._shop.assert_called_once()
    task._buy.assert_called_once()
    task._purchase.assert_not_called()


def test_mix_salt_and_candles_at_cheaper_shop(logs):
    task = Mock(ticket_id="test")
    task._shop.side_effect = lambda *a, **kw: ps.Task._shop(task, *a, **kw)
    task._purchase.side_effect = lambda *a, **kw: ps.Task._purchase(task, *a, **kw)
    task._open_shop.return_value = {"盐": 0, "蜡烛": 1}
    task._shop_state.return_value = 41200, {}
    task._quotes.side_effect = [{"盐": 5400, "蜡烛": 1900}, {"盐": 5300, "蜡烛": 1800}]
    task._quote.side_effect = [5300, 1800]
    task._buy.side_effect = [30600, 0]
    ps.Task._market(task, "aolai", "长寿村")
    assert task._open_shop.call_count == task._shop_state.call_count == 2
    assert [(c.args[0], c.args[1], c.args[4]) for c in task._buy.call_args_list] == [
        ("aolai.goods_merchant", "盐", 5300), ("aolai.goods_merchant", "蜡烛", 1800)]
    assert [c.kwargs for c in task._buy.call_args_list] == [{"quantity": 2}, {"capacity": 17}]


def test_short_salt_stock_preserves_consumed_capacity(logs):
    task = Mock(ticket_id="test")
    task._shop.side_effect = [
        ({"盐": 5400}, 102600, {}, {}, {}, {"盐": 0}),
        ({"蜡烛": 1800}, 86400, {}, {"盐": (10, None)}, {}, {"蜡烛": 1}),
    ]
    task._quote.side_effect = [5400, 1800]
    task._purchase.side_effect = lambda *args: ps.Task._purchase(task, *args)
    task._buy.side_effect = [86400, 57600]
    ps.Task._market(task, "aolai", "长寿村")
    assert [c.args[1] for c in task._buy.call_args_list] == ["盐", "蜡烛"]
    assert task._buy.call_args.kwargs == {"capacity": 16}


def test_missed_maximum_does_not_buy_one_when_stock_is_sufficient(logs):
    task = Mock(ticket_id="test", frame=ps.np.zeros((480, 640, 3), ps.np.uint8))
    task._stock.return_value = {"盐": 0}
    task.wait_until.side_effect = lambda check, **kw: check() or check()
    with patch.object(ps, "shop_origin", return_value=(0, 0)), patch.object(
            ps, "selected_price", return_value=5300), patch.object(
            ps, "order_quantity", return_value=1), patch.object(ps, "stock_count", return_value=180):
        assert ps.Task._buy(task, "aolai.merchant", "盐", {"盐": 0}, 41200, 5300, 120) is None
    assert [c.args[1] for c in task._click_once.call_args_list] == ["最大数量"]
    task._balance.assert_not_called()
    assert not latest_trade(logs / "trades")


def test_sale_price_drop_requotes_before_submit(logs):
    task = Mock(ticket_id="test")
    task._quote.return_value = 3100
    sales = {"纸钱": {"商人": "北俱商人", "单价": 3500}}
    shops = ps.WORLD.market_pair("beiju")
    pid = next(p for p in shops if ps.WORLD.points[p]["name"] == "北俱商人")
    assert ps.Task._sell(task, pid, shops, sales, 1059, quoted_at=110, cargo={"纸钱": (2, None)}) is None
    task._click_once.assert_not_called()
    assert price_book(logs / "prices", 120, ps.SECOND_REFRESH, selling=True)[pid]["卖价"]["纸钱"] == 3100


@pytest.mark.parametrize("selling", [False, True])
@pytest.mark.parametrize("start,end", [(609, 611), (82, 84)])
def test_stale_window_does_not_seed_new_prices(logs, start, end, selling):
    with patch.object(ps, "time", return_value=end):
        ps.record_price("test", "diyu.merchant", "纸钱", 2800, selling, since=start)
    assert not (logs / "prices/latest.json").exists()


@pytest.mark.parametrize("start,end", [(590, 612), (60, 85)])
def test_refresh_during_dialog_reopens_before_reading(logs, monkeypatch, start, end):
    task = Mock(ticket_id="test")
    task._shop.side_effect = lambda *a, **kw: ps.Task._shop(task, *a, **kw)
    task._open_shop.return_value = {"佛珠": 0}
    task._quotes.side_effect = [{"佛珠": 6100}, {"佛珠": 6200}]
    task._purchase.return_value = 42000
    monkeypatch.setattr(ps, "SECOND_REFRESH", "01:23")
    monkeypatch.setattr(ps, "time", lambda: start)

    def state(pid):
        monkeypatch.setattr(ps, "time", lambda: end)
        return 42000, {}

    task._shop_state.side_effect = state
    ps.Task._market(task, "changan", "地府")
    visits = [call.args[0] for call in task._open_shop.call_args_list]
    assert visits == ["changan.goods_merchant", "changan.goods_merchant", "changan.merchant"]
    assert task._close_shop.call_count == 2
    assert task._quotes.call_count == 2
    assert all(call.kwargs["since"] == end for call in task._quotes.call_args_list)
    assert price_book(logs / "prices", end, ps.SECOND_REFRESH)["changan.goods_merchant"]["买价"] == {"佛珠": 6100}


@pytest.mark.parametrize("start,end", [(590, 612), (60, 85)])
def test_refresh_before_buy_confirm_requotes_without_old_click(logs, monkeypatch, start, end):
    task = Mock(ticket_id="test")
    task._market.side_effect = lambda *a, **kw: ps.Task._market(task, *a, **kw)
    task._purchase.side_effect = lambda *a: ps.Task._purchase(task, *a)
    task._shop.return_value = ({"纸钱": 2800}, 42000, {}, {}, {}, {"纸钱": 0})
    task._quote.return_value = 2800
    monkeypatch.setattr(ps, "SECOND_REFRESH", "01:23")
    monkeypatch.setattr(ps, "time", lambda: start)

    def prepare(*args, **kwargs):
        monkeypatch.setattr(ps, "time", lambda: end)
        return True

    task.wait_until.side_effect = prepare
    task._buy.side_effect = lambda *a: ps.Task._buy(task, *a) if task._buy.call_count == 1 else 0
    with patch.object(ps, "shop_origin", return_value=(0, 0)), patch.object(ps, "select_max"):
        task._market("diyu", "北俱芦洲")
    assert task._market.call_count == 2
    assert [call.args[-1] for call in task._buy.call_args_list] == [start, end]
    task._click_once.assert_not_called()


@pytest.mark.parametrize("start", [73, 600])
@pytest.mark.parametrize("cash,price", [(1000, 3750), (145000, 2500)])
def test_rush_sells_only_high_or_finishing_cargo(logs, monkeypatch, start, cash, price):
    monkeypatch.setattr(ps, "time", lambda: start)
    monkeypatch.setattr(ps, "SECOND_REFRESH", "01:23")
    task = Mock(ticket_id="test")
    cargo = {"纸钱": (1, 2), "夜明珠": (2, 1)}
    task._shop.return_value = {}, cash, {}, cargo, {"纸钱": price, "夜明珠": 4000}, {}
    ps.Task._market(task, "beiju", None)
    task.sleep.assert_not_called()
    task._shop.assert_called_once()
    task._sell.assert_called_once()
    assert task._sell.call_args.args[2] == {"纸钱": {"商人": "北俱货商", "单价": price}}


@pytest.mark.parametrize("start", [73, 600])
def test_low_bid_waits_then_reopens_and_compares(logs, monkeypatch, start):
    monkeypatch.setattr(ps, "time", lambda: start)
    monkeypatch.setattr(ps, "SECOND_REFRESH", "01:23")
    task = Mock(ticket_id="test")
    task.sleep.side_effect = lambda seconds: monkeypatch.setattr(ps, "time", lambda: start + seconds)
    task._shop.side_effect = [({}, 1000, {}, {"纸钱": (1, 2)}, {"纸钱": p}, {})
                              for p in (3749, 4500, 4900)]
    ps.Task._market(task, "beiju", None)
    task.sleep.assert_called_once_with(12)
    assert [c.args[0] for c in task._shop.call_args_list] == [
        "beiju.goods_merchant", "beiju.goods_merchant", "beiju.merchant"]
    assert task._close_shop.call_count == 2
    task._sell.assert_called_once()
    assert task._sell.call_args.args[2]["纸钱"]["单价"] == 4900


def test_reuse_selected_item(logs):
    task = Mock(frame=ps.np.zeros((480, 640, 3), dtype="uint8"))
    task._wait.side_effect = lambda check, *a, **kw: (check(), check())[-1]
    with patch.object(ps, "selected_price", return_value=2764):
        assert ps.Task._quote(task, "纸钱", 1, origin=(0, 0)) == 2764
    task._click_once.assert_not_called()
    task.ocr.assert_not_called()


def test_salt_limit_and_same_price_prefer_open_shop():
    quotes = {"a": {"盐": 6001, "蜡烛": 1800}, "b": {"蜡烛": 1800}}
    assert ps.buy_offers("傲来国", quotes, "b") == [(1800, "b", "蜡烛"), (1800, "a", "蜡烛")]
    assert ps.buy_offers("傲来国", {"a": quotes["a"]}) == []
    sales = ps.compare_sales({"a": {"纸钱": 3200}, "b": {"纸钱": 3200}}, {"纸钱": (3, None)}, "b")
    assert sales["纸钱"]["商人"] == "b"
    assert not ps.compare_sales({"a": {"纸钱": 3200}, "b": {}}, {"纸钱": (3, 16)}, "b")


def test_purchase_changed_cycle_during_walk(logs):
    task = Mock(ticket_id="test")
    task._open_shop.return_value = {"纸钱": 0}
    task._shop_state.return_value = (40000, {})
    task._quote.return_value = 2800
    with patch.object(ps, "time", side_effect=[590, 611]):
        ps.Task._purchase(task, "地府", {"diyu.merchant": ({"纸钱": 2800},)}, 40000, {}, 590)
    task._buy.assert_not_called()
    task._close_shop.assert_called_once()
    assert not (logs / "prices/latest.json").exists()


@pytest.mark.parametrize("cached", [False, True])
def test_trial_buys_one_each_then_picks_higher_ratio(logs, cached):
    task = Mock(ticket_id="test")
    task._trial.side_effect = lambda *args: ps.Task._trial(task, *args)
    pid = "changan.merchant"
    prices = {"武器": 3500, "扇子": 3400}
    bids = {"武器": 1760, "扇子": 1740}  # 扇子回收单价低，比例更高
    if cached:
        for item, bid in bids.items():
            ps.record_price("test", pid, item, bid, selling=True)
    task._quote.side_effect = lambda item, slot, selling=False: (bids if selling else prices)[item]
    task._buy.side_effect = [100] if cached else [13600, 10200, 0]
    task._shop_state.return_value = 10200, {"武器": (17, 1), "扇子": (16, 1)}
    ps.Task._purchase(task, "长安城", {pid: (prices,)}, 17100, {}, 120, pid, {"武器": 1, "扇子": 2})
    orders = [(c.args[1], c.kwargs.get("quantity") == 1) for c in task._buy.call_args_list]
    assert orders == ([] if cached else [("武器", True), ("扇子", True)]) + [("扇子", False)]
    assert task._buy.call_args.args[3] == (17100 if cached else 10200)
    task._sell.assert_not_called()
    assert price_book(logs / "prices", 120, ps.SECOND_REFRESH, selling=True)[pid]["卖价"] == bids


@pytest.mark.parametrize("cash,winner", [(42000, "面粉"), (116000, "鹿茸")])
def test_trial_uses_total_gain_when_capacity_limited(logs, cash, winner):
    task = Mock(ticket_id="test")
    task._trial.side_effect = lambda *args: ps.Task._trial(task, *args)
    pid = "changshou.merchant"
    prices = {"面粉": 2700, "鹿茸": 6900}
    for item, bid in {"面粉": 1620, "鹿茸": 3795}.items():
        ps.record_price("test", pid, item, bid, selling=True)
    task._quote.side_effect = lambda item, slot: prices[item]
    task._buy.return_value = 0
    ps.Task._purchase(task, "长寿村", {pid: (prices,)}, cash, {}, 120, pid, {"面粉": 0, "鹿茸": 1})
    assert task._buy.call_args.args[1] == winner


def test_trial_refresh_after_first_purchase_does_not_add_orders(logs, monkeypatch):
    task = Mock(ticket_id="test")
    pid = "changan.merchant"
    task._trial.side_effect = lambda *args: ps.Task._trial(task, *args)
    task._quote.return_value = 3500

    def bought(*args, **kwargs):
        monkeypatch.setattr(ps, "time", lambda: 612)
        return 13600

    task._buy.side_effect = bought
    balance = ps.Task._purchase(task, "长安城", {pid: ({"武器": 3500, "扇子": 3400},)},
                                17100, {}, 120, pid, {"武器": 0, "扇子": 1})
    assert balance == 13600
    task._buy.assert_called_once()
    task._close_shop.assert_called_once()
    assert not price_book(logs / "prices", 612, ps.SECOND_REFRESH, selling=True)


@pytest.mark.parametrize("invalid_row", [None, 334, 362])
def test_single_order_requires_exact_quantity_and_total(logs, invalid_row):
    from pathlib import Path
    import cv2
    image = Path(__file__).parent / "image/debug/paoshang_shots/win1_20261221_202840_439.png"
    frame = cv2.imdecode(ps.np.frombuffer(image.read_bytes(), ps.np.uint8), 1)
    if invalid_row:
        frame[invalid_row:invalid_row+24, 195:307] = frame[390:414, 195:307]
    task = Mock(ticket_id="test", frame=frame)
    task._stock.return_value = {"佛珠": 1}
    task.wait_until.side_effect = lambda check, **kw: check() or check()
    task._balance.return_value = 42000 - 4217
    with patch.object(ps, "select_max") as maximum:
        balance = ps.Task._buy(task, "changan.merchant", "佛珠", {"佛珠": 1}, 42000, 4217, 120, quantity=1)
    maximum.assert_not_called()
    if invalid_row:
        task._click_once.assert_not_called()
        assert balance is None
    else:
        task._click_once.assert_called_once()
        assert latest_trade(logs / "trades")["持货"] == {"佛珠": 1}
        task._balance.return_value = balance - 4217 * 2
        with pytest.raises(ps.InteractionTimeout, match="实际扣款"):
            ps.Task._buy(task, "changan.merchant", "佛珠", {"佛珠": 1}, 42000, 4217, 120, quantity=1)
        assert latest_trade(logs / "trades")["数量"] == 3


@pytest.mark.parametrize("total", [10600, 5300])
def test_partial_order_verifies_total_before_submitting(logs, total):
    task = Mock(ticket_id="test", frame=ps.np.zeros((480, 640, 3), dtype="uint8"))
    task._stock.return_value = {"盐": 0}
    task.wait_until.side_effect = lambda check, **kw: check() or check()
    task._balance.return_value = 30600
    with patch.object(ps, "shop_origin", return_value=(0, 0)), patch.object(
            ps, "selected_price", return_value=5300), patch.object(ps, "amount", side_effect=[2, total, 41200] * 2):
        balance = ps.Task._buy(task, "aolai.merchant", "盐", {"盐": 0}, 41200, 5300, 120, quantity=2)
    task.executor.interaction.enter_quantity.assert_called_once_with((0, 0), 2)
    if total == 10600:
        assert balance == 30600
        assert latest_trade(logs / "trades")["数量"] == 2
        assert task._click_once.call_count == 2
    else:
        assert balance is None
        task._balance.assert_not_called()
        assert not latest_trade(logs / "trades")
        assert task._click_once.call_count == 1


def test_order_check_only_matches_target():
    task = Mock(frame=ps.np.zeros((480, 640, 3), dtype="uint8"))
    task.npc_vision.goods_icon.return_value = (123, 24)
    assert ps.Task._stock(task, origin=(0, 0), target="纸钱") == {"纸钱": 2}
    task.npc_vision.goods_icon.assert_called_once()
    task.current_map.assert_not_called()


@pytest.mark.parametrize("cached", [False, True])
def test_entire_cargo_goes_to_high_shop_then_buy_low(logs, cached):
    task = Mock(ticket_id="test", frame=ps.np.zeros((480, 640, 3), ps.np.uint8))
    task._shop.side_effect = lambda *a, **kw: ps.Task._shop(task, *a, **kw)
    task._sell.side_effect = lambda *a, **kw: ps.Task._sell(task, *a, **kw)
    task._purchase.side_effect = lambda *a: ps.Task._purchase(task, *a)
    low, high = ps.WORLD.market_pair("changshou")
    prices = {low: {"符": 4100}, high: {"符": 4800}}
    if cached:
        for pid, buy in prices.items():
            ps.save_shop(logs / "prices", 60, 大刷=ps.period(60), 阶段="二刷前", 二刷设置=ps.SECOND_REFRESH,
                         地图="长寿村", 商人ID=pid, 商人=ps.WORLD.points[pid]["name"], 买价=buy, 卖价={})
    visits = []
    task._open_shop.side_effect = lambda pid: visits.append(pid) or {"符": 0}
    task._quotes.side_effect = lambda slots, pid, **kw: prices[pid]
    cargo = {"盐": (16, 2), "酒": (17, 1)}
    task._shop_state.side_effect = ([(1000, cargo)] * (1 if cached else 2)
                                    + [(17000, {"酒": (17, 1)}), (22000, {}), (22000, {})])
    task._balance.side_effect = [17000, 22000]
    task._buy.return_value = 1500
    task._wait.side_effect = lambda check, *a, **kw: check() or check()
    reads = []
    def quote(item, slot, **kw):
        reads.append((visits[-1], item))
        return {"盐": 8000, "酒": 5000, "符": 4100}[item]
    task._quote.side_effect = quote
    with patch.object(ps, "shop_origin", return_value=(0, 0)), patch.object(ps, "select_max"), patch.object(
            ps, "selected_price", side_effect=lambda frame, boxes, slot, **kw: {16: 8000, 17: 5000}[slot]), patch.object(
            ps, "cargo_slots", return_value=cargo), patch.object(
            ps, "order_quantity", side_effect=[2, 2, 1, 1]):
        ps.Task._market(task, "changshou", None)
    assert visits == ([high, low] if cached else [low, high, low])
    assert reads == [(high, "盐"), (high, "酒"), (low, "符")]
    assert task._quotes.call_count == (0 if cached else 2)
    assert task._buy.call_args.args[:2] == (low, "符")
    assert set(price_book(logs / "prices", 120, ps.SECOND_REFRESH, selling=True)) == {high}


def test_equal_shelves_compare_bids_without_reopening_current_shop(logs):
    task = Mock(ticket_id="test")
    task._market.side_effect = lambda *a, **kw: ps.Task._market(task, *a, **kw)
    task._shop.side_effect = lambda *a, **kw: ps.Task._shop(task, *a, **kw)
    task._shop_state.return_value = 1000, {"盐": (16, 2)}
    task._open_shop.return_value = {"符": 0}
    task._quotes.return_value = {"符": 4100}
    task._quote.side_effect = [8000, 8500]
    task._market("changshou", None)
    a, b = ps.WORLD.market_pair("changshou")
    assert [c.args[0] for c in task._open_shop.call_args_list] == [a, b, a]
    assert task._quotes.call_count == task._quote.call_count == 2
    assert task._sell.call_args.args[2]["盐"]["单价"] == 8500
    assert task._sell.call_args.args[2]["盐"]["商人"] == ps.WORLD.points[a]["name"]


def test_round_trip_reads_both_prices_in_one_visit(logs):
    task = Mock(ticket_id="test")
    task._shop_state.return_value = 1194, {"盐": (17, 6)}
    task._quote.return_value = 8919
    task._quotes.return_value = {"符": 4656}
    pid = "changshou.merchant"
    result = ps.Task._shop(task, pid, selling=True, slots={"符": 1})
    assert result[0] == {"符": 4656} and result[4] == {"盐": 8919}
    task._open_shop.assert_not_called()


@pytest.mark.parametrize("remaining", [{}, {"蜡烛": (18, 1)}])
def test_return_purchase_reuses_sale_window_only_after_sellout(logs, remaining):
    task = Mock(ticket_id="test", frame=ps.np.zeros((480, 640, 3), ps.np.uint8))
    task._shop_state.return_value = 57559, remaining
    task._quote.return_value = 8919
    task._balance.return_value = 57559
    task._wait.side_effect = lambda check, *a, **kw: check() or check()
    a, b = "changshou.merchant", "changshou.goods_merchant"
    prices = {a: ({"符": 4656},), b: ({"符": 4416},)}
    with patch.object(ps, "shop_origin", return_value=(0, 0)), patch.object(
            ps, "selected_price", return_value=8919), patch.object(
            ps, "cargo_slots", return_value={"盐": (17, 6)}), patch.object(ps, "order_quantity", return_value=6):
        ps.Task._sell(task, a, (a, b), {"盐": {"商人": "长寿商人", "单价": 8919}}, 4045,
                      quoted_at=100, cargo={"盐": (17, 6)}, observed=prices, slots={"符": 1})
    if remaining:
        task._purchase.assert_not_called()
    else:
        task._purchase.assert_called_once_with("长寿村", prices, 57559, {}, 100, a, {"符": 1})
        task._close_shop.assert_not_called()


def test_stop_at_aolai_even_with_cached_shelf(logs):
    task = Mock(ticket_id="test")
    save_trade(logs / "trades", 100, "test", "核对", 银票=1059, 持货={"纸钱": None})
    task._open_shop.side_effect = [{"盐": 0}, ps.InteractionTimeout("尚未开店"), {"盐": 0}]
    task._quotes.side_effect = [{"盐": 5700}, {"盐": 5400}]
    task.npc_vision.captcha.return_value = False
    task.wait_until.return_value = True
    with patch.object(ps, "shop_origin", return_value=None):
        ps.Task._sample_aolai(task)
        ps.Task._sample_aolai(task)
    assert task._open_shop.call_count == 3
    assert price_book(logs / "prices", 120, ps.SECOND_REFRESH)["aolai.merchant"]["买价"] == {"盐": 5400}
    task._buy.assert_not_called()
    task._sell.assert_not_called()


def test_failed_stop_does_not_enter_huaguo(logs):
    task = Mock(ticket_id="test")
    save_trade(logs / "trades", 100, "test", "核对", 银票=1059, 持货={"纸钱": 16})
    task._sample_aolai.side_effect = lambda: ps.Task._sample_aolai(task)
    task._open_shop.side_effect = ps.InteractionTimeout("未开店")
    task.npc_vision.captcha.return_value = False
    task.wait_until.return_value = True
    with patch.object(ps.Navigator, "_transfer") as move, patch.object(ps, "shop_origin", return_value=None):
        with pytest.raises(RuntimeError, match="采价未完成"):
            ps.Task._transfer(task, {"from": ps.传送点.花果山入口}, "花果山")
    assert task._open_shop.call_count == 3
    move.assert_not_called()


@pytest.mark.parametrize("screen", ["场景", "菜单", "延迟开店", "未知提示", "验证"])
def test_aolai_retry_uses_current_screen(screen):
    task = Mock()
    task.in_map.return_value = True
    task.npc_vision.captcha.return_value = screen == "验证"
    task.npc_vision.detect.return_value = [] if screen == "场景" else [{"name": "对话窗口"}]
    task.ocr.return_value = [ps.Box(100, 205, 60, 15, name="傲来商人")]
    button = ps.Box(80, 280, 64, 16, name="我要交易")
    task._dialog.return_value = button if screen == "菜单" else None
    task._stock.return_value = {"盐": 0}
    task._wait.side_effect = lambda check, *a, **kw: check() or check() or ps.Task._wait(task, check, *a, **kw)
    task.wait_until.return_value = None
    origin = (0, 0) if screen == "延迟开店" else None
    with patch.object(ps, "shop_origin", return_value=origin), patch("mhxy.core.npc.save_timeout"):
        if screen in ("未知提示", "验证"):
            with pytest.raises(RuntimeError):
                ps.Task._open_shop(task, ps.人物.傲来商人, passing=True)
        else:
            result = ps.Task._open_shop(task, ps.人物.傲来商人, passing=True)
            if screen == "延迟开店":
                assert result == {"盐": 0}
    task.sleep.assert_not_called()
    assert task.talk.call_count == int(screen == "场景")
    assert task.select.call_count == int(screen == "菜单")
    if screen == "菜单":
        assert task.select.call_args.args[0] == button


def test_transient_shop_notice_is_kept_in_dialog_trace():
    task = Mock()
    capture = task.executor.method
    trace = ps.InteractionTrace("dialog", "我要交易", 0, None)
    capture.bot.hardware.trace = trace
    capture.decision_frame = ps.np.zeros((480, 640, 3), dtype="uint8")
    task.ocr.return_value = [ps.Box(85, 257, 120, 18, name="临时提示")]
    task._dialog.side_effect = [object(), None]
    with patch.object(ps, "shop_origin", return_value=None):
        ps.Task._stock(task)
        assert not trace.frames
        ps.Task._stock(task)
        first = capture.decision_frame
        capture.decision_frame = first.copy()
        ps.Task._stock(task)
        assert trace.frames["notice"] is first
