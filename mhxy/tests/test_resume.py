import json
from unittest.mock import Mock, patch

import pytest

from mhxy.core.records import latest_trade, local_time, migrate_records, price_book, save_trade
from mhxy.task import paoshang as ps


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "ROOT", tmp_path)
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
    task.require_map.side_effect = ["大唐国境", "北俱芦洲", "北俱芦洲", "长安城"]
    events = []

    def market(key, destination):
        events.append((key, destination))
        cash, cargo = [(80000, {}), (2000, {"香油": 18}), (150000, {})][len(events)-1]
        save_trade(folder, 120, "test", "核对", 银票=cash, 持货=cargo)

    task._market.side_effect = market
    ps.Task.run(task)
    assert events == [("beiju", None), ("beiju", "长安城"), ("changan", None)]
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
    task._buy_max.assert_not_called()
    state = latest_trade(folder)
    assert "待确认交易" not in state and state["银票"] == 150000


def test_empty_beiju_does_not_sell_or_repeat(logs):
    task = restart()
    task.require_map.return_value = "北俱芦洲"
    task._market.return_value = {}
    ps.Task.run(task)
    task._market.assert_called_once_with("beiju", "长安城")
    task._sell_goods.assert_not_called()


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
    task._shop.return_value = ({"盐": 6000}, 6000, {}, {}, {}, {"盐": 0})
    task._quote.return_value = 6000
    task._buy_max.return_value = 0
    ps.Task._market(task, "aolai", "长寿村")
    task._shop.assert_called_once()
    task._buy_max.assert_called_once()
    task._purchase.assert_not_called()


def test_compare_after_salt(logs):
    task = Mock(ticket_id="test")
    task._shop.side_effect = lambda *a, **kw: ps.Task._shop(task, *a, **kw)
    task._purchase.side_effect = lambda *a, **kw: ps.Task._purchase(task, *a, **kw)
    task._open_shop.return_value = {"盐": 0, "蜡烛": 1}
    bag = {"盐": (6, None)}
    task._shop_state.side_effect = [(8000, {}), (2000, bag)]
    task._quotes.side_effect = [{"盐": 6000, "蜡烛": 1900}, {"盐": 5900, "蜡烛": 1800}]
    task._quote.side_effect = [6000, 1800]
    task._buy_max.side_effect = [2000, 200]
    ps.Task._market(task, "aolai", "长寿村")
    assert task._open_shop.call_count == task._shop_state.call_count == 2
    assert [(c.args[0], c.args[1], c.args[4]) for c in task._buy_max.call_args_list] == [
        ("aolai.merchant", "盐", 6000), ("aolai.goods_merchant", "蜡烛", 1800)]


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
    task._buy_max.side_effect = lambda *a: ps.Task._buy_max(task, *a) if task._buy_max.call_count == 1 else 0
    with patch.object(ps, "shop_origin", return_value=(0, 0)), patch.object(ps, "select_max"):
        task._market("diyu", "北俱芦洲")
    assert task._market.call_count == 2
    assert [call.args[-1] for call in task._buy_max.call_args_list] == [start, end]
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
    task._buy_max.assert_not_called()
    task._close_shop.assert_called_once()
    assert not (logs / "prices/latest.json").exists()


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
    task._buy_max.return_value = 1500
    task._wait.side_effect = lambda check, *a, **kw: check() or check()
    reads = []
    def quote(item, slot, **kw):
        reads.append((visits[-1], item))
        return {"盐": 8000, "酒": 5000, "符": 4100}[item]
    task._quote.side_effect = quote
    with patch.object(ps, "shop_origin", return_value=(0, 0)), patch.object(ps, "select_max"), patch.object(
            ps, "selected_price", side_effect=lambda frame, boxes, slot, **kw: {16: 8000, 17: 5000}[slot]), patch.object(
            ps, "cargo_slots", return_value=cargo):
        ps.Task._market(task, "changshou", None)
    assert visits == ([high, low] if cached else [low, high, low])
    assert reads == [(high, "盐"), (high, "酒"), (low, "符")]
    assert task._quotes.call_count == (0 if cached else 2)
    assert task._buy_max.call_args.args[:2] == (low, "符")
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
            ps, "cargo_slots", return_value={"盐": (17, 6)}):
        ps.Task._sell(task, a, (a, b), {"盐": {"商人": "长寿商人", "单价": 8919}}, 4045,
                      quoted_at=100, cargo={"盐": (17, 6)}, observed=prices, slots={"符": 1})
    if remaining:
        task._purchase.assert_not_called()
    else:
        task._purchase.assert_called_once_with("长寿村", prices, 57559, {}, 100, a, {"符": 1})
        task._close_shop.assert_not_called()
