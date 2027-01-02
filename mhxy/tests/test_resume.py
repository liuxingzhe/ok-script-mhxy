import json
from unittest.mock import Mock, patch

import numpy as np
import pytest

from mhxy.config.goods import REFERENCE_PRICES
from mhxy.config.ids import 人物, 传送点
from mhxy.core.diagnostics import InteractionTrace
from mhxy.core.recovery import InteractionTimeout, TargetChanged
from mhxy.task import paoshang as ps
from mhxy.task.business import clock, market, records, route, shop, strategy, trade
from mhxy.task.business.market import Market
from mhxy.task.business.records import latest_trade, local_time, migrate_records, price_book, save_trade
from mhxy.task.business.shop import Shop, ShopSnapshot
from mhxy.task.business.ticket import Ticket
from mhxy.task.business.trade import Trade
from mhxy.tests.business_support import mock_task, shop_visits
from ok.feature.Box import Box


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setattr(records, "ROOT", tmp_path)
    monkeypatch.setattr("mhxy.core.diagnostics.ROOT", tmp_path)
    monkeypatch.setattr(clock, "time", lambda: 120)
    return tmp_path / "mhxy/data"


def test_partial_prices(logs):
    task = mock_task(ticket_id="test")
    task.shop.quote.side_effect = [2764, TimeoutError()]
    with patch.object(shop, "shop_origin", return_value=(0, 0)), pytest.raises(TimeoutError):
        Shop.quotes(task.shop, {"纸钱": 0, "夜明珠": 1}, "diyu.merchant")
    folder = logs / "prices"
    assert not price_book(folder, 120, clock.SECOND_REFRESH)
    path = folder / "latest.json"
    assert json.loads(path.read_text("utf8"))[records.period(120)]["地府"]["地府商人"]["商品"]["纸钱"]["单价"] == 2764
    task.shop.quote.reset_mock(side_effect=True)
    task.shop.quote.return_value = 8000
    with patch.object(shop, "shop_origin", return_value=(0, 0)):
        assert Shop.quotes(task.shop, {"纸钱": 0, "夜明珠": 1}, "diyu.merchant") == {"纸钱": 2764, "夜明珠": 8000}
    task.shop.quote.assert_called_once_with("夜明珠", 1, origin=(0, 0))
    records.record_price("test", "diyu.merchant", "纸钱", 2700)
    records.record_price("test", "diyu.merchant", "纸钱", 2000, True)
    records.record_price("test", "diyu.goods_merchant", "纸钱", 2750)
    latest = json.loads(path.read_text("utf8"))[records.period(120)]["地府"]
    assert latest["地府商人"]["商品"]["纸钱"]["单价"] == 2700
    assert latest["地府商人"]["商品"]["纸钱"]["回收价"]["二刷后"]["价格"] == 2000
    assert latest["地府货商"]["商品"]["纸钱"]["单价"] == 2750
    assert len(next((folder / "history").glob("*.jsonl")).read_text("utf8").splitlines()) == 5


def restart():
    task = mock_task()
    task.require_map.return_value = "大唐国境"
    task._resume.side_effect = lambda: ps.Task._resume(task)
    task._buy_goods.side_effect = lambda scene: ps.Task._buy_goods(task, scene)
    task._sell_goods.side_effect = lambda *args: ps.Task._sell_goods(task, *args)
    task.ticket.visible.return_value = True
    task.npc_vision.captcha.return_value = False
    task.ticket.active.return_value = True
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
    task.shop.state.return_value = 1072, {"纸钱": (16, 16)}
    task._sell_goods.side_effect = lambda *_: save_trade(
        logs / "trades", 121, task.ticket_id, "核对", 银票=150000, 持货={})
    with patch.object(ps, "shop_origin", return_value=(0, 0)):
        ps.Task.run(task)
    task.shop.state.assert_called_once_with(None)
    task.shop.close.assert_called_once()
    task._sell_goods.assert_called_once_with("大唐国境", {"纸钱": 16})
    task._buy_goods.assert_not_called()
    task.trade.buy.assert_not_called()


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
    task.trade.buy.assert_not_called()
    task.shop.close.assert_not_called()


def test_resume(logs):
    folder = logs / "trades"
    save_trade(folder, 100, "test", "核对", 银票=42000, 持货={})
    task = restart()
    assert task._resume()["银票"] == 42000
    task.shop.open.assert_not_called()
    save_trade(folder, 102, "test", "买入", 商人ID="diyu.merchant", 商品="纸钱",
               单价=2558, 成交前银票=42000, 银票=1072)
    save_trade(folder, 110, "test", "过图", 地图="大唐国境")
    with pytest.raises(RuntimeError, match="均未变化"):
        ps.Task.run(task)
    task.market.run.assert_called_once_with("beiju", None)
    state = latest_trade(folder)
    assert state["持货"] == {"纸钱": 16}
    assert state["银票"] == 1072 and state["下一站"] == "北俱芦洲"
    task.shop.open.assert_not_called()
    task.shop.state.assert_not_called()
    task.shop.close.assert_not_called()


def test_direct_sale(logs):
    save_trade(logs / "trades", 100, "test", "核对", 银票=1072, 持货={"纸钱": 16})
    for pid, price in [("beiju.merchant", 4900), ("beiju.goods_merchant", 5500)]:
        records.record_price("test", pid, "纸钱", price, True)
    task = mock_task(ticket_id="test")
    task.market.visit.side_effect = lambda *a, **kw: Market.visit(task.market, *a, **kw)
    task.shop.state.return_value = 1072, {"纸钱": (16, 16)}
    task.trade.sell.side_effect = lambda view, *_: ShopSnapshot(view.merchant, view.opened_at, 89072, {}, {})
    Market.run(task.market, "beiju", None)
    task.shop.open.assert_called_once_with("beiju.goods_merchant")
    task.shop.close.assert_called_once_with()  # 卖完由市场关窗
    task.shop.quote.assert_not_called()
    assert task.trade.sell.call_args.args[2]["纸钱"]["单价"] == 5500
    assert not price_book(logs / "prices", 720, clock.SECOND_REFRESH, selling=True)


@pytest.mark.parametrize("known", [True, False])
def test_switch_to_sale_in_open_shop(logs, known):
    task = mock_task(ticket_id="test")
    task.market.run.side_effect = lambda *a, **kw: Market.run(task.market, *a, **kw)
    task.market.visit.side_effect = lambda *a, **kw: Market.visit(task.market, *a, **kw)
    task.shop.open.return_value = {"佛珠": 0}
    task.shop.state.return_value = 1072, {"香油": (5, 3)}
    task.shop.quote.return_value = 5100
    task.trade.sell.side_effect = lambda view, *_: ShopSnapshot(view.merchant, view.opened_at, 16372, {}, {})
    records.record_price("test", "changan.merchant", "香油", 4500, True)
    if known:
        records.record_price("test", "changan.goods_merchant", "香油", 5100, True)

    assert Market.run(task.market, "changan", "傲来国") is None
    task.shop.open.assert_called_once_with("changan.goods_merchant")
    task.shop.state.assert_called_once_with("changan.goods_merchant")
    task.shop.close.assert_called_once_with()  # 卖完由市场关窗
    task.trade.purchase.assert_not_called()
    task.shop.quotes.assert_not_called()
    if known:
        task.shop.quote.assert_not_called()
    else:
        task.shop.quote.assert_called_once_with("香油", 5, selling=True)
    assert task.trade.sell.call_args.args[2]["香油"]["商人"] == "长安货商"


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

    task.market.run.side_effect = market
    ps.Task.run(task)
    assert events == [("beiju", None), ("aolai", "长寿村"), ("changshou", None)]
    task.ticket.submit.assert_called_once()
    task.ticket.receive.assert_not_called()


def test_first_normal_visit_refreshes_cached_holdings(logs):
    task = restart()
    folder = logs / "trades"
    save_trade(folder, 100, "test", "核对", 银票=42000, 持货={})
    task.market.run.side_effect = lambda *a, **kw: Market.run(task.market, *a, **kw)
    task.market.visit.side_effect = lambda *a, **kw: Market.visit(task.market, *a, **kw)
    task.shop.open.return_value = {"纸钱": 2}

    def check(shop):
        save_trade(folder, 120, "test", "行囊核对", 银票=1072, 持货={"佛珠": 7})
        return 1072, {"佛珠": (16, 7)}

    task.shop.state.side_effect = check
    task._sell_goods.side_effect = lambda *_: save_trade(
        folder, 121, "test", "行囊核对", 银票=150000, 持货={})
    ps.Task.run(task)
    task.ticket.submit.assert_called_once()
    task.shop.open.assert_called_once()
    assert task.shop.open.call_args.args[0].startswith("diyu.")
    task.shop.state.assert_called_once()
    task._sell_goods.assert_called_once_with("大唐国境", {"佛珠": 7})
    task.trade.buy.assert_not_called()
    state = latest_trade(folder)
    assert "待确认交易" not in state and state["银票"] == 150000


def test_empty_beiju_does_not_sell_or_repeat(logs):
    task = restart()
    task.require_map.return_value = "北俱芦洲"
    task.market.run.return_value = {}
    ps.Task.run(task)
    task.market.run.assert_called_once_with("aolai", "长寿村")
    task._sell_goods.assert_not_called()


def test_restart_checks_local_shop_before_following_old_cargo(logs):
    folder = logs / "trades"
    save_trade(folder, 100, "test", "核对", 地图="傲来国", 银票=47174, 持货={"纸钱": 13})
    task = restart()
    task.require_map.return_value = "长寿村"
    def check(key, destination):
        save_trade(folder, 120, "test", "行囊核对", 地图="长寿村", 银票=90479, 持货={})
        return {"本轮无合适商品": True}
    task.market.run.side_effect = check
    ps.Task.run(task)
    task.market.run.assert_called_once_with("changshou", "傲来国")
    task._sell_goods.assert_not_called()
    task.goto.assert_not_called()
    assert latest_trade(folder)["持货"] == {}


@pytest.mark.parametrize("now,prices,expected", [
    (120, {"盐": 5499}, "傲来国"),
    (120, {"盐": 5500}, "傲来国"),
    (120, {"盐": 5501, "蜡烛": 1900}, "傲来国"),
    (120, {"盐": 5501, "蜡烛": 2100}, "长寿村"),
    (519, {"酒": 4200}, "长寿村"),
    (520, {"酒": 4200}, "傲来国"),
])
def test_after_beiju_uses_prices_and_big_refresh_only(now, prices, expected):
    assert route.after_beiju(now, {"aolai.merchant": {"买价": prices}}) == expected


def test_pass_aolai_read_only_then_go_changshou(logs):
    task = mock_task(ticket_id="test")
    task.market.sample_aolai.side_effect = lambda: Market.sample_aolai(task.market)
    save_trade(logs / "trades", 100, "test", "核对", 银票=1200, 持货={"纸钱": 15})
    task.shop.open.return_value = {"盐": 0, "酒": 1}
    task.shop.quotes.return_value = {"盐": 5501, "酒": 4200}
    with patch.object(ps.Navigator, "_transfer") as move:
        ps.Task._transfer(task, {"from": "aolai.huaguo_entrance"}, "花果山")
        move.assert_called_once()
    task.shop.open.assert_called_once_with("aolai.merchant", passing=True)
    assert task.shop.quotes.call_args.kwargs["fresh"]
    task.shop.close.assert_called_once()
    task.shop.state.assert_not_called()
    task.trade.buy.assert_not_called()
    task.trade.sell.assert_not_called()
    assert latest_trade(logs / "trades")["持货"] == {"纸钱": 15}
    assert route.purchase_route("北俱芦洲") == [("changshou", "傲来国")]
    with patch.object(clock, "time", return_value=612):
        assert route.purchase_route("北俱芦洲") == [("aolai", "长寿村")]


@pytest.mark.parametrize("end", [181, 612], ids=["second-refresh", "big-refresh"])
def test_survey_crossing_refresh_is_not_a_complete_shelf(logs, monkeypatch, end):
    monkeypatch.setattr(clock, "SECOND_REFRESH", "03:00")
    task = mock_task(ticket_id="test")
    save_trade(logs / "trades", 100, "test", "核对", 银票=1200, 持货={"纸钱": 15})
    task.shop.open.return_value = {"盐": 0}

    def quote(*args, **kwargs):
        monkeypatch.setattr(clock, "time", lambda: end)
        return {"盐": 5500 if task.shop.open.call_count == 1 else 5400}

    task.shop.quotes.side_effect = quote
    task.npc_vision.captcha.return_value = False
    with patch.object(market, "shop_origin", return_value=None):
        Market.sample_aolai(task.market)
    assert task.shop.open.call_count == task.shop.close.call_count == 2
    if end == 612:
        assert not price_book(logs / "prices", 120, clock.SECOND_REFRESH)
    assert price_book(logs / "prices", end, clock.SECOND_REFRESH)["aolai.merchant"]["买价"] == {"盐": 5400}


def test_changan_cached_poor_bid_then_purchase_diyu_without_empty_departure(logs):
    task = mock_task(ticket_id="test")
    for pid in ("changan.merchant", "changan.goods_merchant"):
        records.record_price("test", pid, "佛珠", 3500, selling=True)
    task.trade.trial.side_effect = lambda *a: Trade.trial(task.trade, *a)
    task.market.run.side_effect = lambda *a: Market.run(task.market, *a)
    task.trade.purchase.side_effect = lambda *a: Trade.purchase(task.trade, *a)
    task.market.visit.side_effect = shop_visits([dict(cash=42000, cargo={}, slots={item: i for i, item in enumerate(prices)}, buy=prices, sell={})
                              for prices in ({"佛珠": 7200}, {"佛珠": 7100},
                                             {"首饰": 4200, "纸钱": 2950}, {"首饰": 3600, "纸钱": 2900})])
    task.shop.quote.return_value = 3600
    task.trade.buy.return_value = 2400
    assert ps.Task._buy_goods(task, "长安城")
    assert [call.args for call in task.market.run.call_args_list] == [("changan", "傲来国"), ("diyu", "北俱芦洲")]
    task.trade.buy.assert_called_once()
    assert task.trade.buy.call_args.args[:2] == ("diyu.goods_merchant", "首饰")
    assert route.sale_market({"首饰": 6}) == "beiju"


def test_still_survey_near_big_refresh_and_wait_after_return(logs, monkeypatch):
    task = mock_task(ticket_id="test")
    save_trade(logs / "trades", 530, "test", "核对", 银票=1200, 持货={"纸钱": 15})
    monkeypatch.setattr(clock, "time", lambda: 540)
    task.shop.open.return_value = {"酒": 0}
    task.shop.quotes.return_value = {"酒": 4200}
    Market.sample_aolai(task.market)
    task.shop.open.assert_called_once()
    task.shop.close.assert_called_once()
    save_trade(logs / "trades", 560, "test", "核对", 银票=80000, 持货={})
    monkeypatch.setattr(clock, "time", lambda: 560)
    task.goto.side_effect = lambda *a, **kw: monkeypatch.setattr(clock, "time", lambda: 600)
    task.sleep.side_effect = lambda seconds: monkeypatch.setattr(clock, "time", lambda: 600 + seconds)
    task.market.run.return_value = None
    assert ps.Task._buy_goods(task, "北俱芦洲")
    task.sleep.assert_called_once_with(12)
    task.market.run.assert_called_once_with("aolai", "长寿村")


def test_submission_timeout_keeps_last_real_balance(logs):
    folder = logs / "trades"
    save_trade(folder, 100, "test", "核对", 银票=150000, 持货={})
    task = restart()
    task.ticket_id = "test"
    task.in_map.return_value = True
    task.ticket.active.side_effect = TimeoutError()
    task.interact.side_effect = lambda pid, check, *a, **kw: check()
    with pytest.raises(TimeoutError):
        Ticket.submit(task.ticket)
    task._click_once.assert_called_once_with(task._dialog.return_value, "给我些任务")
    assert latest_trade(folder)["操作"] == "核对"
    assert latest_trade(folder)["银票"] == 150000


def test_resume_unsold_cargo_at_market_when_tracker_misses_ticket(logs):
    save_trade(logs / "trades", 100, "test", "行囊核对", 银票=2544, 持货={"扇子": None}, 地图="傲来国")
    task = restart()
    task.require_map.return_value = "傲来国"
    task.ticket.active.return_value = False
    task.market.run.side_effect = TimeoutError("商人未确认")
    with pytest.raises(TimeoutError):
        ps.Task.run(task)
    task.market.run.assert_called_once_with("aolai", None)
    task.goto.assert_not_called()
    task.ticket.receive.assert_not_called()
    task._buy_goods.assert_not_called()
    assert latest_trade(logs / "trades")["持货"] == {"扇子": None}


def test_restart_uses_current_ticket_status_for_legacy_record(logs):
    folder = logs / "trades"
    save_trade(folder, 100, "test", "交票待确认", 银票=150000, 持货={})
    task = restart()
    task.in_map.return_value = True
    task.ticket.active.return_value = False
    task._buy_goods.side_effect = None
    task._buy_goods.return_value = False
    ps.Task.run(task)
    task.npc_vision.captcha.assert_not_called()
    task._wait.assert_not_called()
    task.ticket.submit.assert_not_called()
    task.ticket.receive.assert_called_once()
    assert task._open_tracker.call_count == 2
    task._click_once.assert_not_called()
    state = latest_trade(folder)
    assert state["操作"] == "已交票"
    assert state["银票"] is None and state["持货"] == {} and state["下一站"] is None
    assert records.resume_trade(folder, 121) == {}


def test_submission_requires_visible_tracker_and_stable_absence(logs):
    task = restart()
    task.ticket_id = "test"
    task.in_map.return_value = True
    title = Box(520, 110, 50, 15, name="任务追踪")
    active = Box(490, 145, 60, 15, name="白虎任务")
    other = Box(490, 145, 60, 15, name="签到答题")
    task.ocr.side_effect = [[], [title], [title, other], [title, active], [title, other], [title, other]]
    task.npc_vision.captcha.side_effect = [True] + [False] * 6

    def wait(check, *args, **kwargs):
        for _ in range(6):
            assert not check()
        return check()

    task._wait.side_effect = wait
    task.ticket.read = Ticket.read.__get__(task.ticket)
    task.ticket.active = Ticket.active.__get__(task.ticket)
    assert Ticket.submit(task.ticket)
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
        records.save_price(folder, 120, "test", key + ".merchant", scene, scene + "商人", item, price, False, None)
    assert records.shelf_prices(folder, "diyu.merchant", 120) == {"纸钱": 2800}
    assert records.shelf_prices(folder, "changan.merchant", 120) == {"佛珠": 6100}


def test_price_cycle_migrates_old_snapshot_and_expires(logs):
    from datetime import datetime
    after = datetime(2026, 12, 28, 10, 20, 10).timestamp()
    before = after - 1
    folder = logs / "prices"
    folder.mkdir(parents=True)
    path = folder / "latest.json"
    old = {"diyu.merchant": {"地图": "地府", "商人": "地府商人", "买价": {
        "纸钱": {"大刷": records.period(before), "单价": 2800},
        "首饰": {"大刷": records.period(before - 600), "单价": 3200}}}}
    path.write_text(json.dumps(old), encoding="utf8")
    assert records.shelf_prices(folder, "diyu.merchant", before) == {"纸钱": 2800}
    with patch.object(clock, "time", return_value=before):
        records.record_price("test", "changan.merchant", "佛珠", 6000)
    maps = json.loads(path.read_text("utf8"))[records.period(before)]
    assert set(maps) == {"地府", "长安城"}
    assert maps["地府"]["地府商人"]["商品"]["纸钱"]["单价"] == 2800
    assert not records.shelf_prices(folder, "diyu.merchant", after)
    with patch.object(clock, "time", return_value=after):
        records.record_price("test", "diyu.merchant", "纸钱", 2600)
    assert list(json.loads(path.read_text("utf8"))) == [records.period(after)]
    assert records.shelf_prices(folder, "diyu.merchant", after) == {"纸钱": 2600}
    assert price_book(folder, before, clock.SECOND_REFRESH) == {}
    assert sum(len(p.read_text("utf8").splitlines()) for p in (folder / "history").glob("*.jsonl")) == 2


def test_grouped_snapshot_keeps_sell_only_goods_out_of_shelf(logs):
    folder = logs / "prices"
    folder.mkdir(parents=True)
    pid = "diyu.merchant"
    old = {records.period(120): {"地府": {"地府商人": {
        "商人ID": pid, "买价": {"纸钱": {"单价": 2800, "记录时间": local_time(100)}},
        "卖价": {"香油": {"单价": 4300, "记录时间": local_time(110)}}}}}}
    path = folder / "latest.json"
    path.write_text(json.dumps(old), encoding="utf8")
    records.record_price("test", pid, "纸钱", 2300, True)
    items = json.loads(path.read_text("utf8"))[records.period(120)]["地府"]["地府商人"]["商品"]
    assert "单价" not in items["香油"]
    assert items["香油"]["回收价"]["时间未知"]["价格"] == 4300
    assert "单价时间" not in items["纸钱"]
    assert items["纸钱"]["回收价"]["二刷后"]["价格"] == 2300
    assert records.shelf_prices(folder, pid, 120) == {"纸钱": 2800}


def test_repurchase_quotes_keep_both_stages(logs):
    folder = logs / "prices"
    pid = "diyu.merchant"
    for stamp, price in [(82, 2200), (83, 2300), (84, 2350)]:
        records.save_price(folder, stamp, "test", pid, "地府", "地府商人", "纸钱", price, True, "01:23")
    items = json.loads((folder / "latest.json").read_text("utf8"))[records.period(84)]["地府"]["地府商人"]["商品"]
    assert items["纸钱"]["回收价"]["二刷前"]["价格"] == 2200
    assert items["纸钱"]["回收价"]["二刷后"]["价格"] == 2350
    assert price_book(folder, 84, "01:23", selling=True)[pid]["卖价"] == {"纸钱": 2350}


def test_cache_reads_only_once_and_tracks_writes(logs):

    prices, trades = logs / "prices", logs / "trades"
    pid = "diyu.merchant"
    records.record_price("test", pid, "纸钱", 2800, True)
    save_trade(trades, 120, "test", "核对", 银票=1072, 持货={"纸钱": 16})
    records._snapshot.cache_clear()
    records._history.cache_clear()
    with patch.object(records.json, "loads", wraps=json.loads) as parse:
        for _ in range(10):
            assert latest_trade(trades)["持货"].pop("纸钱") == 16
            assert records.cycle_prices(prices, records.period(120)).pop("地府")
            assert price_book(prices, 120, clock.SECOND_REFRESH, selling=True)[pid]["卖价"].pop("纸钱") == 2800
        assert parse.call_count == 2
        records.record_price("test", pid, "纸钱", 3000, True)
        save_trade(trades, 121, "test", "核对", 银票=2000)
        assert latest_trade(trades)["银票"] == 2000
        assert price_book(prices, 120, clock.SECOND_REFRESH, selling=True)[pid]["卖价"]["纸钱"] == 3000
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
    records.record_price("test", "diyu.merchant", "纸钱", 2800, True)
    assert price_book(prices, 120, clock.SECOND_REFRESH, selling=True)
    next((prices / "history").glob("*.jsonl")).write_text("", encoding="utf8")
    assert price_book(prices, 120, clock.SECOND_REFRESH, selling=True)
    (prices / "latest.json").unlink()
    assert not price_book(prices, 120, clock.SECOND_REFRESH, selling=True)


@pytest.mark.parametrize("seen", [{}, {"盐": (17, None)}])
def test_same_balance_preserves_missing_cargo(logs, seen):
    folder = logs / "trades"
    cargo = {"盐": 6, "蜡烛": 1}
    save_trade(folder, 100, "test", "行囊核对", 银票=1194, 持货=cargo)
    task = mock_task(ticket_id="test")
    task._wait.return_value = 1194, seen
    with pytest.raises(InteractionTimeout, match="银票未变"):
        Shop.state(task.shop, "changshou.merchant")
    assert latest_trade(folder)["持货"] == cargo


@pytest.mark.parametrize("counts,expected", [((16, 16), 16), ((1, 16), None), ((None, None), None)])
def test_bag_count_optional(logs, counts, expected):
    task = mock_task(ticket_id="test")
    task._wait.side_effect = lambda check, *a, **kw: check() or check()
    task.current_map.return_value = "地府"
    with patch.object(shop, "shop_origin", return_value=(0, 0)), patch.object(shop, "shop_numbers", return_value=(1072, {})), patch.object(
            shop, "cargo_slots", side_effect=[{"纸钱": (16, n)} for n in counts]):
        cash, cargo = Shop.state(task.shop, None)
    assert cash == 1072 and cargo == {"纸钱": (16, expected)}
    state = latest_trade(logs / "trades")
    assert state["持货"] == {"纸钱": expected}
    assert route.sale_market(state["持货"]) == "beiju"
    offer = strategy.best_sale({"商人": {"纸钱": 3000}, "货商": {"纸钱": 3500}}, "纸钱", expected)
    assert offer.merchant == "货商"
    assert offer.total == (56000 if expected else None)


@pytest.mark.parametrize("item", ["佛珠", "扇子", "武器", "棉布"])
def test_changan_goods_resume_to_aolai(logs, item):
    task = mock_task(ticket_id="test")
    assert route.purchase_route("长安城")[0] == ("changan", "傲来国")
    ps.Task._sell_goods(task, "北俱芦洲", {item: None})
    task.market.run.assert_called_once_with("aolai", None)
    assert latest_trade(logs / "trades")["下一站"] == "傲来国"


@pytest.mark.parametrize("opened", [True, False])
def test_tracker_only_opens_when_closed(opened):
    task = mock_task()
    task.frame = np.zeros((480, 640, 3), np.uint8)
    task.executor.method.origin = (622, 261)
    task.npc_vision.captcha.return_value = False
    with patch("mhxy.core.interaction.window.tracker_open", side_effect=[None, opened, True]):
        ps.Task._open_tracker(task)
        ps.Task._open_tracker(task)
    assert task._click_once.call_count == int(not opened)
    task.executor.method.bot.hardware.move_verified.assert_called_once()


@pytest.mark.parametrize("direction", [False, True, None])
def test_tracker_rechecks_after_crowded_stalls_and_lost_cursor(direction):
    from mhxy.core.vision.scene import stalls_visible

    task = mock_task()
    task.executor.method.origin = (622, 261)
    task.npc_vision.captcha.return_value = False
    task.npc_vision.detect.return_value = []
    task.frame = np.zeros((480, 640, 3), np.uint8)
    task.frame[120:220, 320:500] = (190, 200, 240)
    assert not stalls_visible(task.frame)
    for y in (125, 147, 169):
        task.frame[y:y+12, 330:410:2] = (230, 100, 30)
    assert stalls_visible(task.frame)
    task.executor.method.bot.hardware.move_verified.side_effect = TargetChanged("未点击")
    with patch("mhxy.core.interaction.window.tracker_open", side_effect=[None, None, direction]):
        ps.Task._open_tracker(task)
    task.executor.interaction.press_alt_h.assert_called_once()
    assert task._click_once.call_count == int(direction is False)


def test_tracker_does_not_double_click_on_delayed_feedback():
    task = mock_task()
    task.npc_vision.captcha.return_value = False
    task.wait_until.side_effect = [None, True]
    with patch("mhxy.core.interaction.window.tracker_open", side_effect=[False, False]):
        ps.Task._open_tracker(task)
    task._click_once.assert_called_once()
    box = task._click_once.call_args.args[0]
    assert 627 <= box.x < box.x + box.width <= 633
    assert 120 <= box.y < box.y + box.height <= 128


def test_unknown_tracker_does_not_click():
    task = mock_task()
    task.frame = np.zeros((480, 640, 3), np.uint8)
    task.executor.method.origin = (622, 261)
    task.npc_vision.captcha.return_value = False
    with patch("mhxy.core.interaction.window.tracker_open", return_value=None):
        ps.Task._open_tracker(task)
    task._click_once.assert_not_called()


def test_old_cargo_survives_transfer_without_old_cash(logs):
    folder = logs / "trades"
    save_trade(folder, 100, "test", "核对", 银票=150000, 持货={"纸钱": None})
    with patch.object(clock, "time", return_value=4000):
        state = ps.Task._resume(restart())
    assert state["银票"] is None
    assert route.sale_market(state["持货"]) == "beiju"
    save_trade(folder, 4001, "test", "过图", 地图="大唐国境")
    assert latest_trade(folder)["银票"] is None
    assert latest_trade(folder)["持货"] == {"纸钱": None}


def test_complete_shelf_after_restart(logs):

    folder = logs / "prices"
    records.save_shop(folder, 120, 票号="test", 大刷=records.period(120), 二刷设置=clock.SECOND_REFRESH,
                      阶段="二刷后", 地图="地府", 商人ID="diyu.merchant", 商人="地府商人",
                      库存={"纸钱": 40}, 买价={"纸钱": 2800}, 卖价={"布": 4000})
    records._snapshot.cache_clear()
    with patch.object(records, "_daily_prices", side_effect=AssertionError):
        shop = price_book(folder, 120, clock.SECOND_REFRESH)["diyu.merchant"]
        assert shop["买价"] == {"纸钱": 2800}
        assert "库存" not in shop
        latest = records.cycle_prices(folder, records.period(120))["地府"]["地府商人"]
        assert set(latest) == {"商人ID", "商品"}
        assert latest["商品"]["纸钱"] == {"单价": 2800}
        assert shop["卖价"] == {"布": 4000}
        assert not price_book(folder, 120, "05:00", selling=True)


@pytest.mark.parametrize("scene,target", [("傲来国", "长寿村"), ("长寿村", "傲来国")])
def test_local_purchase_and_sale_route(scene, target):
    from mhxy.core.navigation.navigator import plan_route
    for item in REFERENCE_PRICES[scene]:
        assert ps.WORLD.scene(route.sale_market({item: None}))["name"] == target
    (market, destination), = route.purchase_route(scene)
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

    task.market.run.side_effect = visit
    ps.Task.run(task)
    assert visits == [("aolai", None), ("aolai", "长寿村"), ("changshou", None),
                      ("changshou", "傲来国"), ("aolai", None)]
    task.ticket.submit.assert_called_once()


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
    task._sell_goods.side_effect = InteractionTimeout("成交未确认")
    with pytest.raises(InteractionTimeout, match="成交未确认"):
        ps.Task.run(task)
    task._sell_goods.assert_called_once()


def test_priority_salt_one_shop(logs):
    task = mock_task(ticket_id="test")
    task.market.visit.side_effect = shop_visits([dict(cash=19 * 5400, cargo={}, slots={"盐": 0}, buy={"盐": 5400}, sell={})])
    task.shop.quote.return_value = 5400
    task.trade.buy.return_value = 0
    Market.run(task.market, "aolai", "长寿村")
    task.market.visit.assert_called_once()
    task.trade.buy.assert_called_once()
    task.trade.purchase.assert_not_called()


@pytest.mark.parametrize("remaining", [3400, 25000])
def test_salt_first_even_with_limited_cash_or_stock(logs, remaining):
    task = mock_task(ticket_id="test")
    task.market.visit.side_effect = lambda *a, **kw: Market.visit(task.market, *a, **kw)
    task.shop.open.return_value = {"蜡烛": 0, "盐": 1}
    task.shop.state.return_value = 41200, {}
    task.shop.quote.return_value = 5400
    task.trade.buy.return_value = remaining
    Market.run(task.market, "aolai", "长寿村")
    task.shop.open.assert_called_once_with("aolai.merchant")
    task.shop.quote.assert_called_once_with("盐", 1)
    task.shop.quotes.assert_not_called()
    task.trade.buy.assert_called_once_with("aolai.merchant", "盐", task.shop.open.return_value, 41200, 5400, 120)
    task.trade.purchase.assert_not_called()
    task.shop.close.assert_called_once()


def test_missed_maximum_does_not_buy_one_when_stock_is_sufficient(logs):
    task = mock_task(ticket_id="test", frame=np.zeros((480, 640, 3), np.uint8))
    task.shop.stock.return_value = {"盐": 0}
    task.wait_until.side_effect = lambda check, **kw: check() or check()
    with patch.object(trade, "shop_origin", return_value=(0, 0)), patch.object(
            trade, "selected_price", return_value=5300), patch.object(
            trade, "order_quantity", return_value=1), patch.object(trade, "stock_count", return_value=180):
        assert Trade.buy(task.trade, "aolai.merchant", "盐", {"盐": 0}, 41200, 5300, 120) is None
    assert [c.args[1] for c in task._click_once.call_args_list] == ["最大数量"]
    task.trade.balance.assert_not_called()
    assert not latest_trade(logs / "trades")


def test_sale_price_drop_requotes_before_submit(logs):
    task = mock_task(ticket_id="test")
    task.shop.quote.return_value = 3100
    sales = {"纸钱": {"商人": "北俱商人", "单价": 3500}}
    shops = ps.WORLD.market_pair("beiju")
    pid = next(p for p in shops if ps.WORLD.points[p]["name"] == "北俱商人")
    assert Trade.sell(task.trade, ShopSnapshot(pid, 110, 1059, {"纸钱": (2, None)}, {}), shops, sales) is None
    task._click_once.assert_not_called()
    assert price_book(logs / "prices", 120, clock.SECOND_REFRESH, selling=True)[pid]["卖价"]["纸钱"] == 3100


@pytest.mark.parametrize("selling", [False, True])
@pytest.mark.parametrize("start,end", [(609, 611), (82, 84)])
def test_stale_window_does_not_seed_new_prices(logs, start, end, selling):
    with patch.object(clock, "time", return_value=end):
        records.record_price("test", "diyu.merchant", "纸钱", 2800, selling, since=start)
    assert not (logs / "prices/latest.json").exists()


@pytest.mark.parametrize("start,end", [(590, 612), (60, 85)])
def test_refresh_during_dialog_reopens_before_reading(logs, monkeypatch, start, end):
    task = mock_task(ticket_id="test")
    task.market.visit.side_effect = lambda *a, **kw: Market.visit(task.market, *a, **kw)
    task.shop.open.return_value = {"佛珠": 0}
    task.shop.quotes.side_effect = [{"佛珠": 6100}, {"佛珠": 6200}]
    task.trade.purchase.return_value = 42000
    monkeypatch.setattr(clock, "SECOND_REFRESH", "01:23")
    monkeypatch.setattr(clock, "time", lambda: start)

    def state(pid):
        monkeypatch.setattr(clock, "time", lambda: end)
        return 42000, {}

    task.shop.state.side_effect = state
    Market.run(task.market, "changan", "地府")
    visits = [call.args[0] for call in task.shop.open.call_args_list]
    assert visits == ["changan.goods_merchant", "changan.goods_merchant", "changan.merchant"]
    assert task.shop.close.call_count == 2
    assert task.shop.quotes.call_count == 2
    assert all(call.kwargs["since"] == end for call in task.shop.quotes.call_args_list)
    assert price_book(logs / "prices", end, clock.SECOND_REFRESH)["changan.goods_merchant"]["买价"] == {"佛珠": 6100}


@pytest.mark.parametrize("start,end", [(540, 612), (25, 85)])
def test_refresh_before_buy_confirm_requotes_without_old_click(logs, monkeypatch, start, end):
    task = mock_task(ticket_id="test")
    task.market.run.side_effect = lambda *a, **kw: Market.run(task.market, *a, **kw)
    task.trade.purchase.side_effect = lambda *a: Trade.purchase(task.trade, *a)
    task.market.visit.side_effect = shop_visits([dict(cash=42000, cargo={}, slots={"纸钱": 0}, buy={"纸钱": 2800})] * 4)
    task.shop.quote.return_value = 2800
    monkeypatch.setattr(clock, "SECOND_REFRESH", "01:23")
    monkeypatch.setattr(clock, "time", lambda: start)

    def prepare(*args, **kwargs):
        monkeypatch.setattr(clock, "time", lambda: end)
        return True

    task.wait_until.side_effect = prepare
    task.trade.buy.side_effect = lambda *a: Trade.buy(task.trade, *a) if task.trade.buy.call_count == 1 else 0
    with patch.object(trade, "shop_origin", return_value=(0, 0)), patch.object(trade, "select_max"):
        task.market.run("diyu", "北俱芦洲")
    assert task.market.run.call_count == 1  # 采价重试在本轮内完成
    assert [call.args[-1] for call in task.trade.buy.call_args_list] == [start, end]
    task._click_once.assert_not_called()


@pytest.mark.parametrize("start", [73, 600])
@pytest.mark.parametrize("cash,price", [(1000, 3750), (145000, 2500)])
def test_rush_sells_only_high_or_finishing_cargo(logs, monkeypatch, start, cash, price):
    monkeypatch.setattr(clock, "time", lambda: start)
    monkeypatch.setattr(clock, "SECOND_REFRESH", "01:23")
    task = mock_task(ticket_id="test")
    cargo = {"纸钱": (1, 2), "夜明珠": (2, 1)}
    task.market.visit.side_effect = shop_visits([dict(cash=cash, cargo=cargo, slots={}, buy={}, sell={"纸钱": price, "夜明珠": 4000})])
    Market.run(task.market, "beiju", None)
    task.sleep.assert_not_called()
    task.market.visit.assert_called_once()
    task.trade.sell.assert_called_once()
    assert task.trade.sell.call_args.args[2] == {"纸钱": {"商人": "北俱货商", "单价": price}}


@pytest.mark.parametrize("start", [73, 600])
def test_low_bid_waits_then_reopens_and_compares(logs, monkeypatch, start):
    monkeypatch.setattr(clock, "time", lambda: start)
    monkeypatch.setattr(clock, "SECOND_REFRESH", "01:23")
    task = mock_task(ticket_id="test")
    task.sleep.side_effect = lambda seconds: monkeypatch.setattr(clock, "time", lambda: start + seconds)
    task.market.visit.side_effect = shop_visits([dict(cash=1000, cargo={"纸钱": (1, 2)}, slots={}, buy={}, sell={"纸钱": p})
                              for p in (3749, 4500, 4900)])
    Market.run(task.market, "beiju", None)
    task.sleep.assert_called_once_with(12)
    assert [c.args[0] for c in task.market.visit.call_args_list] == [
        "beiju.goods_merchant", "beiju.goods_merchant", "beiju.merchant"]
    assert task.shop.close.call_count == 3  # 刷新、换店和售清各关闭一次
    task.trade.sell.assert_called_once()
    assert task.trade.sell.call_args.args[2]["纸钱"]["单价"] == 4900


def test_reuse_selected_item(logs):
    task = mock_task(frame=np.zeros((480, 640, 3), dtype="uint8"))
    task._wait.side_effect = lambda check, *a, **kw: (check(), check())[-1]
    with patch.object(shop, "selected_price", return_value=2764):
        assert Shop.quote(task.shop, "纸钱", 1, origin=(0, 0)) == 2764
    task._click_once.assert_not_called()
    task.ocr.assert_not_called()


def test_salt_limit_and_same_price_prefer_open_shop():
    quotes = {"a": {"盐": 5501, "蜡烛": 1800}, "b": {"蜡烛": 1800}}
    assert strategy.buy_offers("傲来国", quotes, "b") == [(1800, "b", "蜡烛"), (1800, "a", "蜡烛")]
    assert strategy.buy_offers("傲来国", {"a": quotes["a"]}) == []
    sales = strategy.compare_sales({"a": {"纸钱": 3200}, "b": {"纸钱": 3200}}, {"纸钱": (3, None)}, "b")
    assert sales["纸钱"]["商人"] == "b"
    assert not strategy.compare_sales({"a": {"纸钱": 3200}, "b": {}}, {"纸钱": (3, 16)}, "b")


def test_purchase_changed_cycle_during_walk(logs):
    task = mock_task(ticket_id="test")
    task.shop.open.return_value = {"纸钱": 0}
    task.shop.state.return_value = (40000, {})
    task.shop.quote.return_value = 2800
    with patch.object(clock, "time", side_effect=[590, 611]):
        Trade.purchase(task.trade, "地府", {"diyu.merchant": {"纸钱": 2800}}, ShopSnapshot(None, 590, 40000, {}, {}))
    task.trade.buy.assert_not_called()
    task.shop.close.assert_called_once()
    assert not (logs / "prices/latest.json").exists()


@pytest.mark.parametrize("bid,extra", [(2200, True), (2100, True), (2050, False), (1980, False)])
def test_above_base_trials_one_before_restocking(logs, bid, extra):
    task = mock_task(ticket_id="test")
    pid = "changan.merchant"
    task.trade.trial.side_effect = lambda *args: Trade.trial(task.trade, *args)
    task.shop.quote.side_effect = lambda item, slot, selling=False: bid if selling else 4100
    task.shop.state.return_value = 8200, {"武器": (17, 1)}
    task.trade.buy.side_effect = [8200, 0]
    view = ShopSnapshot(pid, 120, 12300, {}, {"武器": 1})
    balance = Trade.purchase(task.trade, "长安城", {pid: {"武器": 4100}}, view)
    orders = task.trade.buy.call_args_list
    assert orders[0].kwargs == {"quantity": 1}
    assert len(orders) == 1 + extra
    assert balance == (0 if extra else 8200)
    if extra:
        assert orders[1].args[3] == 8200
        assert orders[1].kwargs == {"capacity": 18, "estimate": 2 * bid}


@pytest.mark.parametrize("bid,refill", [(3400, "面粉"), (4500, "鹿茸")])
def test_over_base_compares_before_restocking(logs, bid, refill):
    task = mock_task(ticket_id="test")
    pid = "changshou.merchant"
    prices = {"鹿茸": 8000, "面粉": 3200}
    bids = {"鹿茸": bid, "面粉": 1700}
    task.trade.trial.side_effect = lambda *args: Trade.trial(task.trade, *args)
    task.shop.quote.side_effect = lambda item, slot, selling=False: (bids if selling else prices)[item]
    task.shop.state.return_value = 28800, {"鹿茸": (17, 1), "面粉": (16, 1)}
    task.trade.buy.side_effect = lambda pid, item, slots, cash, price, ts, **kw: cash - price * kw.get("quantity", cash // price)
    view = ShopSnapshot(pid, 120, 40000, {}, {"鹿茸": 0, "面粉": 1})
    Trade.purchase(task.trade, "长寿村", {pid: prices}, view)
    orders = task.trade.buy.call_args_list
    assert {o.args[1] for o in orders[:2]} == set(prices)
    assert all(o.kwargs["quantity"] == 1 for o in orders[:2])
    assert orders[2].args[1] == refill and orders[2].kwargs["capacity"] == 17
    assert orders[2].kwargs.get("quantity", 2) > 1


@pytest.mark.parametrize("bid,stock", [(3700, {"鹿茸", "面粉"}), (3700, {"鹿茸"}), (4500, {"鹿茸", "面粉"})])
def test_only_visit_high_for_missing_cheap_goods_when_trial_fails(logs, bid, stock):
    task = mock_task(ticket_id="test")
    low, high = ps.WORLD.market_pair("changshou")
    task.trade.purchase.side_effect = lambda *args: Trade.purchase(task.trade, *args)
    task.trade.trial.side_effect = lambda *args: Trade.trial(task.trade, *args)
    task.shop.open.return_value = {"鹿茸": 0, "面粉": 1}
    task.shop.state.return_value = 32000, {"鹿茸": (17, 1)}
    task.shop.quote.side_effect = lambda item, slot, selling=False: bid if selling else {"鹿茸": 8000, "面粉": 2500}[item]
    task.shop.quotes.return_value = {"面粉": 2500}
    task.trade.buy.side_effect = [32000, 2000 if bid == 3700 else 0]
    view = ShopSnapshot(low, 120, 40000, {}, {"鹿茸": 0})
    observed = {p: {"买价": {"鹿茸": price}} for p, price in [(low, 8000), (high, 8200)]}
    observed[high]["现货"] = stock
    market._deal(task.market, view, observed, 120, buying=True, shelf_book=None, partial={high})
    if bid == 3700 and "面粉" not in stock:
        task.shop.open.assert_not_called()
        task.trade.buy.assert_called_once()
        return
    if bid == 3700:
        task.shop.open.assert_called_once_with(high)
        task.shop.quotes.assert_called_once_with({"面粉": 1}, high, since=120, fresh=True)
        assert task.trade.buy.call_args.args[:2] == (high, "面粉")
    else:
        task.shop.open.assert_not_called()
        assert task.trade.buy.call_args.args[:2] == (low, "鹿茸")
    assert task.trade.buy.call_args.kwargs["capacity"] == 18


def test_large_ticket_compares_margin_and_fills_with_cheaper_goods(logs):
    task = mock_task(ticket_id="test")
    pid = "changshou.merchant"
    prices = {"鹿茸": 8000, "面粉": 3000}
    bids = {"鹿茸": 4600, "面粉": 1800}
    task.trade.trial.side_effect = lambda *args: Trade.trial(task.trade, *args)
    task.shop.quote.side_effect = lambda item, slot, selling=False: (bids if selling else prices)[item]
    task.shop.state.return_value = 96000, {"鹿茸": (17, 1), "面粉": (16, 1)}
    task.trade.buy.side_effect = [99000, 96000, 24000, 0]
    view = ShopSnapshot(pid, 120, 107000, {}, {"鹿茸": 0, "面粉": 1})
    assert Trade.purchase(task.trade, "长寿村", {pid: prices}, view) == 0
    orders = task.trade.buy.call_args_list
    assert [(o.args[1], o.kwargs.get("quantity")) for o in orders] == [
        ("鹿茸", 1), ("面粉", 1), ("鹿茸", 9), ("面粉", None)]
    assert orders[-1].kwargs["capacity"] == 8


def test_large_ticket_leaves_cash_when_extra_units_reduce_profit(logs):
    task = mock_task(ticket_id="test")
    pid = "changshou.merchant"
    prices = {"鹿茸": 8000, "面粉": 3000}
    task.trade.trial.return_value = (98000, set(prices), {"鹿茸": 9600, "面粉": 3200})
    task.shop.quote.return_value = 8000
    task.trade.buy.return_value = 2000
    view = ShopSnapshot(pid, 120, 109000, {}, {"鹿茸": 0, "面粉": 1})
    assert Trade.purchase(task.trade, "长寿村", {pid: prices}, view) == 2000
    task.trade.buy.assert_called_once_with(pid, "鹿茸", view.slots, 98000, 8000, 120, capacity=17, estimate=9600)


@pytest.mark.parametrize("now,refresh", [(20, "01:23"), (82, "01:23"), (120, None), (605, "01:23")])
def test_no_trial_outside_second_refresh_window(logs, monkeypatch, now, refresh):
    monkeypatch.setattr(clock, "SECOND_REFRESH", refresh)
    monkeypatch.setattr(clock, "time", lambda: now)
    task = mock_task(ticket_id="test")
    pid = "aolai.merchant"
    assert not strategy.premium_trial("傲来国", {pid: {"盐": 5800}}, 120000, now, refresh)
    pair = [(6900, pid, "鹿茸"), (2700, pid, "面粉")]
    assert not strategy.trial_items("长寿村", pair, 120000, now, refresh)
    Trade.trial(task.trade, pid, {"盐": 5800}, {"盐": 0}, 120000, now)
    task.trade.buy.assert_not_called()
    task.shop.quote.assert_not_called()


def test_before_second_refresh_skips_thin_margin_even_for_spare_slots(logs, monkeypatch):
    monkeypatch.setattr(clock, "time", lambda: 20)
    task = mock_task(ticket_id="test")
    pid = "changshou.merchant"
    view = ShopSnapshot(pid, 20, 100000, {}, {"鹿茸": 0, "面粉": 1})
    task.shop.quote.return_value = 6900
    task.trade.buy.return_value = 3400
    prices = {pid: {"鹿茸": 6900, "面粉": 2950}}
    assert Trade.purchase(task.trade, "长寿村", prices, view) == 3400
    task.trade.trial.assert_not_called()
    task.trade.buy.assert_called_once_with(pid, "鹿茸", view.slots, 100000, 6900, 20)


def test_premium_trial_keeps_salt_priority_and_refresh_guard():
    assert strategy.premium_trial("傲来国", {"a": {"盐": 5501}}, 42000, 120, "01:23") == strategy.Order("a", "盐", 5501, 1)
    assert not strategy.premium_trial("傲来国", {"a": {"盐": 5500, "酒": 4200}}, 42000, 120, "01:23")
    for scene, goods in REFERENCE_PRICES.items():
        item, base = next(iter(goods.items()))
        quotes = {"高": {item: base+100}, "低": {item: base+50}}
        assert strategy.premium_trial(scene, quotes, 42000, 120, "01:23") == strategy.Order("低", item, base+50, 1)
        assert not strategy.premium_trial(scene, quotes, base+50, 120, "01:23")
        for now in (70, 600):
            assert not strategy.premium_trial(scene, quotes, 42000, now, "01:23")


@pytest.mark.parametrize("cached", [False, True])
def test_trial_buys_one_each_then_picks_higher_ratio(logs, cached):
    task = mock_task(ticket_id="test")
    task.trade.trial.side_effect = lambda *args: Trade.trial(task.trade, *args)
    pid = "changan.merchant"
    prices = {"武器": 3500, "扇子": 3400}
    bids = {"武器": 1760, "扇子": 1740}  # 扇子回收单价低，比例更高
    if cached:
        for item, bid in bids.items():
            records.record_price("test", pid, item, bid, selling=True)
    task.shop.quote.side_effect = lambda item, slot, selling=False: (bids if selling else prices)[item]
    task.trade.buy.side_effect = [100] if cached else [13600, 10200, 0]
    task.shop.state.return_value = 10200, {"武器": (17, 1), "扇子": (16, 1)}
    Trade.purchase(task.trade, "长安城", {pid: prices}, ShopSnapshot(pid, 120, 17100, {}, {"武器": 1, "扇子": 2}))
    orders = [(c.args[1], c.kwargs.get("quantity") == 1) for c in task.trade.buy.call_args_list]
    assert orders == ([] if cached else [("武器", True), ("扇子", True)]) + [("扇子", False)]
    assert task.trade.buy.call_args.args[3] == (17100 if cached else 10200)
    task.trade.sell.assert_not_called()
    assert price_book(logs / "prices", 120, clock.SECOND_REFRESH, selling=True)[pid]["卖价"] == bids


@pytest.mark.parametrize("cash,winner", [(42000, "面粉"), (116000, "鹿茸")])
def test_trial_uses_total_gain_when_capacity_limited(logs, cash, winner):
    task = mock_task(ticket_id="test")
    task.trade.trial.side_effect = lambda *args: Trade.trial(task.trade, *args)
    pid = "changshou.merchant"
    prices = {"面粉": 2700, "鹿茸": 6900}
    for item, bid in {"面粉": 1620, "鹿茸": 3795}.items():
        records.record_price("test", pid, item, bid, selling=True)
    task.shop.quote.side_effect = lambda item, slot: prices[item]
    task.trade.buy.return_value = 0
    Trade.purchase(task.trade, "长寿村", {pid: prices}, ShopSnapshot(pid, 120, cash, {}, {"面粉": 0, "鹿茸": 1}))
    assert task.trade.buy.call_args.args[1] == winner


def test_trial_refresh_after_first_purchase_does_not_add_orders(logs, monkeypatch):
    task = mock_task(ticket_id="test")
    pid = "changan.merchant"
    task.trade.trial.side_effect = lambda *args: Trade.trial(task.trade, *args)
    task.shop.quote.return_value = 3500

    def bought(*args, **kwargs):
        monkeypatch.setattr(clock, "time", lambda: 612)
        return 13600

    task.trade.buy.side_effect = bought
    balance = Trade.purchase(task.trade, "长安城", {pid: {"武器": 3500, "扇子": 3400}}, ShopSnapshot(pid, 120, 17100, {}, {"武器": 0, "扇子": 1}))
    assert balance == 13600
    task.trade.buy.assert_called_once()
    task.shop.close.assert_called_once()
    assert not price_book(logs / "prices", 612, clock.SECOND_REFRESH, selling=True)


@pytest.mark.parametrize("invalid_row", [None, 334, 362])
def test_single_order_requires_exact_quantity_and_total(logs, invalid_row):
    from pathlib import Path
    import cv2
    image = Path(__file__).parent / "image/debug/paoshang_shots/win1_20261221_202840_439.png"
    frame = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), 1)
    if invalid_row:
        frame[invalid_row:invalid_row+24, 195:307] = frame[390:414, 195:307]
    task = mock_task(ticket_id="test", frame=frame)
    task.shop.stock.return_value = {"佛珠": 1}
    task.wait_until.side_effect = lambda check, **kw: check() or check()
    task.trade.balance.return_value = 42000 - 4217
    with patch.object(trade, "select_max") as maximum:
        balance = Trade.buy(task.trade, "changan.merchant", "佛珠", {"佛珠": 1}, 42000, 4217, 120, quantity=1)
    maximum.assert_not_called()
    if invalid_row:
        task._click_once.assert_not_called()
        assert balance is None
    else:
        task._click_once.assert_called_once()
        assert latest_trade(logs / "trades")["持货"] == {"佛珠": 1}
        task.trade.balance.return_value = balance - 4217 * 2
        with pytest.raises(InteractionTimeout, match="实际扣款"):
            Trade.buy(task.trade, "changan.merchant", "佛珠", {"佛珠": 1}, 42000, 4217, 120, quantity=1)
        assert latest_trade(logs / "trades")["数量"] == 3


@pytest.mark.parametrize("total", [10600, 5300])
def test_partial_order_verifies_total_before_submitting(logs, total):
    task = mock_task(ticket_id="test", frame=np.zeros((480, 640, 3), dtype="uint8"))
    task.shop.stock.return_value = {"盐": 0}
    task.wait_until.side_effect = lambda check, **kw: check() or check()
    task.trade.balance.return_value = 30600
    with patch.object(trade, "shop_origin", return_value=(0, 0)), patch.object(
            trade, "selected_price", return_value=5300), patch.object(trade, "amount", side_effect=[2, total, 41200] * 2):
        balance = Trade.buy(task.trade, "aolai.merchant", "盐", {"盐": 0}, 41200, 5300, 120, quantity=2)
    task.executor.interaction.enter_quantity.assert_called_once_with((0, 0), 2)
    if total == 10600:
        assert balance == 30600
        assert latest_trade(logs / "trades")["数量"] == 2
        assert task._click_once.call_count == 2
    else:
        assert balance is None
        task.trade.balance.assert_not_called()
        assert not latest_trade(logs / "trades")
        assert task._click_once.call_count == 1


def test_order_check_only_matches_target():
    task = mock_task(frame=np.zeros((480, 640, 3), dtype="uint8"))
    task.npc_vision.goods_icon.return_value = (123, 24)
    assert Shop.stock(task.shop, origin=(0, 0), target="纸钱") == {"纸钱": 2}
    task.npc_vision.goods_icon.assert_called_once()
    task.current_map.assert_not_called()


@pytest.mark.parametrize("cached", [False, True])
def test_entire_cargo_goes_to_high_shop_then_buy_low(logs, cached):
    task = mock_task(ticket_id="test", frame=np.zeros((480, 640, 3), np.uint8))
    task.market.visit.side_effect = lambda *a, **kw: Market.visit(task.market, *a, **kw)
    task.trade.sell.side_effect = lambda *a, **kw: Trade.sell(task.trade, *a, **kw)
    task.trade.purchase.side_effect = lambda *a: Trade.purchase(task.trade, *a)
    low, high = ps.WORLD.market_pair("changshou")
    prices = {low: {"符": 4100}, high: {"符": 4800}}
    if cached:
        for pid, buy in prices.items():
            records.save_shop(logs / "prices", 60, 大刷=records.period(60), 阶段="二刷前", 二刷设置=clock.SECOND_REFRESH,
                         地图="长寿村", 商人ID=pid, 商人=ps.WORLD.points[pid]["name"], 买价=buy, 卖价={})
    visits = []
    task.shop.open.side_effect = lambda pid: visits.append(pid) or {"符": 0}
    task.shop.quotes.side_effect = lambda slots, pid, **kw: prices[pid]
    cargo = {"盐": (16, 2), "酒": (17, 1)}
    task.shop.state.side_effect = ([(1000, cargo)] * (1 if cached else 2)
                                    + [(17000, {"酒": (17, 1)}), (22000, {}), (22000, {})])
    task.trade.balance.side_effect = [17000, 22000]
    task.trade.buy.return_value = 1500
    task._wait.side_effect = lambda check, *a, **kw: check() or check()
    reads = []
    def quote(item, slot, **kw):
        reads.append((visits[-1], item))
        return {"盐": 8000, "酒": 5000, "符": 4100}[item]
    task.shop.quote.side_effect = quote
    with patch.object(trade, "shop_origin", return_value=(0, 0)), patch.object(trade, "select_max") as maximum, patch.object(
            trade, "selected_price", side_effect=lambda frame, boxes, slot, **kw: {16: 8000, 17: 5000}[slot]), patch.object(
            trade, "cargo_slots", return_value=cargo), patch.object(
            trade, "order_quantity", side_effect=[2, 2, 1, 1]):
        Market.run(task.market, "changshou", None)
    maximum.assert_called_once_with(task, (0, 0), selling=True)  # 两件盐点最大，单件酒直接卖。
    assert visits == ([high, low] if cached else [low, high, low])
    assert reads == [(high, "盐"), (high, "酒"), (low, "符")]
    assert task.shop.quotes.call_count == (0 if cached else 2)
    assert task.trade.buy.call_args.args[:2] == (low, "符")
    assert set(price_book(logs / "prices", 120, clock.SECOND_REFRESH, selling=True)) == {high}


def test_equal_shelves_sell_in_current_shop_without_returning(logs):
    task = mock_task(ticket_id="test")
    task.market.run.side_effect = lambda *a, **kw: Market.run(task.market, *a, **kw)
    task.market.visit.side_effect = lambda *a, **kw: Market.visit(task.market, *a, **kw)
    task.shop.state.return_value = 1000, {"盐": (16, 2)}
    task.shop.open.return_value = {"符": 0}
    task.shop.quotes.return_value = {"符": 4100}
    task.shop.quote.side_effect = [8000, 8500]
    task.market.run("changshou", None)
    a, b = ps.WORLD.market_pair("changshou")
    assert [c.args[0] for c in task.shop.open.call_args_list] == [a, b]
    assert task.shop.quotes.call_count == 2
    task.shop.quote.assert_not_called()
    assert task.trade.sell.call_args.args[2]["盐"] == {"单价": None, "商人": ps.WORLD.points[b]["name"]}


def test_round_trip_reads_both_prices_in_one_visit(logs):
    task = mock_task(ticket_id="test")
    task.shop.state.return_value = 1194, {"盐": (17, 6)}
    task.shop.quote.return_value = 8919
    task.shop.quotes.return_value = {"符": 4656}
    pid = "changshou.merchant"
    result = Market.visit(task.market, pid, selling=True, slots={"符": 1})
    assert result.buy == {"符": 4656} and result.sell == {"盐": 8919}
    task.shop.open.assert_not_called()


@pytest.mark.parametrize("remaining", [{}, {"蜡烛": (18, 1)}])
def test_return_purchase_reuses_sale_window_only_after_sellout(logs, remaining):
    task = mock_task(ticket_id="test", frame=np.zeros((480, 640, 3), np.uint8))
    task.shop.state.return_value = 57559, remaining
    task.shop.quote.return_value = 8919
    task.trade.balance.return_value = 57559
    task._wait.side_effect = lambda check, *a, **kw: check() or check()
    a, b = "changshou.merchant", "changshou.goods_merchant"
    from mhxy.task.business.market import _sell_and_restock
    prices = {a: {"符": 4656}, b: {"符": 4416}}
    task.trade.sell.side_effect = lambda *args: Trade.sell(task.trade, *args)
    with patch.object(trade, "shop_origin", return_value=(0, 0)), patch.object(
            trade, "selected_price", return_value=8919), patch.object(
            trade, "cargo_slots", return_value={"盐": (17, 6)}), patch.object(trade, "order_quantity", return_value=6):
        _sell_and_restock(task, "长寿村", (a, b), {"盐": {"商人": "长寿商人", "单价": 8919}},
                          ShopSnapshot(a, 100, 4045, {"盐": (17, 6)}, {"符": 1}), prices)
    if remaining:
        task.trade.purchase.assert_not_called()
    else:
        task.trade.purchase.assert_called_once_with("长寿村", prices, ShopSnapshot(a, 100, 57559, {}, {"符": 1}))
        task.shop.close.assert_not_called()


def test_stop_at_aolai_even_with_cached_shelf(logs):
    task = mock_task(ticket_id="test")
    save_trade(logs / "trades", 100, "test", "核对", 银票=1059, 持货={"纸钱": None})
    task.shop.open.side_effect = [{"盐": 0}, InteractionTimeout("尚未开店"), {"盐": 0}]
    task.shop.quotes.side_effect = [{"盐": 5700}, {"盐": 5400}]
    task.npc_vision.captcha.return_value = False
    task.wait_until.return_value = True
    with patch.object(market, "shop_origin", return_value=None):
        Market.sample_aolai(task.market)
        Market.sample_aolai(task.market)
    assert task.shop.open.call_count == 3
    assert price_book(logs / "prices", 120, clock.SECOND_REFRESH)["aolai.merchant"]["买价"] == {"盐": 5400}
    task.trade.buy.assert_not_called()
    task.trade.sell.assert_not_called()


def test_failed_stop_does_not_enter_huaguo(logs):
    task = mock_task(ticket_id="test")
    save_trade(logs / "trades", 100, "test", "核对", 银票=1059, 持货={"纸钱": 16})
    task.market.sample_aolai.side_effect = lambda: Market.sample_aolai(task.market)
    task.shop.open.side_effect = InteractionTimeout("未开店")
    task.npc_vision.captcha.return_value = False
    task.wait_until.return_value = True
    with patch.object(ps.Navigator, "_transfer") as move, patch.object(market, "shop_origin", return_value=None):
        with pytest.raises(RuntimeError, match="采价未完成"):
            ps.Task._transfer(task, {"from": 传送点.花果山入口}, "花果山")
    assert task.shop.open.call_count == 3
    move.assert_not_called()


@pytest.mark.parametrize("screen", ["场景", "菜单", "延迟开店", "未知提示", "验证"])
def test_aolai_retry_uses_current_screen(screen):
    task = mock_task()
    task.in_map.return_value = True
    task.npc_vision.captcha.return_value = screen == "验证"
    task.npc_vision.detect.return_value = [] if screen == "场景" else [{"name": "对话窗口"}]
    task.ocr.return_value = [Box(100, 205, 60, 15, name="傲来商人")]
    button = Box(80, 280, 64, 16, name="我要交易")
    task._dialog.return_value = button if screen == "菜单" else None
    task.shop.stock.return_value = {"盐": 0}
    task._wait.side_effect = lambda check, *a, **kw: check() or check() or ps.Task._wait(task, check, *a, **kw)
    task.wait_until.return_value = None
    origin = (0, 0) if screen == "延迟开店" else None
    with patch.object(shop, "shop_origin", return_value=origin), patch("mhxy.core.interaction.npc.save_timeout"):
        if screen in ("未知提示", "验证"):
            with pytest.raises(RuntimeError):
                Shop.open(task.shop, 人物.傲来商人, passing=True)
        else:
            result = Shop.open(task.shop, 人物.傲来商人, passing=True)
            if screen == "延迟开店":
                assert result == {"盐": 0}
    task.sleep.assert_not_called()
    assert task.talk.call_count == int(screen == "场景")
    assert task.select.call_count == int(screen == "菜单")
    if screen == "菜单":
        assert task.select.call_args.args[0] == button


def test_transient_shop_notice_is_kept_in_dialog_trace():
    task = mock_task()
    capture = task.executor.method
    trace = InteractionTrace("dialog", "我要交易", 0, None)
    capture.bot.hardware.trace = trace
    capture.decision_frame = np.zeros((480, 640, 3), dtype="uint8")
    task.ocr.return_value = [Box(85, 257, 120, 18, name="临时提示")]
    task._dialog.side_effect = [object(), None]
    with patch.object(shop, "shop_origin", return_value=None):
        Shop.stock(task.shop)
        assert not trace.frames
        Shop.stock(task.shop)
        first = capture.decision_frame
        capture.decision_frame = first.copy()
        Shop.stock(task.shop)
        assert trace.frames["notice"] is first
