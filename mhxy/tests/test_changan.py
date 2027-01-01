import json
from datetime import datetime
from unittest.mock import Mock, patch

import numpy as np
import pytest

from mhxy.core.navigation.world import WORLD
from mhxy.core.recovery import InteractionTimeout
from mhxy.task.business.market import Market
from mhxy.task.business.records import latest_trade, period, price_book
from mhxy.task.business.shop import Shop, ShopSnapshot, selected_price
from mhxy.task.business.strategy import compare_prices
from mhxy.task.business.ticket import Ticket
from mhxy.task.business.trade import Trade, select_max
from mhxy.task.paoshang import Task
from mhxy.tests.business_support import mock_task, shop_visits
from ok.feature.Box import Box


def test_price_uses_unique_selection_and_window_offset():
    frame = np.zeros((480, 640, 3), np.uint8)
    boxes = [Box(x, y+15, 4, 4, name=name) for x, y, name in
             [(185, 50, "货商"), (166, 316, "单价"), (214, 316, "6625")]]
    frame[85, 109:160] = (10, 223, 245)
    frame[85, 160:211] = 255
    frame[327:339, 202:295] = 75
    assert selected_price(frame, boxes, 1) == 6625
    frame[327:339, 202:295] = 182
    assert selected_price(frame, boxes, 1) == 6625
    assert selected_price(frame, boxes, 0) is None
    frame[85, 58:109] = (10, 223, 245)
    assert selected_price(frame, boxes, 1) is None


def test_compare_only_shared_items():
    result = compare_prices({"佛珠": 6756}, {"棉布": 4135, "佛珠": 6625})
    assert list(result) == ["佛珠"]
    assert result["佛珠"]["低价方"] == "长安商人"


@pytest.mark.parametrize("selling, slot", [(True, 18), (False, 1)])
@pytest.mark.parametrize("covered, unreadable", [(False, False), (True, False), (False, True), (True, True)])
def test_quote_moves_only_if_price_covered(selling, slot, covered, unreadable):
    task = mock_task()
    task.executor.method.origin = (100, 50)
    move = task.executor.method.bot.hardware.move_verified

    def wait(check, *args, **kwargs):
        task.frame = np.full((480, 640, 3), 182, np.uint8)
        x = 212 + (271 if selling else 0)
        task.frame[317:329, x:x+93] = 75 if covered else 182
        assert check() is None
        if unreadable:
            assert check() is None
            task.frame[:] = 182
            assert check() is None
        return check()

    task._wait.side_effect = wait
    with patch("mhxy.task.business.shop.shop_origin", return_value=(10, 5)), patch(
            "mhxy.task.business.shop.selected_price", side_effect=([None, None] if unreadable else []) + [1779, 1779]):
        assert Shop.quote(task.shop, "纸钱", slot, selling=selling) == 1779
    if covered and unreadable:
        move.assert_called_once_with(*((617, 344) if selling else (244, 200)), tolerance=3)
    else:
        move.assert_not_called()
    task._click_once.assert_called_once()
    box = task._click_once.call_args.args[0]
    assert (box.x, box.y) == ((497, 233) if selling else (124, 81))


def test_quotes_follow_shelf_order():
    task = mock_task(frame=shop_frame())
    stock = {"佛珠": 2, "扇子": 3, "棉布": 0}
    task.shop.quote.side_effect = [3000, 6000, 4000]
    assert Shop.quotes(task.shop, stock) == {"棉布": 3000, "佛珠": 6000, "扇子": 4000}
    task.ocr.assert_not_called()
    task.shop.close.assert_not_called()


@pytest.mark.parametrize("failures", [0, 1, 2])
@pytest.mark.parametrize("footer_first", [False, True])
def test_close_shop_retries_only_unsent_move(failures, footer_first):
    from mhxy.core.interaction.click import box_bounds
    from mhxy.core.recovery import TargetChanged

    task = mock_task()
    task.executor.method.origin = (0, 0)
    task._click_once.side_effect = [TargetChanged()] * failures + [True]
    def pick(items, weights):
        assert weights == [b.width*b.height for b in items]
        return [items[int(footer_first and task._click_once.call_count == 0)]]

    with patch("mhxy.core.interaction.window.choices", side_effect=pick), patch(
            "mhxy.task.business.shop.shop_origin", return_value=(10, 5)):
        Shop.close(task.shop)
    task.executor.method.bot.hardware.move_verified.assert_not_called()
    assert task._click_once.call_count == failures+1
    box, label = task._click_once.call_args.args
    assert label == "关闭货商"
    expected = [(64, 49, 581, 72), (64, 420, 600, 439)]
    if footer_first:
        expected.reverse()
    expected.append((589, 53, 597, 61))
    assert box_bounds(box) == expected[failures]
    assert task._click_once.call_args.kwargs["key"] == ("left" if failures == 2 else "right")


def test_shop_dark_regions_exclude_controls():
    from mhxy.core.interaction.click import CLOSE

    mask = np.zeros((480, 640), bool)
    for x, y, w, h in [CLOSE["shop_title"], CLOSE["shop_footer"], *CLOSE["shop_dark"]]:
        mask[y:y+h, x:x+w] = True
    assert mask[52, 55:572].all() and mask[425, 55:591].all()
    assert not mask[70:275].any()
    for dx in (0, 271):
        assert not mask[305:414, 193+dx:309+dx].any()
        assert not mask[334:357, 67+dx:145+dx].any()
        assert not mask[390:413, 94+dx:147+dx].any()
        assert mask[320, 84+dx] and mask[375, 84+dx]


def test_close_excludes_game_edges_and_does_not_repeat_unknown_result():
    from mhxy.core.interaction.click import box_bounds
    from mhxy.core.interaction.window import close_areas, close_box, close_window

    areas = close_areas(close_box((250, 38, 141, 19)), close_box((628, 42, 9, 9)),
                        close_box((173, 467, 245, 12)))
    assert [(box_bounds(box), key) for box, key in areas] == [((250, 38, 390, 56), "right")]
    attempt = Mock(side_effect=RuntimeError("发送结果未知"))
    with pytest.raises(RuntimeError, match="发送结果未知"):
        close_window(areas * 2, attempt)
    attempt.assert_called_once()


def test_manual_purchase_uses_latest_balance(tmp_path):
    task = mock_task(ticket_id=None)
    task.trade.purchase.side_effect = lambda scene, shelves, view: view.cash
    task.market.visit.side_effect = shop_visits([dict(cash=cash, cargo=cargo, slots={"佛珠": 0}, buy={"佛珠": 6500}, sell={})
                              for cash, cargo in [(42000, {}), (35500, {"佛珠": (11, 1)})]])
    with patch("mhxy.task.business.records.ROOT", tmp_path), patch("mhxy.task.business.clock.time", return_value=100):
        Market.run(task.market, "changan", "地府")
    assert task.market.visit.call_count == 2
    task.trade.purchase.assert_not_called()
    task.market.run.assert_not_called()  # 由主循环接管卖货


def test_refresh_restarts_at_current_merchant(tmp_path):
    task = mock_task(ticket_id=None)
    task.trade.purchase.side_effect = lambda scene, shelves, view: view.cash
    task.market.visit.side_effect = shop_visits([dict(cash=42000, cargo={}, slots={"佛珠": 0}, buy={"佛珠": p}, sell={}) for p in (6100, 6200, 6400, 6500)])
    with patch("mhxy.task.business.records.ROOT", tmp_path), patch(
            "mhxy.task.business.clock.time", side_effect=[540, 541, 610, 620, 630]):
        prices = Market.run(task.market, "changan", "地府")
    a, b = "changan.goods_merchant", "changan.merchant"
    assert [c.args[0] for c in task.market.visit.call_args_list] == [a, b, b, a]
    assert task.market.visit.call_args_list[2].args[1] is None
    assert task.shop.close.call_count == 3
    assert prices["佛珠"] == {"长安货商": 6500, "长安商人": 6400, "低价方": "长安商人"}
    task.ticket.receive.assert_not_called()


def test_second_shop_timeout_keeps_first_quote(tmp_path):
    task = mock_task(ticket_id=None)
    history = tmp_path / "mhxy/data/prices"

    def visit(pid, cached, **kwargs):
        if pid == "changan.goods_merchant":
            return ShopSnapshot(pid, kwargs["since"], cash=42000, cargo={}, slots={"佛珠": 0}, buy={"佛珠": 6500}, sell={})
        assert price_book(history, 592, None)["changan.goods_merchant"]["买价"] == {"佛珠": 6500}
        raise TimeoutError("第二家超时")

    task.market.visit.side_effect = visit
    with patch("mhxy.task.business.records.ROOT", tmp_path), patch("mhxy.task.business.clock.time", side_effect=[540, 541]):
        with pytest.raises(TimeoutError):
            Market.run(task.market, "changan", "地府")
    assert not price_book(history, 610, None)
    assert not (history / "comparison.json").exists()
    task.goto.assert_not_called()

    restarted = mock_task(ticket_id=None)
    restarted.trade.purchase.side_effect = lambda scene, shelves, view: view.cash
    restarted.market.visit.side_effect = shop_visits([dict(cash=40000, cargo={}, slots={"佛珠": 0}, buy={"佛珠": 6700}, sell={})])
    with patch("mhxy.task.business.records.ROOT", tmp_path), patch("mhxy.task.business.clock.time", return_value=550):
        prices = Market.run(restarted.market, "changan", "地府")
    restarted.market.visit.assert_called_once_with("changan.merchant", None, selling=False, since=550, slots=None,
                                                    initial=None, by_shelf=False,
                                                    compare_with={"佛珠": 6500})
    assert prices["佛珠"]["低价方"] == "长安货商"
    assert list(history.glob("*.json")) == [history / "latest.json"]
    assert latest_trade(history.parent / "trades")["银票"] == 40000
    book = price_book(history, 594, None)
    assert book["changan.goods_merchant"]["买价"] == {"佛珠": 6500}
    assert book["changan.merchant"]["买价"] == {"佛珠": 6700}
    assert restarted.trade.purchase.call_args.args[2].cash == 40000


def test_route_order_and_no_repeat_ticket(tmp_path):
    with patch("mhxy.task.business.records.ROOT", tmp_path), patch("mhxy.task.business.clock.time", return_value=100):
        for has_ticket in (False, True):
            task = mock_task(ticket_id=None)
            task.trade.purchase.side_effect = lambda scene, shelves, view: view.cash
            task.ticket.active.return_value = has_ticket
            task.npc_vision.captcha.return_value = False
            task.market.run.side_effect = lambda *args: Market.run(task.market, *args)
            task.market.visit.side_effect = shop_visits([
                dict(cash=42000, cargo={}, slots={item: 0}, buy={item: p}, sell={})
                for item in ("佛珠", "纸钱") for p in ((2900,) if has_ticket else (3000, 2900))])
            task.require_map.return_value = "长安城"
            task._resume.side_effect = lambda: Task._resume(task)
            task._buy_goods.side_effect = lambda scene: Task._buy_goods(task, scene)
            Task.run(task)
            book = price_book(tmp_path / "mhxy/data/prices", 100, None)
            assert book["diyu.goods_merchant"]["买价"]["纸钱"] < book["diyu.merchant"]["买价"]["纸钱"]
            if has_ticket:
                task.ticket.receive.assert_not_called()
            else:
                task.ticket.receive.assert_called_once()
            if has_ticket:
                expected = ["changan.merchant", "diyu.goods_merchant"]
                task.shop.close.assert_not_called()
            else:
                expected = ["changan.goods_merchant", "changan.merchant", "diyu.merchant", "diyu.goods_merchant"]
            assert [c.args[0] for c in task.market.visit.call_args_list] == expected
            assert [c.args[0] for c in task.goto.call_args_list] == ([] if has_ticket else ["vault.manager"])


@pytest.mark.parametrize("prompt,allowed", [("我可以送你去酆都", True), ("我可以送你去长安城", False)])
def test_station_destination(prompt, allowed):
    task = mock_task()
    task.ocr.return_value = [Box(x, y, 5, 5, name=name) for x, y, name in
                             [(146, 216, "驿站老板"), (175, 250, prompt), (120, 276, "是的，我要去")]]
    task.in_map.side_effect = lambda key: WORLD.scene(key)["name"] == "大唐国境"

    def wait(check, reason, **kwargs):
        result = check() or check()
        if not result:
            raise RuntimeError(reason)
        return result

    task._wait.side_effect = wait
    task.click_target.side_effect = lambda *args, **kw: Task.click_target(task, *args, **kw)
    task.interact.side_effect = lambda *args, **kw: Task.interact(task, *args, **kw)
    task.select.side_effect = lambda *args, **kw: Task.select(task, *args, **kw)
    edge = next(e for e in WORLD.links["changan"] if e["from"] == "changan.station")
    if allowed:
        Task._transfer(task, edge, "大唐国境")
        assert task._click_once.call_count == 2
    else:
        with pytest.raises(RuntimeError, match="目的地"):
            Task._transfer(task, edge, "大唐国境")
        task._click_once.assert_called_once()


@pytest.mark.parametrize("start,target,transfers,walk", [
    ("长安城", "vault.manager", ["changan.guild_manager", "guild.driver"], "changan.guild_manager"),
    ("帮派", "vault.manager", ["guild.driver"], None),
    ("无名城", "vault.manager", [], None),
    ("无名城", "changan.goods_merchant", ["vault.automaton", "guild.changan_entrance"], "changan.goods_merchant"),
    ("长安城", "guojing", ["changan.station"], "changan.station"),
])
def test_goto_uses_current_map(start, target, transfers, walk):
    task = Task(Mock(), None)
    task.next_frame = Mock()
    task.npc_vision = Mock()
    task.npc_vision.read_scene.return_value = start
    task.npc_vision.detect.return_value = []
    task.walker = Mock()
    task._walk_to = Mock()
    task._target = Mock(side_effect=lambda pid, **kw: pid)
    actions = []
    task.interact = Mock(side_effect=lambda pid, *_, **kw: actions.append(pid))
    task._click_once = Mock(side_effect=lambda pid, _: actions.append(pid))
    task.select = Mock()
    task._wait = Mock()
    task.goto(target)
    assert actions == transfers
    if "guild.changan_entrance" in transfers:
        task._target.assert_any_call("guild.changan_entrance", portal_destination="长安城")
    assert [c.args[0] for c in task._walk_to.call_args_list] == ([walk] if walk else [])
    if target == "vault.manager":
        task._target.assert_called_with(target)


def test_goto_refuses_partial_route():
    task = Task.__new__(Task)
    task.routes = Task.routes - {"huaguo.land_god.to_beiju"}
    task._transfer = Mock()
    with pytest.raises(RuntimeError, match="无可用路线"):
        task.goto("北俱芦洲", start="无名城")
    task._transfer.assert_not_called()


def test_select_does_not_repeat_on_timeout():
    task = Task.__new__(Task)
    task._click_once = Mock()
    task.wait_until = Mock(return_value=None)
    with pytest.raises(RuntimeError, match="未确认交易"):
        task.select("box", "我要交易", lambda: False, "未确认交易")
    task._click_once.assert_called_once_with("box", "我要交易")


def test_talk_orders_navigation_dialog_and_confirmation():
    task = mock_task()
    find, confirm = Mock(), Mock()
    task.interact.return_value = "选项框"
    task.select.return_value = {"佛珠": 2}
    result = Task.talk(task, "changan.merchant", "我要交易", find=find, confirm=confirm)
    assert [c[0] for c in task.method_calls] == ["goto", "interact", "select"]
    assert task.interact.call_args.args[1] is find
    assert task.select.call_args.args[:3] == ("选项框", "我要交易", confirm)
    assert result == {"佛珠": 2}


@pytest.mark.parametrize("refresh, later, visits", [
    ("05:10", 294, 1), ("05:10", 310, 1), ("05:10", 610, 2), (None, 200, 1),
])
def test_price_history(tmp_path, refresh, later, visits):
    with patch("mhxy.task.business.records.ROOT", tmp_path), patch("mhxy.task.business.clock.SECOND_REFRESH", refresh):
        for instant in (100, later):
            task = mock_task(ticket_id=None)
            task.trade.purchase.side_effect = lambda scene, shelves, view: view.cash
            task.market.visit.side_effect = shop_visits([
                dict(cash=42000, cargo={}, slots={"佛珠": 0}, buy={"佛珠": 6200}, sell={})
                for p in (1500, 1600)])
            with patch("mhxy.task.business.clock.time", return_value=instant):
                Market.run(task.market, "changan", "地府")
        assert task.market.visit.call_count == visits
        entry = task.market.visit.call_args_list[0].args[1]
        if later == 610:
            assert entry is None
        else:
            assert entry["买价"] == {"佛珠": 6200}
            assert entry["卖价"] == {}
        files = list((tmp_path / "mhxy/data/prices/history").glob("*.jsonl"))
        latest = json.loads((tmp_path / "mhxy/data/prices/latest.json").read_text("utf8"))
        assert list(latest) == [period(later)]
        assert len(latest[period(later)]["长安城"]) == 2
        assert len(files) == 1
        rows = [json.loads(line) for line in files[0].read_text(encoding="utf8").splitlines()]
        assert len(rows) == 2 + visits
        assert sum(bool(row["买价"]) for row in rows) == (4 if later == 610 else 2)
        assert not any(row["卖价"] for row in rows)
        ledger = tmp_path / "mhxy/data/trades/history" / files[0].name
        observations = [json.loads(line) for line in ledger.read_text(encoding="utf8").splitlines()]
        assert [row["操作"] for row in observations] == ["核对", "核对"]
        assert observations[0]["持货"] == {}
        assert observations[0]["票号"] is None


def test_daily_rollover(tmp_path):
    from mhxy.task.business.records import append_record, period, price_book

    midnight = datetime(2026, 12, 26).timestamp()
    for t, buy in [(midnight-1, {"佛珠": 6300}), (midnight+1, {})]:
        append_record(tmp_path, t, 大刷=period(t), 二刷设置=None, 阶段="时间未知",
                      商人ID="a", 库存={"佛珠": 70}, 买价=buy, 卖价={})
    assert len(list((tmp_path / "history").glob("*.jsonl"))) == 2
    assert price_book(tmp_path, midnight+2, None)["a"]["买价"] == {"佛珠": 6300}
    assert price_book(tmp_path, midnight+10, None) == {}


def test_ticket_numbers(tmp_path):
    task = mock_task()
    task.interact.return_value = (None, "领取")
    task._unique.side_effect = [None, "回执"]
    task.ticket.visible.return_value = False
    with patch("mhxy.task.business.records.ROOT", tmp_path), patch("mhxy.task.business.clock.time", return_value=100):
        for _ in range(2):
            Ticket.receive(task.ticket)
    path, = (tmp_path / "mhxy/data/trades/history").glob("*.jsonl")
    rows = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    assert [r["操作"] for r in rows] == ["领票", "领票"]
    assert rows[0]["票号"] != rows[1]["票号"]
    task._click_once.assert_called_once_with("回执", "关闭领票提示")


def test_shop_missing_stock_still_collects_prices():
    task = mock_task()
    task.frame = shop_frame()
    task.shop.open.return_value = {"佛珠": 0, "棉布": 1}
    task.shop.state.side_effect = lambda *args: Shop.state(task.shop, *args)
    task.shop.quotes.return_value = {"佛珠": 6100, "棉布": 3100}
    task.ocr.return_value = [Box(x, y, 4, 4, name=name) for x, y, name in [
        (185, 50, "货商"), (166, 316, "单价"), (210, 400, "42000"), (72, 76, "180")]]
    task.npc_vision.reader.side_effect = lambda crop, **kw: (
        Mock(txts=("42000",), scores=(.99,)) if crop.shape[1] > 100 else Mock(txts=None))
    task._wait.side_effect = lambda check, *args, **kw: check() or check()
    with patch("mhxy.task.business.shop.cargo_slots", return_value={}):
        result = Market.visit(task.market, "changan.merchant")
    assert result.cash == 42000 and result.cargo == {}
    assert result.buy == {"佛珠": 6100, "棉布": 3100}


def test_walk_interruption_does_not_trigger_battle_ocr_or_escape():
    task = Task.__new__(Task)
    task.npc_vision = Mock()
    edge = {"from": "guojing.diyu_entrance", "action": "walk_to_entrance"}
    with patch("mhxy.core.navigation.navigator.Navigator._transfer", side_effect=RuntimeError("中断")) as walk:
        with pytest.raises(RuntimeError, match="中断"):
            task._transfer(edge, "地府")
        walk.assert_called_once()
    task.npc_vision.is_battle_scene.assert_not_called()


@pytest.mark.parametrize("captcha", [True, False])
def test_input_guard_only_checks_captcha(captcha):
    from mhxy.core.vision.detector import Vision
    vision = Mock()
    vision.texts.return_value = []
    with patch("mhxy.core.vision.detector.locations", return_value=[(20, 10)] if captcha else []):
        assert Vision.captcha(vision, np.zeros((480, 640, 3), np.uint8)) is captcha
    assert vision.texts.call_count == int(not captcha)
    vision.is_battle_scene.assert_not_called()


@pytest.mark.parametrize("message", ["你我可没有业务往来哦！", "你已不再是商人", "商人资格已被取消"])
def test_merchant_denied_stops_before_retry(message):
    task = mock_task()
    with patch("mhxy.task.business.shop.save_timeout") as save:
        Shop.check_notice(task.shop, [Box(80, 130, 150, 16, name=message)])
        save.assert_not_called()
        with pytest.raises(RuntimeError, match="商人资格"):
            Shop.check_notice(task.shop, [Box(80, 255, 150, 16, name=message)])
        save.assert_called_once()
    task._click_once.assert_not_called()



def test_purchase_uses_cheapest_then_latest_cash():
    task = mock_task()
    offers = {"a": {"首饰": 3650},
              "b": {"首饰": 3400}}
    task.shop.open.return_value = {"首饰": 1}
    task.shop.state.side_effect = [(15128, {}), (8328, {"首饰": (2, None)})]
    task.shop.quote.side_effect = [3400, 3650]
    task.trade.buy.side_effect = [8328, 1028]
    with patch("mhxy.task.business.clock.time", return_value=100):
        assert Trade.purchase(task.trade, "地府", offers, ShopSnapshot(None, 100, 15128, {}, {})) == 1028
    assert [(c.args[0], c.args[3]) for c in task.trade.buy.call_args_list] == [("b", 15128), ("a", 8328)]


@pytest.mark.parametrize("cash, remaining, expected", [(9000, 2000, 1), (3000, 0, 0)])
def test_changan_buys_only_affordable_goods(cash, remaining, expected):
    task = mock_task()
    offers = {"a": {"佛珠": 7100, "扇子": 3500},
              "b": {"武器": 3800}}
    task.shop.open.return_value = {"扇子": 1}
    task.shop.state.return_value = cash, {}
    task.shop.quote.return_value = 3500
    task.trade.buy.return_value = remaining
    with patch("mhxy.task.business.clock.time", return_value=100):
        Trade.purchase(task.trade, "长安城", offers, ShopSnapshot(None, 100, cash, {}, {}))
    assert task.shop.open.call_count == expected
    assert task.trade.buy.call_count == expected


@pytest.mark.parametrize("balance, clicks", [(42000, 2), (41000, 1)])
def test_buy_max_checks_order_and_submits_once(balance, clicks):
    task = mock_task(ticket_id=None)
    task.frame = np.zeros((480, 640, 3), np.uint8)
    task.wait_until.side_effect = lambda check, **kw: check() or check()
    task.shop.stock.return_value = {"纸钱": 1}
    task.trade.balance.return_value = 2562
    with patch("mhxy.task.business.trade.shop_origin", return_value=(0, 0)), patch(
            "mhxy.task.business.trade.selected_price", return_value=2817), patch(
            "mhxy.task.business.trade.amount", return_value=balance), patch(
            "mhxy.task.business.trade.order_quantity", return_value=14), patch(
            "mhxy.task.business.clock.time", return_value=100), patch("mhxy.task.business.trade.save_trade"), patch(
            "mhxy.task.business.trade.save_timeout") as timeout:
        from mhxy.task.business.trade import save_trade
        task.trade.balance.side_effect = TimeoutError
        if balance == 42000:
            with pytest.raises(TimeoutError):
                Trade.buy(task.trade, "diyu.merchant", "纸钱", {"纸钱": 1}, 42000, 2817, 100)
            save_trade.assert_not_called()
            task._click_once.reset_mock()
        task.trade.balance.side_effect = None
        result = Trade.buy(task.trade, "diyu.merchant", "纸钱", {"纸钱": 1}, 42000, 2817, 100)
        assert timeout.call_count == int(balance != 42000)
        assert save_trade.call_count == int(clicks == 2)
        if result:
            assert save_trade.call_args.args[3] == "买入"
    assert task._click_once.call_count == clicks
    assert bool(result) == (clicks == 2)


@pytest.mark.parametrize("count", [None, 180])
def test_current_cheapest_shop_uses_max_when_stock_digits_missing(count):
    task = mock_task()
    slots = {"纸钱": 1}
    stock = {} if count is None else {"纸钱": count}
    task.trade.balance.return_value = 42000
    task.shop.quote.return_value = 2563
    task.trade.buy.return_value = 992
    offers = {"diyu.goods_merchant": {"纸钱": 2563},
              "diyu.merchant": {"纸钱": 2764}}
    with patch("mhxy.task.business.clock.time", return_value=100):
        cash = Trade.purchase(task.trade, "地府", offers, ShopSnapshot("diyu.goods_merchant", 100, 42000, {}, slots))
    task.shop.open.assert_not_called()
    task.shop.close.assert_called_once_with()
    task.trade.buy.assert_called_once_with("diyu.goods_merchant", "纸钱", slots, 42000, 2563, 100)
    assert cash == 992


@pytest.mark.parametrize("cash, expected, balances", [
    (42000, ["夜明珠", "纸钱"], [5400, 2500]), (3000, ["纸钱"], [100]), (115900, ["夜明珠"], [0])])
def test_purchase_maximizes_profit_then_quantity(cash, expected, balances):
    task = mock_task()
    offers = {"a": {"纸钱": 2900, "夜明珠": 6100}}
    task.trade.trial.return_value = (cash, set(), {"夜明珠": 8000, "纸钱": 3000})
    task.shop.open.return_value = {"纸钱": 1, "夜明珠": 2}
    task.shop.state.return_value = cash, {}
    task.shop.quote.side_effect = lambda item, slot: offers["a"][item]
    task.trade.buy.side_effect = balances
    with patch("mhxy.task.business.clock.time", return_value=100):
        assert Trade.purchase(task.trade, "地府", offers, ShopSnapshot(None, 100, cash, {}, {})) == balances[-1]
    assert [call.args[1] for call in task.trade.buy.call_args_list] == expected
    if cash == 115900:
        assert task.trade.trial.call_args.args[1] == offers["a"]
    else:
        task.trade.trial.assert_not_called()


def test_shelf_fast_path_reads_twice_without_full_ocr():
    task = mock_task()
    task._wait.side_effect = lambda check, *args, **kwargs: check() or check()
    with patch("mhxy.task.business.shop.selected_price", return_value=2764) as read:
        assert Shop.quote(task.shop, "纸钱", 2, origin=(0, 0)) == 2764
    task.ocr.assert_not_called()
    assert read.call_count == 2


@pytest.mark.parametrize("detected", ["text", "dialog", "none"])
def test_purchase_dismisses_receipt_once_before_balance(detected):
    task = mock_task(frame=np.zeros((480, 640, 3), np.uint8))
    popup = [Box(120, 255, 80, 18, name="你购买了纸钱")] if detected == "text" else []
    hits = [{"name": "对话窗口", "xyxy": (44, 220, 600, 370)}] if detected == "dialog" else []
    task.ocr.side_effect = [popup, popup, [], []]
    task.npc_vision.detect.side_effect = [hits, hits, [], []]
    task._wait.side_effect = lambda check, *args, **kwargs: check() or check() or check() or check()
    with patch("mhxy.task.business.trade.shop_numbers", return_value=(1059, {})):
        assert Trade.balance(task.trade, "diyu.goods_merchant", before=38919) == 1059
    assert task._click_once.call_count == int(detected != "none")


def test_recheck_suspicious_paper_price_before_leaving():
    task = mock_task()
    task.shop.quote.return_value = 2128
    task.executor.method.origin = (100, 50)
    task._wait.side_effect = lambda check, *args, **kwargs: check() or check()
    with patch("mhxy.task.business.shop.shop_origin", return_value=(0, 0)), patch(
            "mhxy.task.business.shop.selected_price", return_value=2728):
        assert Shop.quotes(task.shop, {"纸钱": 2}) == {"纸钱": 2728}
    task.shop.close.assert_not_called()

def test_diyu_low_cash_skips_both_quotes_and_goes_north(tmp_path):
    task = mock_task(ticket_id=None)
    task.market.visit.side_effect = lambda *args, **kwargs: Market.visit(task.market, *args, **kwargs)
    task.shop.state.return_value = 1059, {"纸钱": (16, 16)}
    with patch("mhxy.task.business.records.ROOT", tmp_path):
        Market.run(task.market, "diyu", "北俱芦洲")
    task.shop.open.assert_called_once()
    task.shop.quote.assert_not_called()
    task.shop.quotes.assert_not_called()
    task.shop.close.assert_called_once()
    task.market.run.assert_not_called()  # 由主循环接管卖货


def test_diyu_north_route():
    from mhxy.core.navigation.navigator import plan_route
    from mhxy.task.business.route import sale_market
    assert sale_market({"纸钱": (16, 16)}) == "beiju"
    assert sale_market({"香油": (0, None)}) == "changan"
    route = plan_route("地府", "北俱", carrying_ticket=True, allowed=Task.routes)
    assert [name for name, _ in route] == [
        "大唐国境", "赤水洲", "女魃墓", "东海岩洞", "东海湾", "傲来国", "花果山", "北俱芦洲"]

@pytest.mark.parametrize("bids,winner", [([5500, 4900], "北俱货商"), ([4900, 5500], "北俱商人")])
def test_sale_compares_only_cargo_and_uses_higher_bid(tmp_path, bids, winner):
    task = mock_task(ticket_id=None)
    task.shop.open.return_value = {}  # 没有可比货架，按两家实际回收价选择。
    task.market.visit.side_effect = lambda *a, **kw: Market.visit(task.market, *a, **kw)
    task.shop.state.return_value = 1059, {"纸钱": (16, 16)}
    task.shop.quote.side_effect = bids
    task.trade.sell.side_effect = lambda view, *_: ShopSnapshot(view.merchant, view.opened_at, 89059, {}, {})
    with patch("mhxy.task.business.records.ROOT", tmp_path), patch("mhxy.task.business.clock.time", return_value=100):
        Market.run(task.market, "beiju", None)
    task.trade.purchase.assert_not_called()
    task.shop.quotes.assert_not_called()
    assert [c.args[0] for c in task.shop.open.call_args_list] == ["beiju.goods_merchant", "beiju.merchant"]
    assert task.trade.sell.call_args.args[2]["纸钱"]["商人"] == winner
    assert all(c.kwargs["selling"] for c in task.shop.quote.call_args_list)


def test_sale_clicks_right_side_once(tmp_path):
    task = mock_task(ticket_id=None, frame=np.zeros((480, 640, 3), np.uint8))
    task.shop.state.side_effect = [(1059, {"纸钱": (16, None)}), (89059, {})]
    task.shop.quote.return_value = 5500
    task.trade.balance.return_value = 89059
    task._wait.side_effect = lambda check, *a, **kw: check() or check()
    with patch("mhxy.task.business.records.ROOT", tmp_path), patch("mhxy.task.business.trade.shop_origin", return_value=(0, 0)), patch(
            "mhxy.task.business.trade.selected_price", return_value=5500), patch(
            "mhxy.task.business.trade.cargo_slots", return_value={"纸钱": (16, 16)}), patch(
            "mhxy.task.business.trade.order_quantity", return_value=16):
        Trade.sell(task.trade, ShopSnapshot("beiju.goods_merchant", None, 1059, {}, {}),
                   ("beiju.merchant", "beiju.goods_merchant"), {"纸钱": {"商人": "北俱商人", "单价": 5500}})
    task.shop.open.assert_called_once_with("beiju.merchant")
    assert [c.args[0].x for c in task._click_once.call_args_list] == [345, 372]
    task.trade.balance.assert_called_once_with("beiju.merchant", before=1059, selling=True, item="纸钱")
    assert task.shop.state.call_count == 2
    task.shop.state.assert_called_with("beiju.merchant", record=False)
    folder = tmp_path / "mhxy/data/trades"
    state = json.loads((folder / "latest.json").read_text(encoding="utf8"))
    assert state["操作"] == "卖出" and state["持货"] == {} and state["银票"] == 89059
    assert len(next((folder / "history").glob("*.jsonl")).read_text(encoding="utf8").splitlines()) == 1


@pytest.mark.parametrize("instant, expected", [
    (595, 17), (594, 0), (80, 5),
])
def test_refresh_wait(instant, expected):
    from mhxy.task.business.clock import refresh_wait
    with patch("mhxy.task.business.clock.SECOND_REFRESH", "01:23"):
        assert refresh_wait(instant) == expected


def test_near_refresh_closes_before_wait_and_reopens(tmp_path):
    task = mock_task(ticket_id=None)
    events = []
    task.shop.close.side_effect = lambda *args: events.append("close")
    task.sleep.side_effect = lambda delay: events.append(delay)
    def shop(pid, cached, **kwargs):
        events.append(pid)
        return ShopSnapshot(pid, kwargs["since"], cash=42000, cargo={}, slots={"佛珠": 0}, buy={"佛珠": 6200}, sell={})
    task.market.visit.side_effect = shop
    task.trade.purchase.return_value = 42000
    with patch("mhxy.task.business.records.ROOT", tmp_path), patch(
            "mhxy.task.business.clock.time", side_effect=[580, 602, 612, 620, 640]):
        Market.run(task.market, "changan", "地府")
    assert events[:4] == ["changan.goods_merchant", "close", 10, "changan.goods_merchant"]


def test_wait_before_first_dialog(tmp_path):
    task = mock_task(ticket_id=None)
    task.trade.purchase.return_value = 42000
    def shop(pid, cached, **kwargs):
        task.sleep.assert_called_once_with(12)
        return ShopSnapshot(pid, kwargs["since"], cash=42000, cargo={}, slots={"佛珠": 0}, buy={"佛珠": 6200}, sell={})
    task.market.visit.side_effect = shop
    with patch("mhxy.task.business.records.ROOT", tmp_path), patch(
            "mhxy.task.business.clock.time", side_effect=[600, 612, 620, 640]):
        Market.run(task.market, "changan", "地府")
    assert task.market.visit.call_count == 2


def test_full_ocr_only_reused_on_same_hdmi_frame(monkeypatch):
    task = Task.__new__(Task)
    task.npc_vision = Mock()
    monkeypatch.setattr(Task, 'executor', Mock())
    task.executor.method.frame_id = 10
    task.executor.frame = np.zeros((480, 640, 3), np.uint8)
    with patch("mhxy.task.paoshang.BaseTask.ocr", side_effect=[1, 2, 3, 4]) as read:
        assert task.ocr() == task.ocr() == 1
        assert task.ocr(x=0.2) == 2
        task.executor.method.frame_id += 1
        assert task.ocr() == 3
        task.executor.frame = task.executor.frame.copy()
        assert task.ocr() == 4
        assert read.call_count == 4


@pytest.mark.parametrize("offset", [0, 271])
def test_max_wait_only_responds_to_selected_quantity(offset):
    selection = np.full((480, 640, 3), 180, np.uint8)
    task = mock_task(frame=selection.copy())
    def poll(check, **kwargs):
        assert kwargs == dict(time_out=.2, settle_time=0)
        assert not check()
        task.frame[340:348, 205:210] = 0
        assert bool(check()) == (offset == 0)
        task.frame[340:348, 476:481] = 0
        assert check()
    task.wait_until.side_effect = poll
    select_max(task, (0, 0), selling=bool(offset))
    task._click_once.assert_called_once()
    task.wait_until.assert_called_once()


def test_max_unchanged_single_item_continues_to_order_check():
    frame = np.zeros((480, 640, 3), np.uint8)
    task = mock_task(frame=frame)
    task.wait_until.side_effect = lambda check, **kw: None if not check() else pytest.fail()
    select_max(task, (0, 0))
    task._click_once.assert_called_once()
    task.wait_until.assert_called_once()


def shop_frame(dx=0, dy=0, titles=("shop", "bag")):
    from mhxy.core.vision.templates import template
    frame = np.zeros((480, 640, 3), np.uint8)
    for name in titles:
        x = (168 if name == "shop" else 427) + dx
        y = 44 + dy
        image = template(f"windows/{name}.png")
        h, w = image.shape
        frame[y:y+h, x:x+w] = image[:, :, None]
    return frame


@pytest.mark.parametrize("titles", [("shop",), ("bag",), ("shop", "bag")])
def test_shop_offset_from_visible_title(titles):
    from mhxy.task.paoshang import shop_origin
    assert shop_origin(frame=shop_frame(-7, 13, titles)) == (-7, 13)
    assert shop_origin(frame=shop_frame(titles=())) is None


def test_balance_from_visible_shop_skips_ocr():
    task = mock_task(frame=shop_frame())
    task.npc_vision.detect.return_value = []
    task._wait.side_effect = lambda check, *a, **kw: check() or check()
    with patch("mhxy.task.business.shop.amount", return_value=1059):
        assert Trade.balance(task.trade, "diyu.goods_merchant", before=42000) == 1059
    task.ocr.assert_not_called()


def test_trade_template_requires_correct_merchant():
    from mhxy.task.business.shop import merchant_option
    button = Box(80, 270, 60, 17, name="我要交易")
    title = Box(120, 210, 55, 16, name="长安货商")
    assert merchant_option([title], "changan.goods_merchant", button) is button
    assert merchant_option([title], "changan.merchant", button) is None
    lowered = Box(80, 313, 60, 17, name="我要交易")
    assert merchant_option([title], "changan.goods_merchant", lowered) is lowered


@pytest.mark.parametrize("selling,cash,held,ok", [
    (True, 12000, False, True), (False, 100, True, True),
    (True, 12000, True, False), (False, 100, False, False), (True, 500, False, False),
])
def test_timeout_reconciles_without_resubmitting(selling, cash, held, ok):
    task = mock_task()
    task._wait.side_effect = InteractionTimeout
    task.shop.state.return_value = cash, {"纸钱": (16, None)} if held else {}
    args = dict(before=500, selling=selling, item="纸钱")
    if ok:
        assert Trade.balance(task.trade, "beiju.merchant", **args) == cash
    else:
        with pytest.raises(InteractionTimeout):
            Trade.balance(task.trade, "beiju.merchant", **args)
    task._click_once.assert_not_called()


def test_quote_timeout_reopens_same_shop_once():
    task = mock_task()
    task.shop.state.return_value = 42000, {}
    task.shop.quotes.side_effect = [InteractionTimeout, {"佛珠": 6100}]
    task.shop.open.return_value = {"佛珠": 1}
    with patch("mhxy.task.business.market.shop_origin", return_value=(0, 0)), patch("mhxy.task.business.clock.refresh_wait", return_value=3):
        result = Market.visit(task.market, "changan.merchant", slots={"佛珠": 0})
    assert result.buy == {"佛珠": 6100}
    task.shop.open.assert_called_once_with("changan.merchant")
    task.sleep.assert_called_once_with(3)
    assert task.shop.state.call_count == 2


def test_ambiguous_receipt_does_not_click():
    from mhxy.core.interaction.window import close_receipt
    task = mock_task()
    assert not close_receipt(task, Box(120, 255, 80, 18), "买入", [{}, {}])
    assert not close_receipt(task, None, "领票")
    task._click_once.assert_not_called()
