"""保留真实任务和各业务模块，只替换外设与商店读数。"""
from unittest.mock import Mock

import pytest

from mhxy.config.goods import REFERENCE_PRICES, SELL_TO
from mhxy.config.ids import 人物
from mhxy.core.navigation.world import WORLD
from mhxy.core.recovery import InteractionTimeout
from mhxy.task.business import clock, records, shop
from mhxy.task.paoshang import Task


@pytest.fixture
def task(tmp_path, monkeypatch):
    monkeypatch.setattr(records, "ROOT", tmp_path)
    monkeypatch.setattr(clock, "time", lambda: 120)
    monkeypatch.setattr(clock, "SECOND_REFRESH", None)
    task = Task(Mock(scene=None), None)
    task.ticket_id = "test"
    task.shop.open = Mock(return_value={"纸钱": 0})
    task.shop.close = Mock()
    task.shop.state = Mock(return_value=(42000, {}))
    task.shop.quote = Mock(return_value=2800)
    monkeypatch.setattr(shop, "shop_origin", lambda frame: (0, 0))
    return task


def test_passing_replaces_cached_shelf_without_changing_cargo(task):
    pid = 人物.傲来商人
    trades = records.folder_for("trades")
    prices = records.folder_for("prices")
    records.save_trade(trades, 100, task.ticket_id, "核对", 银票=1059, 持货={"纸钱": 16})
    records.record_quotes(task.ticket_id, 100, pid, {"盐": 5700, "酒": 4100}, {})
    task.shop.open.return_value = {"盐": 0}
    task.shop.quote.return_value = 5400

    task.market.sample_aolai()

    task.shop.quote.assert_called_once_with("盐", 0, origin=(0, 0))
    task.shop.close.assert_called_once()
    assert records.price_book(prices, 120, None)[pid]["买价"] == {"盐": 5400}
    assert records.latest_trade(trades)["持货"] == {"纸钱": 16}


def test_unknown_purchase_result_is_never_retried(task):
    task.trade.buy = Mock(side_effect=InteractionTimeout("扣款未确认"))
    with pytest.raises(InteractionTimeout, match="扣款未确认"):
        task.market.run("diyu", "北俱芦洲")
    task.trade.buy.assert_called_once()
    assert task.shop.open.call_count == 2


def test_repricing_is_bounded_even_if_both_orders_expire(task, monkeypatch):
    def expired(*args):
        now = clock.time()
        monkeypatch.setattr(clock, "time", lambda: now + 600)
        return None

    task.trade.buy = Mock(side_effect=expired)
    with pytest.raises(RuntimeError, match="报价再次变化"):
        task.market.run("diyu", "北俱芦洲")
    assert [call.args[-1] for call in task.trade.buy.call_args_list] == [120, 720]
    assert task.shop.open.call_count == 4
    assert task.shop.close.call_count == 4


def test_diagnostics_only_report_current_ticket(task):
    records.save_trade(records.folder_for("trades"), 120, "test", "核对", 银票=42000, 持货={})
    assert task.diagnostic_state()["银票"] == 42000
    task.ticket_id = "new"
    assert task.diagnostic_state() == {}


@pytest.mark.parametrize("resume", [False, True])
def test_one_common_item_then_complete_only_low_shop(task, resume):
    high, low = "aolai.merchant", "aolai.goods_merchant"
    prices = records.folder_for("prices")
    if resume:
        records.record_quotes(task.ticket_id, 120, high, {"帽子": 3214}, {})
    task.shop.open.side_effect = lambda pid: ({"帽子": 0, "酒": 1} if pid == high else
                                              {"蜡烛": 0, "帽子": 1, "酒": 2})
    reads = []

    def quote(item, slot, **kw):
        pid = task.shop.open.call_args.args[0]
        reads.append((pid, item))
        return 3214 if pid == high else {"帽子": 2755, "酒": 3672, "蜡烛": 1536}[item]

    task.shop.quote.side_effect = quote
    task.trade.purchase = Mock(return_value=100)
    task.market.run("aolai", "长寿村")
    assert reads == ([] if resume else [(high, "帽子")]) + [(low, "帽子"), (low, "蜡烛"), (low, "酒")]
    assert task.shop.open.call_count == (1 if resume else 2)
    assert task.trade.purchase.call_args.args[2].merchant == low
    assert records.shelf_prices(prices, high, 120) == {"帽子": 3214}
    assert set(records.price_book(prices, 120, None)) == ({low, high} if resume else {low})


def test_sell_high_then_return_to_low_without_repeating_comparison(task):
    low, high = "aolai.merchant", "aolai.goods_merchant"
    task.shop.open.return_value = {"帽子": 0, "酒": 1}
    task.shop.state.side_effect = [(2831, {"棉布": (16, 13)})] * 2 + [(47174, {})]
    task.shop.quote.side_effect = [2755, 3214, 3672]
    task.trade.sell = Mock(return_value=shop.ShopSnapshot(high, 120, 47174, {}, task.shop.open.return_value))
    task.trade.purchase = Mock(return_value=100)
    task.market.run("aolai", None)
    assert task.trade.sell.call_args.args[2]["棉布"]["商人"] == "傲来货商"
    task.market.run("aolai", "长寿村")
    assert [c.args[0] for c in task.shop.open.call_args_list] == [low, high, low]
    assert [c.args[0] for c in task.shop.quote.call_args_list] == ["帽子", "帽子", "酒"]
    assert task.trade.purchase.call_args.args[2].merchant == low


def test_first_shop_is_cheaper_reopen_only_to_complete_it(task):
    low, high = "aolai.merchant", "aolai.goods_merchant"
    task.shop.open.side_effect = lambda pid: ({"帽子": 0, "酒": 1, "蜡烛": 2, "盐": 3} if pid == low
                                              else {"帽子": 0, "酒": 1, "蜡烛": 2})
    task.shop.quote.side_effect = [43000, 2755, 3100, 3672, 1536]
    task.trade.purchase = Mock(return_value=100)
    task.market.run("aolai", "长寿村")
    assert [c.args[0] for c in task.shop.open.call_args_list] == [low, high, low]
    assert [c.args[0] for c in task.shop.quote.call_args_list] == ["盐", "帽子", "帽子", "酒", "蜡烛"]
    _, shelves, view = task.trade.purchase.call_args.args
    assert view.merchant == low and not shelves[high]
    assert shelves[low] == {"盐": 43000, "帽子": 2755, "酒": 3672, "蜡烛": 1536}


def test_equal_sample_cannot_choose_shop(task):
    task.shop.open.return_value = {"帽子": 0, "酒": 1}
    task.shop.quote.side_effect = [3000, 3000, 3500, 3700]
    task.trade.purchase = Mock(return_value=100)
    task.market.run("aolai", "长寿村")
    assert [c.args[0] for c in task.shop.quote.call_args_list] == ["帽子", "帽子", "酒"]
    assert task.shop.open.call_count == 2
    task.trade.purchase.assert_called_once()


def test_empty_bag_switches_to_purchase_in_same_window(task):
    first, second = "changshou.merchant", "changshou.goods_merchant"
    task.shop.open.side_effect = [{"木料": 0, "面粉": 1, "鹿茸": 2, "符": 3},
                                  {"面粉": 0, "鹿茸": 1, "符": 2}]
    task.shop.state.return_value = 90479, {}
    task.shop.quote.side_effect = [3267, 2800, 6900, 4700]
    task.trade.sell = Mock()
    task.trade.purchase = Mock(return_value=400)
    task.market.run("changshou", None)
    assert [c.args[0] for c in task.shop.open.call_args_list] == [first, second]
    assert [c.args[:2] for c in task.shop.quote.call_args_list[:2]] == [("面粉", 1), ("面粉", 0)]
    assert task.shop.state.call_count == 2
    task.trade.sell.assert_not_called()
    task.trade.purchase.assert_called_once()
    view = task.trade.purchase.call_args.args[2]
    assert view.merchant == second and view.cash == 90479 and not view.cargo


def test_sold_out_sample_skips_comparison_and_buys_available_goods(task):
    task.shop.open.side_effect = [{"面粉": 0, "符": 1}, {"鹿茸": 0, "符": 1}]
    task.shop.quote.side_effect = [3267, 6900, 4700]
    task.trade.purchase = Mock(return_value=100)
    task.market.run("changshou", "傲来国")
    assert [c.args[0] for c in task.shop.quote.call_args_list] == ["面粉", "鹿茸", "符"]
    assert task.shop.open.call_count == 2
    _, shelves, current = task.trade.purchase.call_args.args
    assert shelves[current.merchant] == {"鹿茸": 6900, "符": 4700}


def test_sold_out_sample_sells_in_current_shop_without_reopening(task):
    task.shop.open.side_effect = [{"木料": 0, "面粉": 1}, {"鹿茸": 0, "符": 1}]
    task.shop.state.return_value = 2000, {"盐": (16, 10)}
    task.shop.quote.return_value = 3267
    task.trade.sell = Mock(return_value=shop.ShopSnapshot("changshou.goods_merchant", 120, 85000, {}, {}))
    task.market.run("changshou", None)
    task.shop.quote.assert_called_once_with("面粉", 1, origin=(0, 0))
    assert task.shop.open.call_count == 2
    assert task.trade.sell.call_args.args[2] == {"盐": {"商人": "长寿货商", "单价": None}}


@pytest.mark.parametrize("nearby", ["changshou.merchant", "changshou.goods_merchant"])
def test_start_with_nearby_shop_and_purchase_without_another_trip(task, nearby, monkeypatch):
    monkeypatch.setattr(clock, "SECOND_REFRESH", "01:23")
    task.nearby_shop = Mock(return_value=nearby)
    task.shop.open.return_value = {"面粉": 0, "符": 1}
    task.trade.buy = Mock(side_effect=[36500, 100])
    task.shop.state.side_effect = [(42000, {}), (42000, {}), (36500, {"符": (17, 1)})]
    task.shop.quote.side_effect = [3267, 2800, 5500, 5500, 2500, 2800]
    task.market.run("changshou", "傲来国")
    assert task.shop.open.call_args_list[0].args == (nearby,)
    assert task.shop.open.call_count == 2
    assert [c.args[1] for c in task.trade.buy.call_args_list] == ["符", "面粉"]
    assert task.trade.buy.call_args_list[0].kwargs == {"quantity": 1}
    assert task.trade.buy.call_args.args[:2] == (task.shop.open.call_args.args[0], "面粉")


def test_salt_at_limit_skips_cached_cheaper_shop(task):
    pid = 人物.傲来商人
    records.record_quotes(task.ticket_id, 120, pid, {"帽子": 3900, "盐": 5200}, {})
    records.record_quotes(task.ticket_id, 120, "aolai.goods_merchant", {"帽子": 2900}, {})
    task.shop.open.return_value = {"帽子": 0, "盐": 1}
    task.shop.quote.return_value = 5500
    task.trade.buy = Mock(return_value=3500)
    task.market.run("aolai", "长寿村")
    task.shop.open.assert_called_once_with(pid)
    task.shop.quote.assert_called_once_with("盐", 1)
    task.trade.buy.assert_called_once_with(pid, "盐", task.shop.open.return_value, 42000, 5500, 120)
    task.shop.close.assert_called_once()


@pytest.mark.parametrize("bid,restock", [(3100, "盐"), (2700, "帽子")])
def test_live_salt_above_limit_overrides_cached_deal(task, bid, restock, monkeypatch):
    monkeypatch.setattr(clock, "SECOND_REFRESH", "01:23")
    pid = 人物.傲来商人
    records.record_quotes(task.ticket_id, 120, pid, {"帽子": 3000, "盐": 5200}, {})
    records.record_quotes(task.ticket_id, 120, "aolai.goods_merchant", {"帽子": 3290}, {})
    task.shop.open.return_value = {"帽子": 0, "盐": 1}
    task.shop.state.side_effect = [(42000, {}), (36499, {"盐": (17, 1)})]
    task.shop.quote.side_effect = [5501, 5501, bid, 5501 if restock == "盐" else 3000]
    task.trade.buy = Mock(side_effect=[36499, 3493 if restock == "盐" else 499])
    task.market.run("aolai", "长寿村")
    task.shop.open.assert_called_once_with(pid)
    first, second = task.trade.buy.call_args_list
    assert first.args[1] == "盐" and first.kwargs == {"quantity": 1}
    assert second.args[1] == restock and second.args[3] == 36499
    assert second.kwargs["capacity"] == 18


def test_sell_then_buy_salt_in_open_window(task):
    pid = 人物.傲来商人
    slots = {"帽子": 0, "盐": 1}
    task.shop.open.return_value = slots
    task.shop.state.return_value = (500, {"棉布": (16, 15)})
    task.trade.sell = Mock(return_value=shop.ShopSnapshot(pid, 120, 42000, {}, slots))
    task.trade.buy = Mock(return_value=3500)
    task.shop.quote.side_effect = [3100, 2800, 5500]
    task.market.run("aolai", None)
    task.trade.sell.assert_called_once()
    assert task.shop.open.call_count == 2
    task.trade.buy.assert_called_once_with(pid, "盐", slots, 42000, 5500, 120)


@pytest.mark.parametrize("scene", SELL_TO)
def test_sample_one_then_only_read_low_shop(task, scene):
    key = WORLD.scene(scene)["id"]
    high, low = WORLD.market_pair(key)
    goods = REFERENCE_PRICES[scene]
    goods = {k: v for k, v in goods.items() if k != "盐"}
    common, *rest = goods
    task.shop.open.return_value = {item: i for i, item in enumerate(reversed(goods))}
    reads = []

    def quote(item, slot, **kw):
        pid = task.shop.open.call_args.args[0]
        reads.append((pid, item))
        return goods[item] - (100 if pid == low else 0)

    task.shop.quote.side_effect = quote
    task.trade.purchase = Mock(return_value=100)
    task.market.run(key, SELL_TO[scene])
    assert reads[:2] == [(high, common), (low, common)]
    assert sorted(reads[2:]) == sorted((low, k) for k in rest)
    assert task.shop.open.call_count == 2
    assert task.trade.purchase.call_args.args[2].merchant == low


@pytest.mark.parametrize("now", [568, 41])
def test_wait_here_when_sold_out_before_switching_shops(task, monkeypatch, now):
    monkeypatch.setattr(clock, "SECOND_REFRESH", "01:23")
    monkeypatch.setattr(clock, "time", lambda: now)
    high, low = WORLD.market_pair("aolai")
    records.record_quotes(task.ticket_id, now, high, {"帽子": 3125}, {})
    records.record_quotes(task.ticket_id, now, low, {"帽子": 3059}, {})
    task.nearby_shop = Mock(return_value=high)
    task.shop.open.return_value = {"帽子": 0}
    task.shop.quote.side_effect = [3000, 2800]
    task.trade.purchase = Mock(return_value=100)

    def wait(seconds):
        task.shop.open.assert_not_called()
        monkeypatch.setattr(clock, "time", lambda: now + seconds)

    task.sleep = Mock(side_effect=wait)
    task.market.run("aolai", "长寿村")
    task.sleep.assert_called_once_with(44)
    assert task.trade.purchase.call_count == 1
