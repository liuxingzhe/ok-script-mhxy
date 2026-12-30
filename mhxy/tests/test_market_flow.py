"""保留真实任务和各业务模块，只替换外设与商店读数。"""
from unittest.mock import Mock

import pytest

from mhxy.config.ids import 人物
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
        records.record_price(task.ticket_id, high, "帽子", 3214, since=120)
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
    assert set(records.price_book(prices, 120, None)) == {low}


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
    task.shop.open.return_value = {"帽子": 0, "酒": 1, "蜡烛": 2, "盐": 3}
    task.shop.quote.side_effect = [5200, 5800, 2755, 3672, 1536]
    task.trade.purchase = Mock(return_value=100)
    task.market.run("aolai", "长寿村")
    assert [c.args[0] for c in task.shop.open.call_args_list] == [low, high, low]
    assert [c.args[0] for c in task.shop.quote.call_args_list] == ["盐", "盐", "帽子", "酒", "蜡烛"]
    _, shelves, view = task.trade.purchase.call_args.args
    assert view.merchant == low and not shelves[high]
    assert shelves[low] == {"盐": 5200, "帽子": 2755, "酒": 3672, "蜡烛": 1536}


def test_equal_sample_cannot_choose_shop(task):
    task.shop.open.return_value = {"帽子": 0, "酒": 1}
    task.shop.quote.side_effect = [3000, 3000, 3500, 3700]
    task.trade.purchase = Mock(return_value=100)
    task.market.run("aolai", "长寿村")
    assert [c.args[0] for c in task.shop.quote.call_args_list] == ["帽子", "帽子", "酒", "酒"]
    task.trade.purchase.assert_called_once()
