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
