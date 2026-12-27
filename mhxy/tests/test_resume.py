import json
from unittest.mock import Mock, patch

import pytest

from mhxy.core.records import latest_trade, price_book, save_trade
from mhxy.task import paoshang as ps


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setattr(ps, "ROOT", tmp_path)
    monkeypatch.setattr(ps, "time", lambda: 120)
    return tmp_path / "mhxy/logs"


def test_partial_prices(logs):
    task = Mock(ticket_id="test")
    task._quote.side_effect = [2764, TimeoutError()]
    with patch.object(ps, "shop_origin", return_value=(0, 0)), pytest.raises(TimeoutError):
        ps.Task._quotes(task, {"纸钱": 0, "夜明珠": 1}, "diyu.merchant")
    folder = logs / "prices"
    assert not price_book(folder, 120, ps.SECOND_REFRESH)
    path = folder / "latest.json"
    assert json.loads(path.read_text("utf8"))["diyu.merchant"]["买价"]["纸钱"]["单价"] == 2764
    task._quote.reset_mock(side_effect=True)
    task._quote.return_value = 8000
    with patch.object(ps, "shop_origin", return_value=(0, 0)):
        assert ps.Task._quotes(task, {"纸钱": 0, "夜明珠": 1}, "diyu.merchant") == {"纸钱": 2764, "夜明珠": 8000}
    task._quote.assert_called_once_with("夜明珠", 1, origin=(0, 0))
    ps.record_price("test", "diyu.merchant", "纸钱", 2700)
    ps.record_price("test", "diyu.merchant", "纸钱", 2000, True)
    ps.record_price("test", "diyu.goods_merchant", "纸钱", 2750)
    latest = json.loads(path.read_text("utf8"))
    assert latest["diyu.merchant"]["买价"]["纸钱"]["单价"] == 2700
    assert latest["diyu.merchant"]["卖价"]["纸钱"]["单价"] == 2000
    assert latest["diyu.goods_merchant"]["买价"]["纸钱"]["单价"] == 2750
    assert len(next(folder.glob("*.jsonl")).read_text("utf8").splitlines()) == 5


def restart():
    task = Mock()
    task.npc_vision.read_scene.return_value = "大唐国境"
    task._has_ticket.return_value = True
    task._dismiss_open_window.return_value = None
    return task


def test_resume(logs):
    folder = logs / "trades"
    save_trade(folder, 100, "test", "核对", 银票=42000, 持货={})
    save_trade(folder, 101, "test", "准备买入", 商品="纸钱", 单价=2558)
    task = restart()
    with pytest.raises(RuntimeError, match="上次交易未确认"):
        ps.Task.run_paoshang(task)
    task._market.assert_not_called()
    save_trade(folder, 102, "test", "买入", 商人ID="diyu.merchant", 商品="纸钱",
               单价=2558, 成交前银票=42000, 银票=1072)
    save_trade(folder, 110, "test", "过图", 地图="大唐国境")
    ps.Task.run_paoshang(task)
    task._market.assert_called_once_with("beiju", None)
    state = latest_trade(folder)
    assert state["持货"] == {"纸钱": 16}
    assert state["银票"] == 1072 and state["下一站"] == "北俱芦洲"
    task = restart()
    task._dismiss_open_window.return_value = {}
    ps.Task.run_paoshang(task)
    task._market.assert_called_once_with("diyu", "北俱芦洲")


def test_direct_sale(logs):
    save_trade(logs / "trades", 100, "test", "核对", 银票=1072, 持货={"纸钱": 16})
    for pid, price in [("beiju.merchant", 4900), ("beiju.goods_merchant", 5500)]:
        ps.record_price("test", pid, "纸钱", price, True)
    task = Mock(ticket_id="test")
    task._shop.side_effect = lambda *a, **kw: ps.Task._shop(task, *a, **kw)
    task._shop_state.return_value = 1072, {}, {"纸钱": (16, 16)}
    task._sell.return_value = 89072
    ps.Task._market(task, "beiju", None)
    task._open_shop.assert_called_once_with("beiju.goods_merchant")
    task._close_shop.assert_not_called()
    task._quote.assert_not_called()
    assert task._sell.call_args.args[2]["纸钱"]["单价"] == 5500
    assert not price_book(logs / "prices", 720, ps.SECOND_REFRESH, selling=True)
