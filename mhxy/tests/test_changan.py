from unittest.mock import Mock, patch

import numpy as np
import pytest

from mhxy.core.world_map import WORLD
from mhxy.task.paoshang import Task, compare_prices, selected_price
from ok.feature.Box import Box


def test_price_uses_unique_selection_and_window_offset():
    frame = np.zeros((480, 640, 3), np.uint8)
    boxes = [Box(x, y+15, 4, 4, name=name) for x, y, name in
             [(185, 50, "货商"), (166, 316, "单价"), (214, 316, "6625")]]
    frame[85, 109:160] = 255
    assert selected_price(frame, boxes, 1) == 6625
    assert selected_price(frame, boxes, 0) is None
    frame[85, 58:109] = 255
    assert selected_price(frame, boxes, 1) is None


def test_compare_only_shared_items():
    result = compare_prices({"佛珠": 6756}, {"棉布": 4135, "佛珠": 6625})
    assert list(result) == ["佛珠"]
    assert result["佛珠"]["低价方"] == "长安商人"


def test_route_order_and_no_repeat_ticket(tmp_path):
    with patch("mhxy.task.paoshang.ROOT", tmp_path):
        for has_ticket in (False, True):
            task = Mock()
            task._has_ticket.return_value = has_ticket
            task._shop.side_effect = [{"佛珠": 6756}, {"佛珠": 6625}]
            Task.run_paoshang(task)
            if has_ticket:
                task._receive_ticket.assert_not_called()
            else:
                task._receive_ticket.assert_called_once()
                task._close_receipt.assert_called_once()
            assert [c.args[0] for c in task._shop.call_args_list] == [
                "changan.goods_merchant", "changan.merchant"]
            assert [c.args[0] for c in task.goto.call_args_list] == (["guojing"] if has_ticket else ["vault.manager", "guojing"])


@pytest.mark.parametrize("prompt,allowed", [("我可以送你去酆都", True), ("我可以送你去长安城", False)])
def test_station_destination(prompt, allowed):
    task = Mock()
    task.ocr.return_value = [Box(x, y, 5, 5, name=name) for x, y, name in
                             [(146, 216, "驿站老板"), (175, 250, prompt), (120, 276, "是的，我要去")]]
    task._scene.side_effect = lambda key: WORLD.scene(key)["name"] == "大唐国境"

    def wait(check, reason, **kwargs):
        result = check() or check()
        if not result:
            raise RuntimeError(reason)
        return result

    task._wait.side_effect = wait
    task.interact.side_effect = lambda *args: Task.interact(task, *args)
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
    ("无名城", "changan.goods_merchant", ["vault.automaton", "guild.changan_exit"], "changan.goods_merchant"),
    ("长安城", "guojing", ["changan.station"], "changan.station"),
])
def test_goto_uses_current_map(start, target, transfers, walk):
    task = Task(Mock(), None)
    task.next_frame = Mock()
    task.npc_vision = Mock()
    task.npc_vision.read_scene.return_value = start
    task.walker = Mock()
    task._walk_to = Mock()
    task._target = Mock(side_effect=lambda pid: pid)
    actions = []
    task.interact = Mock(side_effect=lambda pid, *_: actions.append(pid))
    task._click_once = Mock(side_effect=lambda pid, _: actions.append(pid))
    task.select = Mock()
    task._wait = Mock()
    task.goto(target)
    assert actions == transfers
    assert [c.args[0] for c in task._walk_to.call_args_list] == ([walk] if walk else [])
    if target == "vault.manager":
        task._target.assert_called_with(target)


def test_goto_refuses_partial_route():
    task = Task.__new__(Task)
    task._transfer = Mock()
    with pytest.raises(RuntimeError, match="无可用路线"):
        task.goto("地府", start="无名城")
    task._transfer.assert_not_called()


def test_select_does_not_repeat_on_timeout():
    task = Task.__new__(Task)
    task._click_once = Mock()
    task.wait_until = Mock(return_value=None)
    with pytest.raises(RuntimeError, match="未确认交易"):
        task.select("box", "我要交易", lambda: False, "未确认交易")
    task._click_once.assert_called_once_with("box", "我要交易")


def test_talk_orders_navigation_dialog_and_confirmation():
    task = Mock()
    find, confirm = Mock(), Mock()
    task.interact.return_value = "选项框"
    task.select.return_value = {"佛珠": 2}
    result = Task.talk(task, "changan.merchant", "我要交易", find=find, confirm=confirm)
    assert [c[0] for c in task.method_calls] == ["goto", "interact", "select"]
    assert task.interact.call_args.args[1] is find
    assert task.select.call_args.args[:3] == ("选项框", "我要交易", confirm)
    assert result == {"佛珠": 2}
