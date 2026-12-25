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
                task._return_to_changan.assert_called_once()
            assert [c.args[0] for c in task._shop.call_args_list] == [
                "changan.goods_merchant", "changan.merchant"]
            task._talk_transfer.assert_called_once_with("changan.station")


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
    task._open_npc.side_effect = lambda *args: Task._open_npc(task, *args)
    if allowed:
        Task._talk_transfer(task, "changan.station")
        assert task._click_once.call_count == 2
    else:
        with pytest.raises(RuntimeError, match="目的地"):
            Task._talk_transfer(task, "changan.station")
        task._click_once.assert_called_once()
