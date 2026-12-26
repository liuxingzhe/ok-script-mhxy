from unittest.mock import Mock

import numpy as np
import pytest
from ok.feature.Box import Box

from mhxy.core.npc import InteractionTimeout, NpcInteraction


@pytest.fixture
def npc():
    task = NpcInteraction()
    task.walker = Mock()
    task.executor = Mock()
    task.sleep = Mock()
    task.frame = np.full((480, 640, 3), 95, np.uint8)
    task._scene = Mock(return_value=True)
    task.click = Mock(return_value=True)
    task.next_frame = Mock()
    task.npc_vision = Mock()
    task.npc_vision.detect.return_value = []
    task.npc_vision.blocked.return_value = False
    task.npc_vision.read_position.return_value = ("长安城", 299, 114)
    task._target = Mock()
    task.click_box = Mock(return_value=True)
    task.wait_until = Mock(return_value="我要交易")
    return task


def test_direct_interaction_without_offset(npc):
    npc._npc = Mock(return_value=Box(200, 100, 40, 80))
    npc._walk_to("changan.merchant")
    assert npc.interact("changan.merchant", Mock(), "失败") == "我要交易"
    npc.walker.walk.assert_called_once_with("changan", 299, 114, tolerance=7)
    npc.executor.interaction.press_f9.assert_not_called()
    npc.click.assert_not_called()
    npc.click_box.assert_called_once()


@pytest.mark.parametrize("visible,position,move", [
    (True, (299, 114), False), (False, (299, 114), True), (False, (299, 116), True),
    (False, (293, 115), False),
])
def test_hide_players_before_moving_off_merchant(npc, visible, position, move):
    npc._npc = Mock(side_effect=[None, visible])
    npc.npc_vision.read_position.return_value = ("长安城", *position)
    npc._walk_to("changan.merchant")
    npc.executor.interaction.press_f9.assert_called_once()
    assert npc.click.called == move


@pytest.mark.parametrize("x", [110, 320])
def test_reacquire_after_failed_dialog(npc, x):
    npc.wait_until.side_effect = [None, "给我些任务"]
    npc._target.side_effect = [Box(x, 120, 44, 80), Box(240, 150, 44, 80)]
    npc.npc_vision.detect.return_value = [
        dict(name="白虎堂总管", xyxy=(x, 120, x+44, 200), confidence=.98)]
    assert npc.interact("vault.manager", lambda: None, "失败") == "给我些任务"
    npc.click.assert_called_once()
    u, v = npc.click.call_args.args
    assert 44 <= abs(u-x-22) <= 66 and abs(v-200) <= 22
    assert [c.args[0].x for c in npc.click_box.call_args_list] == [x, 240]
    npc.npc_vision.read_position.assert_not_called()


def test_invisible_target_does_not_move(npc):
    npc._target.side_effect = InteractionTimeout()
    with pytest.raises(InteractionTimeout):
        npc.interact("changan.merchant", Mock(), "失败")
    npc.click.assert_not_called()
    npc.click_box.assert_not_called()


@pytest.mark.parametrize("obstacle", ["对话窗口", "白虎堂总管", "传送点", None])
def test_step_aside_only_once(npc, obstacle):
    npc.wait_until.return_value = None
    npc._target.return_value = Box(110, 120, 44, 80)
    hits = [dict(name="白虎堂总管", xyxy=(110, 120, 154, 200), confidence=.98)]
    if obstacle:
        hits.append(dict(name=obstacle, xyxy=(0, 0, 640, 480), confidence=.98))
    npc.npc_vision.detect.return_value = hits
    with pytest.raises(InteractionTimeout):
        npc.interact("vault.manager", lambda: None, "失败")
    assert npc.click.call_count == (0 if obstacle else 1)
    assert npc.click_box.call_count == (1 if obstacle else 2)


def test_ground_miss_reacquires_shifted_merchant(npc):
    old, new = Box(279, 137, 38, 77), Box(320, 174, 38, 77)
    npc._target.side_effect = [old, new]
    npc._npc = Mock(return_value=new)
    npc.wait_until.side_effect = [None, "我要交易"]
    assert npc.interact("changan.goods_merchant", lambda: None, "未确认") == "我要交易"
    assert [c.args[0] for c in npc.click_box.call_args_list] == [old, new]
    npc.click.assert_not_called()


def test_late_dialog_never_reclicks(npc):
    npc.wait_until.return_value = None
    assert npc.interact("changan.goods_merchant", lambda: "我要交易", "未确认") == "我要交易"
    npc.click_box.assert_called_once()
    npc.click.assert_not_called()


@pytest.mark.parametrize("width,height", [(14, 14), (44, 80), (72, 16), (41, 41)])
def test_all_click_boxes_use_same_area(npc, width, height):
    from mhxy.core.ch9329 import CH9329Interaction

    interaction = Mock(spec=CH9329Interaction)
    npc.executor.interaction = interaction
    box = Box(100, 100, width, height)
    npc._click_once(box, "确认")
    interaction.click.assert_called_once_with(*box.center(), option_box=box)
    npc.click_box.assert_not_called()
    npc.executor.reset_scene.assert_called_once()
