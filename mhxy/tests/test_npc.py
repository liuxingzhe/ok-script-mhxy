from unittest.mock import Mock

import pytest

from mhxy.core.npc import InteractionTimeout, NpcInteraction


@pytest.fixture
def npc():
    task = NpcInteraction()
    task.walker = Mock()
    task.frame = object()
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
    npc._walk_to("changan.merchant")
    assert npc._open_npc("changan.merchant", Mock(), "失败") == "我要交易"
    npc.walker.walk.assert_called_once_with("changan", 299, 114)
    npc.click_box.assert_called_once()


def test_reacquire_after_overlap(npc):
    npc.wait_until.side_effect = [None, "我要交易"]
    npc._target.side_effect = ["原位置", "新位置"]
    assert npc._open_npc("changan.merchant", Mock(), "失败") == "我要交易"
    npc.walker.walk.assert_called_once_with("长安城", 299, 109, tolerance=1)
    assert [call.args[0] for call in npc.click_box.call_args_list] == ["原位置", "新位置"]


@pytest.mark.parametrize("second,hits", [
    (None, []), (("长安城", 300, 114), []), (("长安城", 299, 114), ["对话窗口"]),
    (("长安城", 299, 114), ["商人", "商人"]),
])
def test_reject_uncertain_overlap(npc, second, hits):
    npc.npc_vision.read_position.side_effect = [("长安城", 299, 114), second]
    npc.npc_vision.detect.return_value = [{"name": name} for name in hits]
    npc._target.side_effect = InteractionTimeout()
    with pytest.raises(InteractionTimeout):
        npc._open_npc("changan.merchant", Mock(), "失败")
    npc.walker.walk.assert_not_called()
    npc.click_box.assert_not_called()


def test_step_aside_only_once(npc):
    npc._target.side_effect = InteractionTimeout()
    with pytest.raises(InteractionTimeout):
        npc._open_npc("changan.merchant", Mock(), "失败")
    npc.walker.walk.assert_called_once()
    assert npc._target.call_count == 2
