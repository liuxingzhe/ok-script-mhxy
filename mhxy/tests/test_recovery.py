from unittest.mock import Mock, call

import pytest

from mhxy.core.recovery import InteractionTimeout, recover


def test_late_confirmation_prevents_another_click():
    action = Mock(side_effect=InteractionTimeout)
    prepare = Mock()
    assert recover("对话", action, verify=lambda *_: 0, prepare=prepare) == 0
    action.assert_called_once_with(0)
    prepare.assert_not_called()


def test_verify_even_after_final_failure():
    action = Mock(side_effect=InteractionTimeout)
    verify = Mock(side_effect=[None, "已打开"])
    prepare = Mock()
    assert recover("对话", action, verify=verify, prepare=prepare) == "已打开"
    assert action.call_args_list == [call(0), call(1)]
    prepare.assert_called_once()


def test_retry_limit_preserves_last_error():
    action = Mock(side_effect=[InteractionTimeout("首次"), InteractionTimeout("第二次")])
    with pytest.raises(InteractionTimeout, match="第二次"):
        recover("识别", action)
    assert action.call_count == 2


def test_unsafe_scene_vetoes_walk():
    action = Mock(side_effect=InteractionTimeout)
    with pytest.raises(InteractionTimeout):
        recover("寻路", action, prepare=lambda *_: False)
    action.assert_called_once_with(0)


def test_unexpected_error_never_retries():
    action = Mock(side_effect=RuntimeError("商人资格取消"))
    with pytest.raises(RuntimeError, match="资格取消"):
        recover("采价", action)
    action.assert_called_once_with(0)
