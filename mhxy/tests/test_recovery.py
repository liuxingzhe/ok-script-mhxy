import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from mhxy.core import diagnostics
from mhxy.core.recovery import InteractionTimeout, recover
from mhxy.task.business.market import Market
from mhxy.tests.business_support import mock_task
from mhxy.tools.recovery_report import summarize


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


@pytest.fixture
def monitored(tmp_path, monkeypatch):
    monkeypatch.setattr(diagnostics, "ROOT", tmp_path)
    monkeypatch.setattr(diagnostics, "SAVE_INTERACTIONS", "error")
    capture = SimpleNamespace(frame_id=7, decision_frame=np.zeros((480, 640, 3), np.uint8))
    task = SimpleNamespace(npc_vision=Mock(), executor=SimpleNamespace(method=capture), ticket_id="demo")
    return task, tmp_path / "mhxy/logs"


def rows(logs):
    path, = (logs / "recovery").glob("*.jsonl")
    return [json.loads(line) for line in path.read_text("utf8").splitlines()]


def test_first_frame_saved_before_recovery(monitored):
    task, logs = monitored

    def prepare(*args):
        event, = rows(logs)
        assert event["帧号"] == 7
        assert (logs / event["现场"] / "first.png").is_file()
        task.executor.method.frame_id = 9

    @diagnostics.monitor_run
    def run(task):
        return recover("寻路", Mock(side_effect=[InteractionTimeout("漏检"), 42]), prepare=prepare)

    assert run(task) == 42
    first, last = rows(logs)
    assert first["编号"] == last["编号"]
    assert last["结果"] == "重试成功"
    assert summarize(logs / "recovery")["寻路", "InteractionTimeout"]["恢复"] == 1


def test_stopped_incident_not_counted_twice(monitored, monkeypatch):
    task, logs = monitored
    monkeypatch.setattr(diagnostics, "SAVE_INTERACTIONS", "off")

    @diagnostics.monitor_run
    def run(task):
        recover("采价", Mock(side_effect=[InteractionTimeout("一"), InteractionTimeout("二")]))

    with pytest.raises(InteractionTimeout, match="二"):
        run(task)
    events = rows(logs)
    assert [r["结果"] for r in events] == ["首次失败", "再次失败", "局部未恢复", "任务停止"]
    assert len({r["编号"] for r in events}) == 1
    assert not (logs / "screenshots").exists()
    assert summarize(logs / "recovery")["采价", "InteractionTimeout"] == {"总数": 1, "停止": 1}


def test_log_failure_never_blocks_confirmation(monitored, monkeypatch):
    task, _ = monitored
    monkeypatch.setattr(diagnostics.Incident, "_write", Mock(side_effect=OSError("disk full")))
    action = Mock(side_effect=InteractionTimeout)

    @diagnostics.monitor_run
    def run(task):
        return recover("成交核对", action, verify=lambda *_: 0)

    assert run(task) == 0
    action.assert_called_once()


def test_shop_can_reopen_only_in_clear_scene():
    from mhxy.task.business import market, clock
    from unittest.mock import patch

    task = mock_task()
    task.frame = np.zeros((480, 640, 3), np.uint8)
    task.in_map.return_value = True
    task.npc_vision.captcha.return_value = False
    task.npc_vision.detect.return_value = []
    task.shop.state.side_effect = [InteractionTimeout("关窗"), (20000, {})]
    task.shop.open.return_value = {"纸钱": 1}
    task.shop.quotes.return_value = {"纸钱": 2800}
    with patch.object(market, "shop_origin", return_value=None), patch.object(clock, "refresh_wait", return_value=0):
        assert Market.visit(task.market, "diyu.merchant", slots={"纸钱": 0}).buy == {"纸钱": 2800}
        task.shop.open.assert_called_once_with("diyu.merchant")
        task.npc_vision.detect.return_value = [{"name": "对话窗口"}]
        task.shop.state.side_effect = InteractionTimeout("遮挡")
        with pytest.raises(InteractionTimeout):
            Market.visit(task.market, "diyu.merchant", slots={"纸钱": 0})
        task.shop.open.assert_called_once()
