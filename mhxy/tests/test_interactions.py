import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from mhxy.core.diagnostics import trace_interaction
from mhxy.core.ch9329 import CH9329Interaction
from mhxy.core.navigator import Navigator
from mhxy.core.hdmi import HdmiCapture
from mhxy.core.mouse import Mouse
from mhxy.core.npc import NpcInteraction
from ok.feature.Box import Box


@pytest.fixture
def setup_trace(tmp_path, monkeypatch):
    monkeypatch.setattr("mhxy.core.diagnostics.ROOT", tmp_path)
    monkeypatch.setattr("mhxy.core.diagnostics.SAVE_INTERACTIONS", "error")
    camera, vision, stop = Mock(), Mock(), Event()
    mouse = Mouse(camera, vision, stop)
    mouse.screen_width, mouse.screen_height = 800, 600
    bot = SimpleNamespace(hardware=mouse, capture=camera, vision=vision)
    capture = HdmiCapture(bot, stop, (640, 480))
    vision.extract_windows.side_effect = lambda full, **kw: [
        dict(left=20, top=30, width=640, height=480, frame=full[30:510, 20:660])]
    vision.read_location.return_value = ("长安城", (299, 114))
    vision.detect.return_value = []
    vision.blocked.return_value = False
    camera.capture_hdmi.side_effect = [
        (np.full((600, 800, 3), i, np.uint8), i, 0) for i in range(1, 6)]
    mouse.reference = capture.get_frame()
    mouse.origin = capture.origin
    mouse._click_button = Mock()
    yield capture, mouse, tmp_path / "mhxy/logs/interactions"
    mouse.close()


def test_input_screens_without_task_trace(setup_trace, monkeypatch):
    capture, mouse, root = setup_trace
    monkeypatch.setattr("mhxy.core.diagnostics.SAVE_INTERACTIONS", "all")
    full = np.zeros((600, 800, 3), np.uint8)
    mouse.camera.latest_frame.return_value = (full, 1, 0)
    mouse.camera.wait_frame.return_value = (full+1, 2, 0)
    mouse._send = Mock()
    mouse.press_tab()
    mouse.press_f9()
    mouse._start_cursor = Mock(return_value=((140, 170), capture.decision_frame))
    mouse._verified_frame = Mock(return_value=((140, 170), capture.decision_frame))
    mouse.move_verified(140, 170)
    mouse.mouse_click(140, 170, button="right")
    mouse.close()
    folders = {d.name.split("_输入_")[1]: d for d in root.iterdir()}
    assert len(list(root.iterdir())) == 4
    assert set(folders) == {"TAB", "F9", "移动", "点击"}
    for folder in folders.values():
        for stage in ("before", "after"):
            img = cv2.imdecode(np.fromfile(folder / f"{stage}.png", np.uint8), 1)
            assert img.shape == (480, 640, 3)
    assert json.loads((folders["点击"] / "info.json").read_text("utf8"))["按键"] == "right"
    mouse.vision.read_location.assert_not_called()


def test_failed_key_saves_and_reraises(setup_trace):
    capture, mouse, root = setup_trace
    mouse.camera.latest_frame.return_value = (np.zeros((600, 800, 3), np.uint8), 1, 0)
    mouse.camera.wait_frame.return_value = None
    mouse._key = Mock(side_effect=RuntimeError("未发送"))
    with pytest.raises(RuntimeError, match="未发送"):
        mouse.press_tab()
    mouse.close()
    folder, = root.iterdir()
    assert (folder / "before.png").exists()
    assert json.loads((folder / "info.json").read_text("utf8"))["结果"] == "失败"


def test_real_click_path_records_only_window_and_first_after(setup_trace):
    capture, mouse, root = setup_trace
    box = Box(100, 100, 40, 80, confidence=.97)
    with patch("mhxy.core.mouse.cursor_tip", return_value=(140, 170)), pytest.raises(RuntimeError, match="超时"):
        with trace_interaction(capture, "changan.merchant", "长安商人", 0, box):
            mouse.mouse_click(140, 170, option_box=box)
            capture.get_frame()
            capture.get_frame()
            raise RuntimeError("超时")
    folder, = root.iterdir()
    info = json.loads((folder / "info.json").read_text("utf8"))
    assert info["实际落点"] == info["预计落点"] == [120, 140]
    assert info["置信度"] == .97 and info["点击状态"] == "已发送"
    for stage, number in dict(before=1, hover=2, after=3, result=4).items():
        frame = cv2.imdecode(np.fromfile(folder / (stage+".png"), np.uint8), 1)
        assert frame.shape == (480, 640, 3) and np.all(frame == number)
        assert info["帧"][stage]["帧号"] == number
    assert mouse.trace is None
    mouse._click_button.assert_called_once()


def test_portal_records_occlusion_and_arrival(setup_trace, monkeypatch):
    capture, mouse, root = setup_trace
    monkeypatch.setattr("mhxy.core.diagnostics.SAVE_INTERACTIONS", "all")
    nav = Navigator()
    interaction = CH9329Interaction(capture, enabled=True)
    nav.executor = SimpleNamespace(method=capture, interaction=interaction)
    nav.next_frame = Mock()
    nav.frame = capture.decision_frame
    nav._scene = Mock(return_value=True)
    nav.walker = Mock()

    def assert_detached(*args):
        assert mouse.trace is None

    nav.walker.start_walk.side_effect = assert_detached

    def locate(*args, **kwargs):
        interaction.press_f9()
        capture.get_frame()
        capture.get_frame()
        return Box(300, 150, 40, 60, confidence=.78)

    nav._target = locate
    nav._click_once = lambda *_: setattr(mouse.trace, "clicked", True)
    nav._wait = lambda *args, **kwargs: (capture.get_frame(), capture.get_frame())
    with patch.object(interaction, "_check_keyboard"), patch.object(mouse, "press_f9"):
        nav.goto("diyu", start="guojing")
    folder, = root.iterdir()
    info = json.loads((folder / "info.json").read_text("utf8"))
    assert info["目标"] == "guojing.diyu_exit" and info["结果"] == "成功"
    assert {k: v["帧号"] for k, v in info["帧"].items()} == {
        "before": 1, "before_f9": 1, "after_f9": 2, "target": 3, "after": 4, "result": 5}
    assert mouse.trace is None


def test_success_and_write_failure(setup_trace):
    capture, mouse, root = setup_trace
    args = capture, "changan.merchant", "长安商人", 0, Box(100, 100, 40, 80)
    with trace_interaction(*args):
        pass
    assert mouse.trace is None and not root.exists()
    with patch("mhxy.core.diagnostics.cv2.imencode", side_effect=OSError()), pytest.raises(RuntimeError, match="原始错误"):
        with trace_interaction(*args):
            raise RuntimeError("原始错误")
    assert mouse.trace is None


def test_first_failure_kept_even_if_retry_succeeds(setup_trace):
    capture, mouse, root = setup_trace
    task = NpcInteraction()
    task.executor = SimpleNamespace(method=capture)
    task.npc_vision = capture.bot.vision
    task._target = Mock(return_value=Box(100, 100, 40, 80, confidence=.98))
    task.next_frame = capture.get_frame
    task._prepare_retry = Mock(return_value=True)
    task.wait_until = Mock(side_effect=[None, "我要交易"])
    task._click_once = Mock()
    assert task.interact("changan.merchant", lambda: None, "未打开") == "我要交易"
    folder, = root.iterdir()
    info = json.loads((folder / "info.json").read_text("utf8"))
    assert info["尝试"] == 1 and info["原因"] == "未打开"
    assert info["检测框xywh"] == [100, 100, 40, 80]
    assert set(info["帧"]) == {"before"}
    assert "_交互_" in folder.name
    assert task._click_once.call_count == 2 and mouse.trace is None


@pytest.mark.parametrize("mode", ["all", "error", "off"])
@pytest.mark.parametrize("failed", [True, False])
def test_screenshot_modes(setup_trace, monkeypatch, mode, failed):
    capture, mouse, root = setup_trace
    monkeypatch.setattr("mhxy.core.diagnostics.SAVE_INTERACTIONS", mode)
    box = Box(100, 100, 40, 80)
    with patch("mhxy.core.mouse.cursor_tip", return_value=(140, 170)):
        try:
            with trace_interaction(capture, "changan.merchant", "长安商人", 0, box):
                mouse.mouse_click(140, 170, option_box=box)
                capture.get_frame()
                capture.get_frame()
                if failed:
                    raise RuntimeError("对话超时")
        except RuntimeError as exc:
            assert failed and str(exc) == "对话超时"
    assert mouse.trace is None
    if mode == "off" or (mode == "error" and not failed):
        assert not root.exists()
        return
    folder, = root.iterdir()
    info = json.loads((folder / "info.json").read_text("utf8"))
    assert info["结果"] == ("失败" if failed else "成功")
    assert folder.name.endswith(info["结果"])
    assert {p.stem for p in folder.glob("*.png")} == {"before", "hover", "after", "result"}
