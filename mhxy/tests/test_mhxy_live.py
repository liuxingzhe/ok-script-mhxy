from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from mhxy.ui.live import read_view, preview_tip
from mhxy.core.device.mouse import Mouse


class LiveViewTest(TestCase):
    def test_target_belongs_to_current_window_and_frame_time(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        bot = Mock()
        bot.capture.wait_frame.return_value = (frame, 7, 10.)
        bot.vision.extract_windows.return_value = [dict(frame=frame, left=10, top=20)]
        for origin, stamp, expected in [
            ((10, 20), 9., (50, 60)), ((11, 20), 9., None),
            ((10, 20), 6., None), ((10, 20), 11., None),
        ]:
            bounds = (40, 50, 60, 70)
            bot.hardware.last_target = (origin, (50, 60), stamp, bounds)
            self.assertEqual(read_view(bot, 6)[4:], (expected, bounds if expected else None))
        bot.vision.extract_windows.return_value = []
        self.assertIsNone(read_view(bot, 6))

    def test_preview_only_reuses_recent_mouse_measurements(self):
        mouse = Mock(origin=(10, 20), trace=None)
        Mouse._record_hover(mouse, (111, 101))
        now = mouse.last_tip[2]
        self.assertEqual(preview_tip(mouse.last_tip, mouse.origin, now), (101, 81))
        self.assertIsNone(preview_tip(mouse.last_tip, (11, 20), now))
        self.assertIsNone(preview_tip(mouse.last_tip, mouse.origin, now+.4))
        Mouse._record_hover(mouse, None)
        self.assertIsNone(preview_tip(mouse.last_tip, mouse.origin, now))


def test_click_during_warmup_and_task_failure(tmp_path, monkeypatch):
    import time
    from threading import Event
    import pytest
    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox
    from PySide6.QtGui import QMouseEvent
    from PySide6.QtCore import QEvent, QPointF
    from mhxy import main_background
    from mhxy.ui import live

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    capture = Mock(exit_event=Event(), decision_frame=None)
    frame = np.zeros((480, 640, 3), np.uint8)
    capture.bot.hardware.last_tip = None
    capture.bot.capture.rate.fps = 60
    capture.bot.vision.detect.return_value = []
    clicked = Event()
    capture.bot.vision.warmup_yolo.side_effect = lambda: clicked.wait(2)
    monkeypatch.setattr(main_background, "ROOT", tmp_path)
    monkeypatch.setattr("mhxy.core.diagnostics.ROOT", tmp_path)
    monkeypatch.setattr(main_background, "open_hdmi", lambda event: capture)
    monkeypatch.setattr(main_background, "run_task", Mock(side_effect=RuntimeError("模拟点击异常")))
    monkeypatch.setattr(live, "read_view", lambda *a: (frame, 1, time.monotonic(), (0, 0), None, None))
    alert = Mock()
    monkeypatch.setattr(QMessageBox, "critical", alert)

    def click():
        window = next(w for w in app.topLevelWidgets() if w.isVisible() and "HDMI" in w.windowTitle())
        for kind, buttons in [(QEvent.MouseButtonPress, Qt.LeftButton), (QEvent.MouseButtonRelease, Qt.NoButton)]:
            app.sendEvent(window, QMouseEvent(kind, QPointF(120, 120), QPointF(120, 120),
                                              Qt.LeftButton, buttons, Qt.NoModifier))
        if window.isVisible():
            clicked.set()

    QTimer.singleShot(50, click)
    with pytest.raises(RuntimeError, match="模拟点击异常"):
        main_background.main()
    assert clicked.is_set() and capture.exit_event.is_set()
    alert.assert_called_once()
    capture.bot.close.assert_called_once()
    logs = tmp_path / "mhxy/logs"
    assert "模拟点击异常" in (logs / "background.log").read_text("utf8")
    assert not list(logs.rglob("*.png"))


def test_terrain_overlay_reuses_matches_and_expires(monkeypatch):
    import cv2
    from pathlib import Path
    from PySide6.QtWidgets import QApplication
    from mhxy.core.vision.scene import terrain_portal, TerrainOverlay, WORLD
    from mhxy.ui.live import render, TERRAIN, PORTAL

    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    path = Path(__file__).parents[1] / "train/annotation/npc/npc-v3_capture_1502.png"
    frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    matches = []
    center = terrain_portal(frame, WORLD.points["aolai.huaguo_entrance"]["terrain"], matches)
    overlay = TerrainOverlay((10, 20), 1., 7, "花果山入口", tuple(matches), center)
    assert overlay.visible((10, 20), 8, 1.2)
    assert not overlay.visible((11, 20), 8, 1.2)
    assert not overlay.visible((10, 20), 6, 1.2)
    assert not overlay.visible((10, 20), 9, 1.4)
    monkeypatch.setattr(cv2, "matchTemplate", Mock(side_effect=AssertionError))
    image = render(frame, 8, [], None, None, "", terrain=overlay).toImage()
    assert center == (494, 119)
    assert image.pixelColor(512, 119) == PORTAL
    assert sum(bool(rect) for _, rect in matches) >= 2
    for score, rect in matches:
        if rect:
            assert score >= .90 and image.pixelColor(rect[0], rect[1]+10) == TERRAIN
