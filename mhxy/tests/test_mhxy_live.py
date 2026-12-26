from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from mhxy.ui.live import read_view, preview_tip
from mhxy.core.vision import template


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
            bot.hardware.last_target = (origin, (50, 60), stamp)
            self.assertEqual(read_view(bot, 6)[4], expected)
        bot.vision.extract_windows.return_value = []
        self.assertIsNone(read_view(bot, 6))

    def test_current_frame_required_for_cursor_overlay(self):
        frame = np.zeros((480, 640, 3), np.uint8)
        icon = template("cursor.png")
        h, w = icon.shape[:2]
        frame[80:80+h, 100:100+w] = icon[:, :, :3]
        self.assertEqual(preview_tip(frame, (95, 84)), (101, 81))
        frame.fill(0)
        self.assertIsNone(preview_tip(frame, (101, 81)))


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
    capture.bot.capture.rate.fps = 60
    capture.bot.vision.detect.return_value = []
    clicked = Event()
    capture.bot.vision.warmup_yolo.side_effect = lambda: clicked.wait(2)
    monkeypatch.setattr(main_background, "ROOT", tmp_path)
    monkeypatch.setattr("mhxy.core.diagnostics.ROOT", tmp_path)
    monkeypatch.setattr(main_background, "open_hdmi", lambda event: capture)
    monkeypatch.setattr(main_background, "run_task", Mock(side_effect=RuntimeError("模拟点击异常")))
    monkeypatch.setattr(live, "read_view", lambda *a: (frame, 1, time.monotonic(), (0, 0), None))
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
    folder, = (logs / "screenshots").glob("*_异常")
    assert (folder / "preview.png").exists()
    assert "模拟点击异常" in (folder / "error.txt").read_text("utf8")
