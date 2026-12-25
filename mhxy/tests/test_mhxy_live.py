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
