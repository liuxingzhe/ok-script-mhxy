from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from mhxy.ui.live import read_view


class LiveViewTest(TestCase):
    @patch("mhxy.ui.live.cursor_tip", return_value=(30, 40))
    def test_target_belongs_to_current_window_and_frame_time(self, cursor):
        frame = np.zeros((480, 640, 3), np.uint8)
        bot, locator = Mock(), Mock()
        bot.capture.capture_hdmi.return_value = (frame, 7, 10.)
        locator.extract_windows.return_value = [dict(frame=frame, left=10, top=20)]
        for origin, stamp, expected in [
            ((10, 20), 9., (50, 60)), ((11, 20), 9., None),
            ((10, 20), 6., None), ((10, 20), 11., None),
        ]:
            bot.hardware.last_target = (origin, (50, 60), stamp)
            self.assertEqual(read_view(bot, locator)[3:], ((30, 40), expected))
        locator.extract_windows.return_value = []
        self.assertIsNone(read_view(bot, locator))
