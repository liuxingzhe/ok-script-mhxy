"""模拟采集、识别和输入；不会打开设备。"""
import unittest
import re
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from mhxy.core.ch9329 import CH9329Interaction
from mhxy.core.hdmi import HdmiCapture
from mhxy import main_background
from mhxy.task.paoshang import Task
from ok.feature.Box import Box


class TestHdmi(unittest.TestCase):
    def setUp(self):
        self.full = np.zeros((960, 1280, 3), np.uint8)
        self.frame = self.full[:480, :640].copy()
        self.window = dict(left=100, top=200, width=640, height=480, frame=self.frame)
        self.bot = SimpleNamespace(
            capture=Mock(), vision=Mock(),
            hardware=SimpleNamespace(screen_width=1280, screen_height=960,
                                     mouse_click=Mock(return_value=(110, 220))),
        )
        self.bot.vision.extract_windows.return_value = [self.window]
        self.bot.vision.blocked.return_value = False
        self.capture = HdmiCapture(self.bot, Event(), (640, 480))
        self.input = CH9329Interaction(self.capture, enabled=True)

    def set_frames(self, *ids):
        self.bot.capture.capture_hdmi.side_effect = [(self.full, i, 0) for i in ids]

    def test_coordinate_conversion_and_no_repeat(self):
        self.set_frames(10, 11)
        self.assertIs(self.capture.get_frame(), self.frame)
        self.input.click(10, 20)
        with self.assertRaisesRegex(RuntimeError, "新决策帧"):
            self.input.click(10, 20)
        self.bot.hardware.mouse_click.assert_called_once_with(110, 220, button="left")

    def test_readonly_blocks_input(self):
        with self.assertRaisesRegex(RuntimeError, "未启用"):
            CH9329Interaction(self.capture).click(10, 20)
        self.bot.capture.capture_hdmi.assert_not_called()
        self.bot.hardware.mouse_click.assert_not_called()

    def test_repeated_frame_or_moved_window_blocks_input(self):
        for frames, second_window in (
            ((1, 1), self.window), ((2, 3), {**self.window, "left": 101}),
        ):
            with self.subTest(frames=frames):
                self.set_frames(*frames)
                self.bot.vision.extract_windows.side_effect = [[self.window], [second_window]]
                self.assertIsNotNone(self.capture.get_frame())
                with self.assertRaisesRegex(RuntimeError, "无法确认原窗口"):
                    self.input.click(10, 20)
        self.bot.hardware.mouse_click.assert_not_called()

    def test_two_windows_rejected(self):
        self.set_frames(1)
        self.bot.vision.extract_windows.return_value = [self.window, self.window]
        self.assertIsNone(self.capture.get_frame())
        self.assertIsNone(self.capture.origin)

    def test_no_frame_invalidates_previous_window(self):
        self.bot.capture.capture_hdmi.side_effect = [(self.full, 1, 0), None]
        self.assertIsNotNone(self.capture.get_frame())
        self.assertIsNone(self.capture.get_frame())
        self.assertIsNone(self.capture.origin)

    def test_captcha_blocks_click(self):
        self.set_frames(1, 2)
        self.capture.get_frame()
        self.bot.vision.blocked.return_value = True
        with self.assertRaisesRegex(RuntimeError, "验证码"):
            self.input.click(10, 20)
        self.bot.hardware.mouse_click.assert_not_called()

    def test_unknown_task_rejected_before_capture(self):
        with patch.object(main_background, "RUN_TASK", "missing"), patch.object(main_background, "open_hdmi") as op:
            with self.assertRaisesRegex(SystemExit, "paoshang"):
                main_background.main()
            op.assert_not_called()

    def test_background_requires_hdmi_and_gui_only_receives(self):
        task = Task.__new__(Task)
        with self.assertRaisesRegex(RuntimeError, "HDMI"):
            task.run()
        self.assertIn(["mhxy.task.paoshang", "ReceiveTicket"], main_background.config["onetime_tasks"])

    def test_executor_uses_hdmi_and_ch9329_overrides(self):
        self.set_frames(1, 2)

        def run(task):
            self.assertIs(task.npc_vision, self.bot.vision)
            task.next_frame()
            return task.click(10, 20)

        with patch.object(Task, "run", run), patch.dict("mhxy.main_background.config", {"ocr": {}}):
            self.assertTrue(main_background.run_task(self.capture, self.input, Task))
        self.bot.hardware.mouse_click.assert_called_once_with(110, 220, button="left")

    def test_generic_yolo_class_needs_matching_name_location(self):
        task = Task(SimpleNamespace(scene=None, frame=self.frame), None)
        task.npc_vision = self.bot.vision
        task.ocr = Mock(return_value=[Box(105, 90, 20, 10, name="车夫")])
        merchant = dict(name="商人", confidence=.93, xyxy=(100, 100, 140, 160))
        self.bot.vision.detect.return_value = [merchant]
        label = re.compile(r"^(帮派)?车夫$")
        self.assertEqual(task._npc(label, "商人").center(), (120, 130))
        task.ocr.return_value = [Box(260, 90, 20, 10, name="车夫")]
        self.assertIsNone(task._npc(label, "商人"))
        self.bot.vision.detect.return_value = [merchant, merchant]
        self.assertIsNone(task._npc(label, "商人"))

    def test_driver_uses_guild_and_unique_merchant_without_name(self):
        task = Task(SimpleNamespace(scene=None, frame=self.frame), None)
        task.npc_vision = self.bot.vision
        merchant = dict(name="商人", confidence=.93, xyxy=(100, 100, 140, 160))
        task.npc_vision.detect.return_value = [merchant]
        for scene in ("长安城", "", "帮派主管"):
            task.npc_vision.read_scene.return_value = scene
            self.assertIsNone(task._driver())
        task.npc_vision.read_scene.return_value = "帮派"
        self.assertEqual(task._driver().center(), (120, 130))
        task.npc_vision.read_scene.assert_called_with(self.frame)
        for hits in ([], [merchant, merchant], [merchant, {"name": "对话窗口"}]):
            task.npc_vision.detect.return_value = hits
            self.assertIsNone(task._driver())
