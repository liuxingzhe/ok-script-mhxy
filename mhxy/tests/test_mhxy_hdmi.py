"""模拟采集、识别和输入；不会打开设备。"""
import os
import re
import runpy
import sys
import unittest
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from mhxy.core.device.ch9329 import CH9329Interaction
from mhxy.core.device.hdmi import HdmiCapture, submit_hdmi
from mhxy.config.ids import 人物
from mhxy import main_background
from mhxy.task.paoshang import Task
from ok.feature.Box import Box


class TestHdmi(unittest.TestCase):
    def test_background_sets_devices_before_project_imports(self):
        launcher = Mock()
        launcher.prepare_project.side_effect = SystemExit
        with patch.dict(os.environ, MHXY_PORT="old", MHXY_CAMERA="99"), patch.dict(sys.modules, main_gui=launcher):
            with self.assertRaises(SystemExit):
                runpy.run_path(main_background.__file__, run_name="__main__")
            launcher.prepare_project.assert_called_once()
            self.assertEqual(os.environ["MHXY_PORT"], main_background.RUN_PORT)
            self.assertEqual(os.environ["MHXY_CAMERA"], str(main_background.RUN_CAMERA))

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
        self.bot.vision.captcha.return_value = False
        self.capture = HdmiCapture(self.bot, Event(), (640, 480))
        self.input = CH9329Interaction(self.capture, enabled=True)

    def set_frames(self, *ids):
        self.bot.capture.capture_hdmi.side_effect = [(self.full, i, 0) for i in ids]

    def test_wait_recovers_missing_window(self):
        self.set_frames(10, 11)
        self.bot.vision.extract_windows.side_effect = [[], [self.window]]
        self.assertIs(self.capture.get_frame(busy_wait=.2), self.frame)
        self.assertEqual(self.capture.frame_id, 11)

    def test_timeout_only_saves_crop_for_unique_title(self):
        from time import monotonic
        from mhxy.core.vision.templates import template

        self.bot.capture.latest_frame.return_value = (self.full, 1, monotonic())
        self.bot.vision.extract_windows.return_value = []
        with patch("mhxy.core.diagnostics.save_timeout") as save:
            self.assertIn("0 个游戏标题", self.capture.timeout_reason())
            save.assert_not_called()
            self.full[49:65, 98:207] = template("window_tab_logo.png")
            self.assertIn("底部工具栏", self.capture.timeout_reason())
            save.assert_called_once()
            self.assertEqual(save.call_args.args[0].shape, (480, 640, 3))
            self.assertIsNone(self.capture.origin)
            self.assertIsNone(self.capture.decision_frame)

    def test_missing_frame_stops_before_recognition(self):
        task = Task.__new__(Task)
        with patch.object(Task, "executor", Mock(frame=None)):
            with self.assertRaisesRegex(RuntimeError, "HDMI 取帧超时"):
                _ = task.frame

    def test_coordinate_conversion_and_no_repeat(self):
        self.set_frames(10, 11)
        self.assertIs(self.capture.get_frame(), self.frame)
        self.input.click(10, 20)
        with self.assertRaisesRegex(RuntimeError, "新决策帧"):
            self.input.click(10, 20)
        self.bot.hardware.mouse_click.assert_called_once_with(110, 220, button="left")

    def test_single_frame_glitch_does_not_repeat_click(self):
        self.set_frames(1, 2, 3)
        self.bot.vision.extract_windows.side_effect = [
            [self.window], [{**self.window, "left": 101}], [self.window],
        ]
        self.capture.get_frame()
        self.input.click(10, 20)
        self.bot.hardware.mouse_click.assert_called_once_with(110, 220, button="left")

    def test_missing_window_before_key(self):
        self.set_frames(1, 2, 3)
        self.bot.vision.extract_windows.side_effect = [[self.window], [], [self.window]]
        self.bot.vision.detect.return_value = []
        self.bot.hardware.press_f9 = Mock()
        self.bot.hardware.trace = None
        self.capture.get_frame()
        with self.assertLogs("mhxy.background", level="INFO") as logs:
            self.input.press_f9()
        self.assertIn("已发送 F9", logs.output[0])
        self.bot.hardware.press_f9.assert_called_once()

    def test_readonly_blocks_input(self):
        with self.assertRaisesRegex(RuntimeError, "未启用"):
            CH9329Interaction(self.capture).click(10, 20)
        self.bot.capture.capture_hdmi.assert_not_called()
        self.bot.hardware.mouse_click.assert_not_called()

    def test_repeated_frame_or_moved_window_blocks_input(self):
        for frames, second_window in (
            ((1, 1, 1, 1), self.window), ((2, 3, 4, 5), {**self.window, "left": 101}),
        ):
            with self.subTest(frames=frames):
                self.set_frames(*frames)
                self.bot.vision.extract_windows.side_effect = [[self.window]] + [[second_window]] * 3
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
        self.bot.vision.captcha.return_value = True
        with self.assertRaisesRegex(RuntimeError, "验证码"):
            self.input.click(10, 20)
        self.bot.hardware.mouse_click.assert_not_called()

    def test_unknown_task_rejected_before_capture(self):
        with patch.object(main_background, "RUN_TASK", "missing"), patch.object(main_background, "open_hdmi") as op:
            with self.assertRaisesRegex(SystemExit, "paoshang"):
                main_background.main()
            op.assert_not_called()

    def test_no_local_task_card_or_unbound_run(self):
        task = Task.__new__(Task)
        with self.assertRaisesRegex(RuntimeError, "HDMI"):
            task.run()
        self.assertEqual(main_background.config["onetime_tasks"], [])

    def test_hdmi_rejects_mismatched_or_disabled_input(self):
        executor = Mock()
        for interaction in (CH9329Interaction(self.capture), CH9329Interaction(Mock(), enabled=True)):
            with self.assertRaisesRegex(RuntimeError, "CH9329"):
                submit_hdmi(executor, self.capture, interaction, Task)
        self.capture.exit_event.set()
        with self.assertRaisesRegex(RuntimeError, "HDMI"):
            submit_hdmi(executor, self.capture, self.input, Task)
        executor.submit.assert_not_called()

    def test_executor_uses_hdmi_and_ch9329_overrides(self):
        self.set_frames(1, 2)

        def run(task):
            self.assertIs(task.npc_vision, self.bot.vision)
            self.assertIs(task.walker.capture, self.capture)
            self.assertIs(task.walker.interaction, self.input)
            task.next_frame()
            return task.click(10, 20)

        with patch.object(Task, "run", run), patch.dict("mhxy.main_background.config", {"ocr": {}}):
            self.assertTrue(main_background.run_task(self.capture, self.input, Task))
        self.bot.hardware.mouse_click.assert_called_once_with(110, 220, button="left")

    def test_generic_yolo_class_needs_matching_name_location(self):
        task = Task(SimpleNamespace(scene=None, frame=self.frame), None)
        task.npc_vision = self.bot.vision
        task.ocr = Mock(return_value=[Box(105, 90, 20, 10, name="车夫")])
        merchant = dict(name="merchant", confidence=.93, xyxy=(100, 100, 140, 160))
        self.bot.vision.detect.return_value = [merchant]
        label = re.compile(r"^(帮派)?车夫$")
        self.assertEqual(task._npc(label, "merchant").center(), (120, 130))
        task.ocr.return_value = [Box(260, 90, 20, 10, name="车夫")]
        self.assertIsNone(task._npc(label, "merchant"))
        self.bot.vision.detect.return_value = [merchant, merchant]
        self.assertIsNone(task._npc(label, "merchant"))

    def test_driver_uses_guild_and_unique_merchant_without_name(self):
        task = Task(SimpleNamespace(scene=None, frame=self.frame), None)
        task.npc_vision = self.bot.vision
        merchant = dict(name="merchant", confidence=.93, xyxy=(100, 100, 140, 160))
        task.npc_vision.detect.return_value = [merchant]
        task._wait = lambda check, *args, **kw: check() or check()
        for scene in ("长安城", "", "帮派主管"):
            task.npc_vision.read_scene.return_value = scene
            self.assertIsNone(task._target(人物.帮派车夫))
        task.npc_vision.read_scene.return_value = "帮派"
        self.assertEqual(task._target(人物.帮派车夫).center(), (120, 130))
        task.npc_vision.read_scene.assert_called_with(self.frame)
        for hits in ([], [merchant, merchant], [merchant, {"name": "对话窗口"}]):
            task.npc_vision.detect.return_value = hits
            self.assertIsNone(task._target(人物.帮派车夫))

    def test_ambiguous_manager_does_not_click(self):
        task = Task(SimpleNamespace(scene=None, frame=self.frame, method=None), None)
        task.npc_vision = self.bot.vision
        self.bot.vision.read_scene.return_value = "长安城"
        self.bot.vision.detect.return_value = [
            dict(name="帮派主管", confidence=.93, xyxy=(x, 100, x+40, 160))
            for x in (100, 200)
        ]
        task.wait_until = lambda check, **kwargs: check() or check()
        task.click_box = Mock()
        with patch("mhxy.core.interaction.npc.save_timeout"), self.assertRaisesRegex(RuntimeError, "未稳定识别"):
            task.interact(人物.帮派主管, Mock(), "未打开对话")
        task.click_box.assert_not_called()
