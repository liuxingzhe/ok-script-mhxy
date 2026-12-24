"""对正式领票顺序做离线模拟，不连接游戏窗口或发送输入。"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from mhxy.mhxy_receive import Task


class TestReceiveFlow(unittest.TestCase):
    def make_task(self, screens):
        task = Task.__new__(Task)
        index = 0
        current = ()

        def next_frame():
            nonlocal index, current
            current = screens[min(index, len(screens) - 1)]
            index += 1

        def ocr(match=None, **_roi):
            patterns = match if isinstance(match, list) else [match]
            return [SimpleNamespace(name=text) for text in current if any(
                pattern.search(text) if hasattr(pattern, "search") else pattern in text
                for pattern in patterns
            )]

        def wait(condition, time_out, settle_time):
            for _ in range(3):
                next_frame()
                if result := condition():
                    return result
            return None

        task.next_frame = next_frame
        task.ocr = ocr
        task.wait_until = wait
        task.click_box = Mock(return_value=True)
        task.log_info = Mock()
        return task

    def test_receive(self):
        task = self.make_task([
            ("长安城[385,268]", "帮派主管"), ("我要回自己帮派",),
            ("帮派[215,108]",), ("帮派车夫",), ("金库",),
            ("无名城[21,14]",), ("白虎堂总管",), ("给我些任务",), ("白虎任务",),
        ])
        self.assertTrue(task.run())
        self.assertEqual([call.args[0].name for call in task.click_box.call_args_list],
                         ["帮派主管", "我要回自己帮派", "帮派车夫", "金库", "白虎堂总管", "给我些任务"])

    def test_ticket_already_present(self):
        task = self.make_task([("白虎堂任务",)])
        self.assertTrue(task.run())
        task.click_box.assert_not_called()

    def test_transfer_not_confirmed(self):
        task = self.make_task([("长安城", "帮派主管"), ("我要回自己帮派",), ("长安城",)])
        with self.assertRaisesRegex(RuntimeError, "未确认进入帮派"):
            task.run()
        self.assertEqual(task.click_box.call_count, 2)

    def test_unknown_receipt_does_not_reclick(self):
        task = self.make_task([
            ("长安城", "帮派主管"), ("我要回自己帮派",), ("帮派",), ("车夫",),
            ("金库",), ("金库",), ("白虎堂总管",), ("给我些任务",),
        ])
        with self.assertRaisesRegex(RuntimeError, "领票结果未确认"):
            task.run()
        self.assertEqual([call.args[0].name for call in task.click_box.call_args_list].count("给我些任务"), 1)

    def test_ambiguous_manager(self):
        task = self.make_task([("长安城", "帮派主管", "帮派主管")])
        with self.assertRaisesRegex(RuntimeError, "主管名称可见"):
            task.run()
        task.click_box.assert_not_called()
