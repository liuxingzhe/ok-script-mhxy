"""对正式领票顺序做离线模拟，不连接游戏窗口或发送输入。"""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from mhxy.core.navigation.world import WORLD
from mhxy.task.business.ticket import Ticket
from mhxy.task.paoshang import Task


def receive(task):
    task.next_frame()
    if task.ticket.visible():
        return True
    task.goto("vault", start=task.require_map())
    return task.ticket.receive()


class TestReceiveFlow(unittest.TestCase):
    def setUp(self):
        self.save_trade = self.enterContext(patch("mhxy.task.business.ticket.save_trade"))

    def make_task(self, screens):
        task = Task.__new__(Task)
        task.ticket = Ticket(task)
        index = 0
        current = ()

        def next_frame():
            nonlocal index, current
            current = screens[min(index, len(screens) - 1)]
            index += 1

        def ocr(match=None, **_roi):
            patterns = match if isinstance(match, list) else [match]
            return [SimpleNamespace(name=text) for text in current if any(
                pattern.search(text) if hasattr(pattern, "search") else pattern == text
                for pattern in patterns
            )]

        def wait(condition, time_out, settle_time):
            for _ in range(3):
                next_frame()
                if result := condition():
                    return result
            return None

        def target(pid, **kwargs):
            point = WORLD.points[pid]
            labels = {point["name"], *point.get("aliases", [])}
            for _ in range(3):
                hits = [text for text in current if text in labels]
                if len(hits) == 1:
                    return SimpleNamespace(name=hits[0])
                next_frame()
            raise RuntimeError("目标不可见")

        task._target = target
        task.next_frame = next_frame
        task.ocr = ocr
        task.wait_until = wait
        task.click_box = Mock(return_value=True)
        task.log_info = Mock()
        return task

    def test_scene_rejects_aliases_and_partial_labels(self):
        for text, scene in [("大唐国", "guojing"), ("女魅墓[10,5]", "nvba"),
                            ("水洲", "chishui"), ("金库", "vault"), ("北俱", "beiju")]:
            task = self.make_task([(text,)])
            task.next_frame()
            self.assertFalse(task.in_map(scene))

    def test_map_without_npc(self):
        for label, key in [("傲来国", "aolai"), ("花果山", "huaguo"), ("北俱芦洲[188，8]", "beiju")]:
            with self.subTest(label=label):
                task = self.make_task([(label,)])
                task.next_frame()
                self.assertTrue(task.in_map(key))
                self.assertEqual(task.current_map(), label.split("[")[0])
                task.click_box.assert_not_called()

    def test_receive(self):
        task = self.make_task([
            ("长安城[385,268]", "帮派主管"), ("我要回自己帮派",),
            ("帮派[215,108]",), ("帮派", "帮派车夫"), ("金库",),
            ("无名城[21,14]",), ("白虎堂总管",), ("给我些任务", "我暂时不想做商人了"), ("白虎任务",),
        ])
        self.assertTrue(receive(task))
        self.assertEqual([call.args[0].name for call in task.click_box.call_args_list],
                         ["帮派主管", "我要回自己帮派", "帮派车夫", "金库", "白虎堂总管", "给我些任务"])

    def test_start_in_guild_or_vault(self):
        vault = [("无名城", "白虎堂总管"), ("白虎堂总管",), ("给我些任务", "我暂时不想做商人了"), ("白虎任务",)]
        guild = [("帮派", "车夫"), ("帮派", "车夫"), ("金库",)]
        for prefix, actions in [(guild, ["车夫", "金库"]), ([], [])]:
            with self.subTest(actions=actions):
                task = self.make_task(prefix + vault)
                self.assertTrue(receive(task))
                self.assertEqual([call.args[0].name for call in task.click_box.call_args_list],
                                 actions + ["白虎堂总管", "给我些任务"])

    def test_apply_before_receive(self):
        manager = ("无名城", "白虎堂总管")
        pending = ("给我些任务", "申请成为商人")
        approved = ("给我些任务", "我暂时不想做商人了")
        for reopen in ([], [manager]):
            with self.subTest(reopen=reopen):
                task = self.make_task([manager, manager, pending, pending, *reopen, approved, ("白虎任务",)])
                self.assertTrue(receive(task))
                clicks = [call.args[0].name for call in task.click_box.call_args_list]
                self.assertEqual(clicks, ["白虎堂总管", "申请成为商人"] +
                                 ["白虎堂总管"] * len(reopen) + ["给我些任务"])

    def test_contribution_denied_stops_without_reopening(self):
        manager = ("无名城", "白虎堂总管")
        task = self.make_task([manager, manager, ("给我些任务", "申请成为商人"),
                               (*manager, "你为帮派作的贡献太少了，师爷我没有权限变更你的职位")])
        with self.assertRaisesRegex(RuntimeError, "帮派贡献不足"):
            receive(task)
        self.assertEqual([call.args[0].name for call in task.click_box.call_args_list],
                         ["白虎堂总管", "申请成为商人"])

    def test_unconfirmed_application_stops(self):
        manager = ("无名城", "白虎堂总管")
        task = self.make_task([manager, manager, ("给我些任务", "申请成为商人")])
        with self.assertRaisesRegex(RuntimeError, "未确认成为商人"):
            receive(task)
        self.assertEqual([call.args[0].name for call in task.click_box.call_args_list],
                         ["白虎堂总管", "申请成为商人"])

    def test_ticket_already_present(self):
        task = self.make_task([("白虎堂任务",)])
        self.assertTrue(receive(task))
        task.click_box.assert_not_called()

    def test_transfer_not_confirmed(self):
        task = self.make_task([("长安城", "帮派主管"), ("我要回自己帮派",), ("长安城",)])
        with self.assertRaisesRegex(RuntimeError, "未确认进入帮派"):
            receive(task)
        self.assertEqual(task.click_box.call_count, 2)

    def test_unknown_receipt_does_not_reclick(self):
        task = self.make_task([
            ("长安城", "帮派主管"), ("我要回自己帮派",), ("帮派",), ("帮派", "车夫"),
            ("金库",), ("无名城",), ("白虎堂总管",), ("给我些任务", "我暂时不想做商人了"),
        ])
        with self.assertRaisesRegex(RuntimeError, "领票结果未确认"):
            receive(task)
        self.assertEqual([call.args[0].name for call in task.click_box.call_args_list].count("给我些任务"), 1)

    def test_manual_answer_needs_ticket_evidence(self):
        for success in (False, True):
            with self.subTest(success=success):
                self.save_trade.reset_mock()
                task = Mock()
                ticket = Ticket(task)
                task.interact.return_value = (None, "领取")
                task.ocr.return_value = []
                task.npc_vision.captcha.side_effect = [True, True, False, False]
                task.select.side_effect = lambda box, label, confirm, reason: confirm()

                def wait(check, reason, timeout):
                    for _ in range(3):
                        if check():
                            return True
                    raise RuntimeError(reason)

                task._wait.side_effect = wait
                task._unique.side_effect = [None, None, "给你银票" if success else None, None]
                if success:
                    self.assertTrue(ticket.receive())
                    self.save_trade.assert_called_once()
                else:
                    with self.assertRaisesRegex(RuntimeError, "领票结果未确认"):
                        ticket.receive()
                    self.save_trade.assert_not_called()
                task.select.assert_called_once()
                self.assertEqual([c.kwargs["timeout"] for c in task._wait.call_args_list], [120, 8])

    def test_ticket_dialog_in_full_sentence(self):
        task = self.make_task([("雄厚的资金是帮派强大的根本，给你银票，你去多为帮里赚些钱回来吧。",),
                               ("我要交还银票取消任务",)])
        task.next_frame()
        self.assertTrue(task.ticket.received())
        task.next_frame()
        self.assertFalse(task.ticket.received())
