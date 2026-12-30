"""白虎堂任务及商人资格。"""
import re
from functools import partial
from uuid import uuid4

from mhxy.config.goods import TICKET_GOAL
from mhxy.config.ids import 人物, 地图
from mhxy.core.checks import stable
from mhxy.core.interaction.click import dialog_roi
from mhxy.core.interaction.window import close_receipt
from mhxy.core.navigation.world import WORLD
from mhxy.core.recovery import recover
from mhxy.task.business import clock
from mhxy.task.business.records import folder_for, save_trade
from mhxy.task.business.route import sale_market


TICKET_TEXT = re.compile(r"白虎(?:堂)?任务|为帮派赚够")  # 任务追踪中用于确认白虎任务的文字
VAULT = WORLD.interactions[人物.白虎堂总管]  # 白虎堂总管的领票、申请和回执配置


def ensure_ticket(task, state):
    """追踪栏漏字但有持货记录时，先在卖货地核对，避免重新领票。"""
    task._set_tracker(True)
    active = task.ticket.active()
    cargo = state.get("持货")
    if not active and cargo and task.require_map() == WORLD.scene(sale_market(cargo))["name"]:
        # 追踪栏漏字时，留在卖货地。交易窗会重新核对商人资格、银票和行囊。
        task.log_info(f"追踪栏未读到白虎任务，仍有持货记录 {cargo}，先在本地商人处核对")
        state = {**state, "银票": None}
    elif not active:
        if (state.get("银票") or 0) >= TICKET_GOAL and task.in_map(地图.金库):
            save_trade(folder_for("trades"), clock.time(), task.ticket_id, "已交票", 地图=WORLD.scene(地图.金库)["name"])
        task.goto(人物.白虎堂总管)
        task._set_tracker(True)
        task.ticket.receive()
        state = {}
    task._set_tracker(False)
    return state


class Ticket:
    def __init__(self, task):
        self.task = task

    def submit(self):
        """向总管提交任务，确认任务结束后再记录交票。"""
        task = self.task
        located = task.goto(人物.白虎堂总管)
        task._set_tracker(True)
        if not task.in_map(地图.金库) or not self.visible():
            raise RuntimeError("交票前未确认金库和白虎任务，请展开任务追踪")
        label = VAULT["receive"]
        option = task.interact(人物.白虎堂总管, lambda: task._dialog(label), "未确认总管交票选项", located=located)
        task._click_once(option, label)
        task.log_info("如出现成语验证请手动完成，并保持任务追踪展开")
        self.active(after_submit=True)
        save_trade(folder_for("trades"), clock.time(), task.ticket_id, "已交票", 地图=WORLD.scene(地图.金库)["name"])
        return True

    def active(self, *, after_submit=False):
        """只有任务追踪可读，才判断白虎任务是否消失。"""
        task = self.task
        read = partial(self.read, after_submit=after_submit)
        def check(attempt):
            if attempt:
                task.next_frame()
                if task.npc_vision.captcha(task.frame):
                    task.log_info("请手动完成验证，等待验证窗口关闭")
                    task._wait(stable(lambda: not task.npc_vision.captcha(task.frame)),
                               "验证仍未完成，未发送操作", timeout=120)
                task._set_tracker(True)
            return task._wait(stable(read), "请展开任务追踪，核对白虎任务和验证窗口",
                              timeout=120 if after_submit else 4)

        status = recover("核对白虎任务", check, attempts=1 if after_submit else 2)
        return status == "有票"

    def read(self, *, after_submit):
        """从右侧任务追踪判断有票或无票，画面不可靠时返回 None。"""
        task = self.task
        if task.npc_vision.captcha(task.frame):
            task.sleep(.4)
            return None
        if after_submit and not task.in_map(地图.金库):
            return None
        boxes = task.ocr(x=.75, y=.10, to_x=.999, to_y=.50)
        text = "".join(box.name for box in boxes)
        if TICKET_TEXT.search(text):
            return None if after_submit else "有票"
        if "任务追踪" in text and any(box.y >= 135 and box.name.strip() for box in boxes):
            return "无票"
        return None

    def visible(self):
        """只检查追踪区域是否出现白虎任务，未命中也可能是遮挡。"""
        task = self.task
        return bool(task.ocr(x=.75, y=.10, to_x=.999, to_y=.50,
                             match=TICKET_TEXT))

    def received(self):
        """匹配领票回执，供领票流程确认结果。"""
        task = self.task
        return self.visible() or task._unique(
            re.compile(re.escape(VAULT["receipt"])), **dialog_roi("menu")
        ) is not None

    def menu(self):
        """识别总管菜单中的申请商人和领取任务选项。"""
        # 两种身份都有领票选项，必须同时核对商人身份。
        task = self.task
        receive = task._dialog(VAULT["receive"])
        if receive is None:
            return None
        apply = task._dialog(re.compile("^" + re.escape(VAULT["apply"]) + "$"))
        merchant = task._dialog(VAULT["active"])
        if (apply is None) == (merchant is None):
            return None
        return apply, receive

    def receive(self):
        """通过总管菜单申请或领取任务，成功后启用新票号。"""
        task = self.task
        apply, receive = task.interact(人物.白虎堂总管, self.menu, "未确认领票选项和商人身份")
        if apply is not None:
            reopened = False

            def confirmed_menu():
                nonlocal reopened
                menu = self.menu()
                if menu is not None:
                    return menu[1] if menu[0] is None else None
                if task.ocr(match=re.compile("贡献太少|没有权限变更你的职位"),
                            **dialog_roi("receipt")):
                    raise RuntimeError("帮派贡献不足，白虎堂总管无法授予商人职位，请联系帮主")
                if not reopened and task.in_map(地图.金库) and not task._dialog(VAULT["receive"]):
                    if task.npc_vision is not None:
                        if any(h["name"].endswith("窗口") for h in task.npc_vision.detect(task.frame, windows_only=True)):
                            return None
                        # 申请结果 OCR 期间对话可能已关闭，重新定位后再点。
                        manager = task._target(人物.白虎堂总管)
                    else:
                        manager = task._npc(WORLD.points[人物.白虎堂总管]["name"])
                    if manager is not None:
                        reopened = True
                        task.click_target(人物.白虎堂总管, manager)
                return None

            receive = task.select(apply, VAULT["apply"], confirmed_menu, "未确认成为商人，停止领票，不重复申请")
        if self.visible():
            return True
        reason = "领票结果未确认。请人工核对银票或商人资格，不重复领取"

        def confirm():
            if task.npc_vision is None or not task.npc_vision.captcha(task.frame):
                return self.received()
            task.log_info("领票遇到验证，请手动完成。答题后会继续核对白虎任务和银票回执")
            task._wait(stable(lambda: not task.npc_vision.captcha(task.frame)),
                       "领票验证仍未完成，未重复领取", timeout=120)
            # 人工验证可能用完外层对话时限，回答正确也不代表已经发票。
            return task._wait(self.received, reason, timeout=8)

        task.select(receive, VAULT["receive"], confirm, reason)
        task.ticket_id = uuid4().hex
        save_trade(folder_for("trades"), clock.time(), task.ticket_id, "领票", 地图="金库")
        task.log_info("已确认领取白虎任务")
        task.next_frame()
        receipt = task._unique(re.compile(re.escape(VAULT["receipt"])), **dialog_roi("receipt"))
        close_receipt(task, receipt, "领票")
        return True
