"""单次领票：从长安、帮派或金库附近的对应 NPC 开始。"""
import re

from ok.feature.Box import Box
from ok.task.task import BaseTask

from mhxy.core.world_map import WORLD
from mhxy.core.navigator import plan_route


class Task(BaseTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "跑商：长安领票"
        self.description = "从长安帮派主管、帮派车夫或金库白虎堂总管附近开始领票。"
        self.add_first_run_alert("此任务卡使用本机游戏窗口。双机请先用 HDMI 预览，不要从这张卡操作被控机。")
        self.npc_vision = None  # 双机模式使用本地 YOLO。

    def reset_to_start(self):
        """不盲目关窗或走位；起点由用户准备，再由画面验证。"""
        pass

    def verify_start_state(self):
        return self._has_ticket() or self._start_map() is not None

    def _start_map(self):
        if self._scene("长安城") and self._npc(WORLD.points["changan.guild_manager"]["name"]) is not None:
            return "长安城"
        if self._driver() is not None:
            return "帮派"
        if self._scene("金库") and self._npc(WORLD.points["vault.manager"]["name"]) is not None:
            return "金库"
        return None

    def _driver(self):
        if not self._scene("guild"):
            return None
        point = WORLD.points["guild.driver"]
        # 帮派内唯一的商人框即车夫，名字可能被人物遮挡。
        if getattr(self, "npc_vision", None) is not None:
            return self._npc(point["yolo_class"])
        labels = [point["name"], *point.get("aliases", [])]
        pattern = re.compile(r"^(?:" + "|".join(map(re.escape, labels)) + r")$")
        return self._unique(pattern)

    def _unique(self, text, **roi):
        """只点击唯一识别到的目标。"""
        boxes = self.ocr(match=text, **roi)
        return boxes[0] if len(boxes) == 1 else None

    def _npc(self, text, yolo_class=None):
        """双机模式用唯一 YOLO 框定位；通用类别额外核对 NPC 名字。"""
        vision = getattr(self, "npc_vision", None)
        if vision is None:
            return self._unique(text)
        frame = self.frame
        hits = vision.detect(frame)
        if any(hit["name"] in {"地图窗口", "对话窗口", "输入窗口", "飞行旗窗口"} for hit in hits):
            return None
        matches = [hit for hit in hits if hit["name"] == (yolo_class or text)]
        if len(matches) != 1:
            return None
        hit = matches[0]
        x1, y1, x2, y2 = hit["xyxy"]
        height, width = frame.shape[:2]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            return None
        if yolo_class:
            label = self._unique(text)
            if label is None:
                return None
            _, ly = label.center()
            if not (label.x < x2 and x1 < label.x + label.width
                    and y1 - (y2 - y1) <= ly <= y2 + (y2 - y1)):
                return None
        return Box(x1, y1, x2 - x1, y2 - y1, name=hit["name"], confidence=hit["confidence"])

    def _scene(self, scene):
        data = WORLD.scene(scene)
        names = [data["name"], *data["aliases"], *data["ocr_aliases"]]
        pattern = re.compile(r"^(?:" + "|".join(re.escape(name) for name in names) + r")(?:$|[\[(（【\s\d])")
        return bool(self.ocr(x=10/640, y=25/480, to_x=150/640, to_y=43/480, match=pattern))

    def _has_ticket(self):
        return bool(self.ocr(x=.75, y=.10, to_x=.999, to_y=.50,
                             match=re.compile(r"白虎(?:堂)?任务|为帮派赚够")))

    def _ticket_received(self):
        return self._has_ticket() or self._unique(
            re.compile(r"给你银票"), x=.05, y=.45, to_x=.95, to_y=.94
        ) is not None

    def _dialog(self, text):
        vision = getattr(self, "npc_vision", None)
        if vision is not None:
            option = text if isinstance(text, str) else text.pattern.strip("^$")
            return vision.dialog_box(self.frame, option)
        if isinstance(text, str):
            text = re.compile(re.escape(text))
        return self._unique(text, x=.05, y=.45, to_x=.95, to_y=.94)

    def _wait(self, condition, reason, timeout=8):
        result = self.wait_until(condition, time_out=timeout, settle_time=0)
        if not result:
            raise RuntimeError(reason)
        return result

    def _click_once(self, box, label):
        if not self.click_box(box, after_sleep=0):
            raise RuntimeError(f"{label}未执行，停止以免重复提交")

    def run(self):
        self.next_frame()
        if self._has_ticket():
            return True
        current = self._start_map()
        if current is None:
            raise RuntimeError("请确保长安帮派主管名称可见，或站在帮派车夫、金库白虎堂总管附近")

        self._go_to_vault(current)
        return self._receive_ticket()

    def _go_to_vault(self, current):
        for target, edge in plan_route(current, "金库"):
            if edge["from"] == "changan.guild_manager":
                self._enter_guild(edge["option_text"])
            elif edge["from"] == "guild.driver":
                self._enter_vault(edge["option_text"])
            else:
                raise RuntimeError(f"未支持的领票路段：{current} → {target}")
            self._wait(lambda: self._scene(target), f"未确认进入{target}")


    def _enter_guild(self, option):
        manager = self._npc(WORLD.points["changan.guild_manager"]["name"])
        if manager is None:
            raise RuntimeError("帮派主管识别不唯一")
        self._click_once(manager, "帮派主管")
        self._click_once(self._wait(lambda: self._dialog(option), "未确认回帮派选项"),
                         "我要回自己帮派")

    def _enter_vault(self, option):
        self._click_once(self._wait(lambda: self._driver(),
                                    "未唯一识别帮派车夫"), "帮派车夫")
        self._click_once(self._wait(lambda: self._dialog(re.compile(f"^{re.escape(option)}$")), "未确认金库选项"), "金库")

    def _merchant_menu(self):
        # 两种身份都有领票选项，必须同时核对商人身份。
        receive = self._dialog("给我些任务")
        if receive is None:
            return None
        apply = self._dialog(re.compile(r"^申请成为商人$"))
        merchant = self._dialog("我暂时不想做商人")
        if (apply is None) == (merchant is None):
            return None
        return apply, receive

    def _receive_ticket(self):
        self._click_once(self._wait(lambda: self._npc(WORLD.points["vault.manager"]["name"]), "未唯一识别白虎堂总管"),
                         "白虎堂总管")
        apply, receive = self._wait(self._merchant_menu, "未确认领票选项和商人身份")
        if apply is not None:
            self._click_once(apply, "申请成为商人")
            reopened = False

            def confirmed_menu():
                nonlocal reopened
                menu = self._merchant_menu()
                if menu is not None:
                    return menu[1] if menu[0] is None else None
                if not reopened and self._scene("金库") and not self._dialog("给我些任务"):
                    manager = self._npc(WORLD.points["vault.manager"]["name"])
                    if manager is not None:
                        reopened = True
                        self._click_once(manager, "重新打开白虎堂总管对话")
                return None

            receive = self._wait(confirmed_menu, "未确认成为商人，停止领票，不重复申请")
        if self._has_ticket():
            return True
        self._click_once(receive, "给我些任务")
        self._wait(self._ticket_received,
                   "领票结果未确认。请人工核对银票或商人资格，不重复领取")
        self.log_info("已确认领取白虎任务")
        return True


class VaultNavigation(Task):
    """仅验证过图，抵达金库后停止。"""

    def run(self):
        self.next_frame()
        start = self._start_map()
        if start is None:
            raise RuntimeError("未识别到达点的 NPC，停止导航")
        self._go_to_vault(start)
        self._wait(lambda: self._npc(WORLD.points["vault.manager"]["name"]), "未确认到达白虎堂总管附近")
        return True
