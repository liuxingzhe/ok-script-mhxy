"""单次领票：从长安帮派主管附近出发，不参与交易。"""
import re

from ok.feature.Box import Box
from ok.task.task import BaseTask


class Task(BaseTask):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "跑商：长安领票"
        self.description = "从长安帮派主管附近出发，经帮派车夫进入金库领票。"
        self.add_first_run_alert("此任务卡使用本机游戏窗口。双机请先用 HDMI 预览，不要从这张卡操作被控机。")
        self.npc_vision = None  # 双机模式才使用旧项目的 YOLO。

    def reset_to_start(self):
        """不盲目关窗或走位；起点由用户准备，再由画面验证。"""
        pass

    def verify_start_state(self):
        return self._scene("长安城") and self._npc("帮派主管") is not None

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

    def _scene(self, *names):
        pattern = re.compile(r"^(?:" + "|".join(re.escape(name) for name in names) + r")(?:$|[\[(（【\s\d])")
        return bool(self.ocr(x=10/640, y=25/480, to_x=150/640, to_y=43/480, match=pattern))

    def _has_ticket(self):
        return bool(self.ocr(x=.75, y=.10, to_x=.999, to_y=.50,
                             match=["白虎任务", "白虎堂任务", "为帮派赚够"]))

    def _dialog(self, text):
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
        if not self.verify_start_state():
            raise RuntimeError("请先到长安帮派主管附近，确保主管名称可见")
        manager = self._npc("帮派主管")
        if manager is None:
            raise RuntimeError("帮派主管识别不唯一")
        self._click_once(manager, "帮派主管")
        self._click_once(self._wait(lambda: self._dialog("我要回自己帮派"), "未确认回帮派选项"),
                         "我要回自己帮派")
        self._wait(lambda: self._scene("帮派"), "未确认进入帮派")
        self._click_once(self._wait(lambda: self._npc(re.compile(r"^(帮派)?车夫$"), "商人"),
                                    "未唯一识别帮派车夫"), "帮派车夫")
        self._click_once(self._wait(lambda: self._dialog(re.compile(r"^金库$")), "未确认金库选项"), "金库")
        self._wait(lambda: self._scene("金库", "无名城"), "未确认进入金库")
        self._click_once(self._wait(lambda: self._npc("白虎堂总管"), "未唯一识别白虎堂总管"),
                         "白虎堂总管")
        self._click_once(self._wait(lambda: self._dialog("给我些任务"), "未确认领票选项"), "给我些任务")
        self._wait(lambda: self._has_ticket() or self._dialog("给你银票"),
                   "领票结果未确认。请人工核对银票或商人资格，不重复领取")
        self.log_info("已确认领取白虎任务")
        return True
