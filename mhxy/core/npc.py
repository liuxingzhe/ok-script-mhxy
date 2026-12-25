"""复用任务的识别与输入接口。仅在打开 NPC 对话前允许让位。"""
from ok.feature.Box import Box

from mhxy.core.world_map import WORLD


class InteractionTimeout(RuntimeError):
    pass


class NpcInteraction:
    f9_used = False

    def _walk_to(self, pid):
        self.walker.walk(pid.split(".")[0], *WORLD.position(pid))
        self.next_frame()

    def _step_aside(self, pid):
        point = WORLD.points[pid]
        if not getattr(self, "walker", None) or point["position_status"] != "verified":
            return False
        data = WORLD.scene(pid.split(".")[0])
        if not data["supports_tab_map"] or data["id"] != "changan":
            return False
        scene = data["name"]
        x, y = WORLD.position(pid)
        for _ in range(2):
            self.next_frame()
            frame = self.frame
            if self.npc_vision.read_position(frame) != (scene, x, y):
                return False
            hits = self.npc_vision.detect(frame)
            if any(h["name"].endswith("窗口") for h in hits) or self.npc_vision.blocked(frame):
                return False
            if sum(h["name"] == point["yolo_class"] for h in hits) > 1:
                return False
        self.walker.walk(scene, x, y-5, tolerance=1)
        self.next_frame()
        return True

    def select(self, box, label, confirm, reason, timeout=8):
        """只提交一次，返回后续画面确认的结果。"""
        self._click_once(box, label)
        return self._wait(confirm, reason, timeout=timeout)

    def interact(self, pid, option, reason):
        """只重试打开对话。选项、交易和传送由调用方单次提交。"""
        if self.npc_vision is None:
            name = WORLD.points[pid]["name"]
            if pid == "guild.driver":
                box = self._wait(self._driver, "未唯一识别帮派车夫")
            elif pid == "changan.guild_manager":
                box = self._npc(name)
                if box is None:
                    raise RuntimeError(f"{name}识别不唯一")
            else:
                box = self._wait(lambda: self._npc(name), f"未唯一识别{name}")
            self._click_once(box, name)
            return self._wait(option, reason)
        for attempt in range(2):
            try:
                self._click_once(self._target(pid), WORLD.points[pid]["name"])
                return self._wait(option, reason)
            except InteractionTimeout:
                if attempt or not self._step_aside(pid):
                    raise

    def _wait(self, condition, reason, timeout=8):
        result = self.wait_until(condition, time_out=timeout, settle_time=0)
        if not result:
            raise InteractionTimeout(reason)
        return result

    def _click_once(self, box, label):
        if not self.click_box(box, after_sleep=0):
            raise RuntimeError(f"{label}未执行，停止以免重复提交")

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

    def _target(self, pid):
        scene = pid.split(".")[0]
        point = WORLD.points[pid]
        previous = None
        misses = 0

        def detect():
            nonlocal previous, misses
            if not self._scene(scene):
                previous = None
                return None
            box = self._npc(point["yolo_class"])
            if box is None:
                previous = None
                misses += 1
                if misses == 3 and not self.f9_used and point["type"] == "npc":
                    self.f9_used = True
                    self.executor.interaction.press_f9()
                return None
            x, y = box.center()
            last = previous
            previous = (x, y)
            if last and max(abs(last[0]-x), abs(last[1]-y)) <= 4:
                return box
            return None

        return self._wait(detect, f"未稳定识别 {point['name']}", timeout=16)
