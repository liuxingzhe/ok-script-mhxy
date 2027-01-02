"""复用任务的识别与输入接口。仅在打开 NPC 对话前允许让位。"""
from random import randint
from time import monotonic

import cv2

from mhxy.core.checks import scene_shifted, scene_still, stable
from mhxy.core.device.ch9329 import CH9329Interaction
from mhxy.core.diagnostics import Incident, InteractionTrace, navigation_event, save_npc_review, save_timeout, trace_interaction
from mhxy.core.interaction.click import CLICK, GROUND, behind_tracker, nearby_ground, npc_box, occluded
from mhxy.core.interaction.dialog import dialog_option
from mhxy.core.navigation.world import WORLD, is_merchant
from mhxy.core.recovery import InteractionTimeout, TargetChanged, recover
from mhxy.core.vision.landmarks import terrain_npc_center
from mhxy.core.vision.scene import (
    TerrainOverlay, npc_name_center, portal_glow_matches, portal_side, stalls_visible, terrain_portal,
    tracker_portal,
)
from mhxy.core.vision.window import has_window, tracker_open
from ok.feature.Box import Box


def trace_task(task, pid, name, attempt=0, box=None):
    """将 NPC、尝试序号和目标框关联到本次交互记录。"""
    capture = getattr(getattr(task, "executor", None), "method", None)
    return trace_interaction(capture, pid, name, attempt, box)


class NpcInteraction:
    f9_used = False
    _f9_origin = None, None  # 按键时的坐标和背景，无坐标地图只比较背景

    dialog_ocr = ()

    def _unique(self, text, **roi):
        """只点击唯一识别到的目标。"""
        boxes = self.ocr(match=text, **roi)
        return boxes[0] if len(boxes) == 1 else None

    def _dialog(self, text):
        return dialog_option(self, text)

    def _can_relocate(self, scene):
        """重走或让位前必须仍在原场景，且没有验证提示。"""
        return self.in_map(scene) and not self.npc_vision.captcha(self.frame)

    def _walk_to(self, pid):
        """按地点配置接近 NPC，必要时处理其他玩家遮挡。"""
        scene = WORLD.point_scene[pid]["id"]
        x, y = WORLD.position(pid)
        point = WORLD.points[pid]
        merchant = is_merchant(point)
        position = self.walker.walk(scene, x, y, tolerance=7 if merchant else 3, approach=merchant)
        if position is None:
            return self._target(pid, walking=True)
        if self.f9_used and self._f9_origin[0] != position:
            self.f9_used = False
        self.next_frame()
        if point["type"] != "npc" or not self.in_map(scene):
            return
        box = self._npc(point["yolo_class"])
        if box and not self._overlaps_player(box):
            return
        save_npc_review(pid, self.frame, "坐标到达后未识别或与角色重叠", self.npc_vision)
        self._step_aside()
        self.next_frame()
        if (not self.f9_used and self._can_relocate(scene) and not self._npc(point["yolo_class"])
                and not self.npc_vision.detect(self.frame, windows_only=True)):
            self._hide_players(.4)

    def _hide_players(self, settle=0):
        """发送隐藏玩家快捷键并标记本次操作。"""
        self.executor.interaction.press_f9()
        navigation_event("隐藏玩家")
        self.f9_used = True
        self._f9_origin = self.npc_vision.read_position(self.frame), self.frame
        if settle:
            self.sleep(settle)

    def _overlaps_player(self, box):
        """根据目标框与画面中央角色的相对位置估计是否重叠。"""
        h, w = self.frame.shape[:2]
        x, y = box.center()
        return abs(x-w//2) <= 24 and h//2-80 <= y <= h//2

    def _step_aside(self, side=None):
        """以角色脚下为中心向侧面走一步，即使 NPC 被完全遮住也可让位。"""
        h, w = self.frame.shape[:2]
        return self._walk_beside(Box(w//2-24, h//2-80, 48, 80), side)

    def _walk_beside(self, box, side=None):
        """选择目标侧面的地面落点，让角色与 NPC 错开。"""
        before = self.frame
        point = None
        for attempt in range(2):
            hits = self.npc_vision.detect(self.frame)
            if has_window(hits) or self.npc_vision.captcha(self.frame):
                return False
            point = nearby_ground(self.frame, box, hits, point, side)
            if not point:
                return False
            try:
                self._click_once(point, "走到 NPC 旁", after_sleep=1.6)
                self.f9_used = False
                return True
            except TargetChanged as error:
                self.next_frame()
                scene = self.npc_vision.read_scene(before)
                if attempt or not scene or not self.in_map(scene) or not scene_still(before, self.frame):
                    save_timeout(self.frame, f"让位失败 {point}，{error}", self.npc_vision)
                    raise

    def _prepare_retry(self, pid, box, *, hide=False):
        """重新观察现场，按遮挡或重叠情况准备下一次交互。"""
        scene = WORLD.point_scene[pid]["id"]
        point = WORLD.points[pid]
        if not self._can_relocate(scene):
            return False
        merchant = is_merchant(point)
        if hide or merchant:
            hits = self.npc_vision.detect(self.frame)
            if has_window(hits):
                return False
        if hide:
            if not self.f9_used:
                self._hide_players(.4)
            return True
        if merchant:
            if not any(h["name"] == point["yolo_class"] for h in hits) and isinstance(
                    self.executor.interaction, CH9329Interaction):
                # 先移开光标，排除悬浮气泡。
                capture = self.executor.method
                left, top = capture.origin
                # 误点地面后商人可能已经移到画面中央，不再按旧框向中央偏移。
                cx = self.frame.shape[1] // 2
                side = 1 if box.center()[0] < cx else -1
                capture.bot.hardware.move_verified(left+cx+side*randint(106, 132), top+145, tolerance=6)
                self.next_frame()
            before = self.frame
            self.sleep(.45)
            self.next_frame()
            if not self._can_relocate(scene):
                return False
            hits = self.npc_vision.detect(self.frame)
            if has_window(hits):
                return False
            merchants = [h for h in hits if h["name"] == point["yolo_class"]]
            if len(merchants) > 1:
                return False
            # 已经错开就直接重新瞄准。目标消失或仍与角色重叠时才走一步。
            if merchants:
                l, t, r, b = merchants[0]["xyxy"]
                h, w = self.frame.shape[:2]
                if not (l <= w//2 <= r and t <= h//2 and b >= h//2-80):
                    return True
            if scene_still(before, self.frame):
                self._step_aside()
                self.next_frame()
            return True
        current = self._npc(point["yolo_class"])
        if not current:
            # 误点地面后视角可能仍在移动。只重新找人，不能在已打开的窗口上重试。
            return not any(
                h["name"].endswith("窗口") or h["name"] == point["yolo_class"]
                for h in self.npc_vision.detect(self.frame))
        if max(abs(a-b) for a, b in zip(current.center(), box.center())) > 5:
            # 误点地面后视角已变化，下一轮重新稳定定位，不再点地面。
            return True
        return self._walk_beside(current)

    def select(self, box, label, confirm, reason, timeout=8):
        """只提交一次，返回后续画面确认的结果。"""
        with trace_task(self, "dialog", label, box=box):
            self._click_once(box, label)
            return self._wait(confirm, reason, timeout=timeout)

    def interact(self, pid, option, reason, *, located=None):
        """只重试打开对话。选项、交易和传送由调用方单次提交。"""
        self.navigation_target = pid
        rule = WORLD.interactions[pid]
        point = WORLD.points[pid]
        merchant = is_merchant(point)
        attempts = min(rule["attempts"], 3)
        last_box = None

        def open_dialog(attempt):
            nonlocal last_box
            if not merchant:
                last_box = None
            with trace_task(self, pid, point["name"], attempt) as trace:
                if attempt and (merchant or attempt > 1):
                    box = self._target(pid, retry=True)
                else:
                    box = located if not attempt and located is not None else self._target(
                        pid, walking=bool(attempt and WORLD.navigation(pid) != "visible"))
                last_box = box
                self.click_target(pid, box, retry=attempt, trace=trace)
                return self._wait(option, reason, timeout=rule["timeout"])

        def verify(attempt, error):
            if last_box is None:
                raise error
            self.next_frame()
            return option() or None

        def prepare(attempt, error):
            if isinstance(error, InteractionTimeout):
                return bool(self._prepare_retry(pid, last_box, hide=attempt > 0))

        try:
            result = recover(f"对话 {pid}", open_dialog, attempts=attempts, verify=verify,
                             prepare=prepare, errors=(InteractionTimeout, TargetChanged))
        except (InteractionTimeout, TargetChanged):
            navigation_event("对话失败", pid)
            raise
        navigation_event("对话成功", pid)
        return result

    def _wait(self, condition, reason, timeout=8):
        """在限定秒数内等待识别结果，超时保留失败原因。"""
        result = self.wait_until(condition, time_out=timeout, settle_time=0)
        if not result:
            capture = getattr(getattr(self, "executor", None), "method", None)
            hardware = getattr(getattr(capture, "bot", None), "hardware", None)
            error = InteractionTimeout(reason)
            if not isinstance(getattr(hardware, "trace", None), InteractionTrace):
                error.evidence = save_timeout(getattr(capture, "decision_frame", None), reason,
                                              getattr(self, "npc_vision", None))
            raise error
        return result

    def click_target(self, pid, box=None, *, retry=0, trace=None):
        """场景目标共用定位、遮挡恢复、落点和点击记录。已定位时复用检测框。"""
        point = WORLD.points[pid]
        if box is None:
            box = self._target(pid)
        if trace:
            trace.target(box, self.executor.method)
        frame = getattr(self, "frame", None) if isinstance(box, Box) else None
        target = npc_box(box, point, retry=retry, frame=frame)
        self._click_once(target, point["name"])
        navigation_event("点击目标", pid, visible=True)

    def _click_once(self, target, label, *, key="left", after_sleep=0):
        """坐标走框架，HDMI 目标框额外保留可点击范围。"""
        if isinstance(target, (tuple, list)) and len(target) == 2:
            sent = self.click(*target, key=key, name=label, after_sleep=after_sleep)
        elif isinstance(target, Box) and isinstance(self.executor.interaction, CH9329Interaction):
            self.executor.interaction.click(*target.center(), option_box=target, key=key)
            self.executor.reset_scene()
            if after_sleep:
                self.sleep(after_sleep)
            return True
        elif key == "left":
            sent = self.click_box(target, after_sleep=after_sleep)
        else:
            raise ValueError("右键操作需要明确的坐标")
        if not sent:
            raise RuntimeError(f"{label}未执行，停止以免重复提交")
        return True

    def _npc(self, text, yolo_class=None):
        """双机模式用唯一 YOLO 框定位；通用类别额外核对 NPC 名字。"""
        vision = getattr(self, "npc_vision", None)
        if vision is None:
            return self._unique(text)
        frame = self.frame
        hits = vision.detect(frame)
        if has_window(hits):
            return None
        matches = [hit for hit in hits if hit["name"] == (yolo_class or text)]
        if len(matches) != 1:
            return None
        hit = matches[0]
        x1, y1, x2, y2 = hit["xyxy"]
        height, width = frame.shape[:2]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            return None
        if yolo_class == "merchant" and isinstance(text, str):
            # 只读同帧脚下的单行名字，避免把左右玩家的称号合并进来。
            cx = (x1+x2)//2
            name = frame[max(0, y2-5):y2+28, max(0, cx-49):cx+43]
            if name.shape[0] < 16 or name.shape[1] < 64:
                return None
            result = vision.reader(cv2.resize(name, None, fx=3, fy=3), use_det=False, use_cls=False)
            if not result.txts or len(result.txts) != 1 or result.scores[0] < .85 or result.txts[0].strip() != text:
                return None
        elif yolo_class:
            margin = y2 - y1
            label = self._unique(text, x=max(0, x1-80)/width, to_x=min(width, x2+80)/width,
                                 y=max(0, y1-margin)/height, to_y=min(height, y2+margin)/height)
            if label is None:
                return None
            _, ly = label.center()
            if not (label.x < x2 and x1 < label.x + label.width
                    and y1 - (y2 - y1) <= ly <= y2 + (y2 - y1)):
                return None
        return Box(x1, y1, x2 - x1, y2 - y1, name=hit["name"], confidence=hit["confidence"])

    def _named_npc(self, point):
        """人物漏检时从唯一黄色全名推算上方躯干，仍由对话内容确认交互。"""
        if self.npc_vision is None or self.npc_vision.detect(self.frame, windows_only=True):
            return None
        center = npc_name_center(self.frame, point["name"], self.npc_vision, wide=point["yolo_class"] == "station")
        if center:
            x, y = center
            return Box(x-18, y-108, 36, 76, name=point["name"])

    def _portal_center(self, point):
        """用地形锚点反推光圈，保留当前帧的监控标记。"""
        if not point.get("terrain"):
            return None
        matches = []
        center = terrain_portal(self.frame, point["terrain"], matches)
        capture = getattr(getattr(self, "executor", None), "method", None)
        if getattr(capture, "frame_stamp", None) is not None:
            capture.terrain_overlay = TerrainOverlay(
                capture.origin, capture.frame_stamp, capture.frame_id, point["name"], tuple(matches), center)
        return center

    def _approach_partial(self, box):
        """导航到附近地标后只露出目标头部，向它走一小步。"""
        h, w = self.frame.shape[:2]
        x, y = box.center()
        sx, sy = GROUND["step_ratio"]
        gw, gh = GROUND["step_size"]
        gx = w//2 + int((x-w//2)*sx)
        gy = h//2 + int((y-h//2)*sy)
        ground = Box(gx-gw//2, gy-gh//2, gw, gh, name="车夫上方空地")
        self._click_once(ground, ground.name)
        self.f9_used = False
        self.sleep(1.5)

    def _at_landmark(self, pid):
        return self.npc_vision is not None and self.npc_vision.locate(self.frame, (pid,)) == pid

    def _target(self, pid, *, portal_destination=None, retry=False, probe=False, walking=False, nearby=False):
        """按地点 ID 定位可交互目标，传送入口可额外指定目的地。"""
        scene = WORLD.point_scene[pid]["id"]
        point = WORLD.points[pid]
        previous = None
        merchant = is_merchant(point)
        arrived = stable(lambda: self.in_map(portal_destination))
        source_name = WORLD.point_scene[pid]["name"]
        other_scene = stable(lambda: self.npc_vision.read_scene(self.frame))
        if walking and not retry and not portal_destination:
            self.f9_used = False
        can_step = not nearby and not retry and not probe and not self.f9_used
        hid_stalls = False
        obstruction = Incident(f"遮挡 {pid}")
        stopped = None

        def on_miss(now, far):
            nonlocal stopped, can_step
            if probe or far:
                stopped = None
                return
            # 路上看不到目标很正常。停稳让位后仍未找到，才使用本次 F9。
            if not self.f9_used and not can_step:
                if not self.npc_vision.captcha(self.frame) and not has_window(self.npc_vision.detect(self.frame, windows_only=True)):
                    self._hide_players(.25)
                    stopped = None
                return
            infer = self.f9_used and not retry and point["type"] == "npc"
            if not can_step and not (walking or portal_destination or infer):
                return

            # 移动中继续观察，不提前消耗到达后的遮挡处理。
            stamp = now if now is not None else monotonic()
            if stopped is None:
                stopped = stamp, self.frame
            elif stamp - stopped[0] >= (1.2 if can_step or infer else 2.5):
                if self.npc_vision.captcha(self.frame):
                    stopped = None
                    return
                # 地图导航可能让自己压住 NPC。先让位，下一帧仍被挡才按 F9。
                if walking and can_step and self._at_landmark(pid):
                    if scene_still(stopped[1], self.frame) or (
                            not scene_shifted(stopped[1], self.frame)
                            and self.npc_vision.locate(stopped[1], (pid,)) == pid):
                        save_npc_review(pid, self.frame, "导航到达目标地形，侧移前未找到目标", self.npc_vision)
                        can_step = False
                        self._step_aside()
                    stopped = None
                    return
                if not walking and not self.f9_used and self._at_landmark(pid):
                    save_npc_review(pid, self.frame, "地形已确认，隐藏玩家前未找到目标", self.npc_vision)
                    self._hide_players(.4)
                    stopped = None
                    return
                if scene_still(stopped[1], self.frame):
                    save_npc_review(pid, self.frame, "停稳后未确认目标", self.npc_vision)
                    if point["type"] == "npc" and not retry:
                        if named := self._named_npc(point):
                            return named
                        if infer and (center := terrain_npc_center(self.frame, pid, self.npc_vision)):
                            x, y = center
                            body = Box(x-10, y-16, 20, 32, name="地形推算躯干")
                            if not (can_step and self._overlaps_player(body)) and not occluded(self.frame, body, False):
                                save_npc_review(pid, self.frame, "地形与背景特征推算躯干", self.npc_vision)
                                return body
                    if not can_step:
                        raise InteractionTimeout(f"停步后未找到{point['name']}")
                    can_step = False
                    obstruction.failure(InteractionTimeout(f"停稳后未识别{point['name']}，准备错位"))
                    self._step_aside(portal_side(self.frame) if portal_destination else None)
                elif not self.f9_used:
                    # 人群挡住地形时，画面基本没变可按 F9，但不能据此点地面。
                    before = stopped[1][92:308, 72:456]
                    after = self.frame[92:308, 72:456]
                    if cv2.absdiff(before, after).mean() < 8:
                        self._hide_players(.4)
                stopped = None

        def stationary(box, position, now):
            """普通目标对比相邻帧。寻路途中还要确认人物坐标或场景已停稳。"""
            nonlocal previous, can_step
            x, y = box.center()
            if previous:
                px, py, pos, since, frame = previous
                drift = max(abs(px-x), abs(py-y))
                if walking and merchant and can_step and 5 <= drift <= 64:
                    # 商人正向角色靠近时，提前点靠自己一侧的空地，旧框不能用于对话。
                    h, w = self.frame.shape[:2]
                    cx, cy = w//2, h//2-40
                    distance = max(abs(x-cx), abs(y-cy))
                    if (24 < distance <= 96 and distance+5 <= max(abs(px-cx), abs(py-cy))
                            and self._walk_beside(box, -1 if x > cx else 1)):
                        can_step = False
                        previous = None
                        return False
                if not walking and not merchant and drift <= 4 and not (position and pos and position != pos):
                    return True
                if not walking and merchant and position and position == pos and drift <= 5:
                    return True
                if (merchant or walking) and drift <= 2 and not (position and pos and position != pos):
                    if now - since < .45:
                        return False
                    if not walking or (position and pos) or scene_still(frame, self.frame):
                        return True
            previous = (x, y, position, now, self.frame if walking else None)
            return False

        def detect():
            nonlocal previous, can_step, stopped, hid_stalls
            now = monotonic() if merchant or walking else None
            if portal_destination and arrived():
                return True
            if not self.in_map(scene):
                if portal_destination and not probe:
                    actual = other_scene()
                    if actual and actual not in (portal_destination, source_name):
                        raise InteractionTimeout(f"过图后位于{actual}，预期{portal_destination}")
                stopped = None
                previous = None
                return None
            position = self.npc_vision.read_position(self.frame) if merchant or portal_destination else None
            center = self._portal_center(point) if portal_destination else None
            if center:
                if has_window(self.npc_vision.detect(self.frame, windows_only=True)):
                    previous = None
                    return None
                x, y = center
                box = Box(x-46, y-18, 92, 36, name="portal")
            else:
                box = self._npc(point["yolo_class"])
            far = False
            if walking and position and position[0] == source_name and not point.get("walk_label"):
                x, y = WORLD.position(pid)
                if max(abs(position[1]-x), abs(position[2]-y)) > 7:
                    far = True
                    box = None
            if isinstance(box, Box) and not probe:
                if occluded(self.frame, box, portal_destination):
                    box = None
            if not far and not probe:
                navigation_event("目标检测", pid, visible=box is not None)
            if box is None and not probe and self.f9_used:
                origin, before = self._f9_origin
                if (position and origin and position != origin) or (before is not None and
                        not (position and origin) and scene_shifted(before, self.frame)):
                    self.f9_used = False
                    previous = stopped = None
                    return None
            if nearby and box is None and not probe and not self.f9_used:
                if not self.npc_vision.captcha(self.frame) and not self.npc_vision.detect(self.frame, windows_only=True):
                    save_npc_review(pid, self.frame, "地形已确认，隐藏玩家前未找到目标", self.npc_vision)
                    self._hide_players(.4)
                previous = stopped = None
                return None
            if (not hid_stalls and not probe and (box is None or portal_destination)
                    and stalls_visible(self.frame) and not self.npc_vision.captcha(self.frame)):
                if not far and box is None and (nearby or not walking or stopped):
                    save_npc_review(pid, self.frame, "隐藏摊位前未找到目标", self.npc_vision)
                self.executor.interaction.press_alt_h()
                navigation_event("隐藏摊位", pid)
                previous = stopped = None
                hid_stalls = True
                self.sleep(.4)
                return None
            if portal_destination and box is None and not probe:
                arc = tracker_portal(self.frame, CLICK["tracker"])
                if arc and not any(h["name"].endswith("窗口") or h["name"] == point["yolo_class"]
                                   for h in self.npc_vision.detect(self.frame)):
                    box = Box(*arc, name="portal")
            if box is not None and portal_destination:
                if (not probe and not self.f9_used and
                        (hid_stalls or (behind_tracker(box) and tracker_open(self.frame) is not False))):
                    self._hide_players(.4)
                    previous = stopped = None
                    return None
                # 地图边缘的出口不会居中，直接核对检测框附近的蓝光。
                h, w = self.frame.shape[:2]
                x, y = box.center()
                if not center and (abs(x-w//2) > w//5 or abs(y-h//2) > h//4) and not (
                    portal_glow_matches(self.frame, self.frame, x, y)
                ):
                    box = None
            if box is None:
                previous = None
                return on_miss(now, far)
            stopped = None
            if not stationary(box, position, now):
                return None
            if walking and can_step:
                if point.get("walk_label") and box.center()[1] < self.frame.shape[0]//6 and box.height < 40:
                    can_step = False
                    self._approach_partial(box)
                    previous = None
                    return None
                if self._overlaps_player(box):
                    can_step = False
                    if self._step_aside():
                        previous = None
                        return None
            return box

        if probe:
            return self.wait_until(detect, time_out=5, settle_time=0)
        if merchant and not walking:
            timeout = 2 if retry else 4
        else:
            timeout = 3 if retry else (90 if portal_destination or walking else 16)
        try:
            result = self._wait(detect, f"未稳定识别 {point['name']}", timeout=timeout)
        except Exception as error:
            if isinstance(error, InteractionTimeout) and stopped is not None:
                save_npc_review(pid, self.frame, "定位超时", self.npc_vision)
            if obstruction.uid:
                obstruction.failure(error)
                obstruction.finish("局部未恢复", error)
            raise
        obstruction.finish("重试成功")
        return result
