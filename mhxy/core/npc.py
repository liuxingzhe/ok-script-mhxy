"""复用任务的识别与输入接口。仅在打开 NPC 对话前允许让位。"""
from random import choice, randint
from time import monotonic

import cv2
from ok.feature.Box import Box

from mhxy.core.world_map import WORLD, is_merchant
from mhxy.core.click import CLICK, GROUND, box_bounds
from mhxy.core.vision import diyu_entrance_visible, portal_glow_matches, portal_side, stalls_visible
from mhxy.core.ch9329 import CH9329Interaction
from mhxy.core.diagnostics import InteractionTrace, save_timeout, trace_interaction
from mhxy.core.checks import scene_still, stable
from mhxy.core.mouse import MerchantMoved, TargetChanged


def trace_task(task, pid, name, attempt=0, box=None):
    capture = getattr(getattr(task, "executor", None), "method", None)
    return trace_interaction(capture, pid, name, attempt, box)


class InteractionTimeout(RuntimeError):
    pass


def npc_box(box, point, retry=False):
    if not isinstance(box, Box):
        return box
    key = "portal_click_ratio" if point["type"] == "portal" or box.name == "传送点" else "npc_click_ratio"
    box.click_ratio = point.get("npc_click_ratio", WORLD.click[key])
    if is_merchant(point):
        if box.width < 10 or box.height < 20:
            raise RuntimeError("商人检测框过小，取消点击")
        l, t, r, b = box_bounds(box)
        w, h = r-l+1, b-t+1
        if retry:
            max_w, max_h = WORLD.click["merchant_retry_size"]
            w, h = min(w, max_w), min(h, max_h)
        x, y = (l+r+1)//2, (t+b+1)//2
        box = Box(x-w//2, y-h//2, w, h, name="商人躯干")
        box.click_ratio = (0, 0, 1, 1)
    if key == "portal_click_ratio":
        # 任务追踪栏不随 F9 消失，保留较大的可点击矩形。
        l, t, r, b = box_bounds(box)
        x, y = CLICK["tracker"]
        if r >= x and b >= y:
            if (x-l)*(b-t+1) >= (y-t)*(r-l+1):
                r = x-1
            else:
                b = y-1
            if r-l < 3 or b-t < 3:
                raise TargetChanged("任务追踪栏遮住传送点")
            box = Box(l, t, r-l+1, b-t+1, name="传送点")
            box.click_ratio = (0, 0, 1, 1)
        box.portal = True
    box.check_terrain = True
    return box


def nearby_ground(frame, box, hits, avoid=None, side=None):
    """在 NPC 脚边两侧采样，避开界面、检测框和纹理复杂的区域。"""
    height, width = frame.shape[:2]
    cx, foot = box.center()[0], box.y + box.height
    radius = max(box.width, box.height // 2)
    low, high = [round(radius*n) for n in GROUND["side"]]
    vertical = round(radius*GROUND["vertical"])
    l, t, r, b = GROUND["screen_ratio"]
    for _ in range(32):
        x = cx + (side or choice((-1, 1))) * randint(low, high)
        y = foot + randint(-vertical, vertical)
        if avoid and abs(x-avoid[0]) < 24 and abs(y-avoid[1]) < 24:
            continue
        if not (width*l < x < width*r and height*t < y < height*b):
            continue
        if any(l-10 <= x <= r+10 and t-10 <= y <= b+20 for l, t, r, b in (h["xyxy"] for h in hits)):
            continue
        patch = cv2.cvtColor(frame[y-9:y+10, x-9:x+10], cv2.COLOR_BGR2GRAY)
        if patch.mean() > 25 and patch.std() < 16:
            return x, y


class NpcInteraction:
    f9_used = False

    def _walk_to(self, pid):
        scene = pid.split(".")[0]
        x, y = WORLD.position(pid)
        point = WORLD.points[pid]
        position = self.walker.walk(scene, x, y, tolerance=7 if "trade" in point["uses"] else 3)
        if position is None:
            return self._target(pid, walking=True)
        self.f9_used = False
        self.next_frame()
        if point["type"] != "npc" or not self.in_map(scene):
            return
        box = self._npc(point["yolo_class"])
        if box and not self._overlaps_player(box):
            return
        self._step_aside()
        self.next_frame()
        if self.in_map(scene) and not self._npc(point["yolo_class"]) and not self.npc_vision.blocked(self.frame):
            self._hide_players()

    def _hide_players(self):
        self.executor.interaction.press_f9()
        self.f9_used = True

    def _overlaps_player(self, box):
        h, w = self.frame.shape[:2]
        x, y = box.center()
        return abs(x-w//2) <= 24 and h//2-80 <= y <= h//2

    def _step_aside(self, side=None):
        """以角色脚下为中心向侧面走一步，即使 NPC 被完全遮住也可让位。"""
        h, w = self.frame.shape[:2]
        return self._walk_beside(Box(w//2-24, h//2-80, 48, 80), side)

    def _walk_beside(self, box, side=None):
        before = self.frame
        point = None
        for attempt in range(2):
            hits = self.npc_vision.detect(self.frame)
            if any(h["name"].endswith("窗口") for h in hits) or self.npc_vision.blocked(self.frame):
                return False
            point = nearby_ground(self.frame, box, hits, point, side)
            if not point:
                return False
            try:
                return bool(self.click(*point, name="走到 NPC 旁", after_sleep=1.6))
            except TargetChanged as error:
                self.next_frame()
                scene = self.npc_vision.read_scene(before)
                if attempt or not scene or not self.in_map(scene) or not scene_still(before, self.frame):
                    save_timeout(self.frame, f"让位失败 {point}，{error}", self.npc_vision)
                    raise

    def _prepare_retry(self, pid, box):
        if not self.in_map(pid.split(".")[0]) or self.npc_vision.blocked(self.frame):
            return False
        point = WORLD.points[pid]
        if is_merchant(point):
            hits = self.npc_vision.detect(self.frame)
            if any(h["name"].endswith("窗口") for h in hits):
                return False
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
            if not self.in_map(pid.split(".")[0]) or self.npc_vision.blocked(self.frame):
                return False
            hits = self.npc_vision.detect(self.frame)
            if any(h["name"].endswith("窗口") for h in hits):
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
        rule = WORLD.interactions[pid]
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
            self.click_target(pid, box)
            return self._wait(option, reason, timeout=rule["timeout"])
        point = WORLD.points[pid]
        merchant = is_merchant(point)
        attempts = rule["attempts"]
        last_box = None
        for attempt in range(attempts):
            box = None
            try:
                with trace_task(self, pid, point["name"], attempt) as trace:
                    if merchant and attempt:
                        box = self._target(pid, retry=True)
                    else:
                        box = located if not attempt and located is not None else self._target(
                            pid, walking=bool(attempt and WORLD.navigation(pid) != "visible"))
                    last_box = box
                    self.click_target(pid, box, retry=attempt, trace=trace)
                    return self._wait(option, reason, timeout=rule["timeout"])
            except (InteractionTimeout, TargetChanged) as error:
                if last_box is None or (box is None and not merchant):
                    raise
                self.next_frame()
                confirmed = option()
                if confirmed:
                    return confirmed
                if attempt + 1 == attempts:
                    raise
                if isinstance(error, (InteractionTimeout, MerchantMoved)) and not self._prepare_retry(pid, last_box):
                    raise

    def _wait(self, condition, reason, timeout=8):
        result = self.wait_until(condition, time_out=timeout, settle_time=0)
        if not result:
            capture = getattr(getattr(self, "executor", None), "method", None)
            hardware = getattr(getattr(capture, "bot", None), "hardware", None)
            if not isinstance(getattr(hardware, "trace", None), InteractionTrace):
                save_timeout(getattr(capture, "decision_frame", None), reason, getattr(self, "npc_vision", None))
            raise InteractionTimeout(reason)
        return result

    def click_target(self, pid, box=None, *, retry=0, trace=None):
        """场景目标共用定位、遮挡恢复、落点和点击记录。已定位时复用检测框。"""
        point = WORLD.points[pid]
        if box is None:
            box = self._target(pid)
        if trace:
            trace.target(box, self.executor.method)
        self._click_once(npc_box(box, point, retry=retry), point["name"])

    def _click_once(self, box, label):
        interaction = getattr(getattr(self, "executor", None), "interaction", None)
        if isinstance(interaction, CH9329Interaction) and isinstance(box, Box):
            interaction.click(*box.center(), option_box=box)
            self.executor.reset_scene()
        elif not self.click_box(box, after_sleep=0):
            raise RuntimeError(f"{label}未执行，停止以免重复提交")

    def _npc(self, text, yolo_class=None):
        """双机模式用唯一 YOLO 框定位；通用类别额外核对 NPC 名字。"""
        vision = getattr(self, "npc_vision", None)
        if vision is None:
            return self._unique(text)
        frame = self.frame
        hits = vision.detect(frame)
        if any(hit["name"].endswith("窗口") for hit in hits):
            return None
        matches = [hit for hit in hits if hit["name"] == (yolo_class or text)]
        if len(matches) != 1:
            return None
        hit = matches[0]
        x1, y1, x2, y2 = hit["xyxy"]
        height, width = frame.shape[:2]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            return None
        if yolo_class == "商人" and isinstance(text, str):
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

    def _target(self, pid, *, portal_destination=None, retry=False, probe=False, walking=False):
        scene = pid.split(".")[0]
        point = WORLD.points[pid]
        previous = None
        misses = 0
        merchant = is_merchant(point)
        arrived = stable(lambda: self.in_map(portal_destination))
        source_name = WORLD.scene(scene)["name"]
        other_scene = stable(lambda: self.npc_vision.read_scene(self.frame))
        if not retry and not portal_destination and (walking or WORLD.navigation(pid) != "coordinate"):
            self.f9_used = False
        can_step = not retry and not probe and not self.f9_used
        hid_stalls = False
        stopped = None

        def detect():
            nonlocal previous, misses, can_step, stopped, hid_stalls
            now = monotonic() if merchant or (walking and can_step) else None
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
            entrance = portal_destination and pid == "guojing.diyu_exit" and diyu_entrance_visible(self.frame)
            # 入口探测需连续两帧。岩壁可见时省去逐帧菜单 OCR，按键前仍由交互层复核。
            if portal_destination and not entrance and self.npc_vision.is_battle_scene(self.frame):
                raise RuntimeError("步行过图遇到战斗")
            position = self.npc_vision.read_position(self.frame) if merchant else None
            # 到点后直接用唯一的 YOLO 框，交易前由对话标题区分商人和货商。
            box = self._npc(point["yolo_class"])
            if walking and position and position[0] == source_name and not point.get("walk_label"):
                x, y = WORLD.position(pid)
                if max(abs(position[1]-x), abs(position[2]-y)) > 7:
                    box = None
            if (not hid_stalls and not probe and (box is None or portal_destination)
                    and stalls_visible(self.frame) and not self.npc_vision.blocked(self.frame)):
                self.executor.interaction.press_alt_h()
                previous = stopped = None
                hid_stalls = True
                self.sleep(.4)
                return None
            if box is not None and portal_destination:
                # 地图边缘的出口不会居中，直接核对检测框附近的蓝光。
                h, w = self.frame.shape[:2]
                x, y = box.center()
                tx, ty = CLICK["tracker"]
                if (not probe and not self.f9_used and
                        (hid_stalls or (box.x+box.width > tx and box.y+box.height > ty))):
                    self._hide_players()
                    previous = stopped = None
                    self.sleep(.4)
                    return None
                if (abs(x-w//2) > w//5 or abs(y-h//2) > h//4) and not (
                    portal_glow_matches(self.frame, self.frame, x, y)
                ):
                    box = None
            if box is None:
                previous = None
                misses += 1
                if probe:
                    return None
                if not can_step and not self.f9_used:
                    if misses >= 3 and not self.npc_vision.blocked(self.frame):
                        self._hide_players()
                    return None
                if not can_step and not (walking or portal_destination):
                    return None

                # 所有场景目标共用一个观察周期。移动中只隐藏玩家，停稳才让位。
                stamp = now if now is not None else monotonic()
                if stopped is None:
                    stopped = stamp, self.frame
                elif stamp - stopped[0] >= (1.2 if can_step else 2.5):
                    if self.npc_vision.blocked(self.frame):
                        stopped = None
                        return None
                    if scene_still(stopped[1], self.frame):
                        if not can_step:
                            raise InteractionTimeout(f"停步后未找到{point['name']}")
                        can_step = False
                        misses = 0
                        self._step_aside(portal_side(self.frame) if portal_destination else None)
                    elif not self.f9_used:
                        self._hide_players()
                        self.sleep(.4)
                    stopped = None
                return None
            stopped = None
            misses = 0
            x, y = box.center()
            if previous:
                px, py, pos, since, frame = previous
                drift = max(abs(px-x), abs(py-y))
                if not merchant and not (walking and can_step) and drift <= 4:
                    return box
                if merchant and not walking and position and position == pos and drift <= 5:
                    return box
                if (merchant or (walking and can_step)) and drift <= 2 and not (position and pos and position != pos):
                    if now - since < .45:
                        return None
                    if (position and pos) or scene_still(frame, self.frame):
                        h, w = self.frame.shape[:2]
                        if walking and can_step and point.get("walk_label") and y < h//6 and box.height < 40:
                            # 车夫旁边只露出货商头部时，沿上方空地走一步，随后重新定位。
                            can_step = False
                            sx, sy = GROUND["step_ratio"]
                            gw, gh = GROUND["step_size"]
                            gx = w//2 + int((x-w//2)*sx)
                            gy = h//2 + int((y-h//2)*sy)
                            ground = Box(gx-gw//2, gy-gh//2, gw, gh, name="车夫上方空地")
                            self._click_once(ground, ground.name)
                            self.sleep(1.5)
                            previous = None
                            return None
                        if walking and can_step and self._overlaps_player(box):
                            can_step = False
                            if self._step_aside():
                                previous = None
                                return None
                        return box
            previous = (x, y, position, now, self.frame if merchant or can_step else None)
            return None

        if probe:
            return self.wait_until(detect, time_out=5, settle_time=0)
        if merchant and not walking:
            timeout = 2 if retry else 4
        else:
            timeout = 3 if retry else (90 if portal_destination or walking else 16)
        return self._wait(detect, f"未稳定识别 {point['name']}", timeout=timeout)
