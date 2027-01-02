import re
from collections import deque
from time import monotonic

from mhxy.config.ids import 传送点
from mhxy.core.checks import scene_still, stable
from mhxy.core.diagnostics import Incident, navigation_event, save_npc_review
from mhxy.core.interaction.dialog import transfer_option
from mhxy.core.interaction.npc import NpcInteraction, trace_task
from mhxy.core.navigation.world import WORLD, is_merchant
from mhxy.core.recovery import InteractionTimeout, NavigationBlocked, TargetChanged, recover
from mhxy.core.vision.scene import diyu_entrance_visible
from ok.feature.Box import Box


def plan_route(start, target, *, carrying_ticket=False, allowed=None):
    """按最少过图次数返回 (目的地名称, JSON 连接) 列表。"""
    source = WORLD.scene(start)["id"]
    goal = WORLD.scene(target)["id"]
    pending = deque([(source, [])])
    seen = {source}
    while pending:
        scene, path = pending.popleft()
        if scene == goal:
            return path
        for edge in WORLD.outgoing(scene, carrying_ticket):
            if allowed is not None and edge["id"] not in allowed:
                continue
            destination = edge["to_map"]
            if destination not in seen:
                seen.add(destination)
                step = WORLD.maps[destination]["name"], edge
                pending.append((destination, path + [step]))
    raise RuntimeError(f"无可用路线 {start} → {target}")


_MAP_LABEL = re.compile(
    r"^(" + "|".join(re.escape(m["name"]) for m in WORLD.maps.values()) + r")(?:\[\d{1,3}[,，]\d{1,3}\])?$"
)


class Navigator(NpcInteraction):
    npc_vision = None  # 绑定 HDMI 后提供场景和目标识别
    carrying_ticket = False  # 由任务覆盖，决定是否启用持票路线限制
    # 只开放已接入寻路、对话及到达检查的路段。
    routes = {edge["id"] for links in WORLD.links.values() for edge in links if edge.get("enabled") is True}

    def current_map(self):
        """返回当前帧的正式地图名。地图栏不清楚时返回 None。"""
        if self.npc_vision is not None:
            return self.npc_vision.read_scene(self.frame)
        boxes = self.ocr(x=18/640, y=25/480, to_x=137/640, to_y=43/480, match=_MAP_LABEL)
        if len(boxes) == 1 and (match := _MAP_LABEL.fullmatch(boxes[0].name)):
            return match[1]
        return None

    def in_map(self, scene):
        """比较画面地名和目标地图的标准名称。"""
        return self.current_map() == WORLD.scene(scene)["name"]

    def require_map(self):
        """先读取当前地图名，读不到时等待连续两帧一致。"""
        return self.current_map() or self._wait(
            stable(self.current_map), "未确认起点地图，请检查左上角地图名称", timeout=3)

    def nearby_shop(self, shops):
        """只在本图选择身边的店。无人物坐标时用地形或商人名字。"""
        if self.npc_vision is None:
            return None
        self.next_frame()
        scene = WORLD.point_scene[shops[0]]["name"]
        if self.current_map() != scene:
            return None
        pos = self.npc_vision.read_position(self.frame)
        if pos and pos[0] == scene:
            for pid in shops:
                if max(abs(a-b) for a, b in zip(pos[1:], WORLD.position(pid))) <= 10:
                    return pid
        pid = self.npc_vision.locate(self.frame, shops)
        if pid in shops:
            return pid
        return next((p for p in shops if self._npc(WORLD.points[p]["name"], "merchant")), None)

    def _visible_npc(self, pid):
        """同类商人先核对姓名。屏幕边缘的目标也可用，但不能沿用移动前的框。"""
        if self.npc_vision is None or WORLD.points[pid]["type"] != "npc":
            return None
        self.next_frame()
        point = WORLD.points[pid]
        scene = WORLD.point_scene[pid]["id"]
        if not self.in_map(scene):
            return None
        label = point["yolo_class"]
        first = self._npc(point["name"], label) if is_merchant(point) else self._npc(label)
        by_name = not isinstance(first, Box)
        if by_name and not (first := self._named_npc(point)):
            return None
        before = self.frame if by_name else None
        self.sleep(.2)
        self.next_frame()
        if not self.in_map(scene) or (by_name and not scene_still(before, self.frame)):
            return None
        current = self._named_npc(point) if by_name else self._npc(label)
        if current and max(abs(a-b) for a, b in zip(first.center(), current.center())) <= 4:
            if by_name:
                save_npc_review(pid, self.frame, "检测框缺失，姓名复核成功", self.npc_vision)
            return current
        return None

    def _near_portal(self, pid):
        """光圈外观相同，先用地形或人物位置排除其他出口。"""
        scene = WORLD.point_scene[pid]
        self.next_frame()
        if not self.in_map(scene["id"]):
            return False
        if self._portal_center(WORLD.points[pid]) is not None:
            return True
        pos = self.npc_vision.read_position(self.frame) if self.npc_vision else None
        return (isinstance(pos, tuple) and pos[0] == scene["name"]
                and max(abs(a-b) for a, b in zip(pos[1:], WORLD.position(pid))) <= 12)

    def _approach(self, pid):
        """接近目标地点，无法继续寻路时向任务层报告阻塞。"""
        self.navigation_target = pid
        scene = WORLD.point_scene[pid]["id"]
        mode = WORLD.navigation(pid)
        if mode == "visible":
            return self._target(pid)

        def approach(attempt):
            if visible := self._visible_npc(pid):
                return visible
            if (not attempt and self.npc_vision is not None and WORLD.points[pid]["type"] == "npc"
                    and self.in_map(scene) and self._at_landmark(pid)):
                return self._target(pid, nearby=True)
            if attempt == 0 and mode == "coordinate":
                located = self._walk_to(pid)
                return located if located is not None else self._target(pid)
            self.walker.start_walk(scene, *WORLD.position(pid))
            return self._target(pid, walking=True)

        def safe_to_walk(attempt, error):
            self.next_frame()
            return self._can_relocate(scene)

        try:
            return recover(f"寻路 {pid}", approach, prepare=safe_to_walk)
        except InteractionTimeout as error:
            if self.npc_vision.captcha(self.frame):
                raise
            blocked = NavigationBlocked(f"未到达 {pid}：{error}")
            blocked.incident_id = getattr(error, "incident_id", None)
            raise blocked from error

    def goto(self, target, *, start=None):
        """目标可以是地图或地点。无可执行路线时，在移动前停止。"""
        point = WORLD.points.get(target)
        goal = WORLD.point_scene[target]["id"] if point else target
        if point and WORLD.navigation(target) != "visible":
            WORLD.position(target)
        if start is None:
            self.next_frame()
            start = self.require_map()
        for attempt in range(2):
            route = plan_route(start, goal, carrying_ticket=self.carrying_ticket, allowed=self.routes)
            for destination, edge in route:
                try:
                    self._transfer(edge, destination)
                    navigation_event("过图成功", edge["from"])
                except InteractionTimeout as error:
                    source = WORLD.point_scene[edge["from"]]["name"]
                    actual = self._confirm_landing(source, destination, error)
                    navigation_event("过图成功" if actual == destination else "过图失败", edge["from"])
                    if actual != destination:
                        if attempt:
                            raise
                        start = actual
                        self.f9_used = False
                        break
                self.f9_used = False
            else:
                break
        if point:
            return self._approach(target)

    def _confirm_landing(self, source, destination, error):
        """可能延迟过图。只读画面，确认离开原图后才允许从实际位置重新规划。"""
        def landed():
            scene = self.current_map()
            return scene if scene != source else None

        incident = Incident(f"过图 {source}→{destination}")
        incident.failure(error)
        try:
            actual = self._wait(stable(landed), f"{error}，复核未确认进入{destination}", timeout=3)
        except InteractionTimeout as timeout:
            timeout.incident_id = incident.uid
            incident.finish("局部未恢复", timeout)
            raise
        incident.finish("复核成功" if actual == destination else "重新规划")
        return actual

    def talk(self, target, option, *, confirm, find=None, timeout=8):
        """到达 NPC，核对选项，提交一次并等待业务确认。"""
        name = WORLD.points[target]["name"]
        located = self.goto(target)
        check = find or (lambda: self._dialog(option))
        box = self.interact(target, check, f"未确认{name}对话：{option}", located=located)
        return self.select(box, option, confirm, f"{name}选择{option}后未确认结果", timeout=timeout)

    def _transfer(self, edge, destination):
        """按路线配置走到入口或与传送 NPC 对话，并确认抵达目标地图。"""
        pid = edge["from"]
        self.navigation_target = pid
        if edge["action"] == "walk_to_entrance":
            return self._walk_to_entrance(edge, destination)

        def arrived():
            return self.in_map(destination)

        located = None
        if WORLD.point_scene[pid]["supports_tab_map"] and getattr(self, "walker", None) is not None:
            located = self._approach(pid)
        label = edge["option_text"]

        def option():
            return transfer_option(self, edge)

        box = self.interact(pid, option, "未确认传送目的地及选项", located=located)
        check = stable(arrived) if self.npc_vision is not None else arrived
        self.select(box, label, check, f"未确认进入{destination}", timeout=20)

    def _walk_to_entrance(self, edge, destination):
        """步行出口与传送圈共用过图核对。传送对话不进入这条重试路径。"""
        pid = edge["from"]
        name = WORLD.points[pid]["name"]
        scene = WORLD.point_scene[pid]
        source, tab = scene["id"], scene["supports_tab_map"]
        click = edge.get("click_portal")
        relocate = submitted = False
        box = None

        def wait_for_transfer(attempt):
            arrived = stable(lambda: self.in_map(destination))
            check_at = monotonic() + 2
            last = None

            def check():
                nonlocal check_at, last
                if arrived():
                    return True
                # 光圈可能随人物移动到另一侧。停稳仍在原图时提前走已有的复核流程。
                if attempt or not (click and tab) or monotonic() < check_at:
                    return
                check_at = monotonic() + .5
                ring = self._npc(WORLD.points[pid]["yolo_class"]) if self.in_map(source) else None
                if not isinstance(ring, Box):
                    last = None
                    return
                if (last and max(abs(a-b) for a, b in zip(last[0], ring.center())) <= 4
                        and scene_still(last[1], self.frame)):
                    raise InteractionTimeout(f"仍在{scene['name']}，重新定位{name}")
                last = ring.center(), self.frame

            self._wait(check, f"未确认进入{destination}", timeout=25)

        def walk(attempt):
            nonlocal box, submitted
            with trace_task(self, pid, name, attempt) as trace:
                box = None
                # 岩壁仍可见时等遮挡消失，不重复开图。
                cliff = False
                if not attempt and click and pid == 传送点.地府入口:
                    self.next_frame()
                    cliff = self.in_map(source) and diyu_entrance_visible(self.frame)
                if submitted or cliff or (not attempt and click and tab and self._near_portal(pid)):
                    box = self._target(pid, portal_destination=destination, probe=True)
                    if submitted and not box:
                        raise InteractionTimeout(f"复核未找到{name}，取消再次点击")
                    if cliff:
                        cliff = diyu_entrance_visible(self.frame)
                if not attempt and click and tab and not box and self.in_map(source) and self._at_landmark(pid):
                    box = self._target(pid, portal_destination=destination, nearby=True)
                if tab and not (box or cliff or relocate):
                    if trace:
                        self.executor.method.bot.hardware.trace = None
                    try:
                        self.walker.start_walk(source, *WORLD.position(pid))
                        self.f9_used = False
                    finally:
                        if trace:
                            self.executor.method.bot.hardware.trace = trace
                if click or not tab:
                    if not box:
                        box = self._target(pid, portal_destination=destination)
                    if box is True:
                        return
                    self.click_target(pid, box, trace=trace)
                submitted = True
                wait_for_transfer(attempt)

        def prepare(attempt, error):
            nonlocal relocate
            if submitted and not (tab and click):
                return False
            if not tab and not isinstance(error, TargetChanged):
                return False
            self.next_frame()
            if not self._can_relocate(source):
                return False
            if submitted:
                # 仅步行光圈可在确认原地停稳后重新找圈，绝不重发传送选项。
                before = self.frame
                self.sleep(.5)
                self.next_frame()
                return self._can_relocate(source) and scene_still(before, self.frame)
            relocate = click and box is not None and isinstance(error, TargetChanged)
            if relocate and not self.f9_used:
                self._hide_players(.4)

        return recover(f"入口 {name}", walk, prepare=prepare, errors=(TargetChanged, InteractionTimeout))
