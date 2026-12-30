import re
from collections import deque

from ok.feature.Box import Box

from mhxy.config.ids import 传送点
from mhxy.core.world_map import WORLD, is_merchant
from mhxy.core.click import DIALOG, dialog_roi
from mhxy.core.mouse import TargetChanged
from mhxy.core.vision import diyu_entrance_visible, terrain_portal
from mhxy.core.npc import NpcInteraction, trace_task
from mhxy.core.diagnostics import Incident
from mhxy.core.recovery import InteractionTimeout, NavigationBlocked, recover
from mhxy.core.checks import scene_still, stable, text_at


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
        """等待连续读到相同地图名，避免用过图中的画面规划路线。"""
        return self.current_map() or self._wait(
            stable(self.current_map), "未确认起点地图，请检查左上角地图名称", timeout=3)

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
        if not isinstance(first, Box):
            return None
        self.sleep(.2)
        self.next_frame()
        current = self._npc(label) if self.in_map(scene) else None
        if current and max(abs(a-b) for a, b in zip(first.center(), current.center())) <= 4:
            return current
        return None

    def _near_portal(self, pid):
        """光圈外观相同，先用地形或人物位置排除其他出口。"""
        scene = WORLD.point_scene[pid]
        self.next_frame()
        if not self.in_map(scene["id"]):
            return False
        terrain = WORLD.points[pid].get("terrain")
        if terrain and terrain_portal(self.frame, terrain) is not None:
            return True
        pos = self.npc_vision.read_position(self.frame) if self.npc_vision else None
        return (isinstance(pos, tuple) and pos[0] == scene["name"]
                and max(abs(a-b) for a, b in zip(pos[1:], WORLD.position(pid))) <= 12)

    def _approach(self, pid):
        """接近目标地点，无法继续寻路时向任务层报告阻塞。"""
        scene = WORLD.point_scene[pid]["id"]
        mode = WORLD.navigation(pid)
        if mode == "visible":
            return self._target(pid)

        def approach(attempt):
            if visible := self._visible_npc(pid):
                return visible
            if attempt == 0 and mode == "coordinate":
                located = self._walk_to(pid)
                return located if located is not None else self._target(pid)
            self.walker.start_walk(scene, *WORLD.position(pid))
            return self._target(pid, walking=True)

        def safe_to_walk(attempt, error):
            self.next_frame()
            return bool(self.in_map(scene) and not self.npc_vision.captcha(self.frame))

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
        goal = target.split(".")[0] if point else target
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
                except InteractionTimeout as error:
                    # 传送可能延迟。只有确认已离开原地图，才从实际位置重算路线。
                    source = WORLD.scene(edge["from"].split(".")[0])["name"]

                    def landed():
                        scene = self.current_map()
                        if scene != source:
                            return scene

                    incident = Incident(f"过图 {source}→{destination}")
                    incident.failure(error)
                    try:
                        actual = self._wait(stable(landed), f"{error}，复核未确认进入{destination}", timeout=3)
                    except InteractionTimeout as timeout:
                        timeout.incident_id = incident.uid
                        incident.finish("局部未恢复", timeout)
                        raise
                    incident.finish("复核成功" if actual == destination else "重新规划")
                    if actual != destination:
                        if attempt:
                            raise
                        start = actual
                        break
            else:
                break
        if point:
            return self._approach(target)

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
        source = WORLD.point_scene[pid]["id"]

        def arrived():
            return self.in_map(destination)

        if edge["action"] == "walk_to_entrance":
            name = WORLD.points[pid]["name"]
            tab = WORLD.scene(source)["supports_tab_map"]
            click = edge.get("click_portal")
            probe = False
            if click:
                self.f9_used = False
                if pid == 传送点.地府入口:
                    self.next_frame()
                    probe = self.in_map(source) and diyu_entrance_visible(self.frame)
            relocate = submitted = False
            box = None

            def walk(attempt):
                nonlocal box, probe, submitted
                with trace_task(self, pid, name, attempt) as trace:
                    box = None
                    if submitted:
                        box = self._target(pid, portal_destination=destination, probe=True)
                        if not box:
                            raise InteractionTimeout(f"复核未找到{name}，取消再次点击")
                    elif probe and not attempt:
                        box = self._target(pid, portal_destination=destination, probe=True)
                        probe = diyu_entrance_visible(self.frame)
                    elif click and tab and not attempt and self._near_portal(pid):
                        box = self._target(pid, portal_destination=destination, probe=True)
                    if tab and not box and not probe and not relocate:
                        if trace:
                            self.executor.method.bot.hardware.trace = None
                        self.walker.start_walk(source, *WORLD.position(pid))
                        if trace:
                            self.executor.method.bot.hardware.trace = trace
                    if click or not tab:
                        if tab and not box:
                            box = self._target(pid, portal_destination=destination)
                        elif not tab:
                            box = self._target(pid)
                        if box is True:
                            return
                        self.click_target(pid, box, trace=trace)
                    submitted = True
                    self._wait(stable(arrived), f"未确认进入{destination}", timeout=25)

            def prepare(attempt, error):
                nonlocal relocate, probe
                if submitted and not (tab and click):
                    return False
                if not tab and not isinstance(error, TargetChanged):
                    return False
                self.next_frame()
                if not self.in_map(source) or self.npc_vision.captcha(self.frame):
                    return False
                if submitted:
                    # 仅步行光圈可在确认原地停稳后重新找圈，绝不重发传送选项。
                    before = self.frame
                    self.sleep(.5)
                    self.next_frame()
                    return bool(self.in_map(source) and not self.npc_vision.captcha(self.frame)
                                and scene_still(before, self.frame))
                relocate = click and box is not None and isinstance(error, TargetChanged)
                if relocate and not self.f9_used:
                    self._hide_players()
                    self.sleep(.4)
                probe = False

            return recover(f"入口 {name}", walk, prepare=prepare, errors=(TargetChanged, InteractionTimeout))

        located = None
        if WORLD.scene(source)["supports_tab_map"] and getattr(self, "walker", None) is not None:
            located = self._approach(pid)
        label = edge["option_text"]

        def option():
            if edge["option_match"] == "contains":
                return self._dialog(label) or text_at(self.ocr(**dialog_roi("transfer_contains")), re.escape(label), DIALOG["transfer_contains"])
            boxes = self.ocr(**dialog_roi("transfer"))
            if edge.get("prompt"):
                if not text_at(boxes, edge["prompt"], DIALOG["transfer_prompt"]):
                    return None
                if not text_at(boxes, WORLD.points[pid]["name"], DIALOG["title"]):
                    return None
            return text_at(boxes, "^" + re.escape(label) + "$", DIALOG["transfer_exact"])

        box = self.interact(pid, option, "未确认传送目的地及选项", located=located)
        check = stable(arrived) if self.npc_vision is not None else arrived
        self.select(box, label, check, f"未确认进入{destination}", timeout=20)
