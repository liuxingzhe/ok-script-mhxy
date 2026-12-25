import re
from collections import deque

from mhxy.core.world_map import WORLD
from mhxy.core.npc import NpcInteraction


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


def text_at(boxes, pattern, bounds):
    left, top, right, bottom = bounds
    matches = []
    for box in boxes:
        x, y = box.center()
        if left <= x < right and top <= y < bottom and re.search(pattern, box.name):
            matches.append(box)
    return matches[0] if len(matches) == 1 else None


def stable(check):
    previous = None

    def confirm():
        nonlocal previous
        value = check()
        matched = value and value == previous
        previous = value
        return value if matched else None

    return confirm


class Navigator(NpcInteraction):
    carrying_ticket = False
    # 只开放已接入寻路、对话及到达检查的路段。
    routes = {"changan.guild_manager.to_guild", "guild.driver.to_vault",
              "vault.automaton.to_guild", "guild.changan_exit.to_changan",
              "changan.station.to_guojing"}

    def goto(self, target, *, start=None):
        """目标可以是地图或地点。无可执行路线时，在移动前停止。"""
        point = WORLD.points.get(target)
        goal = target.split(".")[0] if point else target
        if point and goal not in {"changan", "guild", "vault"} and not (
            target == "diyu.merchant" and "guojing.diyu_exit.to_diyu" in self.routes
        ):
            raise RuntimeError(f"尚未接入目标地图的寻路：{goal}")
        if start is None:
            self.next_frame()
            start = self.npc_vision.read_scene(self.frame)
            if not start:
                raise RuntimeError("未确认起点地图")
        route = plan_route(start, goal, carrying_ticket=self.carrying_ticket, allowed=self.routes)
        for destination, edge in route:
            self._transfer(edge, destination)
        if point:
            if goal == "changan":
                self._walk_to(target)
            else:
                if WORLD.scene(goal)["supports_tab_map"]:
                    self.walker.start_walk(goal, *WORLD.position(target))
                self._target(target)

    def talk(self, target, option, *, confirm, find=None):
        """到达 NPC，核对选项，提交一次并等待业务确认。"""
        name = WORLD.points[target]["name"]
        self.goto(target)
        check = find or (lambda: self._dialog(option))
        box = self.interact(target, check, f"未确认{name}对话：{option}")
        return self.select(box, option, confirm, f"{name}选择{option}后未确认结果")

    def _transfer(self, edge, destination):
        pid = edge["from"]

        def arrived():
            return self._scene(destination)

        if edge["action"] == "walk_exit":
            source = pid.split(".")[0]
            if WORLD.scene(source)["supports_tab_map"]:
                self.walker.start_walk(source, *WORLD.position(pid))
            else:
                self._click_once(self._target(pid), WORLD.points[pid]["name"])
            self._wait(stable(arrived), f"未确认进入{destination}", timeout=25)
            return

        if pid.startswith("changan.") and getattr(self, "walker", None) is not None:
            self.next_frame()
            if not self._npc(WORLD.points[pid]["yolo_class"]):
                self._walk_to(pid)
        label = edge["option_text"]

        def option():
            if edge["option_match"] == "contains":
                return self._dialog(label)
            boxes = self.ocr()
            if edge.get("prompt"):
                if not text_at(boxes, edge["prompt"], (60, 232, 560, 268)):
                    return None
                if not text_at(boxes, WORLD.points[pid]["name"], (80, 200, 215, 230)):
                    return None
            return text_at(boxes, "^" + re.escape(label) + "$", (62, 270, 310, 390))

        box = self.interact(pid, option, "未确认传送目的地及选项")
        check = stable(arrived) if self.npc_vision is not None else arrived
        self.select(box, label, check, f"未确认进入{destination}", timeout=20)
