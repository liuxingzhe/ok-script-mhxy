from collections import deque

from mhxy.core.world_map import WORLD


def plan_route(start, target, *, carrying_ticket=False):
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
            destination = edge["to_map"]
            if destination not in seen:
                seen.add(destination)
                step = WORLD.maps[destination]["name"], edge
                pending.append((destination, path + [step]))
    raise RuntimeError(f"无可用路线 {start} → {target}")
