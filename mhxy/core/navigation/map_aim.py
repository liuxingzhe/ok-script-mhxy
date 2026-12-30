"""TAB 选点。只移动并核对悬浮坐标，按键仍由鼠标执行层统一发送。"""
from mhxy.core.diagnostics import save_timeout
from mhxy.core.navigation.hover import read_hover
from mhxy.core.navigation.tab_map import locate_tab
from mhxy.core.navigation.world import WORLD
from mhxy.core.recovery import CursorLost, TargetChanged


def within_map_target(actual, target, radius):
    """按地图格分别校验悬停坐标的横纵误差。"""
    return actual is not None and all(abs(a-b) <= limit for a, b, limit in zip(actual, target, radius))


def _clamp(point, area):
    """只修正越界的轴，保留框内的随机落点。"""
    if area is None:
        return point
    x, y = point
    x1, y1, x2, y2 = area
    return min(max(x, x1), x2), min(max(y, y1), y2)


def _stable_hover(mouse, panel, anchor, target, edge_area):
    """最多检查五帧，须在同一张地图上连续读到两次相同坐标。"""
    left, top = mouse.origin
    previous = actual = local = None
    for _ in range(5):
        tip, frame = mouse._cursor_frame(rescan=False)
        if mouse.exit_event.is_set():
            raise RuntimeError("已停止")
        current = locate_tab(frame, panel)
        if current is not None and current != panel:
            raise TargetChanged("地图已变化")
        if current is None or not within_map_target(tip, anchor, (3, 3)):
            previous = None
            continue
        local = tip[0]-left, tip[1]-top
        actual = read_hover(frame, local)
        if actual is not None and previous == actual:
            return tip, frame, local, actual
        previous = actual

    # 第一次在地图边缘没弹坐标框，允许移回投影点再读一次。
    if local and actual is None and tip is not None and _clamp(local, edge_area) != local:
        return None
    reason = (f"地图悬停未识别到唯一光标，目标 {target}" if tip is None else
              f"地图悬停未稳定，最后光标 {local}，读数 {actual}，目标 {target}")
    save_timeout(frame, reason, mouse.vision)
    if tip is None:
        raise CursorLost(reason)
    raise TargetChanged(reason)


def aim_map(mouse, panel, target, aim, area):
    """名称框决定初始瞄准位置，悬浮数字始终与地点原坐标比较。"""
    left, top = mouse.origin
    start = panel.project(*target)
    radius = WORLD.map_radius(panel.scene, target)
    extents = tuple(limit*scale for limit, scale in zip(radius, panel.scale))
    if aim is not None and not within_map_target(aim, start, tuple(round(n+.5) for n in extents)):
        raise RuntimeError("未确认目标地图和投影位置")
    dx, dy = map(round, extents)
    l, t, r, b = panel.bounds
    preview = area or (max(l, start[0]-dx), max(t, start[1]-dy),
                       min(r-1, start[0]+dx), min(b-1, start[1]+dy))
    u, v = aim or start
    for attempt in range(4):
        anchor, frame = mouse.move_verified(left+u, top+v, tolerance=3 if attempt == 0 else 1,
                                            preview_bounds=preview)
        if locate_tab(frame, panel) not in (None, panel):
            raise TargetChanged("移动后地图已变化")
        sample = _stable_hover(mouse, panel, anchor, target, area if attempt == 0 else None)
        if sample is None:
            u, v = start
            continue
        tip, frame, local, actual = sample
        u, v = _clamp(local, area)
        if (u, v) != local:
            continue
        if within_map_target(actual, target, radius):
            return tip, frame, actual
        # 根据实测偏差修正，避免反复移回原来的投影点。
        ax, ay = panel.project(*actual)
        u, v = u+start[0]-ax, v+start[1]-ay
        if not (l <= u < r and t <= v < b) or not within_map_target((u, v), start, (8, 8)):
            raise TargetChanged("地图坐标修正越界，取消点击")
    raise TargetChanged("地图悬停坐标修正三次仍超差")
