"""640×480 窗口内 TAB 地图的标定与投影。"""
from dataclasses import dataclass
from time import monotonic

import cv2
import numpy as np

from mhxy.core.vision import locations
from mhxy.core.window_close import close_areas, close_point
from mhxy.core.world_map import WORLD
from mhxy.core.diagnostics import save_timeout


@dataclass(frozen=True)
class TabMap:
    scene: str
    # 左下角游戏坐标原点在画面中的位置，Y 轴向上。
    origin: tuple[float, float]
    bounds: tuple[int, int, int, int]
    scale: tuple[float, float]

    def close_areas(self):
        left, top, right, _ = self.bounds
        cross = right + (-3 if self.scene == "长安城" else 71)
        return close_areas(cross, top-49, (left+75, left+155))

    def can_close(self, x, y, button):
        return any(a <= x <= b and y == row and button == key
                   for a, b, row, key in self.close_areas())

    def project(self, x, y):
        u = round(self.origin[0] + self.scale[0] * x)
        v = round(self.origin[1] - self.scale[1] * y)
        left, top, right, bottom = self.bounds
        if x < 0 or y < 0 or not (left <= u < right and top <= v < bottom):
            raise ValueError(f"{self.scene} 目标超出地图有效区域 {(x, y)}")
        return u, v


def changan_panel(left=48, top=110):
    right, bottom = left + 545, top + 276
    return TabMap("长安城", (left + .074, bottom - 2.436), (left, top, right, bottom), (.99216, .97797))


# 外框两边间距 → 地图、路径末项相对标题的左移量、每格像素。悬停数字仍须复核。
PANELS = {
    (471, 428): ("大唐国境", 105, (1.076, 1.06)),
    (463, 344): ("地府", 188, (2.32, 2.28)),
}


def _border_panel(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bright = gray > 135
    rows = bright.sum(axis=1) > 390
    cols = bright.sum(axis=0) > 285
    panels = []
    for (w, h), (scene, shift, scale) in PANELS.items():
        ys = np.flatnonzero(rows[:-h] & rows[h:])
        xs = np.flatnonzero(cols[:-w] & cols[w:])
        if len(xs) != 1 or len(ys) != 1:
            continue
        left, top = int(xs[0]), int(ys[0])
        # 对比标题与路径末项的白字，排除同尺寸的其它窗口。
        x, y = left + (w+1)//2 - 7*len(scene), top+3
        width = 14*len(scene)
        title = bright[y:y+14, x:x+width]
        path = bright[y+29:y+43, x-shift:x-shift+width]
        if .2 < title.mean() < .65 and (title ^ path).mean() < .09:
            l, t, r, b = left+10, top+59, left+w-84, top+h-9
            panels.append(TabMap(scene, (l, b-2), (l, t, r, b), scale))
    return panels[0] if len(panels) == 1 else None


def locate_tab(frame):
    # 长安城截图中标题与当前地图路径末项重复，两个锚点必须同时出现。
    hits = locations(frame, "changan_title.png")
    if not hits:
        return _border_panel(frame)
    anchors = [(x, y) for x, y in hits if (x-64, y+29) in hits]
    if len(anchors) != 1:
        return None
    x, y = anchors[0]
    # 标题左上角 (296,52) 对应地图绘图区 (48,110)-(593,386)。
    left, top = x - 248, y + 58
    panel = changan_panel(left, top)
    _, _, right, bottom = panel.bounds
    if left < 0 or top < 0 or right > frame.shape[1] or bottom > frame.shape[0]:
        return None
    return panel


class Walker:
    def __init__(self, capture, interaction):
        self.capture = capture
        self.interaction = interaction
        self.vision = capture.bot.vision
        self.origin = None

    def frame(self):
        frame = self.capture.get_frame()
        if frame is None or self.capture.exit_event.is_set():
            raise RuntimeError("未取得游戏画面")
        if self.origin is None:
            self.origin = self.capture.origin
        if self.origin is None or self.capture.origin != self.origin:
            raise RuntimeError("导航期间窗口位置改变")
        return frame

    def wait(self, check, timeout, reason):
        deadline = monotonic() + timeout
        frame = None
        while monotonic() < deadline:
            frame = self.frame()
            result = check(frame)
            if result:
                return result
        save_timeout(frame, reason, self.vision)
        raise RuntimeError(reason)

    def walk(self, scene, x, y, tolerance=3):
        data = WORLD.scene(scene)
        scene = data["name"]
        if not data["supports_tab_map"] or data["id"] != "changan":
            raise ValueError(f"尚未标定地图 {scene}")
        changan_panel().project(x, y)
        frame = self.frame()
        position = self.vision.read_position(frame)
        if not position or position[0] != scene:
            raise RuntimeError("请从已关闭地图的长安城画面开始")
        if self.arrived(position, scene, x, y, tolerance):
            frame = self.frame()
            if self.vision.read_position(frame) != position:
                raise RuntimeError("角色位置尚未稳定")
            return position
        self.start_walk(scene, x, y)
        return self._wait_arrival(scene, x, y, tolerance, timeout=90)

    def _wait_arrival(self, scene, x, y, tolerance, timeout):
        def reached(frame):
            location = self.vision.read_location(frame)
            if location and location[0] != scene:
                raise RuntimeError(f"意外进入 {location[0]}")
            position = (scene, *location[1]) if location and location[1] is not None else None
            if self.arrived(position, scene, x, y, tolerance):
                # 60 FPS 下连续两帧可能仍在同一格，跨过走路动画再确认。
                self.capture.exit_event.wait(.5)
                if self.vision.read_location(self.frame()) == location:
                    return position

        return self.wait(reached, timeout, f"未确认到达 {scene} {(x, y)}")

    def start_walk(self, scene, x, y):
        """只提交一次寻路。由调用方按坐标、过图或 NPC 身份确认到达。"""
        scene = WORLD.scene(scene)["name"]
        if scene != "长安城" and not any(scene == name for name, _, _ in PANELS.values()):
            raise ValueError(f"尚未标定地图 {scene}")
        frame = self.frame()
        if self.vision.read_scene(frame) != scene or locate_tab(frame):
            raise RuntimeError(f"请从已关闭地图的{scene}画面开始")
        if any(hit["name"].endswith("窗口") for hit in self.vision.detect(frame)):
            raise RuntimeError("存在遮挡窗口，停止导航")
        self.interaction.press_tab()
        panel = self.wait(locate_tab, 6, f"无法确认{scene} TAB 地图")
        if panel.scene != scene or locate_tab(self.frame()) != panel:
            raise RuntimeError("地图发生变化")
        self.interaction.click(*panel.project(x, y), map_target=(x, y))
        if locate_tab(self.frame()) == panel:
            self.close_map(panel)

    def close_map(self, panel):
        frame = self.frame()
        if locate_tab(frame) != panel:
            return
        x, y, key = close_point(panel.close_areas())
        self.interaction.click(x, y, key=key)
        self.wait(lambda f: locate_tab(f) is None and self.vision.read_scene(f), 5, "地图未关闭")

    @staticmethod
    def arrived(position, scene, x, y, tolerance):
        return (position is not None and position[0] == scene
                and max(abs(position[1]-x), abs(position[2]-y)) <= tolerance)
