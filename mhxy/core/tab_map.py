"""640×480 窗口内 TAB 地图的标定与投影。"""
from dataclasses import dataclass
from time import monotonic

from mhxy.core.vision import locations
from mhxy.core.world_map import WORLD


@dataclass(frozen=True)
class TabMap:
    scene: str
    # 左下角游戏坐标原点在画面中的位置，Y 轴向上。
    origin: tuple[float, float]
    bounds: tuple[int, int, int, int]

    def project(self, x, y):
        # 六个历史坐标提示与箭头尖端的线性拟合，仅用于长安城。
        u = round(self.origin[0] + .99216 * x)
        v = round(self.origin[1] - .97797 * y)
        left, top, right, bottom = self.bounds
        if x < 0 or y < 0 or not (left <= u < right and top <= v < bottom):
            raise ValueError(f"{self.scene} 目标超出地图有效区域 {(x, y)}")
        return u, v


def changan_panel(left=48, top=110):
    right, bottom = left + 545, top + 276
    return TabMap("长安城", (left + .074, bottom - 2.436), (left, top, right, bottom))


def locate_tab(frame):
    # 长安城截图中标题与当前地图路径末项重复，两个锚点必须同时出现。
    hits = locations(frame, "changan_title.png")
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
        while monotonic() < deadline:
            result = check(self.frame())
            if result:
                return result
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
        if any(hit["name"].endswith("窗口") for hit in self.vision.detect(frame)):
            raise RuntimeError("存在遮挡窗口，停止导航")
        self.interaction.press_tab()
        panel = self.wait(locate_tab, 6, "无法确认长安城 TAB 地图")
        point = panel.project(x, y)
        if locate_tab(self.frame()) != panel:
            raise RuntimeError("地图发生变化")
        self.interaction.click(*point, map_target=(x, y))
        # 客户端可能自动关闭地图。仅在连续确认仍打开时切换一次。
        if locate_tab(self.frame()) == panel and locate_tab(self.frame()) == panel:
            self.interaction.press_tab(expected_panel=panel)
        previous = None

        def reached(frame):
            nonlocal previous
            location = self.vision.read_location(frame)
            if location and location[0] != scene:
                raise RuntimeError(f"意外进入 {location[0]}")
            position = (scene, *location[1]) if location and location[1] is not None else None
            if position == previous and self.arrived(position, scene, x, y, tolerance):
                return position
            previous = position
            return None

        return self.wait(reached, 90, f"未确认到达 {scene} {(x, y)}")

    @staticmethod
    def arrived(position, scene, x, y, tolerance):
        return (position is not None and position[0] == scene
                and max(abs(position[1]-x), abs(position[2]-y)) <= tolerance)
