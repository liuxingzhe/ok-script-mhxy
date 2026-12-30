"""640×480 窗口内 TAB 地图的标定与投影。"""
import logging
from dataclasses import dataclass, field, replace
from random import randint
from time import monotonic

import cv2
import numpy as np

from mhxy.core.templates import template
from mhxy.core.click import CLOSE
from mhxy.core.vision import locations
from mhxy.core.ui_windows import has_window, window_hits
from mhxy.core.window_close import close_areas, close_box, close_window
from mhxy.core.world_map import WORLD
from mhxy.core.diagnostics import save_timeout
from mhxy.core.recovery import InteractionTimeout, TargetChanged, recover


@dataclass(frozen=True)
class TabMap:
    scene: str  # 当前展开地图的名称
    # 左下角游戏坐标原点在画面中的位置，Y 轴向上。
    origin: tuple[float, float]
    bounds: tuple[int, int, int, int]  # 地图内容在游戏画面中的左、上、右、下像素边界
    scale: tuple[float, float]  # 横纵方向每个地图坐标单位对应的像素数
    body: np.ndarray | None = field(default=None, compare=False, repr=False)  # 用于比较地图是否变化的采样图，不参与对象相等判断

    def sample(self, frame):
        # 避开标题、路径和滚动公告。保留原像素位置，地图拖动后必须重新定位。
        """抽样地图主体的灰度像素，供后续画面核验。"""
        l, t, r, b = self.bounds
        return cv2.cvtColor(frame[t+(b-t)//4:b:3, l:r:3], cv2.COLOR_BGR2GRAY)

    def close_areas(self):
        """根据地图布局和实时边界计算允许关闭的区域。"""
        left, top, right, bottom = self.bounds
        layout = "bottom_bar" if self.scene in ("长安城", "东海岩洞") else "side_bar"
        cross = close_box(CLOSE["map_cross"][layout], (right, top))
        x, y, gap, height = CLOSE["map_title"]
        title = close_box((left+x, top+y, cross.x-gap-left-x, height))
        lower = [close_box((left, bottom+dy, right-left, h)) for dy, h in CLOSE["map_footer"][layout]]
        if layout == "side_bar":
            dx, dy, w = CLOSE["map_sidebar"]
            lower.append(close_box((right+dx, top+dy, w, bottom-top-dy)))
        return close_areas(title, cross, *lower)

    def close_box_at(self, x, y, button):
        """按鼠标按键和落点查找命中的关闭区域。"""
        for box, key in self.close_areas():
            if key == button and box.x <= x < box.x+box.width and box.y <= y < box.y+box.height:
                return box

    def project(self, x, y):
        """将游戏地图坐标投影到当前窗口，地图向上为正，画面向下为正。"""
        u = round(self.origin[0] + self.scale[0] * x)
        v = round(self.origin[1] - self.scale[1] * y)
        left, top, right, bottom = self.bounds
        if x < 0 or y < 0 or not (left <= u < right and top <= v < bottom):
            raise ValueError(f"{self.scene} 目标超出地图有效区域 {(x, y)}")
        return u, v


def changan_panel(left=48, top=110):
    """按长安城地图内容左上角构造投影参数。"""
    right, bottom = left + 545, top + 276
    return TabMap("长安城", (left + .074, bottom - 2.436), (left, top, right, bottom), (.99216, .97797))


# 外框宽高、标题与路径末项横向差、每格像素。地府和花果山同尺寸。
PANELS = {
    "大唐国境": (471, 428, 105, (1.076, 1.06)),
    "地府": (463, 344, 188, (2.32, 2.28)),
    "赤水洲": (604, 372, 171, (3.169, 3.157)),
    "女魃墓": (314, 398, -62, (2.33, 2.26)),
    "东海岩洞": (571, 356, -20, (2.885, 2.894)),
    "东海湾": (370, 344, -34, (2.33, 2.28)),
    "傲来国": (504, 344, 121, (1.835, 1.816)),
    "花果山": (463, 344, 13, (2.32, 2.29)),
    "北俱芦洲": (461, 344, 187, (1.616, 1.612)),
    "长寿郊外": (410, 344, 74, (1.649, 1.633)),
    "长寿村": (361, 418, 50, (1.675, 1.639)),
}


TAB_TITLES = {scene: template(f"maps/titles/{scene}.png") > 127 for scene in PANELS}


def _border_panel(frame):
    """从边框推断地图范围，仅接受唯一候选。"""
    bright = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) > 135
    # 所有标定窗口都跨过画面中部。边框外可能有亮色地形或交易窗口。
    rows = bright[:, 230:420].mean(axis=1) >= .85  # 允许光标遮住约 28 像素，仍核对两侧边框、标题和路径
    cols = bright.sum(axis=0) > 285
    panels = []
    for scene, (w, h, shift, scale) in PANELS.items():
        ys = np.flatnonzero(rows[:-h] & rows[h:] & ~rows[1:1-h])
        xs = np.flatnonzero(cols[:-w] & cols[w:])
        for top in ys.tolist():
            for left in xs.tolist():
                # 坐标提示框会盖住一侧约 25 像素，另一侧仍须完整。
                sides = bright[top+20:top+h-8, [left, left+w]].mean(axis=0)
                if sides.min() < .88 or sides.max() < .93:
                    continue
                # 对比标题与路径末项的白字，排除同尺寸的其它窗口。
                x, y = left + (w+1)//2 - 7*len(scene), top+3
                width = 14*len(scene)
                title = bright[y:y+14, x:x+width]
                path = bright[y+29:y+43, x-shift:x-shift+width]
                glyph = TAB_TITLES[scene]
                title_error = (title ^ glyph).mean()
                path_ok = (path ^ glyph).mean() < .09
                # 标题被鼠标部分遮挡时，必须同时确认路径末项和同一窗口的图标。
                if title_error >= .09 and (not path_ok or title_error >= .20):
                    continue
                if (title_error < .09 and path_ok) or any(
                    hit["name"] == "地图窗口" and hit["xyxy"][:2] == (left+1, top-18)
                    for hit in window_hits(frame)
                ):
                    l, t, r, b = left+10, top+59, left+w-84, top+h-9
                    if scene == "东海岩洞":
                        r, b = left+w-10, top+h-38
                    panels.append(TabMap(scene, (l, b-2), (l, t, r, b), scale))
    return panels[0] if len(panels) == 1 else None


def locate_tab(frame, expected=None):
    """首次严格核对地图。仅在本次开图期间复用同位置的地图内容。"""
    if expected is not None and expected.body is not None:
        current = expected.sample(frame)
        if (current.shape == expected.body.shape and current.std() > 12
                and (cv2.absdiff(current, expected.body) <= 15).mean() >= .85):
            return expected
    panel = _identify_tab(frame)
    return replace(panel, body=panel.sample(frame)) if panel else None


def _identify_tab(frame):
    # 长安城截图中标题与当前地图路径末项重复，两个锚点必须同时出现。
    """核对地图标题和布局，返回当前地图的标定信息。"""
    hits = locations(frame, "maps/titles/长安城.png")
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


def map_area(frame, panel, x, y, vision):
    """以地图投影为基准，在配置半径内取可点击像素框。"""
    u, v = panel.project(x, y)
    l, t, r, b = panel.bounds
    points = [p for p in WORLD.scene(panel.scene)["points"]
              if p["position"] == [x, y] and p["position_status"] == "verified"]
    point = points[0] if len(points) == 1 else None
    limit = 2 if point and point["type"] == "portal" else 4
    dx, dy = (min(limit, round(n*s)) for n, s in zip(WORLD.map_radius(panel.scene, (x,y)), panel.scale))
    area = max(l, u-dx), max(t, v-dy), min(r-1, u+dx), min(b-1, v+dy)
    if not point:
        return area
    labels = {point["name"], point["name"].removesuffix("入口"), *point.get("map_labels", ())}
    if point.get("walk_label"):
        labels = {point["walk_label"]}
    left, top = max(l, u-48), max(t, v-17)
    roi = frame[top:min(b, v+18), left:min(r, u+49)]
    if np.ptp(roi) < 40:
        return area
    # RapidOCR 沿用上次调用的模式，读取单行数字后须重新开启文字定位。
    result = vision.reader(cv2.resize(roi, None, fx=3, fy=3), use_det=True, use_cls=False, use_rec=True)
    boxes = getattr(result, "boxes", None)
    matches = [(text.strip(), box / 3 + (left, top)) for box, text, score in
               zip(boxes, result.txts, result.scores)
               if score >= .8 and text.strip() in labels] if boxes is not None and result.txts else []
    logging.getLogger(__name__).info("地图 %s %s 目标 %s 投影 %s 局部OCR %s",
                                     panel.scene, point["name"], (x, y), (u, v),
                                     matches[0][0] if len(matches) == 1 else "未唯一匹配，使用坐标")
    # 出口名称常在光圈旁边，识别名称后仍以光圈为落点。
    if len(matches) != 1 or point["type"] == "portal":
        return area
    box = matches[0][1]
    x1, y1 = np.ceil(box.min(axis=0)).astype(int) + 1
    x2, y2 = np.floor(box.max(axis=0)).astype(int) - 1
    left, top = max(area[0], int(x1)), max(area[1], int(y1))
    right, bottom = min(area[2], int(x2)), min(area[3], int(y2))
    return (left, top, right, bottom) if left <= right and top <= bottom else area


class Walker:
    def __init__(self, capture, interaction):
        self.capture = capture
        self.interaction = interaction
        self.vision = capture.bot.vision
        self.origin = None

    def frame(self):
        """读取寻路使用的游戏画面。"""
        frame = self.capture.get_frame()
        if frame is None and not self.capture.exit_event.is_set():
            frame = self.capture.get_frame(busy_wait=1)
        if frame is None or self.capture.exit_event.is_set():
            raise RuntimeError("未取得游戏画面")
        if self.origin is None:
            self.origin = self.capture.origin
        if self.origin is None or self.capture.origin != self.origin:
            raise RuntimeError("导航期间窗口位置改变")
        return frame

    def wait(self, check, timeout, reason):
        """在 timeout 秒内反复读取画面，失败时保留寻路原因。"""
        deadline = monotonic() + timeout
        frame = None
        while monotonic() < deadline:
            frame = self.frame()
            result = check(frame)
            if result:
                return result
        error = InteractionTimeout(reason)
        error.evidence = save_timeout(frame, reason, self.vision)
        raise error

    def walk(self, scene, x, y, tolerance=3):
        """有坐标时确认到达。返回 None 表示已提交，调用方还必须确认画面目标。"""
        data = WORLD.scene(scene)
        scene = data["name"]
        if not data["supports_tab_map"] or (scene != "长安城" and scene not in PANELS):
            raise ValueError(f"尚未标定地图 {scene}")
        frame = self.frame()
        position = self.vision.read_position(frame)
        if position is None:
            self.start_walk(scene, x, y)
            return None
        if position[0] != scene:
            raise RuntimeError(f"请从已关闭地图的{scene}画面开始")
        if self.arrived(position, scene, x, y, tolerance):
            if self.vision.read_position(self.frame()) == position:
                return position
            # 刚走进范围时可能还在移动，沿用到达验证，不重复开图。
            return self._wait_arrival(scene, x, y, tolerance, timeout=90)
        self.start_walk(scene, x, y)
        return self._wait_arrival(scene, x, y, tolerance, timeout=90)

    def _wait_arrival(self, scene, x, y, tolerance, timeout):
        """有坐标时核对目标距离，无坐标时使用画面反馈判断。"""
        last = None
        stopped_at = monotonic()
        retried = False

        def reached(frame):
            nonlocal last, stopped_at, retried
            location = self.vision.read_location(frame)
            if location and location[0] != scene:
                raise RuntimeError(f"意外进入 {location[0]}")
            position = (scene, *location[1]) if location and location[1] is not None else None
            if location == (scene, None) or self.arrived(position, scene, x, y, tolerance):
                last = None
                # 60 FPS 下连续两帧可能仍在同一格，跨过走路动画再确认。
                self.capture.exit_event.wait(.5)
                if self.vision.read_location(self.frame()) == location:
                    return location
            elif position:
                if position != last:
                    last, stopped_at = position, monotonic()
                elif monotonic() - stopped_at >= 5:
                    if retried:
                        reason = f"重新寻路后仍停在 {position}，目标 {(x, y)}"
                        save_timeout(frame, reason, self.vision)
                        raise RuntimeError(reason)
                    self.start_walk(scene, x, y)
                    retried = True
                    last = None
            else:
                last = None

        name, pos = self.wait(reached, timeout, f"未确认到达 {scene} {(x, y)}")
        return (name, *pos) if pos is not None else None

    def _wait_for_map(self, scene):
        # TAB 是开关。仅在连续两帧确认仍在原场景且没有窗口时补按一次。
        """等待目标地图面板可识别，取得实时投影参数。"""
        retry_at = monotonic() + 2
        clear = 0

        def check(frame):
            nonlocal retry_at, clear
            panel = locate_tab(frame)
            if panel or retry_at is None or monotonic() < retry_at:
                return panel
            if has_window(self.vision.detect(frame, windows_only=True)):
                retry_at = None
            elif self.vision.read_scene(frame) == scene and not self.vision.captcha(frame):
                clear += 1
                if clear == 2:
                    self.interaction.press_tab()
                    retry_at = None
            else:
                clear = 0

        return self.wait(check, 6, f"无法确认{scene} TAB 地图")

    def _panel_frame(self, panel, *, allow_closed=False):
        """暂时漏识别时只换帧，绝不补点。"""
        for _ in range(4):
            frame = self.frame()
            current = locate_tab(frame, panel)
            if current == panel:
                return frame
            if current is not None:
                if not allow_closed and current.scene == panel.scene:
                    raise TargetChanged("地图已拖动，重新定位")
                raise RuntimeError("地图位置或名称已变化")
            if (allow_closed and not any(h["name"] == "地图窗口" for h in window_hits(frame))
                    and self.vision.read_scene(frame)):
                return None
        raise RuntimeError("连续多帧无法确认地图窗口")

    def _check_panel(self, frame, panel, scene):
        """点击前检查地图身份、位置和遮挡。"""
        if panel is None or panel.scene != scene:
            raise RuntimeError("地图发生变化")
        if self.vision.captcha(frame) or has_window(
                h for h in self.vision.detect(frame, windows_only=True) if h["name"] != "地图窗口"):
            raise RuntimeError("地图被遮挡，停止导航")

    def start_walk(self, scene, x, y):
        """只提交一次寻路。由调用方按坐标、过图或 NPC 身份确认到达。"""
        scene = WORLD.scene(scene)["name"]
        if scene != "长安城" and scene not in PANELS:
            raise ValueError(f"尚未标定地图 {scene}")
        frame = self.frame()
        if self.vision.read_scene(frame) != scene:
            raise RuntimeError(f"未确认当前场景为{scene}")
        panel = locate_tab(frame)
        if panel is None:
            if has_window(self.vision.detect(frame, windows_only=True)):
                raise RuntimeError("存在遮挡窗口，停止导航")
            self.interaction.press_tab()
            panel = self._wait_for_map(scene)
            if panel.scene != scene:
                raise RuntimeError("地图发生变化")
        else:
            self._check_panel(frame, panel, scene)

        def submit(attempt):
            # 只有按键未发出才能重定位。窗口拖动后使用新投影和名称框。
            if attempt:
                frame = self.frame()
                current = locate_tab(frame, panel)
                self._check_panel(frame, current, scene)
            else:
                frame, current = self._panel_frame(panel), panel
            area = map_area(frame, current, x, y, self.vision)
            left, top, right, bottom = area
            self.interaction.click(randint(left, right), randint(top, bottom),
                                   map_target=(x, y), map_area=area, expected_panel=current)
            return current

        self.close_map(recover(f"{scene}地图选点", submit, errors=TargetChanged))

    def close_map(self, panel):
        """关闭当前地图后等待场景地名重新可读。"""
        def attempt(box, key, retry):
            if self._panel_frame(panel, allow_closed=True) is None:
                return False
            self.interaction.click(*box.center(), key=key, expected_panel=panel)
            return True

        if not close_window(panel.close_areas(), attempt):
            return
        self.wait(lambda f: locate_tab(f, panel) is None and not any(
            h["name"] == "地图窗口" for h in window_hits(f)) and self.vision.read_scene(f), 5, "地图未关闭")

    @staticmethod
    def arrived(position, scene, x, y, tolerance):
        """核对地图名称和两轴坐标偏差是否都在允许范围内。"""
        return (position is not None and position[0] == scene
                and max(abs(position[1]-x), abs(position[2]-y)) <= tolerance)
