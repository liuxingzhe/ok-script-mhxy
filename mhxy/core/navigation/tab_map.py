"""640×480 窗口内 TAB 地图的标定与投影。"""
import logging
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from mhxy.core.interaction.click import CLOSE
from mhxy.core.interaction.window import close_areas, close_box
from mhxy.core.navigation.world import WORLD
from mhxy.core.vision.detector import locations
from mhxy.core.vision.templates import template
from mhxy.core.vision.window import window_hits


@dataclass(frozen=True)
class TabMap:
    scene: str  # 当前展开地图的名称
    # 左下角游戏坐标原点在画面中的位置，Y 轴向上。
    origin: tuple[float, float]
    bounds: tuple[int, int, int, int]  # 地图内容在游戏画面中的左、上、右、下像素边界
    scale: tuple[float, float]  # 横纵方向每个地图坐标单位对应的像素数
    body: np.ndarray | None = field(default=None, compare=False, repr=False)  # 用于比较地图是否变化的采样图，不参与对象相等判断

    def sample(self, frame):
        """抽样地图主体的灰度像素，供后续画面核验。"""
        # 避开标题、路径和滚动公告。保留原像素位置，地图拖动后必须重新定位。
        l, t, r, b = self.bounds
        return cv2.cvtColor(frame[t+(b-t)//4:b:3, l:r:3], cv2.COLOR_BGR2GRAY)

    def close_areas(self):
        """根据地图布局和实时边界计算允许关闭的区域。"""
        left, top, right, bottom = self.bounds
        layout = "bottom_bar" if self.scene in ("长安城", "东海岩洞") else "side_bar"
        cross = close_box(CLOSE["map_cross"][layout], (right, top))
        x, y, end, height = CLOSE["map_header"][0]
        title = close_box((left+x, top+y, cross.x+end-left-x, height))
        # 地图路径末项与标题同字，按两者的相对位置避开路径按钮。
        x, y, end, height = CLOSE["map_header"][1]
        path_end = 246 if self.scene == "长安城" else (PANELS[self.scene][0]+1)//2 - PANELS[self.scene][2] + 28
        start = left + max(x, path_end)
        stop = cross.x - CLOSE["map_controls"].get(self.scene, -end)
        header = close_box((start, top+y, stop-start, height))
        lower = []
        if layout == "side_bar":
            dx, dy, w, extra = CLOSE["map_sidebar"]
            lower.append(close_box((right+dx, top+dy, w, bottom+extra-top-dy)))
        return close_areas(title, cross, header, *lower)

    def close_box_at(self, x, y, button):
        """按鼠标按键和落点查找命中的关闭区域。"""
        left, top, right, bottom = self.bounds
        if left <= x < right and top <= y < bottom:
            return None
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
    """核对地图标题和布局，返回当前地图的标定信息。"""
    # 长安城截图中标题与当前地图路径末项重复，两个锚点必须同时出现。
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


def label_area(panel, target):
    """按当前地图窗口投影，限定在已标定的字内范围。"""
    u, v = panel.project(*target)
    for point in WORLD.scene(panel.scene)["points"]:
        if point["position"] == list(target) and "map_label_box" in point:
            l, t, r, b = point["map_label_box"]
            return u+l, v+t, u+r, v+b


def map_area(frame, panel, x, y, vision, *, coordinate_only=False):
    """以地图投影为基准，在配置半径内取可点击像素框。"""
    u, v = panel.project(x, y)
    l, t, r, b = panel.bounds
    points = [p for p in WORLD.scene(panel.scene)["points"]
              if p["position"] == [x, y] and p["position_status"] == "verified"]
    point = points[0] if len(points) == 1 else None
    limit = 2 if point and point["type"] == "portal" else 4
    dx, dy = (min(limit, round(n*s)) for n, s in zip(WORLD.map_radius(panel.scene, (x,y)), panel.scale))
    area = max(l, u-dx), max(t, v-dy), min(r-1, u+dx), min(b-1, v+dy)
    if not point or coordinate_only:
        return area
    named = label_area(panel, (x, y))
    if named:
        # 地图上的文字会避开相邻标签，不能拿人物站立坐标限定文字位置。
        cx, cy = (named[0]+named[2])//2, (named[1]+named[3])//2
        half = len(point["name"])*6 + 3
        line = frame[max(t, cy-8):min(b, cy+9), max(l, cx-half):min(r, cx+half)]
        if point["yolo_class"] == "station":
            line = cv2.cvtColor(255-cv2.subtract(line[:, :, 2], line[:, :, 1]), cv2.COLOR_GRAY2BGR)
        if np.ptp(line) >= 40:
            result = vision.reader(cv2.resize(line, None, fx=4, fy=4), use_det=False, use_cls=False, use_rec=True)
            if (isinstance(result.txts, (list, tuple)) and len(result.txts) == 1
                    and result.txts[0].strip() == point["name"] and result.scores[0] >= .8):
                logging.getLogger("mhxy.background").info("地图 %s %s 姓名点击范围 %s", panel.scene, point["name"], named)
                return named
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
    logging.getLogger("mhxy.background").info("地图 %s %s 目标 %s 投影 %s 局部OCR %s",
                                     panel.scene, point["name"], (x, y), (u, v),
                                     matches[0][0] if len(matches) == 1 else "未唯一匹配，使用坐标")
    # 出口名称常在光圈旁边，识别名称后仍以光圈为落点。
    if len(matches) != 1 or point["type"] == "portal":
        return area
    box = matches[0][1]
    if named:
        return named if (box.min(axis=0) <= (cx, cy)).all() and (box.max(axis=0) >= (cx, cy)).all() else area
    x1, y1 = np.ceil(box.min(axis=0)).astype(int) + 1
    x2, y2 = np.floor(box.max(axis=0)).astype(int) - 1
    left, top = max(area[0], int(x1)), max(area[1], int(y1))
    right, bottom = min(area[2], int(x2)), min(area[3], int(y2))
    return (left, top, right, bottom) if left <= right and top <= bottom else area
