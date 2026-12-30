import re
from dataclasses import dataclass
from threading import Lock
from functools import cached_property

import cv2
import numpy as np

from mhxy.core.templates import template, template_group
from mhxy.core.world_map import WORLD
from mhxy.core.click import DIALOG
from mhxy.core.ui_windows import window_hits
from mhxy.config.device import ASSETS, TITLE_OFFSET, WINDOW


def single_window(vision, full, *, rescan=False):
    """预览与输入共用唯一窗口判定，输入前可强制全屏复核。"""
    windows = vision.extract_windows(full, rescan=True) if rescan else vision.extract_windows(full)
    if len(windows) != 1:
        return None, None
    window = windows[0]
    return (window["left"], window["top"]), window


def locations(frame, name, threshold=.94, *, rows=None, cols=None):
    """返回超过阈值的模板峰值位置，支持限制搜索行列。"""
    image = template(name)[:rows, :cols]
    h, w = image.shape[:2]
    if frame.shape[0] < h or frame.shape[1] < w:
        return []
    if image.ndim == 2:
        scores = cv2.matchTemplate(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), image, cv2.TM_CCOEFF_NORMED)
    elif image.shape[2] == 4:
        mask = image[:, :, 3]
        scores = cv2.matchTemplate(frame, image[:, :, :3], cv2.TM_CCORR_NORMED, mask=mask)
    else:
        scores = cv2.matchTemplate(frame, image, cv2.TM_CCOEFF_NORMED)
    valid = np.isfinite(scores) & (scores >= threshold)
    peaks = valid & (scores == cv2.dilate(scores, np.ones((5, 5), np.uint8)))
    return [(int(x), int(y)) for y, x in np.argwhere(peaks)]


class _FrameResult:
    """仅复用同一只读数组的同一区域，保留最近一次结果。"""
    def __init__(self):
        self.lock = Lock()
        self.frame = None

    def get(self, frame, compute):
        """仅在同一只读原帧和同一裁剪区域内复用计算结果。"""
        if frame.flags.writeable:
            return compute(frame)
        root = frame if frame.base is None else frame.base
        if not isinstance(root, np.ndarray) or root.flags.writeable:
            return compute(frame)
        region = (frame.ctypes.data, frame.shape, frame.strides)
        with self.lock:
            if self.frame is not root or self.region != region:
                value = compute(frame)
                self.frame, self.region, self.value = root, region, value
            return self.value


@dataclass(frozen=True)
class TerrainOverlay:
    origin: tuple  # 识别时游戏窗口的全屏原点
    stamp: float  # 采样时刻，使用单调时钟秒数
    number: int  # 对应的 HDMI 帧号
    name: str  # 本次定位的入口名称
    matches: tuple  # 各地形模板的匹配分数和命中区域
    center: tuple | None  # 由地形推算的光圈中心，无法确认时为 None

    def visible(self, origin, number, now):
        """窗口移动或识别结果过期时隐藏旧的地形标记。"""
        return self.origin == origin and self.number <= number and 0 <= now-self.stamp <= .35


def terrain_portal(frame, anchors, matches=None):
    """用不同地形独立反推光圈中心，单个特征或冲突结果不作为点击依据。"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    centers = []
    for name, (dx, dy) in anchors.items():
        patch = template(f"terrain/{name}.png")
        scores = cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(scores)
        x, y = u+dx, v+dy
        accepted = score >= .90 and 46 <= x < 594 and 36 <= y < 426
        if matches is not None:
            h, w = patch.shape
            matches.append((score, (u, v, w, h) if accepted else None))
        if not accepted:
            continue
        for px, py in centers:
            if max(abs(px-x), abs(py-y)) <= 2:
                return (px+x)//2, (py+y)//2
        centers.append((x, y))


def diyu_entrance_visible(frame):
    """角色在入口右下方时，紫色岩壁可能只露在画面顶边。"""
    hsv = cv2.cvtColor(frame[:260, 145:410], cv2.COLOR_BGR2HSV)
    purple = cv2.inRange(hsv, (125, 85, 90), (155, 255, 255))
    if cv2.countNonZero(purple) < 2000:
        return False
    stats = cv2.connectedComponentsWithStats(purple)[2]
    return bool(np.any(stats[1:, cv2.CC_STAT_AREA] >= 2000))


def stalls_visible(frame):
    """摊位牌是浅底蓝字的扁长矩形，只检查场景区。"""
    roi = frame[80:430, :540]
    pale = cv2.inRange(roi, (130, 170, 190), (225, 245, 255))
    blue = cv2.inRange(roi, (145, 45, 0), (255, 160, 95))
    mask = cv2.morphologyEx(pale, cv2.MORPH_CLOSE, np.ones((3, 5), np.uint8))
    for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if 46 <= w <= 130 and 17 <= h <= 24 and area > w*h*.65:
            if cv2.countNonZero(blue[y:y+h, x:x+w]) >= 20:
                return True
    # 密集摊位的浅底会连成一片，改看是否有多行浅底蓝字。
    lines = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((2, 6), np.uint8))
    rows = set()
    for x, y, w, h, area in cv2.connectedComponentsWithStats(lines)[2][1:]:
        if 45 <= w <= 105 and 10 <= h <= 16 and area >= w*h*.35:
            if cv2.countNonZero(pale[y:y+h, x:x+w]) >= w*h*.25:
                rows.add(y//18)
                if len(rows) >= 3:
                    return True
    return False


def chat_top(frame):
    """左下频道消息会随行数改变高度，按边框内的小图标定位。"""
    roi = cv2.cvtColor(frame[280:421, :34], cv2.COLOR_BGR2GRAY)
    _, score, _, (_, y) = cv2.minMaxLoc(cv2.matchTemplate(
        roi, template("chat_notice.png"), cv2.TM_CCOEFF_NORMED))
    return 280 + y - 14 if score >= .89 else None


def portal_side(frame):
    """边缘残留的蓝光只引导让位方向，不作为传送点击依据。"""
    mask = cv2.inRange(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (95, 100, 170), (122, 255, 255))
    width = frame.shape[1]
    sides = {1 if x+w//2 > width//2 else -1
             for x, y, w, h, area in cv2.connectedComponentsWithStats(mask)[2][1:]
             if 60 < y < 390 and 40 <= w <= 125 and 7 <= h <= 54 and area >= 180
             and abs(x+w//2-width//2) > width//5}
    return sides.pop() if len(sides) == 1 else None


def tracker_portal(frame, tracker):
    """任务栏压住光圈时，匹配上下两段蓝弧，仅返回上沿可见的点击区域。"""
    tx, ty = tracker
    left, top = max(0, tx-60), max(0, ty-32)
    roi = frame[top:ty+54, left:]
    blue = cv2.inRange(cv2.cvtColor(roi, cv2.COLOR_BGR2HSV), (95, 100, 130), (122, 255, 255))
    parts = cv2.connectedComponentsWithStats(blue)[2][1:].tolist()
    candidates = []
    for x, y, w, h, area in parts:
        if not (50 <= w <= 115 and 7 <= h <= 29 and area >= 230
                and x+left+w > tx and y+top <= ty-9):
            continue
        # 低亮度下弧可能断开，只接受同一水平范围内的对应弧段。
        if not any(32 <= v-y <= 51 and 20 <= width <= 100 and size >= 45
                   and min(x+w, u+width) - max(x, u) >= 16
                   for u, v, width, _, size in parts):
            continue
        cx = left+x+w//2
        candidates.append((cx-12, top+y+3, 24, min(12, ty-top-y-3)))
    return candidates[0] if len(candidates) == 1 else None


def portal_glow_matches(before, after, x, y):
    """光标可能遮挡一侧光圈，核对落点附近及更大范围的蓝光重合。"""
    if not (18 <= x < 622 and 36 <= y < 444):
        return False
    left = max(0, x-70)

    def glow(frame):
        roi = frame[y-36:y+36, left:x+70]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        return cv2.inRange(hsv, (95, 100, 130), (122, 255, 255))

    overlap = glow(before) & glow(after)
    cx = x-left
    return (cv2.countNonZero(overlap) >= 180
            and cv2.countNonZero(overlap[:, cx-18:cx+18]) >= 45)


class Vision:
    def __init__(self):
        self._predict_lock = Lock()
        self._window = _FrameResult()
        self._panels = _FrameResult()
        self._hits = _FrameResult()
        self._text_cache = _FrameResult()
        self._map_label = _FrameResult()
        self._location = _FrameResult()

    @cached_property
    def model(self):
        """延迟加载本地 NPC 检测权重。"""
        from ultralytics import YOLO
        return YOLO(str(ASSETS / "models" / "best.pt"))

    def warmup_yolo(self):
        """用空白游戏帧完成首次推理初始化。"""
        with self._predict_lock:
            self.model.predict(np.zeros((480, 640, 3), np.uint8), verbose=False)

    def detect(self, frame, *, windows_only=False):
        """按需只检测窗口，返回检测结果副本以免改动缓存。"""
        hits = self._panels.get(frame, window_hits)
        if not hits and not windows_only:
            hits = self._hits.get(frame, self._detect)
        return [hit.copy() for hit in hits]

    def _detect(self, frame):
        """推理场景目标，排除由模板单独处理的光标和窗口。"""
        with self._predict_lock:
            result = self.model.predict(frame, conf=.5, verbose=False)[0]
        return [dict(name=name, confidence=float(score),
                     xyxy=tuple(round(v) for v in coords))
                for *coords, score, label in result.boxes.data.tolist()
                if (name := result.names[int(label)].strip()) != "光标" and not name.endswith("窗口")]

    def draw_debug(self, frame, data):
        """在副本上绘制识别结果，避免标记影响下一次识别。"""
        image = frame.copy()
        for hit in data["hits"].values():
            x, y, right, bottom = hit["xyxy"]
            cv2.rectangle(image, (x, y), (right, bottom), (0, 255, 0), 1)
            cv2.drawMarker(image, ((x + right)//2, (y + bottom)//2), (0, 0, 255), markerSize=9)
        return image

    _last_title = None

    def extract_windows(self, full, *, rescan=False):
        """只接受标题栏和底部工具栏位置一致的完整游戏窗口。"""
        if rescan:
            # 强制全屏复核独立于预览的锚点缓存，避免预览等待全屏扫描。
            return self._find_windows(full, True)
        return self._window.get(full, self._find_windows)

    def _find_windows(self, full, rescan=False):
        """优先核对上次标题位置，必要时重新搜索完整窗口。"""
        name = "window_tab_logo.png"
        if self._last_title is not None and not rescan:
            x, y = self._last_title
            h, w = template(name).shape[:2]
            if locations(full[y:y+h, x:x+w], name, .90):
                window = self._window_at(full, x, y)
                if window is not None:
                    return [window]

        if not rescan:
            self._last_title = None
        hits = locations(full, name, .90)
        if len(hits) != 1:
            return []
        window = self._window_at(full, *hits[0])
        if window is None:
            return []
        if not rescan:
            self._last_title = hits[0]
        return [window]

    @staticmethod
    def _window_at(full, x, y):
        """用标题图标偏移计算内容区，拒绝超出全屏的裁剪。"""
        width, height = WINDOW
        left, top = x + TITLE_OFFSET[0], y + TITLE_OFFSET[1]
        if left < 0 or top < 0 or left + width > full.shape[1] or top + height > full.shape[0]:
            return None
        # 标题栏边距随系统主题变化，按游戏内工具栏校正裁图原点。
        hits = locations(full[top+451:top+477, left+267:left+283], "toolbar.png", .85)
        if len(hits) != 1:
            return None
        dx, dy = hits[0]
        left, top = left + dx - 2, top + dy - 2
        if left < 0 or top < 0 or left + width > full.shape[1] or top + height > full.shape[0]:
            return None
        crop = full[top:top + height, left:left + width].copy()
        if not full.flags.writeable:
            crop.setflags(write=False)
        return dict(left=left, top=top, width=width, height=height, frame=crop)

    def goods_icon(self, frame, item):
        """仅在商品图标唯一匹配时返回裁剪区域内的中心点。"""
        from mhxy.config.goods import REFERENCE_PRICES
        if not any(item in items for items in REFERENCE_PRICES.values()):
            return None
        icon = {"帽子": "布帽", "扇子": "折扇"}.get(item, item)
        name = f"goods/{icon}.png"
        hits = locations(frame, name)
        if not hits and frame.shape[:2] == (55, 206):
            # 公告自屏幕第 82 行开始半透明覆盖，下方文字会破坏完整图标。
            hits = locations(frame, name, .98, rows=10)
        # 傲来商品的行囊图标和货架使用同一套模板，仍须唯一命中。
        if not hits and frame.shape[:2] in ((55, 206), (205, 256)) and item in REFERENCE_PRICES["傲来国"]:
            hits = locations(frame, name, .82)
        if len(hits) != 1:
            return None
        h, w = template(name).shape[:2]
        return hits[0][0] + w//2, hits[0][1] + h//2

    def dialog_box(self, frame, option):
        """在对话选项区域匹配模板，返回游戏画面内的文字框。"""
        from ok.feature.Box import Box
        fixed = {
            "送我到赤水洲": "to_chishui_640x480_80_270",
            "送我到傲来国": "to_aolai_640x480_80_270",
            "是的，我要": "to_beiju_640x480_80_270",
            "我要交易": "trade_640x480_80_270",
            "路过啦": "skip_trade_640x480_80_292",
        }
        names = {
            "我要回自己帮派": "return_guild",
            "金库": "enter_vault",
            "给我些任务": "receive",
            "申请成为商人": "apply_merchant",
            "我暂时不想做商人": "merchant_active",
            "购买商品": "buy",
        }
        if option in fixed:
            name = f"dialog/{fixed[option]}.png"
        elif option in names:
            name = f"paoshang/{names[option]}.png"
        else:
            return None
        l, t, r, b = DIALOG["short_template" if option in fixed else "template"]
        hits = locations(frame[t:b, l:r], name)
        if len(hits) != 1:
            return None
        x, y = hits[0]
        h, w = template(name).shape[:2]
        return Box(x+l, y+t, w, h, name=option)

    def is_battle_scene(self, frame):
        # 右侧战斗菜单有展开和精简两种布局。
        """根据战斗菜单文字判断当前场景。"""
        menu = "".join(self.texts(frame[:, 505:])).replace(" ", "")
        return "逃跑" in menu or ("捕捉" in menu and "自动" in menu)

    def escape_button(self, frame):
        """通过相邻战斗选项核对逃跑按钮位置。"""
        result = self.reader(frame[:, 505:], use_det=True, use_cls=False, use_rec=True)
        if getattr(result, "boxes", None) is None:
            return None
        labels = [(s.replace(" ", ""), *map(round, b.mean(axis=0)))
                  for s, b, score in zip(result.txts, result.boxes, result.scores) if score >= .85]
        targets = [(x, y) for s, x, y in labels if s == "逃跑"]
        if len(targets) == 1:
            x, y = targets[0]
            if {s for s, u, v in labels if abs(u-x) <= 5 and 15 <= y-v <= 56} >= {"捕捉", "自动"}:
                return x+505, y

    @cached_property
    def reader(self):
        """延迟初始化本地 OCR 引擎。"""
        from rapidocr import RapidOCR
        # 默认把短边放大到 736，40×238 的提示条会变成万像素宽。
        return RapidOCR(params={"Det.limit_side_len": 224,
                                "EngineConfig.onnxruntime.intra_op_num_threads": 2,
                                "EngineConfig.onnxruntime.inter_op_num_threads": 1})

    def texts(self, frame):
        """读取指定图像的文字列表，同帧同区域复用结果。"""
        return list(self._text_cache.get(frame, self._texts))

    def _texts(self, frame):
        """执行 OCR 并过滤低置信度文字。"""
        result = self.reader(frame, use_det=True, use_cls=False, use_rec=True)
        if not result.txts:
            return []
        return [s for s, score in zip(result.txts, result.scores) if score >= .8]

    @cached_property
    def map_font(self):
        """从地图名称模板构建用于匹配的字形表。"""
        return {key: (image > 127).astype(np.uint8)
                for key, image in template_group("maps/names").items()}

    def read_location(self, frame):
        """返回地图名和可选坐标，未确认地图时返回 None。"""
        return self._location.get(frame, self._read_location)

    def _read_map_label(self, frame):
        """只匹配地名字形，返回地图名和坐标位数对应的水平偏移。"""
        if frame.shape[:2] != WINDOW[::-1]:
            return None
        line = (frame[26:41, 16:138].min(axis=2) > 155).astype(np.uint8)
        matches = []
        for key, glyph in self.map_font.items():
            score = cv2.matchTemplate(line, glyph, cv2.TM_CCORR_NORMED).max(axis=0)
            for x in np.flatnonzero(score >= .98):
                matches.append((key, int(x), glyph.shape[1]))
        if len(matches) != 1:
            return None
        key, x, width = matches[0]
        name = WORLD.maps[key]["name"]
        if line[:, :x].any():
            return None
        if abs(x - (62-width//2)) <= 2 and not line[:, x+width:].any():
            return name, None
        return name, 55-width//2-x

    def _read_location(self, frame):
        """在左上角区域识别地图名和坐标，允许仅显示地名。"""
        header = self._map_label.get(frame, self._read_map_label)
        if not header or header[1] is None:
            return header
        name, offset = header
        label = cv2.resize(frame[25:43, 18:137], None, fx=3, fy=3)
        result = self.reader(label, use_det=False, use_cls=False, use_rec=True)
        if not result.txts or len(result.txts) != 1 or result.scores[0] < .95:
            return name, None
        pair = re.fullmatch(r"[一-龥]+\[([0-9]{1,3})[,，]([0-9]{1,3})\]", result.txts[0])
        if not pair:
            return name, None
        a, b = pair.groups()
        # 中文字宽 12，数字宽 6。坐标每多一位，居中的地名左移 3 像素。
        # HDMI 画面中同一地名栏的横向定位可偏移 2 像素，仍小于一位数字的居中位移。
        if abs(offset - 3*(len(a)+len(b))) > 2:
            return name, None
        return name, (int(a), int(b))

    def read_scene(self, frame):
        """只取当前地图名，不要求画面含坐标。"""
        header = self._map_label.get(frame, self._read_map_label)
        return header[0] if header else None

    def read_position(self, frame):
        """仅在坐标可读时返回地图名、X 和 Y。"""
        location = self.read_location(frame)
        if location and location[1] is not None:
            return (location[0], *location[1])
        return None

    def read_amount(self, images):
        """传入同一金额区域的连续帧，任意一帧读数不一致即拒绝。"""
        values = []
        for image in images:
            parts = self.texts(image)
            if len(parts) != 1 or not re.fullmatch(r"[0-9]{1,9}", parts[0]):
                return None
            values.append(int(parts[0]))
        return values[0] if len(values) >= 2 and len(set(values)) == 1 else None

    def captcha(self, frame):
        """检查是否出现需要人工处理的验证提示。"""
        return (bool(locations(frame, "paoshang/captcha_buttons.png", .80))
                or any("请鼠标点选移动着的" in s for s in self.texts(frame[129:169, 134:372])))
