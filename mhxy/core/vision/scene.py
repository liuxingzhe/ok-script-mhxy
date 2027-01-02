"""场景画面分析。只读取调用方传入的画面，不取新帧、不发送输入。"""
import re
from dataclasses import dataclass

import cv2
import numpy as np

from mhxy.config.device import WINDOW
from mhxy.core.navigation.world import WORLD
from mhxy.core.vision.templates import template
from mhxy.core.vision.window import tracker_open


def npc_name_center(frame, name, vision, *, wide=False):
    """目标停稳后允许向两侧找全名，避开聊天栏、任务栏和底部工具栏。"""
    if not isinstance(frame, np.ndarray) or frame.shape[:2] != (480, 640):
        return None
    left, right = (12, 480 if tracker_open(frame) else 580) if wide else (160, 480)
    bottom = 385 if wide else 340
    b, g, r = cv2.split(frame[160:bottom, left:right])
    yellow = cv2.subtract(cv2.min(r, g), b)
    if wide and (top := chat_top(frame)) is not None:
        yellow[max(0, top-160):, :320-left] = 0
    mask = cv2.morphologyEx((yellow > (60 if wide else 75)).astype(np.uint8),
                            cv2.MORPH_CLOSE, np.ones((4, 10), np.uint8))
    matches = []
    for x, y, w, h, _ in cv2.connectedComponentsWithStats(mask)[2][1:].tolist():
        if not (12 <= h <= 19 and abs(w - 16*len(name)) <= 6):
            continue
        line = yellow[max(0, y-5):y+h+4, max(0, x-5):x+w+4]
        image = cv2.cvtColor(255-line, cv2.COLOR_GRAY2BGR)
        result = vision.reader(cv2.resize(image, None, fx=4, fy=4), use_det=False, use_cls=False)
        if result.txts and len(result.txts) == 1 and result.txts[0].strip() == name and result.scores[0] >= .90:
            matches.append((left+x+w//2, 160+y+h//2))
    return matches[0] if len(matches) == 1 else None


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


def terrain_frame(frame):
    """地形训练、验证和推理共用同一遮罩，保留 HDMI 原帧供 NPC 和地图识别。"""
    if frame is None or frame.shape != (480, 640, 3):
        raise ValueError("地形识别需要 640×480 BGR 游戏画面")
    out = frame.copy()
    out[:44, :160] = 114  # 时间、地名和坐标
    out[44:70, :145] = 114  # 快捷图标
    out[:55, 414:] = 114  # 头像、状态条
    out[450:] = 114  # 操作栏
    out[290:450, 580:] = 114  # 右侧快捷栏
    out[110:136, 618:] = 114  # 追踪开关
    if tracker_open(frame):
        out[110:330, 480:] = 114
    top = chat_top(frame)
    if top is not None:
        out[top:422, :274] = 114
    return out


def _portal_mask(frame, brightness=130):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (95, 100, brightness), (122, 255, 255))


def portal_side(frame):
    """边缘残留的蓝光只引导让位方向，不作为传送点击依据。"""
    mask = _portal_mask(frame, brightness=170)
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
    blue = _portal_mask(roi)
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


def portal_glow_matches(before, after, x, y, *, brightness=130):
    """光标可能遮挡一侧光圈，核对落点附近及更大范围的蓝光重合。"""
    if not (18 <= x < 622 and 36 <= y < 444):
        return False
    left = max(0, x-70)

    area = np.s_[y-36:y+36, left:x+70]
    overlap = _portal_mask(before[area], brightness)
    if before is not after:
        overlap &= _portal_mask(after[area], brightness)
    cx = x-left
    return (cv2.countNonZero(overlap) >= 180
            and cv2.countNonZero(overlap[:, cx-18:cx+18]) >= 45)


def name_highlight(before, after, *, on_map=False):
    """只认原来黄色字笔画上发生的变色。地图变白，场景 NPC 变红。"""
    if not before.size:
        return False
    yellow = cv2.inRange(before, (0, 110, 130), (150, 255, 255))
    yellow &= cv2.subtract(before[:, :, 1], before[:, :, 0]) > 30
    if on_map:
        changed = cv2.inRange(after, (150, 150, 150), (255, 255, 255))
    else:
        changed = cv2.inRange(after, (0, 0, 85), (90, 65, 255))
    strokes = yellow & changed
    _, _, w, h = cv2.boundingRect(strokes)
    return w >= 18 and h >= 6 and 35 <= cv2.countNonZero(strokes) < w*h*.65


def map_label(frame, font):
    """只匹配地名字形，返回地图名和坐标位数对应的水平偏移。"""
    if frame.shape[:2] != WINDOW[::-1]:
        return None
    line = (frame[26:41, 16:138].min(axis=2) > 155).astype(np.uint8)
    matches = []
    for key, glyph in font.items():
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


def map_coordinates(frame, offset, reader):
    """通过地名偏移复核 OCR 坐标位数，读数异常时保留原地图名称。"""
    label = cv2.resize(frame[25:43, 18:137], None, fx=3, fy=3)
    result = reader(label, use_det=False, use_cls=False, use_rec=True)
    if not result.txts or len(result.txts) != 1 or result.scores[0] < .95:
        return None
    pair = re.fullmatch(r"[一-龥]+\[([0-9]{1,3})[,，]([0-9]{1,3})\]", result.txts[0])
    if not pair:
        return None
    a, b = pair.groups()
    # 中文字宽 12，数字宽 6。坐标每多一位，居中的地名左移 3 像素。
    # HDMI 画面中同一地名栏的横向定位可偏移 2 像素，仍小于一位数字的居中位移。
    if abs(offset - 3*(len(a)+len(b))) > 2:
        return None
    return int(a), int(b)
