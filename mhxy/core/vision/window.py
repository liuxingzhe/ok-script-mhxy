"""640×480 游戏画面中的固定界面特征。窗口用于定位及避让，地图投影仍由 tab_map 校验。"""
import cv2

from mhxy.core.checks import text_at
from mhxy.core.vision.templates import template


def _match(gray, key, roi, threshold=.84):
    """在指定区域内匹配窗口特征，返回画面坐标和得分。"""
    x, y, r, b = roi
    scores = cv2.matchTemplate(gray[y:b, x:r], template(f"windows/{key}.png"), cv2.TM_CCOEFF_NORMED)
    _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
    if score >= threshold:
        return x + dx, y + dy, score

def tracker_open(frame):
    """右侧任务追踪箭头的亮色上半部，朝右为展开，朝左为收起。"""
    if frame is None or frame.shape[:2] != (480, 640):
        return None
    gray = cv2.cvtColor(frame[115:124, 625:639], cv2.COLOR_BGR2GRAY)
    if gray[7:, 4:10].mean() < 165:
        return None
    left, right = gray[:6, 2:4].mean(), gray[:6, 10:12].mean()
    if max(left, right) > 175 and min(left, right) < 105:
        return bool(left > right)
    return None


def shop_anchor(gray):
    """定位货商标题。左标题被挡时，按右侧道具行囊标题反推。"""
    title = _match(gray, "shop", (125, 5, 250, 120))
    if title:
        return title
    if bag := _match(gray, "bag", (380, 5, 540, 120)):
        x, y, score = bag
        return x - 259, y, score


def shop_origin(boxes=(), *, frame=None):
    """返回交易控件相对标准布局的像素偏移，未识别时返回 None。"""
    if frame is not None:
        anchor = shop_anchor(cv2.cvtColor(frame[:120], cv2.COLOR_BGR2GRAY))
        if not anchor:
            return None
        dx, dy = anchor[0] - 168, anchor[1] - 44
        return (dx, dy) if -20 <= dx <= 20 and -15 <= dy <= 28 else None
    title = text_at(boxes, "^货商$", (130, 25, 250, 100))
    if not title:
        return None
    x, y = title.center()
    dx, dy = x - 187, y - 52
    if not text_at(boxes, "^单价$", (dx+145, dy+303, dx+193, dy+330)):
        return None
    if not (-20 <= dx <= 20 and -15 <= dy <= 28):
        return None
    return dx, dy


def has_window(hits):
    """复用当前帧已有的检测结果，不额外调用识别。"""
    return any(hit["name"].endswith("窗口") for hit in hits)


def window_hits(frame):
    """汇总当前帧的窗口模板命中结果。"""
    if frame.shape[:2] != (480, 640):
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hits = []

    def add(name, anchor, offset):
        x, y, score = anchor
        l, t, r, b = offset
        hits.append(dict(name=name, confidence=score,
                         xyxy=(max(0, x+l), max(0, y+t), min(640, x+r), min(480, y+b))))

    # 对话框右上角和左下角相距固定，光标遮挡其中一角时还能找到另一角。
    cross = _match(gray, "dialog", (516, 140, 640, 329))
    paper = _match(gray, "paper", (0, 295, 124, 480))
    if cross:
        add("对话窗口", cross, (-523, 0, 23, 175))
    elif paper:
        add("对话窗口", paper, (0, -154, 546, 21))
    if anchor := shop_anchor(gray):
        add("交易窗口", anchor, (-118, -2, 427, 395))
    if icon := _match(gray, "map", (0, 0, 350, 200)):
        add("地图窗口", icon, (0, 0, 38, 35))
    if flag := _match(gray, "flag", (0, 0, 210, 190)):
        add("飞行旗窗口", flag, (-12, -15, 549, 302))
    if entry := _match(gray, "entry", (210, 120, 640, 420)):
        add("输入窗口", entry, (-306, -103, 169, 43))
    return hits


def same_windows(before, after):
    """只比较窗口锚点，允许悬浮高亮和三像素定位抖动。"""
    old, new = window_hits(before), window_hits(after)
    return len(old) == len(new) and all(
        a["name"] == b["name"] and max(abs(x-y) for x, y in zip(a["xyxy"], b["xyxy"])) <= 3
        for a, b in zip(old, new))
