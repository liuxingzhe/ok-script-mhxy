"""640×480 游戏画面中的固定界面特征。窗口只用于避让，地图投影仍由 tab_map 校验。"""
from functools import lru_cache

import cv2

from mhxy.core.templates import template_group


@lru_cache(maxsize=1)
def _templates():
    return template_group("windows")


def window_hits(frame):
    if frame.shape[:2] != (480, 640):
        return []
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    templates = _templates()
    hits = []

    def match(key, roi, threshold=.84):
        x, y, r, b = roi
        scores = cv2.matchTemplate(gray[y:b, x:r], templates[key], cv2.TM_CCOEFF_NORMED)
        _, score, _, (dx, dy) = cv2.minMaxLoc(scores)
        if score >= threshold:
            return x + dx, y + dy, score

    def add(name, anchor, offset):
        x, y, score = anchor
        l, t, r, b = offset
        hits.append(dict(name=name, confidence=score,
                         xyxy=(max(0, x+l), max(0, y+t), min(640, x+r), min(480, y+b))))

    # 对话框右上角和左下角相距固定，光标遮挡其中一角时还能找到另一角。
    cross = match("dialog", (516, 140, 640, 329))
    paper = match("paper", (0, 295, 124, 480))
    if cross:
        add("对话窗口", cross, (-523, 0, 23, 175))
    elif paper:
        add("对话窗口", paper, (0, -154, 546, 21))
    if title := match("shop", (125, 5, 250, 120)):
        add("交易窗口", title, (-118, -2, 427, 395))
    elif bag := match("bag", (380, 5, 540, 120)):
        add("交易窗口", bag, (-377, -2, 168, 395))
    if icon := match("map", (0, 0, 350, 200)):
        add("地图窗口", icon, (0, 0, 38, 35))
    if flag := match("flag", (0, 0, 210, 190)):
        add("飞行旗窗口", flag, (-12, -15, 549, 302))
    if entry := match("entry", (210, 120, 640, 420)):
        add("输入窗口", entry, (-306, -103, 169, 43))
    return hits


def same_windows(before, after):
    """只比较窗口锚点，允许悬浮高亮和三像素定位抖动。"""
    old, new = window_hits(before), window_hits(after)
    return len(old) == len(new) and all(
        a["name"] == b["name"] and max(abs(x-y) for x, y in zip(a["xyxy"], b["xyxy"])) <= 3
        for a, b in zip(old, new))
