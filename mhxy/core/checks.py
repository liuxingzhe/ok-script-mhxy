import re

import cv2
import numpy as np


def scene_still(before, after):
    """比较游戏中部地形，避开顶部 HUD、右侧任务栏与底部聊天框。"""
    def tiles(frame):
        gray = cv2.cvtColor(frame[92:308, 72:456], cv2.COLOR_BGR2GRAY)
        return gray.reshape(3, 72, 6, 64).transpose(0, 2, 1, 3)

    a, b = tiles(before), tiles(after)
    changed = (np.abs(a.astype(np.int16) - b) > 14).mean(axis=(2, 3))
    # 无纹理地块不能证明静止。左右两侧都要有足够的稳定地形。
    still = (changed < .12) & (a.std(axis=(2, 3)) > 10)
    return still[:, :3].sum() >= 3 and still[:, 3:].sum() >= 3


def text_at(boxes, pattern, bounds):
    left, top, right, bottom = bounds
    matches = []
    for box in boxes:
        x, y = box.center()
        if left <= x < right and top <= y < bottom and re.search(pattern, box.name):
            matches.append(box)
    return matches[0] if len(matches) == 1 else None


def stable(check):
    previous = None

    def confirm():
        nonlocal previous
        value = check()
        matched = value and value == previous
        previous = value
        return value if matched else None

    return confirm
