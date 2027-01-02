import re

import cv2
import numpy as np


def scene_shifted(before, after):
    """检测大块背景一致平移，局部人物动画或低纹理不足以证明移动。"""
    def gray(frame):
        return cv2.cvtColor(frame[92:308, 72:456], cv2.COLOR_BGR2GRAY).astype(np.float32)

    a, b = gray(before), gray(after)
    if min(a.std(), b.std()) < 10:
        return False
    (dx, dy), score = cv2.phaseCorrelate(a, b)
    return score >= .3 and max(abs(dx), abs(dy)) >= 4


def scene_still(before, after):
    """比较游戏中部地形，避开顶部 HUD、右侧任务栏与底部聊天框。"""
    def tiles(frame):
        gray = cv2.cvtColor(frame[92:308, 72:456], cv2.COLOR_BGR2GRAY)
        return gray.reshape(3, 72, 6, 64).transpose(0, 2, 1, 3)

    a, b = tiles(before), tiles(after)
    changed = (np.abs(a.astype(np.int16) - b) > 14).mean(axis=(2, 3))
    # 无纹理地块不能证明静止。左右两侧都要有足够的稳定地形。
    still = (changed < .12) & (a.std(axis=(2, 3)) > 10)
    if still[:, :3].sum() >= 3 and still[:, 3:].sum() >= 3:
        return True

    # 人群和坐骑会覆盖大块地面。只在左、中、右都有多处纹理保持原位时接受。
    def patches(frame):
        gray = cv2.cvtColor(frame[80:320, 32:464], cv2.COLOR_BGR2GRAY)
        return gray.reshape(10, 24, 18, 24).transpose(0, 2, 1, 3)

    a, b = patches(before), patches(after)
    changed = (np.abs(a.astype(np.int16) - b) > 14).mean(axis=(2, 3))
    fixed = (changed < .08) & (a.std(axis=(2, 3)) > 10)
    return all(part.sum() >= 4 and part.any(axis=1).sum() >= 2
               for part in np.split(fixed, 3, axis=1))


def text_at(boxes, pattern, bounds):
    """按文字中心和正则筛选 OCR 框，只接受唯一结果。"""
    left, top, right, bottom = bounds
    matches = []
    for box in boxes:
        x, y = box.center()
        if left <= x < right and top <= y < bottom and re.search(pattern, box.name):
            matches.append(box)
    return matches[0] if len(matches) == 1 else None


def stable(check):
    """连续两次取得相同且非空的结果才返回，由调用者负责更新画面。"""
    previous = None

    def confirm():
        nonlocal previous
        value = check()
        matched = value and value == previous
        previous = value
        return value if matched else None

    return confirm


def check_ratio(values):
    """检查点击区域比例是否位于单位矩形内且有正面积。"""
    l, t, r, b = values
    if not (0 <= l < r <= 1 and 0 <= t < b <= 1):
        raise ValueError(f"点击比例无效 {values}")
