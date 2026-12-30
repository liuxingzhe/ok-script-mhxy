"""从游戏光标上方的白框黄字读取 TAB 坐标。"""
from functools import lru_cache

import cv2
import numpy as np

from mhxy.core.vision.templates import template


def _features(gray):
    """将灰度亮度归一化为悬停数字匹配特征。"""
    return np.clip((gray.astype(np.float32) - 75) / 140, 0, 1)


@lru_cache(maxsize=1)
def _digits():
    """准备按数字顺序排列的悬停坐标模板。"""
    return _features(np.stack([template(f"digits/{i}.png") for i in range(10)]))


def read_hover(frame, tip):
    """只接受紧邻光标、宽度与数字位数相符的唯一提示框。"""
    if tip is None:
        return None
    x, y = tip
    if y < 37 or x < 46 or x + 46 >= frame.shape[1]:
        return None
    roi = frame[y-37:y, x-46:x+47]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    white = gray > 160
    boxes = []
    for top in range(12):
        if white[top].sum() < 38 or white[top+25].sum() < 38:
            continue
        edges = np.flatnonzero(white[top+4:top+22].sum(axis=0) >= 16)
        for left in edges[edges < 26]:
            for right in edges[edges > 66]:
                if right-left not in (50, 58, 66, 74, 82) or abs(left+right-92) > 10:
                    continue
                if white[[top, top+25], left+5:right-4].mean() >= .94:
                    boxes.append((top, left, right))
    if len(boxes) != 1:
        return None
    top, left, right = boxes[0]
    area = roi[top+5:top+19, left+9:right-9]
    b, g, r = cv2.split(area)
    if ((r > 160) & (g > 160) & (b < 145)).sum() < 20:
        return None
    cells = gray[top+6:top+20, left+9:right-9].reshape(14, -1, 8).transpose(1, 0, 2)
    # 逗号和其后的空格占两个字宽。
    commas = [i for i in range(1, len(cells)-2)
              if cells[i, 10:13, 4:6].mean() > 145 and cells[i, :9, 2:7].mean() < 100
              and cells[i+1, :, 1:7].mean() < 100]
    if len(commas) != 1:
        return None
    sep = commas[0]
    # X 坐标字形相对 Y 坐标右移一个像素。
    cells[:sep] = np.roll(cells[:sep], -1, axis=2)
    values = []
    for group in (cells[:sep], cells[sep+2:]):
        if not 1 <= len(group) <= 3:
            return None
        value = 0
        for cell in group:
            errors = np.mean((_digits() - _features(cell[:11]))**2, axis=(1, 2))
            best, second = errors.argsort()[:2]
            if errors[best] > .065 or errors[second]-errors[best] < .018:
                return None
            value = value*10 + int(best)
        values.append(value)
    return tuple(values)

