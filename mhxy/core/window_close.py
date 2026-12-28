from random import getrandbits, randint

from mhxy.core.click import CLOSE
from mhxy.core.recovery import recover


def close_areas(cross_x, title_y, title_span, footer_y=None):
    """交易窗随机先右击标题或底部深色条，X 始终最后尝试。"""
    areas = [(*title_span, title_y, "right")]
    if footer_y is not None:
        x = cross_x - CLOSE["shop_cross"][0]
        a, b, _ = CLOSE["shop_footer"]
        areas.append((x+a, x+b, footer_y, "right"))
        if getrandbits(1):
            areas.reverse()
    areas.append((cross_x, cross_x, title_y, "left"))
    left, top, right, bottom = CLOSE["safe"]
    return [(max(a, left), min(b, right), y, key) for a, b, y, key in areas
            if a <= right and b >= left and top <= y <= bottom]


def close_window(areas, attempt):
    """只有明确还没按键时才换一个位置。"""
    from mhxy.core.mouse import TargetChanged

    if not areas:
        raise RuntimeError("没有安全的关窗位置")

    def close(index):
        a, b, y, key = areas[index]
        return attempt(randint(a, b), y, key, index > 0)

    return recover("关闭窗口", close, attempts=len(areas), errors=TargetChanged)
