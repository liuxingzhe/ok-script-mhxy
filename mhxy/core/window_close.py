from random import randint


def close_areas(cross_x, title_y, title_span, footer_y=None):
    """按标题栏、底边、关闭按钮排序，给光标和移动偏差留出边距。"""
    areas = [(*title_span, title_y, "right")]
    if footer_y is not None:
        areas.append((cross_x-410, cross_x-165, footer_y, "right"))
    areas.append((cross_x, cross_x, title_y, "left"))
    return [(max(a, 40), min(b, 596), y, key) for a, b, y, key in areas
            if a <= 596 and b >= 40 and 28 <= y <= 436]


def close_window(areas, attempt):
    """只有明确还没按键时才换一个位置。"""
    from mhxy.core.mouse import TargetChanged

    if not areas:
        raise RuntimeError("没有安全的关窗位置")
    for index, (a, b, y, key) in enumerate(areas):
        try:
            return attempt(randint(a, b), y, key, index > 0)
        except TargetChanged:
            if index == len(areas)-1:
                raise
