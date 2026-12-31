from math import hypot
from random import choices
from time import monotonic

from mhxy.core.interaction.click import CLOSE
from mhxy.core.recovery import TargetChanged, recover
from mhxy.core.vision.window import tracker_open
from ok.feature.Box import Box


def close_box(rect, origin=(0, 0), *, name="关闭窗口"):
    """把窗口相对矩形转成游戏内的实际点击框，硬件在框内选点。"""
    x, y, w, h = rect
    box = Box(origin[0]+x, origin[1]+y, w, h, name=name)
    box.click_ratio = (0, 0, 1, 1)
    return box


def close_areas(title, cross, *lower):
    """裁剪到安全区。标题和底部右键，X 最后左键。"""
    candidates = [(box, "right") for box in (title, *lower)]
    candidates.append((cross, "left"))
    left, top, width, height = CLOSE["safe"]
    areas = []
    for box, key in candidates:
        x, y = max(left, box.x), max(top, box.y)
        r = min(left+width, box.x+box.width)
        b = min(top+height, box.y+box.height)
        if x < r and y < b:
            areas.append((close_box((x, y, r-x, b-y)), key))
    return areas


def close_window(areas, attempt, capture=None, *, include_title=False):
    """优先就近右键大块空白。只重试未发送的点击，最后备用 X。"""
    width, height = CLOSE["min_area_size"]
    right = [b for b, key in areas if key == "right" and b.width >= width and b.height >= height]
    cross = next((box for box, key in areas if key == "left"), None)
    tries = min(2, len(right)) + int(cross is not None)
    if not tries:
        raise RuntimeError("没有安全的关窗位置")

    def close(index):
        if index < 2 and right:
            last = capture.bot.hardware.last_tip if capture is not None else None
            if isinstance(last, tuple) and last[0] == capture.origin and monotonic()-last[2] <= 5:
                x, y = last[1]
                def distance(b):
                    return hypot(max(b.x-x, 0, x-b.x-b.width+1), max(b.y-y, 0, y-b.y-b.height+1))

                box = min(right, key=distance)
                # 地图标题与下方深色栏相邻，距离相差一行内时两者都可选。
                title = areas[0][0]
                if (include_title and box is not title and title in right and distance(box) > 0
                        and distance(title) <= distance(box) + title.height):
                    box = choices([title, box], weights=[title.width*title.height, box.width*box.height])[0]
            else:
                box = choices(right, weights=[b.width*b.height for b in right])[0]
            right.remove(box)
            return attempt(box, "right", index > 0)
        return attempt(cross, "left", index > 0)

    return recover("关闭窗口", close, attempts=tries, errors=TargetChanged)


def close_receipt(task, receipt, action, dialogs=()):
    """优先点提示文字，只有唯一对话框时才用正文上部，避开交易确认按钮。"""
    if len(dialogs) > 1 or not (receipt or dialogs):
        return False
    if not receipt:
        l, t, r, b = dialogs[0]["xyxy"]
        receipt = close_box(CLOSE["receipt"], ((l+r)//2, t+(b-t)//4), name="关闭提示")
    task._click_once(receipt, f"关闭{action}提示")
    return True


def open_tracker(task):
    """只在确认收起时展开任务追踪，发送后不连点开关。"""
    from mhxy.core.vision.scene import stalls_visible
    from mhxy.core.vision.window import has_window

    # 同一按钮负责开关，只在确认方向后点一次，避免来回切换。
    box = close_box(CLOSE["tracker_toggle"], name="任务追踪")
    for attempt in range(3):
        task.next_frame()
        if task.npc_vision.captcha(task.frame):
            return
        current = tracker_open(task.frame)
        if current is True:
            return
        if current is None and attempt < 2:
            if attempt == 0 and stalls_visible(task.frame) and not has_window(
                    task.npc_vision.detect(task.frame, windows_only=True)):
                task.executor.interaction.press_alt_h()
                task.sleep(.4)
                continue
            # 收起后箭头会自动隐藏，先悬停，下一帧确认方向后再点击。
            capture = task.executor.method
            mouse = capture.bot.hardware
            mouse.origin = capture.origin
            mouse.reference = task.frame
            left, top = capture.origin
            x, y = box.center()
            try:
                mouse.move_verified(left+x, top+y, option_box=box)
            except TargetChanged:
                # 悬停可能已唤出箭头，先重新读方向，不能盲点。
                continue
            task.sleep(.2)
        elif current is False:
            try:
                task._click_once(box, "展开任务追踪")
            except TargetChanged:
                continue  # 按键尚未发出，重新核对箭头方向。
            task.wait_until(lambda: tracker_open(task.frame) is True, time_out=.8, settle_time=0)
            return
