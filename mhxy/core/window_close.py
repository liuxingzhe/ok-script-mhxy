from random import choices, getrandbits

from ok.feature.Box import Box
from mhxy.config.goods import REFERENCE_PRICES
from mhxy.core.click import CLOSE
from mhxy.core.ui_windows import shop_origin, tracker_open
from mhxy.core.recovery import recover


def close_box(rect, origin=(0, 0)):
    """把窗口相对矩形转成游戏内的实际点击框，硬件在框内选点。"""
    x, y, w, h = rect
    box = Box(origin[0]+x, origin[1]+y, w, h, name="关闭窗口")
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


def close_window(areas, attempt):
    """只有明确还没按键时才换一个位置。"""
    from mhxy.core.mouse import TargetChanged

    if not areas:
        raise RuntimeError("没有安全的关窗位置")
    # 先选一个下方区域，与标题随机换序。保留全部区域供地图复核，不增加重试次数。
    right = [(box, key) for box, key in areas if key == "right"]
    if len(right) > 1:
        lower = choices(right[1:], weights=[b.width*b.height for b, _ in right[1:]])[0]
        right = [right[0], lower]
        if getrandbits(1):
            right.reverse()
        areas = right + [area for area in areas if area[1] == "left"]

    def close(index):
        return attempt(*areas[index], index > 0)

    return recover("关闭窗口", close, attempts=len(areas), errors=TargetChanged)


def close_receipt(task, receipt, action, dialogs=()):
    """优先点提示文字，只有唯一对话框时才用正文上部，避开交易确认按钮。"""
    if len(dialogs) > 1 or not (receipt or dialogs):
        return False
    if not receipt:
        l, t, r, b = dialogs[0]["xyxy"]
        receipt = close_box(CLOSE["receipt"], ((l+r)//2, t+(b-t)//4))
    task._click_once(receipt, f"关闭{action}提示")
    return True


class WindowActions:
    """任务窗口操作。地图由 Walker 复核地图位置，共用 close_window。"""

    def _set_tracker(self, opened):
        from mhxy.core.mouse import TargetChanged
        from mhxy.core.vision import stalls_visible
        from mhxy.core.ui_windows import has_window

        # 同一按钮负责开关，只在确认方向后点一次，避免来回切换。
        box = close_box(CLOSE["tracker_toggle"])
        for attempt in range(3):
            self.next_frame()
            if self.npc_vision.captcha(self.frame):
                return
            current = tracker_open(self.frame)
            if current is opened:
                return
            if current is None and opened and attempt < 2:
                if attempt == 0 and stalls_visible(self.frame) and not has_window(
                        self.npc_vision.detect(self.frame, windows_only=True)):
                    self.executor.interaction.press_alt_h()
                    self.sleep(.4)
                    continue
                # 收起后箭头会自动隐藏，先悬停，下一帧确认方向后再点击。
                capture = self.executor.method
                mouse = capture.bot.hardware
                mouse.origin = capture.origin
                mouse.reference = self.frame
                left, top = capture.origin
                x, y = box.center()
                try:
                    mouse.move_verified(left+x, top+y, option_box=box)
                except TargetChanged:
                    # 悬停可能已唤出箭头，先重新读方向，不能盲点。
                    continue
                self.sleep(.2)
            elif current is not None:
                try:
                    self._click_once(box, "展开任务追踪" if opened else "收起任务追踪")
                except TargetChanged:
                    continue  # 按键尚未发出，重新核对箭头方向。
                self.wait_until(lambda: tracker_open(self.frame) is opened,
                                time_out=.45, settle_time=0)
                return

    def _close_shop(self, stock=None):
        origin = shop_origin(frame=self.frame)
        if origin is None:
            raise RuntimeError("无法确认货商窗口位置")
        dx, dy = origin
        areas = close_areas(close_box(CLOSE["shop_title"], origin),
                            close_box(CLOSE["shop_cross"], origin),
                            close_box(CLOSE["shop_footer"], origin),
                            *(close_box(rect, origin) for rect in CLOSE["shop_dark"]))

        def same_shop():
            pos = shop_origin(frame=self.frame)
            return pos and abs(pos[0]-dx) <= 3 and abs(pos[1]-dy) <= 3

        def attempt(box, key, retry):
            if retry:
                self.next_frame()
                if not same_shop():
                    raise RuntimeError("关窗期间货商窗口已变化")
            if stock is not None:
                capture = self.executor.method
                left, top = capture.origin
                x, y = box.center()
                capture.bot.hardware.move_verified(left+x, top+y, option_box=box)
                self._wait(lambda: self._stock() == stock and same_shop(),
                           "商品刷新或窗口变化，丢弃本次报价", timeout=15)
            self._click_once(box, "关闭货商", key=key)

        close_window(areas, attempt)
        self._wait(lambda: self.current_map() in REFERENCE_PRICES and shop_origin(frame=self.frame) is None, "货商窗口未关闭")
