from random import choices

from ok.feature.Box import Box
from mhxy.config.goods import REFERENCE_PRICES
from mhxy.core.click import CLOSE
from mhxy.core.checks import stable
from mhxy.core.ui_windows import shop_origin, tracker_open
from mhxy.core.recovery import TargetChanged, recover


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


def close_window(areas, attempt):
    """按可用面积抽取两个不同的右键区域，最后备用 X。只重试未发送的点击。"""
    if not areas:
        raise RuntimeError("没有安全的关窗位置")
    right = [box for box, key in areas if key == "right"]
    cross = next((box for box, key in areas if key == "left"), None)
    tries = min(2, len(right)) + int(cross is not None)

    def close(index):
        if index < 2 and right:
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


class WindowActions:
    """任务窗口操作。地图由 Walker 复核地图位置，共用 close_window。"""

    def _set_tracker(self, opened):
        """将任务追踪切换到指定展开状态，并检查画面反馈。"""
        from mhxy.core.vision import stalls_visible
        from mhxy.core.ui_windows import has_window

        # 同一按钮负责开关，只在确认方向后点一次，避免来回切换。
        box = close_box(CLOSE["tracker_toggle"], name="任务追踪")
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

    def _close_shop(self):
        """通过交易窗关闭区域退出，等待返回游戏场景。"""
        origin = shop_origin(frame=self.frame)
        if origin is None:
            origin = self._wait(lambda: shop_origin(frame=self.frame), "无法确认货商窗口位置", timeout=1)
        areas = close_areas(close_box(CLOSE["shop_title"], origin),
                            close_box(CLOSE["shop_cross"], origin),
                            close_box(CLOSE["shop_footer"], origin),
                            *(close_box(rect, origin) for rect in CLOSE["shop_dark"]))

        def attempt(box, key, retry):
            if retry:
                self.next_frame()
                if shop_origin(frame=self.frame) != origin:
                    raise RuntimeError("关窗期间货商窗口已变化")
            # 硬件移动后统一复核窗口锚点，无需先悬停再移动一次。
            self._click_once(box, "关闭货商", key=key)

        close_window(areas, attempt)
        self._wait(stable(lambda: shop_origin(frame=self.frame) is None and self.current_map() in REFERENCE_PRICES),
                   "货商窗口未关闭")
