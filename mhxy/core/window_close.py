from random import getrandbits, randint

from ok.feature.Box import Box
from mhxy.config.goods import REFERENCE_PRICES
from mhxy.core.click import CLICK, CLOSE
from mhxy.core.ui_windows import shop_origin, tracker_open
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


def close_receipt(task, receipt, action, dialogs=()):
    """优先点提示文字，只有唯一对话框时才用正文上部，避开交易确认按钮。"""
    if len(dialogs) > 1 or not (receipt or dialogs):
        return False
    if not receipt:
        l, t, r, b = dialogs[0]["xyxy"]
        sx, sy = CLOSE["receipt_ratio"]
        w, h = CLOSE["receipt_size"]
        receipt = Box(l+int((r-l)*sx)-w//2, t+int((b-t)*sy), w, h, name="交易提示")
    task._click_once(receipt, f"关闭{action}提示")
    return True


class WindowActions:
    """任务窗口操作。地图由 Walker 复核地图位置，共用 close_window。"""

    def _set_tracker(self, opened):
        # 同一按钮负责开关，只在确认方向后点一次，避免来回切换。
        for _ in range(3):
            self.next_frame()
            if self.npc_vision.captcha(self.frame):
                return
            current = tracker_open(self.frame)
            if current is opened:
                return
            if current is not None:
                self.click(*CLOSE["tracker_toggle"], name="展开任务追踪" if opened else "收起任务追踪")
                self.wait_until(lambda: tracker_open(self.frame) is opened,
                                time_out=.45, settle_time=0)
                return

    def _close_shop(self, stock=None):
        origin = shop_origin(frame=self.frame)
        if origin is None:
            raise RuntimeError("无法确认货商窗口位置")
        dx, dy = origin
        x, y = CLOSE["shop_cross"]
        areas = close_areas(dx+x, dy+y, tuple(dx+n for n in CLOSE["shop_title"]), dy+CLOSE["shop_footer"][2])

        def same_shop():
            pos = shop_origin(frame=self.frame)
            return pos and abs(pos[0]-dx) <= 3 and abs(pos[1]-dy) <= 3

        def attempt(x, y, key, retry):
            if retry:
                self.next_frame()
                if not same_shop():
                    raise RuntimeError("关窗期间货商窗口已变化")
            if stock is not None:
                capture = self.executor.method
                left, top = capture.origin
                capture.bot.hardware.move_verified(left+x, top+y, tolerance=CLICK["point_tolerance"], randomize=True)
                self._wait(lambda: self._stock() == stock and same_shop(),
                           "商品刷新或窗口变化，丢弃本次报价", timeout=15)
            if not self.click(x, y, key=key, name="关闭货商"):
                raise RuntimeError("货商窗口关闭点击未执行")

        close_window(areas, attempt)
        self._wait(lambda: self.current_map() in REFERENCE_PRICES and shop_origin(frame=self.frame) is None, "货商窗口未关闭")
