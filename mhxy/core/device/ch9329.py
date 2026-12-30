import logging

from mhxy.core.recovery import confirm_window
from mhxy.core.vision.detector import single_window
from mhxy.core.vision.window import has_window, shop_origin
from ok.device.interaction_methods.base import BaseInteraction


class CH9329Interaction(BaseInteraction):
    """双机导航和领票输入；每个决策帧最多提交一次。"""

    def __init__(self, capture, *, enabled=False):
        super().__init__(capture)
        self.enabled = enabled
        self.last_click_frame = None

    def click(self, x=-1, y=-1, *, key="left", map_target=None, map_area=None, option_box=None, expected_panel=None, **_):
        """将游戏内落点交给硬件执行，提交结果不明时禁止重发。"""
        if not self.enabled or self.capture.exit_event.is_set():
            raise RuntimeError("CH9329 输入未启用或已停止")
        origin, frame_id = self.capture.origin, self.capture.frame_id
        width, height = self.capture.window_size
        if origin is None or frame_id == self.last_click_frame or not (0 <= x < width and 0 <= y < height):
            raise RuntimeError("点击没有有效的新决策帧，或坐标越界")
        reference = self.capture.decision_frame

        def read():
            frame = self.capture.get_frame()
            return self.capture.origin, frame

        frame = confirm_window(origin, read, self.capture.exit_event)
        bot = self.capture.bot
        vision = bot.vision
        if vision.captcha(frame):
            raise RuntimeError("发现验证码，停止并等待人工处理")
        if self.capture.exit_event.is_set():
            raise RuntimeError("CH9329 输入已停止")
        self.last_click_frame = self.capture.frame_id
        bot.hardware.reference = reference
        bot.hardware.origin = origin
        options = {"map_target": map_target} if map_target is not None else {}
        if expected_panel is not None:
            options["expected_panel"] = expected_panel
        if map_area is not None:
            options["map_area"] = map_area
        if option_box is not None:
            options["option_box"] = option_box
        if bot.hardware.mouse_click(origin[0] + int(x), origin[1] + int(y), button=key, **options) is None:
            raise RuntimeError("CH9329 未确认点击，停止且不重复提交")

    def press_tab(self, expected_panel=None):
        """核对当前面板状态后切换地图。"""
        if expected_panel is None:
            full = self._check_keyboard(None)
            self.capture.bot.hardware.focus_window(self.capture.origin, full)
        self._check_keyboard(expected_panel)
        self.capture.bot.hardware.press_tab()

    def press_f9(self):
        """切换玩家显示并记录按键发送情况。"""
        self._hide("F9", self.capture.bot.hardware.press_f9)

    def press_alt_h(self):
        """切换摊位显示并记录按键发送情况。"""
        self._hide("Alt+H", self.capture.bot.hardware.press_alt_h)

    def _hide(self, name, send):
        """处理遮挡并记录实际发出的快捷键。"""
        self._check_keyboard(None)
        send()
        logging.getLogger("mhxy.background").info("遮挡处理已发送 %s", name)
        trace = self.capture.bot.hardware.trace
        if trace is not None:
            trace.data.setdefault("已发送按键", []).append(name)

    def escape_battle(self):
        """在战斗中请求硬件执行逃跑操作。"""
        if not self.enabled or self.capture.exit_event.is_set() or self.capture.origin is None:
            raise RuntimeError("无法确认战斗窗口")
        mouse = self.capture.bot.hardware
        mouse.origin = self.capture.origin
        mouse.escape_battle()

    def enter_quantity(self, origin, count):
        """核对交易窗位置后输入指定件数。"""
        self._check_keyboard(None, shop=origin)
        self.capture.bot.hardware.enter_quantity(count)

    def _check_keyboard(self, expected_panel, *, shop=None):
        """按预期面板检查画面，避免按键发给错误窗口。"""
        from mhxy.core.navigation.tab_map import locate_tab

        if not self.enabled or self.capture.exit_event.is_set():
            raise RuntimeError("未启用键盘输入")
        bot = self.capture.bot
        origin = self.capture.origin
        if origin is None:
            raise RuntimeError("无法确认窗口")

        def read():
            sample = bot.capture.capture_hdmi()
            if sample is None:
                return None, None
            actual, window = single_window(bot.vision, sample[0], rescan=True)
            return actual, (sample[0], window["frame"]) if window is not None else None

        full, frame = confirm_window(origin, read, self.capture.exit_event)
        if bot.vision.captcha(frame) or locate_tab(frame, expected_panel) != expected_panel:
            raise RuntimeError("键盘操作前画面不符合预期")
        if shop is not None:
            if shop_origin(frame=frame) != shop:
                raise RuntimeError("输入数量前交易窗口已变化")
        elif expected_panel is None and has_window(bot.vision.detect(frame, windows_only=True)):
            raise RuntimeError("存在遮挡窗口")
        return full
