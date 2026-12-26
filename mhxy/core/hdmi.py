from ok.device.capture_methods.base import BaseCaptureMethod

from mhxy.config.device import WINDOW
from mhxy.core.camera import Camera
from mhxy.core.mouse import Mouse
from mhxy.core.vision import Vision


class Devices:
    def __init__(self, exit_event):
        self.capture = Camera()
        self.vision = Vision()
        self.hardware = Mouse(self.capture, self.vision, exit_event)

    def close(self):
        self.hardware.close()
        self.capture.close()


class HdmiCapture(BaseCaptureMethod):
    """将 HDMI 原帧裁成唯一完整的游戏窗口，记录同一帧的全屏原点。"""

    name = "HDMI"
    foreground_only = True

    def __init__(self, bot, exit_event, window_size):
        super().__init__()
        self.bot = bot
        self.exit_event = exit_event
        self.window_size = window_size
        self.origin = self.frame_id = None
        self.decision_frame = None

    def connected(self):
        return not self.exit_event.is_set()

    def do_get_frame(self):
        previous = self.frame_id
        self.origin = self.decision_frame = None
        snapshot = self.bot.capture.capture_hdmi(with_metadata=True)
        if snapshot is None or self.exit_event.is_set():
            return None
        full, frame_id, _ = snapshot
        if previous is not None and frame_id <= previous:
            return None
        self.frame_id = frame_id
        frame = self.crop_window(full)
        trace = getattr(self.bot.hardware, "trace", None)
        if trace is not None:
            if "before_f9" in trace.frames:
                trace.record("after_f9", frame, frame_id, self.origin)
            if trace.clicked:
                trace.record("after", frame, frame_id, self.origin)
        return frame

    def crop_window(self, full):
        """按双锚点裁剪；实时采集和离线原帧共用。"""
        self.origin = None
        hardware = self.bot.hardware
        if full.shape[:2] != (hardware.screen_height, hardware.screen_width):
            return None
        windows = self.bot.vision.extract_windows(full)
        if len(windows) != 1:
            return None
        window = windows[0]
        if (window["width"], window["height"]) != self.window_size:
            return None
        x, y = window["left"], window["top"]
        w, h = self.window_size
        if not (0 <= x <= hardware.screen_width - w and 0 <= y <= hardware.screen_height - h):
            return None
        self.origin = x, y
        self.decision_frame = window["frame"]
        return self.decision_frame


def open_hdmi(exit_event):
    return HdmiCapture(Devices(exit_event), exit_event, WINDOW)
