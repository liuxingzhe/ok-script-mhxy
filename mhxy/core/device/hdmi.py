from time import monotonic

from mhxy.config.device import TITLE_OFFSET, WINDOW
from mhxy.core.device.camera import Camera
from mhxy.core.device.mouse import Mouse
from mhxy.core.vision.detector import Vision, locations, single_window
from ok.device.capture_methods.base import BaseCaptureMethod


class Devices:
    def __init__(self, exit_event):
        self.capture = Camera()
        self.vision = Vision()
        self.hardware = Mouse(self.capture, self.vision, exit_event)

    def close(self):
        """释放 HDMI 设备和关联资源。"""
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
        self.frame_stamp = self.terrain_overlay = None
        self.decision_frame = None

    def connected(self):
        """检查采集会话是否仍在运行，不代表已经找到游戏窗口。"""
        return not self.exit_event.is_set()

    def timeout_reason(self):
        """仅诊断最新快照，推算的裁剪区域不用于操作。"""
        from mhxy.core.diagnostics import save_timeout

        snapshot = self.bot.capture.latest_frame()
        if snapshot is None:
            return "采集卡没有可用画面"
        full, _, stamp = snapshot
        if monotonic() - stamp > 2:
            return "采集卡没有新帧"
        hits = locations(full, "window_tab_logo.png", .90)
        if len(hits) != 1:
            return f"识别到 {len(hits)} 个游戏标题，需保留一个完整窗口"
        x, y = hits[0]
        left, top = x + TITLE_OFFSET[0], y + TITLE_OFFSET[1]
        w, h = WINDOW
        if not (0 <= left <= full.shape[1] - w and 0 <= top <= full.shape[0] - h):
            return "游戏窗口超出采集画面"
        if self.bot.vision.extract_windows(full, rescan=True):
            return "最新快照已定位窗口，等待新帧超时"
        reason = "已识别游戏标题，底部工具栏校验失败"
        save_timeout(full[top:top+h, left:left+w], reason, self.bot.vision)
        return reason

    def do_get_frame_wait(self, timeout):
        """在限定时间内等待可用游戏画面。"""
        deadline = monotonic() + timeout
        while not self.exit_event.is_set():
            frame = self.do_get_frame()
            if frame is not None or monotonic() + 0.016 >= deadline:
                return frame
            self.exit_event.wait(0.016)

    def do_get_frame(self):
        """从 HDMI 全屏画面定位并裁剪游戏窗口。"""
        previous = self.frame_id
        self.origin = self.decision_frame = None
        snapshot = self.bot.capture.capture_hdmi(with_metadata=True)
        if snapshot is None or self.exit_event.is_set():
            return None
        full, frame_id, stamp = snapshot
        if previous is not None and frame_id <= previous:
            return None
        self.frame_id, self.frame_stamp = frame_id, stamp
        return self.crop_window(full)

    def crop_window(self, full):
        """按标题和已校准的原点裁剪，实时采集和离线原帧共用。"""
        self.origin = None
        hardware = self.bot.hardware
        if full.shape[:2] != (hardware.screen_height, hardware.screen_width):
            return None
        origin, window = single_window(self.bot.vision, full)
        if window is None:
            return None
        if (window["width"], window["height"]) != self.window_size:
            return None
        x, y = origin
        w, h = self.window_size
        if not (0 <= x <= hardware.screen_width - w and 0 <= y <= hardware.screen_height - h):
            return None
        self.origin = origin
        self.decision_frame = window["frame"]
        return self.decision_frame


def open_hdmi(exit_event):
    """用同一退出信号创建双机采集和输入设备。"""
    return HdmiCapture(Devices(exit_event), exit_event, WINDOW)


def submit_hdmi(executor, capture, interaction, task_type):
    """仅在任务执行期间覆盖框架的采集和输入设备。"""
    from mhxy.core.device.ch9329 import CH9329Interaction
    if (not isinstance(capture, HdmiCapture) or not capture.connected()
            or not isinstance(interaction, CH9329Interaction)
            or interaction.capture is not capture or not interaction.enabled):
        raise RuntimeError("需要同一套已启用的 HDMI 采集和 CH9329 输入")
    task = task_type(executor, None)
    task.bind_hdmi(capture, interaction)
    return executor.submit(task.run, name=task.name, capture=capture, interaction=interaction)
