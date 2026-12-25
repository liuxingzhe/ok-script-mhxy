import struct
from time import monotonic, sleep

import cv2
import serial

from mhxy.config.device import BAUD, PORT, SCREEN, WINDOW
from mhxy.core.vision import locations, template
from mhxy.core.tab_map import locate_tab


def cursor_tip(frame):
    hits = locations(frame, "cursor.png", .97)
    if len(hits) != 1:
        return None
    left, top, _, _ = cv2.boundingRect(template("cursor.png")[:, :, 3])
    return hits[0][0] + left, hits[0][1] + top


class Mouse:
    screen_width, screen_height = SCREEN

    def __init__(self, camera, vision, exit_event):
        self.camera = camera
        self.vision = vision
        self.exit_event = exit_event
        self.port = None
        self.origin = None
        self.reference = None

    def close(self):
        if self.port:
            self.port.close()
            self.port = None

    def _send(self, command, payload):
        if self.port is None:
            self.port = serial.Serial(PORT, BAUD, timeout=.5, write_timeout=.5)
        message = bytes([0x57, 0xAB, 0, command, len(payload)]) + payload
        self.port.reset_input_buffer()
        self.port.write(message + bytes([sum(message) & 255]))
        reply = self.port.read(7)
        if reply[:6] != bytes([0x57, 0xAB, 0, command | 0x80, 1, 0]) or sum(reply[:6]) & 255 != reply[6]:
            raise RuntimeError("CH9329 串口应答异常")

    def press_tab(self):
        self._key(0x2B)

    def press_f9(self):
        self._key(0x42)

    def _key(self, code):
        if self.exit_event.is_set():
            raise RuntimeError("已停止")
        try:
            self._send(2, bytes([0, 0, code, 0, 0, 0, 0, 0]))
        finally:
            self._send(2, bytes(8))

    def _move(self, x, y):
        if not (0 <= x < self.screen_width and 0 <= y < self.screen_height):
            raise RuntimeError("修正坐标越界")
        self._send(4, struct.pack("<BBHHB", 2, 0, x*4096//self.screen_width, y*4096//self.screen_height, 0))

    def _settled(self, previous):
        deadline = monotonic() + 2
        last = None
        while monotonic() < deadline and not self.exit_event.is_set():
            sample = self.camera.capture_hdmi()
            if sample is None:
                break
            frame = sample[0]
            tip = cursor_tip(frame)
            if tip is not None and tip != previous and tip == last:
                return tip, frame
            last = tip
        raise RuntimeError("无法确认光标新位置")

    def move_verified(self, x, y):
        """只移动光标并复核位置，返回实际落点和游戏画面。"""
        if self.origin is None:
            raise RuntimeError("尚未定位窗口")
        left, top = self.origin
        if not (left <= x < left + WINDOW[0] and top <= y < top + WINDOW[1]):
            raise ValueError("目标在游戏窗口外")
        sample = self.camera.capture_hdmi()
        if sample is None:
            raise RuntimeError("没有定位帧")
        windows = self.vision.extract_windows(sample[0], rescan=True)
        if len(windows) != 1 or (windows[0]["left"], windows[0]["top"]) != self.origin:
            raise RuntimeError("移动前未确认唯一游戏窗口")
        tip = cursor_tip(sample[0])
        if tip is None:
            raise RuntimeError("无法唯一定位初始光标")
        self.errors = []
        command_x, command_y = x, y
        frame = sample[0]
        for _ in range(4):
            if self.exit_event.is_set():
                raise RuntimeError("已停止")
            if max(abs(x-tip[0]), abs(y-tip[1])) > 2:
                self._move(command_x, command_y)
                tip, frame = self._settled(tip)
            dx, dy = x-tip[0], y-tip[1]
            self.errors.append((dx, dy))
            if max(abs(dx), abs(dy)) <= 2:
                break
            command_x += dx
            command_y += dy
        else:
            raise RuntimeError("光标修正三次仍超差")
        windows = self.vision.extract_windows(frame, rescan=True)
        if len(windows) != 1 or (windows[0]["left"], windows[0]["top"]) != self.origin:
            raise RuntimeError("光标移动后窗口已变化")
        return tip, windows[0]["frame"]

    def mouse_click(self, x, y, button="left"):
        if button != "left" or self.origin is None or self.reference is None:
            raise RuntimeError("缺少窗口原点或按键不支持")
        tip, window = self.move_verified(x, y)
        if self.vision.blocked(window) or self.exit_event.is_set():
            raise RuntimeError("点击前画面异常或任务已停止")
        final = self.camera.capture_hdmi()
        if final is None or cursor_tip(final[0]) != tip or self.exit_event.is_set():
            raise RuntimeError("点击前光标位置已变化")
        windows = self.vision.extract_windows(final[0], rescan=True)
        if len(windows) != 1 or (windows[0]["left"], windows[0]["top"]) != self.origin:
            raise RuntimeError("点击前窗口位置已变化")
        # 鼠标覆盖目标右下角，复查其左侧背景，防止对话消失后误点。
        left, top = self.origin
        u, v = x - left, y - top
        region = (slice(max(0, v-16), v+12), slice(max(0, u-28), u-2))
        if u < 12 or v < 4:
            raise RuntimeError("目标过于靠近边界")
        patch = windows[0]["frame"][region]
        reference = self.reference[region]
        panel = locate_tab(self.reference)
        if panel is not None:
            # 地图悬停坐标提示会覆盖目标上方；复核地图锚点及提示框下方的像素。
            if locate_tab(windows[0]["frame"]) != panel:
                raise RuntimeError("点击前地图已变化")
            patch = patch[-10:]
            reference = reference[-10:]
        if cv2.absdiff(patch, reference).mean() > 30 or self.exit_event.is_set():
            raise RuntimeError("点击前目标附近画面已变化")
        try:
            self._send(5, bytes([1, 1, 0, 0, 0]))
            sleep(.05)
        finally:
            self._send(5, bytes([1, 0, 0, 0, 0]))
        return tip
