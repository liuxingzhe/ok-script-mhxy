from threading import Condition, Event, Thread
from time import monotonic

import cv2

from mhxy.config.device import CAMERA, SCREEN


class Camera:
    """单线程独占采集卡，消费者只取请求后的帧。"""

    def __init__(self):
        self.ready = Condition()
        self.stop = Event()
        self.worker = None
        self.error = None
        self.sequence = 0
        self.latest = None

    def _read(self):
        device = cv2.VideoCapture(CAMERA, cv2.CAP_DSHOW)
        try:
            if not device.isOpened():
                raise RuntimeError(f"无法打开 HDMI 设备 {CAMERA}，检查 MHXY_CAMERA")
            device.set(cv2.CAP_PROP_FRAME_WIDTH, SCREEN[0])
            device.set(cv2.CAP_PROP_FRAME_HEIGHT, SCREEN[1])
            while not self.stop.is_set():
                ok, frame = device.read()
                if not ok or frame.shape[1::-1] != SCREEN:
                    raise RuntimeError(f"采集失败或画面尺寸不符，需要 {SCREEN}")
                with self.ready:
                    self.sequence += 1
                    self.latest = (frame, self.sequence, monotonic())
                    self.ready.notify_all()
        except Exception as exc:
            with self.ready:
                self.error = exc
                self.ready.notify_all()
        finally:
            device.release()

    def capture_hdmi(self, *, with_metadata=True):
        with self.ready:
            if self.worker is None:
                self.worker = Thread(target=self._read, daemon=True)
                self.worker.start()
            previous = self.sequence
            self.ready.wait_for(lambda: self.sequence > previous or self.error or self.stop.is_set(), 3)
            if self.error:
                raise self.error
            if self.sequence == previous or self.stop.is_set():
                return None
            frame, sequence, timestamp = self.latest
            return (frame.copy(), sequence, timestamp) if with_metadata else frame.copy()

    def close(self):
        self.stop.set()
        with self.ready:
            self.ready.notify_all()
        if self.worker:
            self.worker.join(timeout=3)
