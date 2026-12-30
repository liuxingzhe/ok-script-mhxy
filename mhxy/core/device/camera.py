import logging
from threading import Condition, Event, Thread
from time import monotonic

import cv2

from mhxy.config.device import CAMERA, SCREEN


class FrameRate:
    """根据实际收到的帧数每秒更新一次。"""
    def __init__(self):
        self.start = None
        self.count = 0
        self.fps = 0.

    def tick(self, now):
        """按收到帧的时间更新实际采集帧率。"""
        if self.start is None:
            self.start = now
            return
        self.count += 1
        if now - self.start >= 1:
            self.fps = self.count / (now - self.start)
            self.count = 0
            self.start = now


class Camera:
    """单线程独占采集卡，只保留最新一张只读原帧。"""

    def __init__(self):
        self.ready = Condition()  # 采集线程发布新帧、发生异常或关闭时唤醒等待读者
        self.stop = Event()
        self.worker = None
        self.error = None
        self.sequence = 0  # 读取成功即递增，帧号变化不保证画面内容变化
        self.latest = None  # 最新只读全屏图、帧号和单调时钟秒数
        self.rate = FrameRate()

    def _read(self):
        """同一采集线程释放后再重连，等待期间绝不沿用旧帧。"""
        for attempt in range(3):
            if self.stop.is_set():
                return
            try:
                self._stream()
                return
            except Exception as exc:
                with self.ready:
                    self.latest = None
                    if not isinstance(exc, ConnectionError) or attempt == 2:
                        self.error = RuntimeError(str(exc)) if isinstance(exc, ConnectionError) else exc
                        self.ready.notify_all()
                        return
                logging.warning("%s，准备第 %s 次重连", exc, attempt+1)
                self.stop.wait(.4)

    def _stream(self):
        """独占采集设备并发布最新全屏帧，退出时释放设备。"""
        device = cv2.VideoCapture(CAMERA, cv2.CAP_DSHOW)
        try:
            if not device.isOpened():
                raise ConnectionError(f"无法打开 HDMI 设备 {CAMERA}，检查 MHXY_CAMERA")
            device.set(cv2.CAP_PROP_FRAME_WIDTH, SCREEN[0])
            device.set(cv2.CAP_PROP_FRAME_HEIGHT, SCREEN[1])
            device.set(cv2.CAP_PROP_FPS, 60)  # 请求值，实际速度由读帧统计
            failed_since = None
            while not self.stop.is_set():
                ok, frame = device.read()
                stamp = monotonic()
                if not ok or frame is None or not frame.size:
                    if failed_since is None:
                        failed_since = stamp
                        with self.ready:
                            self.latest = None
                    if stamp - failed_since >= 1:
                        raise ConnectionError(f"HDMI 设备 {CAMERA} 连续 1 秒未读到帧，请检查设备占用和信号")
                    self.stop.wait(.02)
                    continue
                if frame.shape[1::-1] != SCREEN:
                    raise RuntimeError(f"HDMI 设备 {CAMERA} 实际尺寸 {frame.shape[1::-1]}，需要 {SCREEN}")
                failed_since = None
                self.rate.tick(stamp)
                frame.setflags(write=False)
                with self.ready:
                    self.sequence += 1
                    self.latest = (frame, self.sequence, stamp)
                    self.ready.notify_all()
        finally:
            device.release()

    def latest_frame(self):
        """立即返回采集中的最新只读快照，尚未启动时返回 None。"""
        with self.ready:
            if self.error:
                raise self.error
            return None if self.stop.is_set() else self.latest

    def wait_frame(self, after=None, timeout=3):
        """等待帧号超过 after，省略时从本次请求开始等。"""
        with self.ready:
            if self.stop.is_set():
                return None
            if after is None:
                after = self.sequence
            if self.worker is None:
                self.worker = Thread(target=self._read, daemon=True)
                self.worker.start()
            self.ready.wait_for(lambda: self.sequence > after or self.error or self.stop.is_set(), timeout)
            if self.error:
                raise self.error
            if self.sequence <= after or self.stop.is_set():
                return None
            return self.latest

    def capture_hdmi(self, *, with_metadata=True):
        """等待新帧，默认保留帧号和时间，关闭元数据时返回图像副本。"""
        sample = self.wait_frame()
        if sample is None or with_metadata:
            return sample
        return sample[0].copy()

    def close(self):
        """请求停止采集，通知所有读者并等待采集线程退出。"""
        self.stop.set()
        with self.ready:
            self.ready.notify_all()
        if self.worker:
            self.worker.join(timeout=3)
