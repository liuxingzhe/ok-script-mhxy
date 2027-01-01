"""无需连接硬件，检查分段、漏帧补偿和视频封装。"""
import csv
from threading import Event

import cv2
import numpy as np
import pytest

from mhxy.tools import record_hdmi as recorder


def test_record_segments(tmp_path, monkeypatch):
    monkeypatch.setattr(recorder, "SEGMENT", 1)
    monkeypatch.setattr(recorder, "MIN_FREE_GB", 0)
    stop = Event()
    frame = np.zeros((1080, 1920, 3), np.uint8)

    class Camera:
        closed = False

        def wait_frame(self, after, timeout):
            if after == 62:
                stop.set()
                return None
            seq = after + (2 if after == 2 else 1)
            return frame, seq, 100 + (seq - 1) / 60

        def close(self):
            self.closed = True

    folder = tmp_path / "录制"
    camera = Camera()
    assert recorder.record(camera, stop, folder) == 62
    assert camera.closed
    with (folder / "frames.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 62
    assert [r["camera_seq"] for r in rows[:4]] == ["1", "2", "2", "4"]
    for name, count in [("001.mp4", 60), ("002.mp4", 2)]:
        video = cv2.VideoCapture(str(folder / name))
        try:
            assert video.get(cv2.CAP_PROP_FRAME_COUNT) == count
            assert video.get(cv2.CAP_PROP_FPS) == 60
            assert video.read()[1].shape == frame.shape
        finally:
            video.release()

    stop.clear()
    monkeypatch.setattr(camera, "wait_frame", lambda **kwargs: None)
    with pytest.raises(RuntimeError, match="未收到 HDMI"):
        recorder.record(camera, stop, tmp_path / "empty")
