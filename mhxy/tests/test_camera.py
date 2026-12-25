from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch

import numpy as np

from mhxy.core.camera import Camera, FrameRate
from mhxy.core.vision import Vision


def test_measured_frame_rate():
    rate = FrameRate()
    for i in range(31):
        rate.tick(i / 30)
    assert rate.fps == 30


def test_latest_and_next_are_distinct():
    camera = Camera()
    camera.worker = Mock()
    assert camera.latest_frame() is None
    camera.latest = (object(), 7, 1.)
    camera.sequence = 7
    assert camera.latest_frame() is camera.wait_frame(6)
    assert camera.wait_frame(7, timeout=0) is None
    assert camera.wait_frame(timeout=0) is None
    camera.close()
    assert camera.latest_frame() is None


def test_same_frame_shared_during_inference():
    vision = Vision()
    entered, release = Event(), Event()
    frame = np.zeros((32, 32, 3), np.uint8)
    frame.flags.writeable = False

    def detect(image):
        entered.set()
        assert release.wait(2)
        return [{"name": "商人"}]

    with patch.object(vision, "_detect", side_effect=detect) as model, ThreadPoolExecutor(2) as pool:
        first = pool.submit(vision.detect, frame)
        assert entered.wait(2)
        second = pool.submit(vision.detect, frame)
        release.set()
        first.result()[0]["name"] = "changed"
        assert second.result()[0]["name"] == "商人"
        assert model.call_count == 1
        another = frame.copy()
        another.flags.writeable = False
        vision.detect(another)
        assert model.call_count == 2


def test_roi_and_window_cache():
    vision = Vision()
    frame = np.zeros((64, 64, 3), np.uint8)
    frame.flags.writeable = False
    vision._texts = Mock(return_value=["帮派"])
    vision.texts(frame[:20])
    vision.texts(frame[:20])
    vision.texts(frame[1:21])
    assert vision._texts.call_count == 2
    vision._find_windows = Mock(return_value=[])
    vision.extract_windows(frame)
    vision.extract_windows(frame)
    vision.extract_windows(frame, rescan=True)
    assert vision._find_windows.call_count == 2

