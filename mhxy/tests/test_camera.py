from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from mhxy.core.device.camera import Camera, FrameRate
from mhxy.core.vision.detector import Vision


def test_empty_frame_recovers_without_reusing_old_frame():
    camera = Camera()
    camera.latest = (object(), 0, 0.)
    frame = np.zeros((1080, 1920, 3), np.uint8)

    def samples():
        yield False, None
        assert camera.latest_frame() is None
        camera.stop.set()
        yield True, frame

    with patch("mhxy.core.device.camera.cv2.VideoCapture") as device:
        device.return_value.read.side_effect = samples()
        camera._read()
    assert camera.error is None and camera.latest[0] is frame


@pytest.mark.parametrize("sample,reason", [
    ((False, None), "未读到帧"),
    ((True, np.zeros((480, 640, 3), np.uint8)), "640, 480"),
])
def test_capture_failure_reason(sample, reason):
    camera = Camera()
    with patch("mhxy.core.device.camera.cv2.VideoCapture") as device, patch(
            "mhxy.core.device.camera.monotonic", side_effect=[0., 1.]*3):
        device.return_value.read.return_value = sample
        with patch.object(camera.stop, "wait"):
            camera._read()
    with pytest.raises(RuntimeError, match=reason):
        camera.latest_frame()
    assert device.return_value.release.call_count == (3 if not sample[0] else 1)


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



def test_disconnect_releases_device_before_retry():
    camera = Camera()
    camera.latest = (object(), 12, 1.)
    with patch("mhxy.core.device.camera.cv2.VideoCapture") as device, patch.object(camera.stop, "wait"):
        device.return_value.isOpened.side_effect = [False, True]

        def fresh():
            assert camera.latest is None
            device.return_value.release.assert_called_once()
            camera.stop.set()
            return True, np.zeros((1080, 1920, 3), np.uint8)

        device.return_value.read.side_effect = fresh
        camera._read()
    assert camera.error is None and camera.latest[1] == 1
    assert device.call_count == 2
