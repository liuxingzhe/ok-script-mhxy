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

    from mhxy.core.vision.templates import template
    from mhxy.config.device import TITLE_OFFSET

    def desktop(x):
        full = frame.copy()
        left, top = x + TITLE_OFFSET[0], 50 + TITLE_OFFSET[1]
        full[top:top+480, left:left+640] = 190
        for key, px, py in [("window_tab_logo.png", x, 50), ("toolbar.png", left+269, top+453)]:
            icon = template(key)
            full[py:py+icon.shape[0], px:px+icon.shape[1]] = icon[:, :, None] if icon.ndim == 2 else icon[:, :, :3]
        return full

    before, moved = desktop(100), desktop(650)

    class Camera:
        closed = False

        def wait_frame(self, after, timeout):
            if after == 63:
                stop.set()
                return None
            seq = after + (2 if after == 2 else 1)
            if seq == 10:
                return frame, seq, 100.15
            return (before if seq < 10 else moved), seq, 100 + (seq - 1) / 60 + (5 if seq > 10 else 0)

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
    assert all(row["camera_seq"] != "10" for row in rows)
    assert float(rows[9]["capture_ms"]) > 5000
    for name, count in [("001.mp4", 60), ("002.mp4", 2)]:
        video = cv2.VideoCapture(str(folder / name))
        try:
            assert video.get(cv2.CAP_PROP_FRAME_COUNT) == count
            assert video.get(cv2.CAP_PROP_FPS) == 60
            for _ in range(count):
                image = video.read()[1]
                assert image.shape == (480, 640, 3)
                assert image.mean() > 175
        finally:
            video.release()

    stop.clear()
    monkeypatch.setattr(camera, "wait_frame", lambda **kwargs: None)
    with pytest.raises(RuntimeError, match="未收到 HDMI"):
        recorder.record(camera, stop, tmp_path / "empty")
    assert not (tmp_path / "empty").exists()


def test_record_character_selection_then_game_without_toolbar():
    from mhxy.config.device import TITLE_OFFSET
    from mhxy.core.vision.templates import template

    locator = recorder.RecordingWindow()
    title = template("window_tab_logo.png")
    for w, h in [(800, 600), (640, 480)]:
        full = np.zeros((1080, 1920, 3), np.uint8)
        full[50:50+title.shape[0], 100:100+title.shape[1]] = title
        x, y = 100 + TITLE_OFFSET[0], 50 + TITLE_OFFSET[1]
        full[y:y+h, x:x+w] = 80
        full[y+h-20:y+h, x+w-20:x+w] = 200
        full[y:y+h, x+w+1] = 180
        assert locator.find(full)[0] is None
        full[y+h+1, x:x+w] = 180
        frame, _ = locator.find(full)
        assert frame.shape == (480, 640, 3)
        assert frame[0, 0, 0] == 80 and frame[-1, -1, 0] == 200
        full[:100] = 0
        assert locator.find(full)[0] is None


def test_record_without_title():
    from mhxy.core.vision.templates import template

    desktop = np.zeros((1080, 1920, 3), np.uint8)
    locator = recorder.RecordingWindow()
    assert locator.find(desktop)[0] is None
    game = desktop[600:, 1280:]
    game[453:475, 269:281] = template("toolbar.png")
    assert locator.find(desktop)[0] is None
    glyph = template("maps/names/changan.png")
    game[27:40, 60:96] = glyph[:, :, None]
    image, _ = locator.find(desktop)
    np.testing.assert_array_equal(image, game)
    game[:44] = 0
    assert locator.find(desktop)[0] is not None
    game[:] = 0
    assert locator.find(desktop)[0] is None
