"""只读 GPS 不接触游戏设备。"""
import csv
from types import SimpleNamespace
from threading import Event
from unittest.mock import patch

import numpy as np

from mhxy.tools.visual_map import observer


def test_observer_only_samples_fresh_frames(tmp_path, monkeypatch):
    from mhxy.tools.visual_map import atlas, dual
    from mhxy.core.vision import scene
    monkeypatch.setattr(observer, "LOGS", tmp_path)
    monkeypatch.setattr(atlas, "BASE", tmp_path)
    monkeypatch.setattr(dual, "NEW", tmp_path)
    for name in ("frames/0_1_004800.png", "diyu/features.npz"):
        path = tmp_path/name
        path.parent.mkdir(exist_ok=True)
        path.touch()
    monkeypatch.setattr(scene, "map_label", lambda *_: ("地府", None))
    monkeypatch.setattr(atlas, "window_hits", lambda _: [])
    capture = SimpleNamespace(frame_id=1, decision_frame=np.zeros((480,640,3), np.uint8))
    task = SimpleNamespace(navigation_target="diyu.merchant")
    stop = Event()
    seq = iter([1,1,2,3,None])

    def tick(_):
        capture.frame_id = next(seq)
        return capture.frame_id is None

    stop.wait = tick
    with patch.object(dual, "GPS") as model:
        gps = model.return_value
        gps.points = {"diyu.merchant": {"-1": [25,-20]}}
        gps.locate.side_effect = [(-1,np.array([0,-40]),35),None]
        gps.player.at.return_value = np.array([20,20])
        observer.watch(task,capture,stop)
    with next(tmp_path.glob("*.csv")).open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert [r["状态"] for r in rows] == ["等待地图稳定","地图定位","未定位"]
    assert rows[1]["距离像素"] == "5" and not rows[2]["X"]
    assert not capture.decision_frame.any()


def test_missing_atlas_does_not_interrupt_task(tmp_path, monkeypatch):
    from mhxy.tools.visual_map import atlas
    monkeypatch.setattr(atlas, "BASE", tmp_path)
    monkeypatch.setattr(observer, "GPS_MONITOR", True)
    capture = SimpleNamespace()
    with patch.object(observer, "Thread") as thread:
        thread.return_value.start.side_effect = lambda: observer.watch(None,capture,Event())
        assert observer.observe_gps(lambda task: 123)(SimpleNamespace(gps_capture=capture)) == 123
    assert capture.gps_status == (0,"")
