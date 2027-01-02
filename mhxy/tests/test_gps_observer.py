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

def test_arrival_needs_two_samples_and_real_miss():
    from mhxy.tools.visual_map.advice import Advice
    a = Advice()
    pid = "diyu.merchant"
    args = ("diyu", -1, pid, (320,240), (380,210), (0,0))
    assert a.assess(0,*args)["到达附近"] is None
    assert a.assess(.5,*args)["目标可见"] is None
    a.event(.6,pid,"目标检测",False)
    r = a.assess(1,*args)
    assert r["到达附近"] and r["建议"] == "复核遮挡"
    assert r["预计屏幕位置"] == [380,210]
    assert a.assess(2,*args)["目标可见"] is None
    assert a.assess(3,"diyu","",pid,None,None,None)["移动"] is None
    assert a.assess(4,*args)["到达附近"] is None


def test_stuck_only_during_walk():
    from mhxy.tools.visual_map.advice import Advice
    a = Advice()
    pid = "diyu.merchant"
    args = ("diyu", 0, pid, (300,200), (700,200), (0,0))
    for t in range(6):
        assert not a.assess(t,*args)["疑似卡住"]
    a.event(6,pid,"提交寻路",None)
    for t in range(6,10):
        r = a.assess(t,*args)
    assert r["疑似卡住"] and r["预计屏幕位置"] is None
    a.event(10,pid,"点击目标",True)
    for t in range(10,16):
        assert not a.assess(t,*args)["疑似卡住"]


def test_actual_events_separate_from_predictions(tmp_path,monkeypatch):
    from datetime import datetime
    from collections import deque
    import json
    monkeypatch.setattr(observer,"LOGS",tmp_path)
    events = deque((1,datetime.now(),"diyu.merchant",name,None)
                   for name in ["打开地图","点击目标","对话失败"])
    observer.flush_events(events, observer.Advice())
    data = [json.loads(line) for line in next(tmp_path.glob("*.jsonl")).read_text("utf8").splitlines()]
    assert [row["操作成功"] for row in data] == [None,None,False]

def test_passing_target_does_not_trigger_interaction():
    from mhxy.tools.visual_map.advice import Advice
    a = Advice()
    pid = "aolai.huaguo_entrance"
    a.assess(0,"aolai",-1,pid,(200,230),(300,230),(0,0))
    a.event(.3,pid,"目标检测",False)
    r = a.assess(.5,"aolai",-1,pid,(250,230),(300,230),(0,0))
    assert r["到达附近"] and r["移动"] and r["建议"] == "等待停稳"
    assert a.assess(1,"aolai",1,pid,(250,230),(300,230),(0,0))["移动"] is None
