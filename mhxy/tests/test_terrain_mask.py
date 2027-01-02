from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from mhxy.core.vision import scene
from mhxy.core.vision.detector import Vision
from mhxy.core.vision.landmarks import terrain_npc_center


def test_terrain_npc_needs_consistent_background(monkeypatch):
    pid = "changshou.merchant"
    frame = np.zeros((480, 640, 3), np.uint8)
    vision = Mock()
    vision.detect.return_value = []
    hit = dict(name=pid, confidence=.96, xyxy=(63, 46, 545, 427))
    vision.detect_terrain.return_value = [hit]
    monkeypatch.setattr("mhxy.core.vision.landmarks._references", lambda: {pid: True})
    match = Mock(return_value=(pid, 310, 238))
    monkeypatch.setattr("mhxy.core.vision.landmarks._match", match)
    assert terrain_npc_center(frame, pid, vision) == (307, 237)
    match.return_value = (pid, 224, 238)
    assert terrain_npc_center(frame, pid, vision) is None
    match.return_value = (pid, 310, 238)
    vision.detect_terrain.return_value = [hit, hit]
    assert terrain_npc_center(frame, pid, vision) is None
    vision.detect_terrain.return_value = [hit]
    vision.detect.return_value = [{"name": "对话窗口"}]
    assert terrain_npc_center(frame, pid, vision) is None


@pytest.mark.parametrize("opened, top", [(True, 306), (False, None), (None, None)])
def test_terrain_mask(monkeypatch, opened, top):
    monkeypatch.setattr(scene, "tracker_open", lambda f: opened)
    monkeypatch.setattr(scene, "chat_top", lambda f: top)
    frame = np.full((480, 640, 3), 31, dtype=np.uint8)
    frame.flags.writeable = False
    masked = scene.terrain_frame(frame)
    assert (frame == 31).all()
    assert (masked[:42, :150] == 114).all()
    assert (masked[200, 510] == (114 if opened else 31)).all()
    assert (masked[350, 100] == (114 if top else 31)).all()
    assert (masked[200, 320] == 31).all()
    vision = Vision()
    vision.terrain_model = Mock()
    vision.terrain_model.predict.return_value = [SimpleNamespace(boxes=SimpleNamespace(data=np.empty((0, 6))))]
    assert vision.detect_terrain(frame) == []
    assert vision.detect_terrain(frame) == []
    vision.terrain_model.predict.assert_called_once()
    np.testing.assert_array_equal(masked, vision.terrain_model.predict.call_args.args[0])
    assert "model" not in vars(vision)


def test_locate_only_uses_unique_expected_place(monkeypatch, tmp_path):
    vision = Vision()
    frame = np.zeros((480, 640, 3), np.uint8)
    shops = ("aolai.merchant", "aolai.goods_merchant")
    monkeypatch.setattr("mhxy.core.vision.detector.ASSETS", tmp_path)
    fallback = Mock(return_value=shops[1])
    monkeypatch.setattr("mhxy.core.vision.detector.nearby_landmark", fallback)
    vision.detect = Mock(return_value=[])
    assert vision.locate(frame, shops) == shops[1]
    vision.detect_terrain = Mock(return_value=[{"name": shops[0]}])
    assert vision.locate(frame, shops) == shops[0]
    assert vision.locate(frame, shops[1:]) is None
    vision.detect_terrain.return_value.append({"name": shops[1]})
    assert vision.locate(frame, shops) is None
    vision.detect.return_value = [{"name": "地图窗口"}]
    vision.detect_terrain.reset_mock()
    assert vision.locate(frame, shops) is None
    vision.detect_terrain.assert_not_called()
    fallback.assert_called_once()
