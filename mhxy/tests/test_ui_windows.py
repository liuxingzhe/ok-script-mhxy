from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from mhxy.core.vision.detector import Vision


@pytest.mark.parametrize("pattern,name,cover", [
    ("npc-v3_capture_0682.png", "对话窗口", (566, 225, 608, 257)),
    ("npc-v3_capture_0582.png", "交易窗口", (160, 40, 210, 65)),
    ("npc-v1_*_6_261.png", "地图窗口", None),
    ("npc-v1_*_99_261.png", "输入窗口", None),
    ("npc-v1_*_103_261.png", "飞行旗窗口", None),
])
def test_shifted_window(pattern, name, cover):
    root = Path(__file__).resolve().parents[1] / "train/annotation/npc"
    path = next(root.glob(pattern), None)
    if path is None:
        pytest.skip(f"缺少离线截图 {pattern}")
    frame = cv2.imdecode(np.fromfile(path, np.uint8), 1)
    if cover:
        x, y, r, b = cover
        frame[y:b, x:r] = 0
    vision = Vision()
    vision.model = Mock()
    shifted = cv2.warpAffine(frame, np.float32([[1, 0, 7], [0, 1, 10]]), (640, 480))
    assert name in [hit["name"] for hit in vision.detect(shifted)]
    vision.model.predict.assert_not_called()


def test_model_preserves_english_ids():
    vision = Vision()
    vision.model = Mock()
    result = Mock()
    result.names = {0: "merchant", 1: "portal", 2: "guard"}
    result.boxes.data = np.array([[1, 2, 30, 80, .9, 0], [2, 3, 300, 400, .91, 1], [5, 6, 25, 30, .99, 2]])
    vision.model.predict.return_value = [result]
    frame = np.zeros((480, 640, 3), np.uint8)
    assert vision.detect(frame, windows_only=True) == []
    vision.model.predict.assert_not_called()
    assert [hit["name"] for hit in vision.detect(frame)] == ["merchant", "portal", "guard"]
