from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from mhxy.core.vision import scene
from mhxy.core.vision.detector import Vision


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
    np.testing.assert_array_equal(masked, vision.terrain_model.predict.call_args.args[0])
    assert "model" not in vars(vision)
