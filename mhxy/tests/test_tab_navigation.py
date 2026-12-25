from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from mhxy.core.calibration import check_grid
from mhxy.core.tab_map import Walker, changan_panel, locate_tab
from mhxy.core.vision import template


def test_title_pair_and_projection():
    frame = np.zeros((480, 640, 3), np.uint8)
    title = template("changan_title.png")
    frame[52:70, 296:346] = title
    assert locate_tab(frame) is None
    frame[81:99, 232:282] = title
    panel = locate_tab(frame)
    assert panel == changan_panel()
    samples = [(397, 181, 442, 207), (288, 109, 334, 275), (384, 224, 429, 165),
               (283, 64, 329, 322), (237, 216, 283, 173), (380, 278, 425, 111)]
    for x, y, u, v in samples:
        px, py = panel.project(x, y)
        assert max(abs(px-u), abs(py-v)) <= 2
    with pytest.raises(ValueError):
        panel.project(1000, 0)


def test_walk_clicks_once_and_confirms_twice():
    capture = Mock(origin=(100, 50), exit_event=Event())
    interaction = Mock()
    vision = capture.bot.vision
    vision.detect.return_value = []
    vision.read_position.return_value = ("长安城", 30, 50)
    vision.read_location.side_effect = [
        ("长安城", (385, 268)), ("长安城", None),
        ("长安城", (385, 268)), ("长安城", (386, 268)), ("长安城", (386, 268)),
    ]
    with patch("mhxy.core.tab_map.locate_tab", return_value=changan_panel()):
        assert Walker(capture, interaction).walk("长安城", 385, 268) == ("长安城", 386, 268)
    interaction.click.assert_called_once_with(*changan_panel().project(385, 268), map_target=(385, 268))
    assert interaction.press_tab.call_count == 2


def test_reject_unmapped_scene_and_changed_origin():
    capture = Mock(origin=(100, 50), exit_event=Event())
    interaction = Mock()
    walker = Walker(capture, interaction)
    with pytest.raises(ValueError):
        walker.walk("帮派", 100, 100)
    walker.frame()
    capture.origin = (120, 50)
    with pytest.raises(RuntimeError, match="位置改变"):
        walker.frame()
    assert not interaction.mock_calls


def test_grid_only_moves(tmp_path):
    capture = Mock(origin=(100, 50))
    mouse = capture.bot.hardware
    mouse.move_verified.side_effect = lambda x, y: ((x, y), None)
    mouse.errors = [(0, 0)]
    with patch("mhxy.core.calibration.ROOT", tmp_path):
        rows = check_grid(capture)
    assert len(rows) == 9
    assert rows[4]["actual"] == [320, 240]
    assert mouse.move_verified.call_count == 9
    mouse.mouse_click.assert_not_called()

@pytest.mark.parametrize("scene", ["傲来国", "花果山", "北俱芦洲", "长寿村"])
def test_map_only_label(scene):
    from mhxy.core.vision import Vision

    vision = Vision()
    from mhxy.core.world_map import WORLD
    glyph = vision.map_font[WORLD.scene(scene)["id"]]
    frame = np.zeros((480, 640, 3), np.uint8)
    assert vision.read_scene(frame) is None
    x = 78 - glyph.shape[1]//2
    frame[27:40, x:x+glyph.shape[1]] = glyph[:, :, None]*255
    assert vision.read_scene(frame) == scene
    assert vision.read_position(frame) is None
    frame = np.roll(frame, -1, axis=0)
    assert vision.read_scene(frame) == scene
    frame[:, x:x+12] = 0
    assert vision.read_scene(frame) is None
