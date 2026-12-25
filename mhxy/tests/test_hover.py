from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from mhxy.config.device import ASSETS
from mhxy.core.hover import read_hover
from mhxy.core.mouse import Mouse
from mhxy.core.tab_map import changan_panel


@pytest.mark.parametrize("text", ["384,224", "283,64", "151,5", "86,30"])
def test_hover_digits_and_missing_separator(text):
    frame = np.zeros((480, 640, 3), np.uint8)
    digits = np.load(ASSETS / "hover_digits.npy")
    radius = 4*(len(text)+1)
    left = 320-radius
    box = frame[209:235, left-9:320+radius+10]
    box[[0, -1]] = 255
    box[:, [0, -1]] = 255
    for i, c in enumerate(text.replace(",", ", ")):
        if c.isdigit():
            x = left+8*i
            glyph = digits[int(c)]
            if i < text.index(","):
                glyph = np.roll(glyph, 1, axis=1)
            frame[215:226, x:x+8, 1:] = glyph[:, :, None]
    assert read_hover(frame, (320, 240)) is None
    comma = left+8*text.index(",")+4
    frame[225:228, comma:comma+2] = (0, 255, 255)
    assert read_hover(frame, (320, 240)) == tuple(map(int, text.split(",")))


@pytest.mark.parametrize("samples,success,moves", [
    ([(380, 222)]*2 + [(384, 224)]*3, True, 2),
    ([None]*5, False, 1),
    ([(384, 224), (381, 222)]*3, False, 1),
    ([(384, 224)]*2 + [(380, 222)], False, 1),
    ([(300, 200)]*2, False, 1),
    ([(382, 224)]*8, False, 4),
])
def test_click_requires_stable_hover(samples, success, moves):
    panel = changan_panel()
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.reference = frame
    mouse.origin = (100, 50)
    mouse.vision.blocked.return_value = False
    mouse.vision.extract_windows.return_value = [dict(left=100, top=50, frame=frame)]
    mouse.camera.capture_hdmi.return_value = (frame, 1, 0)
    mouse._send = Mock()
    mouse.move_verified = Mock(side_effect=lambda x, y, **kw: ((x, y), frame))
    u, v = panel.project(384, 224)
    with patch("mhxy.core.mouse.locate_tab", return_value=panel), patch(
        "mhxy.core.mouse.cursor_tip", side_effect=lambda _: mouse.move_verified.call_args.args
    ), patch("mhxy.core.mouse.read_hover", side_effect=samples):
        if success:
            tip = mouse.mouse_click(u+100, v+50, map_target=(384, 224))
            assert tip == (u+104, v+48)
            assert mouse._send.call_count == 2
        else:
            with pytest.raises(RuntimeError):
                mouse.mouse_click(u+100, v+50, map_target=(384, 224))
            mouse._send.assert_not_called()
    assert mouse.move_verified.call_count == moves
