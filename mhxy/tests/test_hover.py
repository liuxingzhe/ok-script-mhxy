from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from mhxy.config.device import ASSETS
from mhxy.core.hover import read_hover
from mhxy.core.mouse import Mouse
from mhxy.core.tab_map import changan_panel


@pytest.mark.parametrize("stuck", [True, False])
def test_small_move_reports_stationary_tip_for_bounded_correction(stuck):
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse.camera.capture_hdmi.return_value = (frame, 1)
    mouse.vision.extract_windows.return_value = [dict(left=0, top=0, frame=frame)]
    prior = (148, 97)
    mouse._start_cursor = Mock(return_value=(prior, frame))
    mouse._glide = Mock()
    mouse._move = Mock()
    mouse._click_button = Mock()
    from itertools import count
    samples = [prior]*3 + [prior if stuck else (146, 94)]*12
    with patch("mhxy.core.mouse.cursor_tip", side_effect=samples), patch(
            "mhxy.core.mouse.monotonic", side_effect=count(0, .05)):
        if stuck:
            with pytest.raises(RuntimeError, match="修正三次"):
                mouse.move_verified(146, 94, tolerance=1)
        else:
            assert mouse.move_verified(146, 94, tolerance=1)[0] == (146, 94)
            mouse._move.assert_called_once()
    mouse._click_button.assert_not_called()
    mouse.close()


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


@pytest.mark.parametrize("last", [(299, 114), (300, 110)])
def test_delayed_label_highlight_rechecks_coordinates(last):
    panel = changan_panel()
    point = (299, 114)
    u, v = panel.project(*point)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    mouse.reference = np.zeros((480, 640, 3), np.uint8)
    label = np.s_[v:v+12, u-28:u-2:2]
    mouse.reference[label] = (0, 255, 255)
    final = mouse.reference.copy()
    final[label] = 255
    mouse._aim_map = Mock(return_value=((u, v), mouse.reference, point))
    mouse._verified_frame = Mock(return_value=((u, v), final))
    mouse.vision.blocked.return_value = False
    mouse._send = Mock()
    with patch("mhxy.core.mouse.locate_tab", return_value=panel), patch(
        "mhxy.core.mouse.read_hover", side_effect=[point, last]
    ):
        if last == point:
            assert mouse.mouse_click(u, v, map_target=point) == (u, v)
        else:
            with pytest.raises(RuntimeError, match="高亮后悬停坐标变化"):
                mouse.mouse_click(u, v, map_target=point)
            mouse._send.assert_not_called()
        assert mouse._verified_frame.call_count == 2


@pytest.mark.parametrize("changed_after_hover", [False, True])
def test_map_background_change_does_not_cancel_stable_coordinates(changed_after_hover):
    panel = changan_panel()
    point = (299, 114)
    u, v = panel.project(*point)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    mouse.reference = np.zeros((480, 640, 3), np.uint8)
    hover = mouse.reference.copy()
    hover[v-16:v+12, u-28:u-2] = 180
    final = mouse.reference if changed_after_hover else hover
    mouse._aim_map = Mock(return_value=((u, v), hover, point))
    mouse._verified_frame = Mock(return_value=((u, v), final))
    mouse.vision.blocked.return_value = False
    mouse._send = Mock()
    with patch("mhxy.core.mouse.locate_tab", return_value=panel), patch(
        "mhxy.core.mouse.read_hover", return_value=point
    ):
        assert mouse.mouse_click(u, v, map_target=point) == (u, v)
        assert mouse._send.call_count == 2
        mouse.vision.blocked.assert_called_once_with(final)


def test_click_ignores_animated_background():
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    mouse.reference = np.zeros((480, 640, 3), np.uint8)
    final = mouse.reference.copy()
    final[120:160, 90:120] = 255
    mouse.vision.blocked.return_value = False
    mouse.move_verified = Mock(return_value=((120, 140), final))
    mouse._verified_frame = Mock(return_value=((120, 140), final))
    mouse._click_button = Mock()
    assert mouse.mouse_click(120, 140) == (120, 140)
    mouse._click_button.assert_called_once_with("left")


@pytest.mark.parametrize("samples,success,moves", [
    ([(380, 222)]*2 + [(384, 224)]*3, True, 2),
    ([None]*5, False, 1),
    ([(384, 224), (381, 222)]*3, False, 1),
    ([(384, 224)]*2 + [(380, 222)], False, 1),
    ([(300, 200)]*2, False, 1),
    ([(381, 227)]*3, True, 1),
    ([(380, 224)]*6, False, 3),  # 下一次修正超过 8 像素
])
@patch("mhxy.core.mouse.save_timeout")
def test_click_requires_stable_hover(save, samples, success, moves):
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
            assert tip == ((u+104, v+48) if moves == 2 else (u+100, v+50))
            assert mouse._send.call_count == 2
        else:
            with pytest.raises(RuntimeError):
                mouse.mouse_click(u+100, v+50, map_target=(384, 224))
            mouse._send.assert_not_called()
    assert mouse.move_verified.call_count == moves

@pytest.mark.parametrize("offsets,success", [
    ([None, 1, 1], True), ([0, None, 0, 0], True),
    ([None]*5, False), ([1, 0], True), ([4], False),
])
def test_map_hover_reacquires_without_moving(offsets, success):
    panel = changan_panel()
    target = (299, 114)
    u, v = panel.project(*target)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (100, 50)
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse.vision.blocked.return_value = False
    mouse.move_verified = Mock(return_value=((100+u, 50+v), frame))
    mouse._cursor_frame = Mock(side_effect=[
        (None if d is None else (100+u+d, 50+v), frame) for d in offsets])
    with patch("mhxy.core.mouse.locate_tab", return_value=panel), patch(
            "mhxy.core.mouse.read_hover", return_value=target), patch("mhxy.core.mouse.save_timeout") as save:
        if success:
            tip, _, actual = mouse._aim_map(panel, target)
            assert tip == (100+u+offsets[-1], 50+v) and actual == target
            save.assert_not_called()
        else:
            with pytest.raises(RuntimeError):
                mouse._aim_map(panel, target)
            save.assert_called_once()
    mouse.move_verified.assert_called_once()


@pytest.mark.parametrize("offsets,success", [
    ([None, 0, 0, 0], True),
    ([0, 1, 1], True),
    ([0, None, 0, None, 0], False),
    ([None]*5 + [None, 0, 0, 0], True),
    ([0, 1, 0], True),
    ([4], False),
    ([0, 0, 1], True),
])
@patch("mhxy.core.mouse.save_timeout")
def test_hover_recovers_only_after_two_stable_samples(save, offsets, success):
    panel = changan_panel()
    point = (299, 114)
    x, y = panel.project(*point)
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    mouse.reference = frame
    mouse.vision.blocked.return_value = False
    mouse.move_verified = Mock(return_value=((x, y), frame))
    mouse._cursor_frame = Mock(side_effect=[
        (None if dx is None else (x+dx, y), frame) for dx in offsets])
    mouse._click_button = Mock()
    mouse._recover_cursor = Mock()
    with patch("mhxy.core.mouse.locate_tab", return_value=panel), patch(
        "mhxy.core.mouse.read_hover", return_value=point
    ):
        if success:
            assert mouse.mouse_click(x, y, map_target=point) == (x+offsets[-1], y)
            mouse._click_button.assert_called_once_with("left")
        else:
            with pytest.raises(RuntimeError, match="光标"):
                mouse.mouse_click(x, y, map_target=point)
            mouse._click_button.assert_not_called()
    recovered = len(offsets) > 5
    assert mouse._recover_cursor.call_count == int(recovered)
    assert mouse.move_verified.call_count == 1 + int(recovered)
    assert mouse._cursor_frame.call_count == len(offsets)
