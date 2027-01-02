from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from mhxy.core.device.mouse import Mouse
from mhxy.core.navigation.hover import read_hover
from mhxy.core.navigation.tab_map import changan_panel
from mhxy.core.vision.templates import template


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
    with patch("mhxy.core.device.mouse.cursor_tip", side_effect=samples), patch(
            "mhxy.core.device.mouse.monotonic", side_effect=count(0, .05)):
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
    digits = np.stack([template(f"digits/{i}.png") for i in range(10)])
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


def test_map_click_uses_confirmed_hover_without_extra_frame():
    panel = changan_panel()
    point = (299, 114)
    tip = panel.project(*point)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    mouse.reference = np.zeros((480, 640, 3), np.uint8)
    mouse._aim_map = Mock(return_value=(tip, mouse.reference, point))
    mouse.vision.captcha.return_value = False
    mouse._click_button = Mock()
    with patch("mhxy.core.device.mouse.locate_tab", return_value=panel):
        assert mouse.mouse_click(*tip, map_target=point) == tip
    mouse.camera.capture_hdmi.assert_not_called()
    mouse._click_button.assert_called_once_with("left")


def test_click_ignores_animated_background():
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    mouse.reference = np.zeros((480, 640, 3), np.uint8)
    final = mouse.reference.copy()
    final[120:160, 90:120] = 255
    mouse.vision.captcha.return_value = False
    mouse.move_verified = Mock(return_value=((120, 140), final))
    mouse._verified_frame = Mock(return_value=((120, 140), final))
    mouse._click_button = Mock()
    assert mouse.mouse_click(120, 140) == (120, 140)
    mouse._click_button.assert_called_once_with("left")


@pytest.mark.parametrize("samples,success,moves", [
    ([(380, 222)]*2 + [(384, 224)]*3, True, 2),
    ([None]*5, False, 1),
    ([(384, 224), (381, 222)]*3, False, 1),
    ([(384, 224)]*2 + [(380, 222)], True, 1),
    ([(300, 200)]*2, False, 1),
    ([(381, 227)]*3, True, 1),
    ([(380, 224)]*6, False, 3),  # 下一次修正超过 8 像素
])
@patch("mhxy.core.navigation.map_aim.save_timeout")
def test_click_requires_stable_hover(save, samples, success, moves):
    panel = changan_panel()
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.reference = frame
    mouse.origin = (100, 50)
    mouse.vision.captcha.return_value = False
    mouse.vision.extract_windows.return_value = [dict(left=100, top=50, frame=frame)]
    mouse.camera.capture_hdmi.return_value = (frame, 1, 0)
    mouse._send = Mock()
    mouse.move_verified = Mock(side_effect=lambda x, y, **kw: ((x, y), frame))
    u, v = panel.project(384, 224)
    with patch("mhxy.core.device.mouse.locate_tab", return_value=panel), patch(
        "mhxy.core.navigation.map_aim.locate_tab", return_value=panel
    ), patch(
        "mhxy.core.device.mouse.cursor_tip", side_effect=lambda *_: mouse.move_verified.call_args.args
    ), patch("mhxy.core.navigation.map_aim.read_hover", side_effect=samples):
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
    ([None]*5, False), ([1, 0], True), ([4, 0, 0], True), ([4]*5, False),
])
def test_map_hover_reacquires_without_moving(offsets, success):
    panel = changan_panel()
    target = (299, 114)
    u, v = panel.project(*target)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (100, 50)
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse.vision.captcha.return_value = False
    mouse.move_verified = Mock(return_value=((100+u, 50+v), frame))
    mouse._cursor_frame = Mock(side_effect=[
        (None if d is None else (100+u+d, 50+v), frame) for d in offsets])
    with patch("mhxy.core.navigation.map_aim.locate_tab", return_value=panel), patch(
            "mhxy.core.navigation.map_aim.read_hover", return_value=target), patch("mhxy.core.navigation.map_aim.save_timeout") as save:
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
    ([None, 0, 0], True),
    ([0, 1], True),
    ([0, None, 0, None, 0], False),
    ([None]*5 + [None, 0, 0], True),
    ([1, 0], True),
    ([4, 0, 0], True), ([4]*5, False),
    ([0, 0], True),
])
@patch("mhxy.core.navigation.map_aim.save_timeout")
def test_hover_recovers_only_after_two_stable_samples(save, offsets, success):
    panel = changan_panel()
    point = (299, 114)
    x, y = panel.project(*point)
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    mouse.reference = frame
    mouse.vision.captcha.return_value = False
    mouse.move_verified = Mock(return_value=((x, y), frame))
    mouse._cursor_frame = Mock(side_effect=[
        (None if dx is None else (x+dx, y), frame) for dx in offsets])
    mouse._click_button = Mock()
    mouse._recover_cursor = Mock()
    with patch("mhxy.core.device.mouse.locate_tab", return_value=panel), patch(
        "mhxy.core.navigation.map_aim.locate_tab", return_value=panel
    ), patch(
        "mhxy.core.navigation.map_aim.read_hover", return_value=point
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


def test_label_offset_does_not_expand_hover_tolerance():
    panel = changan_panel()
    goal = (396, 172)
    aim = panel.project(399, 172)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse.move_verified = Mock(return_value=(aim, frame))
    mouse._cursor_frame = Mock(return_value=(aim, frame))
    with patch("mhxy.core.navigation.map_aim.locate_tab", return_value=panel), patch(
            "mhxy.core.navigation.map_aim.read_hover", side_effect=[(402, 172)]*2 + [goal]*2):
        assert mouse._aim_map(panel, goal, aim)[2] == goal
    assert mouse.move_verified.call_count == 2


@pytest.mark.parametrize("corner", [0, 2])
def test_station_label_keeps_random_tip_and_rejects_wrong_hover(corner):
    from mhxy.core.navigation.tab_map import label_area
    from mhxy.core.recovery import TargetChanged

    panel = changan_panel()
    goal = (280, 43)
    area = label_area(panel, goal)
    aim = area[corner:corner+2]
    hover = (aim[0]-panel.origin[0], panel.origin[1]-aim[1])
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    sample = (aim, np.zeros((480, 640, 3), np.uint8))
    mouse.move_verified = Mock(return_value=sample)
    mouse._cursor_frame = Mock(return_value=sample)
    with patch("mhxy.core.navigation.map_aim.locate_tab", return_value=panel), patch(
            "mhxy.core.navigation.map_aim.read_hover", return_value=hover) as read:
        assert mouse._aim_map(panel, goal, aim, area)[0] == aim
        mouse.move_verified.assert_called_once()
        read.return_value = (999, 999)
        with pytest.raises(TargetChanged):
            mouse._aim_map(panel, goal, aim, area)


def test_map_cursor_outside_area_rechecks_even_when_hover_matches():
    panel = changan_panel()
    goal = (396, 172)
    x, y = panel.project(*goal)
    area = (x-2, y-2, x+2, y+2)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    frame = np.zeros((480, 640, 3), np.uint8)
    outside, inside = ((x+3, y), frame), ((x+1, y), frame)
    mouse.move_verified = Mock(side_effect=[outside, inside])
    mouse._cursor_frame = Mock(side_effect=[outside, outside, inside, inside])
    with patch("mhxy.core.navigation.map_aim.locate_tab", return_value=panel), patch(
            "mhxy.core.navigation.map_aim.read_hover", return_value=goal):
        assert mouse._aim_map(panel, goal, (x+2, y), area)[0] == inside[0]
    assert mouse.move_verified.call_count == 2


def test_missing_guard_hover_repositions_inside_target_before_click():
    from mhxy.core.navigation.tab_map import TabMap
    panel = TabMap("大唐国境", (96, 441), (96, 83, 473, 443), (1.076, 1.06))
    goal = (196, 299)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    frame = np.zeros((480, 640, 3), np.uint8)
    initial, other = ((307, 123), frame), ((310, 127), frame)
    mouse.move_verified = Mock(side_effect=[initial, other])
    mouse._cursor_frame = Mock(side_effect=[initial]*5 + [other]*2)
    with patch("mhxy.core.navigation.map_aim.locate_tab", return_value=panel), patch(
            "mhxy.core.navigation.map_aim.read_hover", side_effect=[None]*5 + [goal]*2):
        assert mouse._aim_map(panel, goal, initial[0], (304, 121, 310, 127))[2] == goal
    assert mouse.move_verified.call_args.args == other[0]
    mouse.close()


def test_missing_hover_at_map_edge_moves_inward_before_confirmation():
    panel = changan_panel()
    goal = (396, 172)
    x, y = panel.project(*goal)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    frame = np.zeros((480, 640, 3), np.uint8)
    outside, inside = ((x, y-5), frame), ((x, y), frame)
    mouse.move_verified = Mock(side_effect=[outside, inside])
    mouse._cursor_frame = Mock(side_effect=[outside]*5 + [inside]*2)
    with patch("mhxy.core.navigation.map_aim.locate_tab", return_value=panel), patch(
            "mhxy.core.navigation.map_aim.read_hover", side_effect=[None]*5 + [goal]*2):
        assert mouse._aim_map(panel, goal, (x, y-2), (x-2, y-2, x+2, y+2))[2] == goal
    assert mouse.move_verified.call_args.args == (x, y)
