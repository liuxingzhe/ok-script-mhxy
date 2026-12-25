from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from mhxy.core.mouse import Mouse, cursor_tip
from mhxy.core.navigator import plan_route
from mhxy.core.vision import Vision, template
from mhxy.config.goods import REFERENCE_PRICES


def test_title_location_and_movement():
    full = np.zeros((1080, 1920, 3), np.uint8)
    vision = Vision()
    for left, dx, dy in ((100, 0, 0), (900, -2, -1)):
        full.fill(0)
        full[49:65, left-2:left+107] = template("window_tab_logo.png")
        full[553+dy:575+dy, left+269+dx:left+281+dx] = template("toolbar.png")
        for _ in range(2):
            window, = vision.extract_windows(full)
            assert (window["left"], window["top"]) == (left+dx, 100+dy)
            assert window["frame"].shape == (480, 640, 3)
    full[49:65, 98:207] = template("window_tab_logo.png")
    assert not vision.extract_windows(full, rescan=True)
    full[49:65] = 0
    assert not vision.extract_windows(full)
    full[909:925, 468:577] = template("window_tab_logo.png")
    assert not vision.extract_windows(full)
    full.fill(0)
    full[49:65, 98:207] = template("window_tab_logo.png")
    assert not vision.extract_windows(full)


def test_masked_tip_and_duplicates():
    frame = np.zeros((120, 160, 3), np.uint8)
    icon = template("cursor.png")
    h, w = icon.shape[:2]
    for x in (10, 90):
        frame[20:20+h, x:x+w] = icon[:, :, :3]
        assert cursor_tip(frame) == ((11, 21) if x == 10 else None)


def test_all_item_templates():
    vision = Vision()
    for items in REFERENCE_PRICES.values():
        for item in items:
            name = {"帽子": "布帽", "扇子": "折扇"}.get(item, item)
            image = template(f"goods/{name}.png")
            assert image.ndim == 2 and image.dtype == np.uint8
            image = np.repeat(image[:, :, None], 3, axis=2)
            assert vision.goods_icon(image, item) == (image.shape[1]//2, image.shape[0]//2)


def test_shop_icon_with_announcement():
    frame = np.zeros((55, 206, 3), np.uint8)
    icon = template("goods/佛珠.png")
    frame[17:45, 19:47] = icon[:, :, None]
    frame[29:] = 180
    assert Vision().goods_icon(frame, "佛珠") == (33, 31)
    assert Vision().goods_icon(frame, "武器") is None


@pytest.mark.parametrize("tips,moves", [
    ([None, (408, 290), (408, 290)], 1),
    ([None, (409, 290), None, (432, 290), (432, 290)], 2),
    ([None]*4, 3),
])
def test_cursor_recovery_only_moves(tips, moves):
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (100, 50)
    mouse._send = Mock()
    mouse.vision.blocked.return_value = False
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse._cursor_frame = Mock(side_effect=[(tip, frame) for tip in tips])
    if tips[-1] is None:
        with pytest.raises(RuntimeError, match="归位"):
            mouse.move_verified(420, 290)
    else:
        assert mouse._start_cursor()[0] == tips[-1]
    assert [c.args[0] for c in mouse._send.call_args_list] == [4]*moves


def test_cursor_recovery_stops_when_window_moves():
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (100, 50)
    mouse._send = Mock()
    mouse.vision.blocked.return_value = False
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse.camera.capture_hdmi.return_value = (frame, 1, 0)
    mouse.vision.extract_windows.side_effect = [
        [dict(left=x, top=50, frame=frame)] for x in (100, 120)]
    try:
        with patch("mhxy.core.mouse.cursor_tip", return_value=None), pytest.raises(RuntimeError, match="窗口"):
            mouse.move_verified(420, 290)
        mouse._send.assert_called_once()
        assert mouse._send.call_args.args[0] == 4
    finally:
        mouse.close()


@pytest.mark.parametrize("moved,arrow", [(False, True), (True, True), (False, False)])
def test_focus_checks_window_and_title_cursor(moved, arrow):
    mouse = Mouse(Mock(), Mock(), Event())
    mouse._send = Mock()
    before = np.full((1080, 1920, 3), 140, np.uint8)
    after = before.copy()
    if arrow:
        after[258:277, 1111:1123] = 0
    mouse.camera.capture_hdmi.return_value = (after, 2, 0)
    mouse.vision.extract_windows.return_value = [dict(left=692 + int(moved), top=300)]
    if moved or not arrow:
        with pytest.raises(RuntimeError):
            mouse.focus_window((692, 300), before)
        assert [c.args[0] for c in mouse._send.call_args_list] == [4]
    else:
        mouse.focus_window((692, 300), before)
        assert [c.args[0] for c in mouse._send.call_args_list] == [4, 5, 5, 4]


def test_mouse_corrections():
    camera, vision = Mock(), Mock()
    frame = np.zeros((480, 640, 3), np.uint8)
    camera.capture_hdmi.return_value = (frame, 1, 0)
    vision.extract_windows.return_value = [dict(left=0, top=0, frame=frame)]
    vision.blocked.return_value = False
    mouse = Mouse(camera, vision, Event())
    mouse.origin = (0, 0)
    mouse.reference = frame
    mouse._send = Mock()
    mouse._move = Mock()
    with patch("mhxy.core.mouse.cursor_tip", side_effect=[(5, 5), (5, 5), (95, 98), (95, 98),
                                                         (100, 100), (100, 100), (100, 100)]):
        assert mouse.mouse_click(100, 100) == (100, 100)
    mouse._move.assert_called_with(105, 102)
    assert mouse._send.call_count == 2
    mouse._send.reset_mock()
    mouse._move.reset_mock()
    with patch("mhxy.core.mouse.cursor_tip", return_value=(5, 5)):
        mouse._settled = Mock(return_value=((90, 90), frame))
        with pytest.raises(RuntimeError, match="超差"):
            mouse.mouse_click(100, 100)
    assert [c.args for c in mouse._move.call_args_list[-4:]] == [
        (100, 100), (110, 110), (120, 120), (130, 130)]
    mouse._send.assert_not_called()


def test_navigation_and_amount():
    assert [scene for scene, _ in plan_route("长安城", "金库")] == ["帮派", "无名城"]
    assert plan_route("金库", "金库") == []
    vision = Vision()
    vision.texts = Mock(side_effect=[["7200"], ["7200"], ["42000"], ["4200"]])
    assert vision.read_amount([1, 2]) == 7200
    assert vision.read_amount([3, 4]) is None


def test_calibration_only_sends_absolute_move():
    camera, vision = Mock(), Mock()
    frame = np.zeros((480, 640, 3), np.uint8)
    camera.capture_hdmi.return_value = (frame, 1, 0)
    vision.extract_windows.return_value = [dict(left=20, top=30, frame=frame)]
    mouse = Mouse(camera, vision, Event())
    mouse.origin = (20, 30)
    mouse._send = Mock()
    with patch("mhxy.core.mouse.cursor_tip", side_effect=[(25, 35), (340, 270), (340, 270)]):
        tip, _ = mouse.move_verified(340, 270)
    assert tip == (340, 270)
    with pytest.raises(ValueError):
        mouse.move_verified(660, 270)
    assert mouse._send.call_count > 1
    assert all(c.args[0] == 4 for c in mouse._send.call_args_list)


def test_glide_curve_bounds_and_stop():
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (20, 30)
    mouse._move = Mock()
    mouse._glide((20, 30), 659, 509)
    points = [c.args for c in mouse._move.call_args_list]
    assert points[-1] == (659, 509)
    assert all(20 <= x <= 659 and 30 <= y <= 509 for x, y in points)
    assert any(abs((x-20)*479 - (y-30)*639) > 639 for x, y in points)
    mouse._move.reset_mock()
    mouse._move.side_effect = lambda *_: mouse.exit_event.set()
    with pytest.raises(RuntimeError, match="已停止"):
        mouse._glide((20, 30), 350, 220)
    mouse._move.assert_called_once()


@pytest.mark.parametrize("last_tip,left", [((105, 100), 0), (None, 0), ((100, 100), 5)])
def test_stationary_cursor_rechecks_new_frame_before_click(last_tip, left):
    camera, vision = Mock(), Mock()
    first = np.zeros((480, 640, 3), np.uint8)
    final = first.copy()
    camera.capture_hdmi.side_effect = [(first, 1, 0), (final, 2, 1)]
    vision.extract_windows.side_effect = [
        [dict(left=0, top=0, frame=first)], [dict(left=left, top=0, frame=final)]]
    vision.blocked.return_value = False
    mouse = Mouse(camera, vision, Event())
    mouse.origin, mouse.reference = (0, 0), first
    mouse._send = Mock()
    try:
        with patch("mhxy.core.mouse.cursor_tip", side_effect=[(100, 100), last_tip]), pytest.raises(RuntimeError):
            mouse.mouse_click(100, 100)
        assert vision.extract_windows.call_count == 2
        assert vision.extract_windows.call_args.args[0] is final
        mouse._send.assert_not_called()
    finally:
        mouse.close()
