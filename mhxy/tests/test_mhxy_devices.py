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
    for left in (100, 900):
        full.fill(0)
        full[49:65, left-2:left+107] = template("window_tab_logo.png")
        full[553:575, left+269:left+281] = template("toolbar.png")
        for _ in range(2):
            window, = vision.extract_windows(full)
            assert (window["left"], window["top"]) == (left, 100)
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
    assert mouse._move.call_count == 4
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
    mouse._send.assert_called_once()
    assert mouse._send.call_args.args[0] == 4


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
