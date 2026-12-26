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
@patch("mhxy.core.mouse.randint", return_value=0)
def test_focus_checks_window_and_title_cursor(random_offset, moved, arrow):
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


@patch("mhxy.core.mouse.randint", return_value=100)
def test_mouse_corrections(random_target):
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
    mouse._move.assert_called_with(103, 100)
    assert mouse._send.call_count == 2
    mouse._send.reset_mock()
    mouse._move.reset_mock()
    with patch("mhxy.core.mouse.cursor_tip", return_value=(5, 5)):
        mouse._settled = Mock(return_value=((90, 90), frame))
        with pytest.raises(RuntimeError, match="超差"):
            mouse.mouse_click(100, 100)
    assert [c.args for c in mouse._move.call_args_list[-4:]] == [
        (100, 100), (108, 108), (116, 116), (124, 124)]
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
    camera.capture_hdmi.side_effect = [(first, 1, 0)] + [(final, i, i) for i in range(2, 6)] + [None]
    vision.extract_windows.side_effect = [
        [dict(left=0, top=0, frame=first)]] + [[dict(left=left, top=0, frame=final)]]*4
    vision.blocked.return_value = False
    mouse = Mouse(camera, vision, Event())
    mouse.origin, mouse.reference = (0, 0), first
    mouse._send = Mock()
    try:
        with patch("mhxy.core.mouse.cursor_tip", side_effect=[(100, 100)] + [last_tip]*4), patch(
                "mhxy.core.mouse.save_timeout"), pytest.raises(RuntimeError):
            mouse.mouse_click(100, 100)
        assert vision.extract_windows.call_count == (2 if left else 5)
        assert vision.extract_windows.call_args.args[0] is final
        mouse._send.assert_not_called()
    finally:
        mouse.close()


@pytest.mark.parametrize("name", ["传送点", "商品", "确定"])
def test_reacquired_tip_inside_box_needs_no_move(name):
    from ok.feature.Box import Box

    frame = np.zeros((480, 640, 3), np.uint8)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin, mouse.reference = (0, 0), frame
    mouse.vision.blocked.return_value = False
    mouse.vision.detect.return_value = [dict(name="传送点", xyxy=(100, 100, 140, 140))]
    mouse._cursor_frame = Mock(side_effect=[((112, 113), frame), (None, frame), ((114, 115), frame)])
    mouse._move = Mock()
    mouse._click_button = Mock()
    box = Box(100, 100, 40, 40, name=name)
    assert mouse.mouse_click(120, 120, option_box=box) == (114, 115)
    mouse._move.assert_not_called()
    mouse._click_button.assert_called_once_with("left")
    mouse.close()


def test_dialog_accepts_off_center_tip_without_correction():
    from ok.feature.Box import Box

    frame = np.zeros((480, 640, 3), np.uint8)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (100, 50)
    mouse.reference = frame
    mouse.vision.blocked.return_value = False
    mouse.vision.extract_windows.return_value = [dict(left=100, top=50, frame=frame)]
    mouse._start_cursor = Mock(return_value=((350, 150), frame))
    mouse._glide = Mock()
    mouse._move = Mock()
    mouse._settled = Mock(return_value=((202, 370), frame))
    mouse._verified_frame = Mock(return_value=((202, 370), frame))
    mouse._click_button = Mock()
    box = Box(80, 312, 70, 16, name="送我回路口")
    with patch("mhxy.core.mouse.randint", side_effect=[230, 371]):
        assert mouse.mouse_click(215, 370, option_box=box) == (202, 370)
    mouse._glide.assert_called_once()
    mouse._move.assert_not_called()
    mouse._click_button.assert_called_once_with("left")


def test_recover_cursor_near_last_target():
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (100, 50)
    mouse.last_target = (mouse.origin, (115, 320), 1)
    mouse.vision.blocked.return_value = False
    mouse._move = Mock()
    mouse._cursor_frame = Mock(side_effect=[(None, frame), ((203, 370), frame), ((203, 370), frame)])
    assert mouse._start_cursor()[0] == (203, 370)
    mouse._move.assert_called_once_with(203, 370)


@pytest.mark.parametrize("button", ["left", "right"])
def test_nearby_click_never_recenters(button):
    mouse = Mouse(Mock(), Mock(), Event())
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse.origin = (0, 0)
    mouse.reference = frame
    mouse.vision.blocked.return_value = False
    mouse._start_cursor = Mock(return_value=((104, 97), frame))
    mouse._verified_frame = Mock(return_value=((104, 97), frame))
    mouse._move = Mock()
    mouse._click_button = Mock()
    assert mouse.mouse_click(100, 100, button) == (104, 97)
    mouse._move.assert_not_called()
    mouse._click_button.assert_called_once_with(button)


@pytest.mark.parametrize("edge", [0, 1])
@pytest.mark.parametrize("size", [None, (14, 14), (41, 41), (72, 16), (44, 80)])
def test_random_click_reaches_both_sides_of_safe_area(size, edge):
    from ok.feature.Box import Box

    frame = np.zeros((480, 640, 3), np.uint8)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    mouse.reference = frame
    mouse.vision.blocked.return_value = False
    mouse.vision.extract_windows.return_value = [dict(left=0, top=0, frame=frame)]
    mouse._start_cursor = Mock(return_value=((20, 20), frame))
    mouse._glide = Mock()
    mouse._move = Mock()
    mouse._click_button = Mock()
    box = Box(100, 100, *size) if size else None
    x, y = box.center() if box else (100, 100)
    mouse._settled = Mock(side_effect=lambda _: (mouse._glide.call_args.args[1:], frame))
    mouse._verified_frame = Mock(side_effect=lambda tip, bounds: (tip, frame))
    with patch("mhxy.core.mouse.randint", side_effect=lambda lo, hi: (lo, hi)[edge]):
        u, v = mouse.mouse_click(x, y, option_box=box)
    assert (u < x and v < y) if edge == 0 else (u > x and v > y)
    if size:
        assert 100 < u < 100+size[0]-1 and 100 < v < 100+size[1]-1
    else:
        assert abs(u-x) == abs(v-y) == 4
    mouse._move.assert_not_called()
    mouse._click_button.assert_called_once_with("left")


@pytest.mark.parametrize("changed", [True, False])
def test_battle_escape_rechecks_button_before_click(changed):
    vision = Mock()
    vision.captcha.return_value = False
    vision.escape_button.side_effect = [(539, 372), None if changed else (539, 372)]
    mouse = Mouse(Mock(), vision, Event())
    mouse.origin = (100, 50)
    mouse._cursor_frame = Mock(return_value=(None, Mock()))
    mouse._move = Mock()
    mouse._settled = Mock(return_value=((653, 422), Mock()))
    mouse._verified_frame = Mock(return_value=((653, 422), Mock()))
    mouse._click_button = Mock()
    if changed:
        with pytest.raises(RuntimeError, match="菜单变化"):
            mouse.escape_battle()
        mouse._click_button.assert_not_called()
    else:
        mouse.escape_battle()
        mouse._click_button.assert_called_once_with("left")


@pytest.mark.parametrize("targets", [[], ["对话窗口"], ["商人", "商人"], ["商人", "对话窗口"], ["偏离"], ["商人"]])
def test_merchant_final_frame_even_when_background_unchanged(targets):
    from mhxy.core.mouse import MerchantMoved
    from ok.feature.Box import Box

    frame = np.zeros((480, 640, 3), np.uint8)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    mouse.reference = frame
    mouse.vision.blocked.return_value = False
    mouse._start_cursor = Mock(return_value=((120, 140), frame))
    mouse._verified_frame = Mock(return_value=((120, 140), frame))
    mouse._click_button = Mock()
    mouse.vision.detect.return_value = [
        dict(name="商人", xyxy=(125, 100, 165, 180)) if name == "偏离"
        # 悬停后框向右偏移，落点仍在商人身上，但不在新框的中央三分之一。
        else dict(name=name, xyxy=(115, 100, 155, 180)) for name in targets]
    box = Box(118, 138, 5, 5, name="商人躯干")
    if targets == ["商人"]:
        mouse.mouse_click(120, 140, option_box=box)
        mouse._click_button.assert_called_once_with("left")
    else:
        with pytest.raises(MerchantMoved):
            mouse.mouse_click(120, 140, option_box=box)
        mouse._click_button.assert_not_called()


@pytest.mark.parametrize("highlight, moved", [(True, False), (False, False), (True, True)])
def test_merchant_hidden_by_hover_only_needs_still_scene(highlight, moved):
    from mhxy.core.mouse import MerchantMoved
    from ok.feature.Box import Box

    before = np.random.default_rng(7).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    before[271:293, 240:320] = 0
    before[275:285, 255:305:3] = (0, 220, 255)
    after = np.roll(before, 12, axis=1) if moved else before.copy()
    if highlight:
        after[275:285, 255:305:3] = (0, 0, 255)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    mouse.reference = before
    mouse.vision.blocked.return_value = False
    mouse.vision.detect.return_value = []
    mouse._start_cursor = Mock(return_value=((279, 225), after))
    mouse._verified_frame = Mock(return_value=((279, 225), after))
    mouse._click_button = Mock()
    box = Box(278, 221, 5, 5, name="商人躯干")
    if not moved:
        mouse.mouse_click(280, 223, option_box=box)
        mouse._click_button.assert_called_once_with("left")
    else:
        with pytest.raises(MerchantMoved):
            mouse.mouse_click(280, 223, option_box=box)
        mouse._click_button.assert_not_called()


@pytest.mark.parametrize("case", ["glow", "shift", "window", "animated"])
def test_portal_final_check(case):
    from mhxy.core.mouse import TargetChanged
    from ok.feature.Box import Box

    frame = np.zeros((480, 640, 3), np.uint8)
    frame[80:120, 250:330] = (200, 20, 170)
    frame[155:177, 341:372] = (240, 100, 10)
    final = frame.copy()
    final[150:178, 331:357] = 255
    if case == "shift":
        final[150:200, 330:390] = 0
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    mouse.reference = frame
    mouse.vision.blocked.return_value = False
    mouse.vision.read_scene.return_value = "大唐国境"
    mouse.vision.detect.return_value = {
        "window": [dict(name="地图窗口")],
        "animated": [dict(name="传送点", xyxy=(320, 140, 380, 190))],
    }.get(case, [])
    mouse._start_cursor = Mock(return_value=((359, 166), frame))
    mouse._verified_frame = Mock(return_value=((359, 166), final))
    mouse._click_button = Mock()
    box = Box(341, 137, 36, 58, name="传送点")
    if case in ("animated", "glow"):
        mouse.mouse_click(359, 166, option_box=box)
        mouse._click_button.assert_called_once_with("left")
    else:
        with pytest.raises(TargetChanged):
            mouse.mouse_click(359, 166, option_box=box)
        mouse._click_button.assert_not_called()


@pytest.mark.parametrize("stage", ["move", "before_click"])
def test_recenter_and_resume_before_single_click(stage):
    from mhxy.core.mouse import CursorLost

    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (100, 50)
    frame = mouse.reference = np.zeros((480, 640, 3), np.uint8)
    mouse.vision.blocked.return_value = False
    mouse.vision.extract_windows.return_value = [dict(left=100, top=50, frame=frame)]
    center, target = (408, 290), (200, 150)
    mouse._glide = Mock()
    mouse._move = Mock()
    mouse._click_button = Mock()
    tips = [(150, 100)] + ([None]*4 if stage == "before_click" else [])
    mouse._cursor_frame = Mock(side_effect=[(p, frame) for p in tips + [None, center, center, center, target]])
    first = CursorLost("无法确认光标新位置") if stage == "move" else (target, frame)
    mouse._settled = Mock(side_effect=[first, (target, frame)])
    assert mouse.mouse_click(*target) == target
    mouse._move.assert_called_once_with(*center)
    mouse._click_button.assert_called_once_with("left")
