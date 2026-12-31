from threading import Event
from unittest.mock import Mock, patch

import numpy as np
import pytest

from mhxy.config.goods import REFERENCE_PRICES
from mhxy.core.device.mouse import Mouse, cursor_tip
from mhxy.core.navigation.navigator import plan_route
from mhxy.core.vision.detector import Vision
from mhxy.core.vision.templates import template


def test_enter_quantity_replaces_digits_without_submitting():
    mouse = Mock()
    Mouse.enter_quantity(mouse, 10)
    assert [c.args[0] for c in mouse._key.call_args_list] == [0x4D, 0x2A, 0x2A, 0x1E, 0x27]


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


def test_stationary_title_reuses_only_origin_until_window_moves():
    full = np.zeros((600, 1000, 3), np.uint8)
    full[49:65, 98:207] = template("window_tab_logo.png")
    full[552:574, 367:379] = template("toolbar.png")
    vision = Vision()
    with patch.object(vision, "_calibrate", wraps=vision._calibrate) as calibrate:
        assert vision.extract_windows(full)
        full[100:] = 0
        for rescan in (False, True):
            full[199, 198] += 1
            window, = vision.extract_windows(full, rescan=rescan)
            assert (window["left"], window["top"]) == (98, 99)
            assert np.array_equal(window["frame"], full[99:579, 98:738])
        assert calibrate.call_count == 1
        full[49:65] = 0
        full[49:65, 298:407] = template("window_tab_logo.png")
        assert not vision.extract_windows(full)
        full[553:575, 569:581] = template("toolbar.png")
        window, = vision.extract_windows(full, rescan=True)
        assert (window["left"], window["top"]) == (300, 100)
        assert not vision.extract_windows(full[:540])


def test_toolbar_occlusion_requires_unique_title_and_both_icons_after_reset():
    full = np.zeros((600, 1000, 3), np.uint8)
    full[49:65, 98:207] = template("window_tab_logo.png")
    crop = full[99:579, 98:738]
    rng = np.random.default_rng(42)
    for x in (295, 545):
        crop[453:475, x:x+20] = rng.integers(256, size=(22, 20, 3), dtype=np.uint8)
    vision = Vision()
    assert not vision.extract_windows(full)
    crop[453:475, 269:281] = template("toolbar.png")
    assert vision.extract_windows(full)
    crop[453:475, 269:281] = 0
    crop[100, 100] = 77
    for rescan in (False, True):
        window, = vision.extract_windows(full, rescan=rescan)
        assert (window["left"], window["top"]) == (98, 99)
        assert np.array_equal(window["frame"], crop)
    full[49:65, 750:859] = template("window_tab_logo.png")
    assert not vision.extract_windows(full, rescan=True)
    full[49:65, 750:859] = 0
    crop[453:475, 545:565] = 0
    assert not vision.extract_windows(full)


def test_hidden_toolbar_can_recalibrate_from_portraits_after_move():
    full = np.zeros((600, 1000, 3), np.uint8)
    full[49:65, 98:207] = template("window_tab_logo.png")
    crop = full[99:579, 98:738]
    crop[453:475, 269:281] = template("toolbar.png")
    crop[:40] = np.random.default_rng(12).integers(256, size=crop[:40].shape, dtype=np.uint8)
    vision = Vision()
    assert vision.extract_windows(full)
    crop[440:] = 0
    for rescan in (False, True):
        window, = vision.extract_windows(full, rescan=rescan)
        assert np.array_equal(window["frame"], crop)
    moved = np.roll(full, 140, axis=1)
    window, = vision.extract_windows(moved)
    assert (window["left"], window["top"]) == (238, 99)
    crop[:40, 410:450] = 0
    assert not vision.extract_windows(full)


def test_start_with_item_tooltip_requires_shop_and_visible_lower_icon():
    full = np.zeros((600, 800, 3), np.uint8)
    full[49:65, 98:207] = template("window_tab_logo.png")
    crop = full[99:579, 98:738]
    crop[464:475, 269:281] = template("toolbar.png")[11:]
    assert not Vision().extract_windows(full)
    title = template("windows/shop.png")
    h, w = title.shape
    crop[44:44+h, 168:168+w] = title[:, :, None]
    window, = Vision().extract_windows(full, rescan=True)
    assert (window["left"], window["top"]) == (98, 99)
    crop[440:] = 0
    assert not Vision().extract_windows(full)


def test_quantity_cursor_requires_shop_and_unique_ibeam():
    from mhxy.core.interaction.click import box_bounds, shop_box

    full = np.zeros((600, 800, 3), np.uint8)
    game = full[80:560, 100:740]
    game[344:366, 257] = (180, 150, 90)
    game[[344, 365], 255:261] = (180, 150, 90)
    assert cursor_tip(full, (100, 80)) is None
    title = template("windows/shop.png")
    h, w = title.shape
    game[44:44+h, 168:168+w] = title[:, :, None]
    assert cursor_tip(full, (100, 80)) == (357, 425)
    l, t, r, b = box_bounds(shop_box(0, 0, "buy_input", "买入数量"))
    assert l <= 257 <= r and t <= 345 <= b
    game[:, 275:281] = game[:, 255:261]
    assert cursor_tip(full, (100, 80)) is None


def test_masked_tip_and_duplicates():
    frame = np.zeros((120, 160, 3), np.uint8)
    icon = template("cursor.png")
    h, w = icon.shape[:2]
    for x in (10, 90):
        frame[20:20+h, x:x+w] = icon[:, :, :3]
        assert cursor_tip(frame) == ((11, 21) if x == 10 else None)


@pytest.mark.parametrize("shifted", [False, True])
def test_map_click_cancels_bad_projection_or_moved_panel(shifted):
    from mhxy.core.navigation.tab_map import changan_panel
    from mhxy.core.recovery import TargetChanged

    panel = changan_panel()
    goal = (396, 172)
    x, y = panel.project(*goal)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (90, 50)
    mouse.reference = np.zeros((480, 640, 3), np.uint8)
    mouse.move_verified = Mock(return_value=((90+x, 50+y), mouse.reference))
    mouse._send = Mock()
    with patch("mhxy.core.device.mouse.locate_tab", return_value=panel), patch(
        "mhxy.core.navigation.map_aim.locate_tab", return_value=changan_panel(left=62)
    ), pytest.raises(TargetChanged if shifted else RuntimeError, match="地图已变化" if shifted else "投影"):
        mouse.mouse_click(90+x+(0 if shifted else 10), 50+y, map_target=goal, expected_panel=panel)
    assert mouse.move_verified.call_count == int(shifted)
    mouse._send.assert_not_called()
    mouse.close()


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
    ([None, (420, 290)], 0),
    ([None, None, (410, 290)], 0),
    ([None]*3 + [(410, 290), (412, 289)], 1),
    ([None]*3 + [(409, 290), None, None, None, (372, 258), (372, 258)], 2),
    ([None]*15, 3),
])
def test_cursor_recovery_only_moves(tips, moves):
    mouse = Mouse(Mock(), Mock(), Event())
    mouse._recovery_points = Mock(return_value=[(420, 290), (372, 258), (476, 300)])
    mouse.origin = (100, 50)
    mouse._send = Mock()
    mouse.vision.captcha.return_value = False
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse._cursor_frame = Mock(side_effect=[(tip, frame) for tip in tips])
    if tips[-1] is None:
        with patch("mhxy.core.device.mouse.save_timeout") as save, pytest.raises(RuntimeError, match="归位"):
            mouse.move_verified(420, 290)
        save.assert_called_once()
    else:
        assert mouse._start_cursor()[0] == tips[-1]
    assert [c.args[0] for c in mouse._send.call_args_list] == [4]*moves


def test_cursor_recovery_stops_when_window_moves():
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (100, 50)
    mouse._send = Mock()
    mouse.vision.captcha.return_value = False
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse.camera.capture_hdmi.return_value = (frame, 1, 0)
    mouse.vision.extract_windows.side_effect = [
        [dict(left=x, top=50, frame=frame)] for x in (100, 120)]
    try:
        with patch("mhxy.core.device.mouse.cursor_tip", return_value=None), pytest.raises(RuntimeError, match="窗口"):
            mouse.move_verified(420, 290)
        mouse._send.assert_not_called()
    finally:
        mouse.close()


@pytest.mark.parametrize("moved,arrow", [(False, True), (True, True), (False, False)])
@patch("mhxy.core.device.mouse.choice", return_value=2*376+300)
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


@patch("mhxy.core.device.mouse.randint", return_value=100)
def test_mouse_corrections(random_target):
    camera, vision = Mock(), Mock()
    frame = np.zeros((480, 640, 3), np.uint8)
    camera.capture_hdmi.return_value = (frame, 1, 0)
    vision.extract_windows.return_value = [dict(left=0, top=0, frame=frame)]
    vision.captcha.return_value = False
    mouse = Mouse(camera, vision, Event())
    mouse.origin = (0, 0)
    mouse.reference = frame
    mouse._send = Mock()
    mouse._move = Mock()
    with patch("mhxy.core.device.mouse.cursor_tip", side_effect=[(5, 5), (5, 5), (95, 98), (95, 98),
                                                         (100, 100), (100, 100), (100, 100)]):
        assert mouse.mouse_click(100, 100) == (100, 100)
    mouse._move.assert_called_with(103, 100)
    assert mouse._send.call_count == 2
    mouse._send.reset_mock()
    mouse._move.reset_mock()
    with patch("mhxy.core.device.mouse.cursor_tip", return_value=(5, 5)):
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
    with patch("mhxy.core.device.mouse.cursor_tip", side_effect=[(25, 35), (340, 270), (340, 270)]):
        tip, _ = mouse.move_verified(340, 270)
    assert tip == (340, 270)
    with pytest.raises(ValueError):
        mouse.move_verified(660, 270)
    assert mouse._send.call_count > 1
    assert all(c.args[0] == 4 for c in mouse._send.call_args_list)


def test_glide_varies_curve_and_duration_without_changing_endpoint():
    mouse = Mouse(Mock(), Mock(), Mock())
    mouse.origin = (0, 0)
    mouse.exit_event.wait.return_value = False
    for bend, interval in [(.10, .014), (.18, .018)]:
        mouse._move = Mock()
        with patch("mhxy.core.device.mouse.uniform", side_effect=[bend, interval]), patch(
                "mhxy.core.device.mouse.monotonic", return_value=0):
            mouse._glide((100, 100), 340, 100)
        points = [call.args for call in mouse._move.call_args_list]
        assert points[6] == (220, round(100 + 120*bend))
        assert points[-1] == (340, 100)
        assert mouse.exit_event.wait.call_args.args[0] == pytest.approx(13*interval)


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


def test_settled_cursor_uses_existing_window_origin():
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (100, 50)
    full = np.zeros((600, 800, 3), np.uint8)
    full[50, 100] = 123
    mouse._start_cursor = Mock(return_value=((110, 80), full))
    mouse._glide = Mock()
    mouse._settled = Mock(return_value=((200, 150), full))
    tip, frame = mouse.move_verified(200, 150)
    assert tip == (200, 150) and frame.shape == (480, 640, 3)
    assert (frame[0, 0] == 123).all()
    mouse.vision.extract_windows.assert_not_called()


@pytest.mark.parametrize("name", ["portal", "商品", "确定", "商人躯干"])
def test_inside_box_clicks_without_redetection(name):
    from ok.feature.Box import Box

    frame = np.zeros((480, 640, 3), np.uint8)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin, mouse.reference = (0, 0), frame
    mouse.vision.captcha.return_value = False
    mouse.vision.detect.return_value = [dict(name="portal", xyxy=(100, 100, 140, 140))]
    mouse._cursor_frame = Mock(side_effect=[((112, 113), frame), (None, frame), ((114, 115), frame)])
    mouse._move = Mock()
    mouse._click_button = Mock()
    box = Box(100, 100, 40, 40, name=name)
    assert mouse.mouse_click(120, 120, option_box=box) == (112, 113)
    mouse._cursor_frame.assert_called_once()
    mouse.vision.detect.assert_not_called()
    mouse._move.assert_not_called()
    mouse._click_button.assert_called_once_with("left")
    mouse.close()


def test_dialog_accepts_off_center_tip_without_correction():
    from ok.feature.Box import Box

    frame = np.zeros((480, 640, 3), np.uint8)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (100, 50)
    mouse.reference = frame
    mouse.vision.captcha.return_value = False
    mouse.vision.extract_windows.return_value = [dict(left=100, top=50, frame=frame)]
    mouse._start_cursor = Mock(return_value=((350, 150), frame))
    mouse._glide = Mock()
    mouse._move = Mock()
    mouse._settled = Mock(return_value=((202, 370), frame))
    mouse._verified_frame = Mock(return_value=((202, 370), frame))
    mouse._click_button = Mock()
    box = Box(80, 312, 70, 16, name="送我回路口")
    with patch("mhxy.core.device.mouse.randint", side_effect=[230, 371]):
        assert mouse.mouse_click(215, 370, option_box=box) == (202, 370)
    mouse._glide.assert_called_once()
    mouse._move.assert_not_called()
    mouse._click_button.assert_called_once_with("left")


def test_recover_cursor_ignores_last_edge_target():
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse = Mouse(Mock(), Mock(), Event())
    mouse._recovery_points = Mock(return_value=[(420, 290), (372, 258), (476, 300)])
    mouse.origin = (100, 50)
    mouse.last_target = (mouse.origin, (630, 10), 1)
    mouse.vision.captcha.return_value = False
    mouse._move = Mock()
    mouse._cursor_frame = Mock(side_effect=[(None, frame)]*3 + [((420, 290), frame)]*2)
    assert mouse._start_cursor()[0] == (420, 290)
    mouse._move.assert_called_once_with(420, 290)


@pytest.mark.parametrize("button", ["left", "right"])
def test_nearby_click_never_recenters(button):
    mouse = Mouse(Mock(), Mock(), Event())
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse.origin = (0, 0)
    mouse.reference = frame
    mouse.vision.captcha.return_value = False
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
    mouse.vision.captcha.return_value = False
    mouse.vision.extract_windows.return_value = [dict(left=0, top=0, frame=frame)]
    mouse._start_cursor = Mock(return_value=((20, 20), frame))
    mouse._glide = Mock()
    mouse._move = Mock()
    mouse._click_button = Mock()
    box = Box(100, 100, *size) if size else None
    x, y = box.center() if box else (100, 100)
    mouse._settled = Mock(side_effect=lambda _: (mouse._glide.call_args.args[1:], frame))
    mouse._verified_frame = Mock(side_effect=lambda tip, bounds: (tip, frame))
    with patch("mhxy.core.device.mouse.randint", side_effect=lambda lo, hi: (lo, hi)[edge]):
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


@pytest.mark.parametrize("stale", [None, (200, 410), (610, 150)])
def test_recenter_and_resume_before_single_click(stale):
    from mhxy.core.recovery import CursorLost

    mouse = Mouse(Mock(), Mock(), Event())
    mouse._recovery_points = Mock(return_value=[(420, 290), (372, 258), (476, 300)])
    mouse.origin = (100, 50)
    frame = mouse.reference = np.zeros((480, 640, 3), np.uint8)
    mouse.vision.captcha.return_value = False
    mouse.vision.extract_windows.return_value = [dict(left=100, top=50, frame=frame)]
    center, target = (420, 290), (200, 150)
    mouse._glide = Mock()
    mouse._move = Mock()
    mouse._click_button = Mock()
    tips = [(150, 100)]
    mouse._cursor_frame = Mock(side_effect=[(p, frame) for p in tips + [None, center, center, center, target]])
    first = (stale, frame) if stale else CursorLost("无法确认光标新位置")
    mouse._settled = Mock(side_effect=[first, (target, frame)])
    assert mouse.mouse_click(*target) == target
    mouse._move.assert_called_once_with(*center)
    mouse._click_button.assert_called_once_with("left")

def test_lost_twice_recenters_before_next_close_area():
    from mhxy.core.recovery import CursorLost
    from mhxy.core.interaction.window import close_areas, close_window

    mouse = Mouse(Mock(), Mock(), Event())
    mouse._recovery_points = Mock(return_value=[(420, 290), (372, 258), (476, 300)])
    mouse.origin = (100, 50)
    frame = mouse.reference = np.zeros((480, 640, 3), np.uint8)
    mouse.vision.captcha.return_value = False
    mouse._cursor_frame = Mock(return_value=((420, 290), frame))
    mouse._move = Mock()
    mouse._glide = Mock()
    mouse._click_button = Mock()
    mouse._settled = Mock(side_effect=[CursorLost(), CursorLost(), ((420, 475), frame)])

    def attempt(box, key, retry):
        x, y = box.center()
        return mouse.mouse_click(100+x, 50+y, button=key, option_box=box)

    from mhxy.core.interaction.window import close_box
    from mhxy.core.interaction.click import CLOSE
    with patch("mhxy.core.interaction.window.choices", side_effect=lambda items, **kw: items[:1]):
        close_window(close_areas(close_box(CLOSE["shop_title"]), close_box(CLOSE["shop_cross"]),
                                 close_box(CLOSE["shop_footer"])), attempt)
    assert [call.args for call in mouse._move.call_args_list] == [(420, 290)] * 2
    mouse._click_button.assert_called_once_with("right")


def test_random_recovery_points_stay_central_and_separated():
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (100, 50)
    for _ in range(100):
        points = sorted(mouse._recovery_points())
        assert len(points) == 3
        assert all(abs(x-420) <= 72 and abs(y-290) <= 48 for x, y in points)
        assert all(b[0]-a[0] >= 24 for a, b in zip(points, points[1:]))
    with patch("mhxy.core.device.mouse.sample", return_value=[56, -56, 0]), patch(
            "mhxy.core.device.mouse.randint", side_effect=[12, 23, -3, 14, 9, -10]):
        assert list(mouse._recovery_points()) == [(488, 313), (361, 304), (429, 280)]


def test_cursor_search_preserves_hdmi_coordinates_at_window_edge():
    full = np.zeros((720, 1280, 3), np.uint8)
    icon = template("cursor.png")[:, :, :3]
    h, w = icon.shape[:2]
    full[578:578+h, 838:838+w] = icon
    assert cursor_tip(full, (200, 100)) == (839, 579)
    full[180:180+h, 300:300+w] = icon
    assert cursor_tip(full, (200, 100)) is None


def test_tracker_approach_measures_inside_before_correcting_at_edge():
    from mhxy.core.interaction.click import CLOSE
    from mhxy.core.interaction.window import close_box

    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (557, 193)
    box = close_box(CLOSE["tracker_toggle"])
    frame = np.zeros((1080, 1920, 3), np.uint8)
    mouse._start_cursor = Mock(return_value=((850, 447), frame))
    mouse._glide = Mock()
    mouse._move = Mock()
    mouse._settled = Mock(side_effect=[((1141, 317), frame), ((1181, 320), frame), ((1187, 317), frame)])
    with patch("mhxy.core.device.mouse.randint", side_effect=[1187, 317]):
        tip, _ = mouse.move_verified(1187, 317, option_box=box)
    assert tip == (1187, 317)
    mouse._glide.assert_called_once_with((850, 447), 1141, 317)
    assert all(call.args[0] <= 1189 for call in mouse._move.call_args_list)


@pytest.mark.parametrize("x", range(628, 633))
def test_game_clips_cursor_at_tracker_arrow(x):
    full = np.zeros((720, 1280, 3), np.uint8)
    icon = template("cursor.png")[:, :, :3]
    full[220:220+len(icon), 199+x:840] = icon[:, :641-x]
    assert cursor_tip(full, (200, 100)) == (200+x, 221)


@pytest.mark.parametrize("x", [415, 822])
def test_game_clips_cursor_at_map_footer(x):
    full = np.zeros((720, 1280, 3), np.uint8)
    icon = template("cursor.png")[:, :, :3]
    width = min(icon.shape[1], 840-x)
    full[562:580, x:x+width] = icon[:18, :width]
    assert cursor_tip(full, (200, 100)) == (x+1, 563)


@pytest.mark.parametrize("edge", [0, 1])
def test_close_click_uses_full_region_in_hardware(edge):
    from mhxy.core.interaction.click import CLOSE, box_bounds
    from mhxy.core.navigation.tab_map import changan_panel
    from mhxy.core.interaction.window import close_box

    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    frame = mouse.reference = np.zeros((480, 640, 3), np.uint8)
    mouse._start_cursor = Mock(return_value=((320, 230), frame))
    mouse._glide, mouse._click_button = Mock(), Mock()
    mouse._settled = Mock(side_effect=lambda _: (mouse._glide.call_args.args[1:], frame))
    with patch("mhxy.core.device.mouse.randint", side_effect=lambda lo, hi: (lo, hi)[edge]):
        for rect in [CLOSE["shop_title"], CLOSE["shop_footer"], *CLOSE["shop_dark"]]:
            box = close_box(rect)
            tip = mouse.mouse_click(*box.center(), button="right", option_box=box)
            assert tip == box_bounds(box)[edge*2:edge*2+2]
        panel = changan_panel()
        with patch("mhxy.core.device.mouse.locate_tab", return_value=panel):
            for box, button in panel.close_areas():
                tip = mouse.mouse_click(*box.center(), button=button, expected_panel=panel)
                assert tip == box_bounds(box)[edge*2:edge*2+2]
    mouse.close()


@pytest.mark.parametrize("pid", ["donghai.boatman", "changan.merchant", "vault.manager",
                                 "guild.driver", "aolai.huaguo_entrance"])
def test_world_click_accepts_background_animation(pid):
    from ok.feature.Box import Box
    from mhxy.core.interaction.click import npc_box
    from mhxy.core.navigation.world import WORLD

    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    mouse.reference = np.random.default_rng(4).integers(0, 255, (480, 640, 3), np.uint8)
    mouse._click_button = Mock()
    box = npc_box(Box(193, 165, 38, 79), WORLD.points[pid])
    mouse.move_verified = Mock(return_value=((208, 199), np.roll(mouse.reference, 190, axis=1)))
    mouse.mouse_click(*box.center(), option_box=box)
    mouse._click_button.assert_called_once_with("left")
    mouse.vision.detect.assert_not_called()
    mouse.close()


@pytest.mark.parametrize("pid", ["yandong.donghai_entrance", "chishui.nvba_entrance"])
def test_portal_moved_while_aiming(pid):
    import cv2
    from mhxy.core.interaction.click import npc_box
    from mhxy.core.navigation.world import WORLD
    from mhxy.core.recovery import TargetChanged
    from ok.feature.Box import Box

    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    mouse.reference = np.zeros((480, 640, 3), np.uint8)
    mouse.reference[:] = (150, 90, 40)  # 岩壁也有蓝色，光圈移走后不能算命中。
    cv2.ellipse(mouse.reference, (65, 405), (47, 21), 0, 0, 360, (255, 120, 0), 6)
    box = npc_box(Box(16, 374, 98, 62), WORLD.points[pid], frame=mouse.reference)
    moved = np.roll(mouse.reference, 271, axis=1)
    mouse.move_verified = Mock(return_value=((45, 411), moved))
    mouse._click_button = Mock()
    with pytest.raises(TargetChanged, match="传送圈"):
        mouse.mouse_click(*box.center(), option_box=box)
    mouse._click_button.assert_not_called()
    mouse.reference = moved
    box = npc_box(Box(287, 374, 98, 62), WORLD.points[pid], frame=moved)
    mouse.move_verified.return_value = (336, 405), moved
    mouse.mouse_click(*box.center(), option_box=box)
    mouse._click_button.assert_called_once_with("left")
    mouse.close()


def test_close_picks_short_random_move_in_title():
    from mhxy.core.interaction.window import close_box
    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    frame = np.zeros((480, 640, 3), np.uint8)
    mouse._start_cursor = Mock(return_value=((420, 190), frame))
    mouse._glide = Mock()
    mouse._settled = Mock(return_value=((414, 59), frame))
    box = close_box((54, 44, 518, 24))
    with patch("mhxy.core.device.mouse.randint", side_effect=[60, 60, 530, 50, 414, 59, 98, 55, 220, 60]):
        mouse.move_verified(*box.center(), option_box=box)
    mouse._glide.assert_called_once_with((420, 190), 414, 59)
    mouse.close()


def test_title_waits_for_hdmi_before_single_press():
    mouse = Mouse(Mock(), Mock(), Event())
    mouse._move, mouse._click_button = Mock(), Mock()
    before = np.full((1080, 1920, 3), 140, np.uint8)
    after = before.copy()
    after[258:277, 1111:1123] = 0
    mouse.camera.capture_hdmi.side_effect = [(before, 1, 0), (after, 2, 0)]
    mouse.vision.extract_windows.return_value = [dict(left=692, top=300)]
    with patch("mhxy.core.device.mouse.choice", return_value=2*376+300):
        mouse.focus_window((692, 300), before)
    mouse._click_button.assert_called_once_with("left")
    mouse.close()


@pytest.mark.parametrize("pick", [min, max])
def test_focus_spans_blank_title_and_skips_text(pick):
    mouse = Mouse(Mock(), Mock(), Event())
    mouse._move, mouse._click_button = Mock(), Mock()
    before = np.full((1080, 1920, 3), 140, np.uint8)
    before[255:261, 990:1070:2] = 0

    def choose(blank):
        assert all(not 178 <= i % 376 < 258 for i in blank)
        return pick(blank)

    def moved():
        x, y = mouse._move.call_args.args
        after = before.copy()
        after[y:y+19, x:x+12] = 0
        return after, 1, 0

    mouse.camera.capture_hdmi.side_effect = moved
    mouse.vision.extract_windows.return_value = [dict(left=692, top=300)]
    with patch("mhxy.core.device.mouse.choice", side_effect=choose):
        mouse.focus_window((692, 300), before)
    assert mouse._move.call_args_list[0].args == ((812, 256) if pick == min else (1187, 260))
    mouse._click_button.assert_called_once_with("left")
    mouse.close()


@pytest.mark.parametrize("window", ["对话窗口", "交易窗口"])
@pytest.mark.parametrize("shift", [None, 2, 12])
def test_window_disappears_or_moves_before_press(window, shift):
    from mhxy.core.recovery import TargetChanged

    mouse = Mouse(Mock(), Mock(), Event())
    mouse.origin = (0, 0)
    mouse.reference = np.zeros((480, 640, 3), np.uint8)
    mouse.move_verified = Mock(return_value=((208, 199), mouse.reference.copy()))
    mouse._click_button = Mock()
    def hits(dx):
        return [] if dx is None else [dict(name=window, xyxy=(50+dx, 50, 590+dx, 420))]
    with patch("mhxy.core.vision.window.window_hits", side_effect=[hits(0), hits(shift)]):
        if shift == 2:
            mouse.mouse_click(208, 199)
            mouse._click_button.assert_called_once()
        else:
            with pytest.raises(TargetChanged):
                mouse.mouse_click(208, 199)
            mouse._click_button.assert_not_called()
    mouse.close()
