from pathlib import Path
from threading import Event
from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from mhxy.core.device.calibration import check_grid
from mhxy.core.device.mouse import cursor_tip
from mhxy.core.navigation.hover import read_hover
from mhxy.core.navigation.navigator import Navigator
from mhxy.core.navigation.tab_map import changan_panel, locate_tab, map_area
from mhxy.core.navigation.walker import Walker
from mhxy.core.navigation.world import WORLD
from mhxy.core.vision.detector import Vision
from mhxy.core.vision.scene import name_highlight
from mhxy.core.vision.templates import template


def shot(name):
    path = Path(__file__).parent / "image/debug/paoshang_shots" / name
    return cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), 1)


def test_merchant_name_highlight():
    # 两次到地府，按字形左上角对齐商人名字。
    idle = shot("地府跑北俱/win1_20261212_184412_388.png")[295:317, 196:276]
    active = shot("地府跑北俱/win1_20261212_183659_957.png")[311:333, 229:309]
    assert name_highlight(idle, active)
    assert not name_highlight(idle, idle)
    assert not name_highlight(idle, np.roll(active, 18, axis=1))
    assert not name_highlight(idle, active, on_map=True)


@pytest.mark.parametrize("name,scene,coord", [
    ("跑商/win1_20261212_182638_217.png", "大唐国境", (45, 329)),
    ("跑商/win1_20261212_182727_279.png", "大唐国境", (88, 252)),
    ("地府跑北俱/win1_20261212_183653_825.png", "地府", (84, 11)),
    ("地府跑北俱/win1_20261212_184403_189.png", "地府", (70, 52)),
    ("地府跑北俱/win1_20261212_183844_233.png", "赤水洲", (60, 58)),
    ("地府跑北俱/win1_20261212_183914_909.png", "女魃墓", (45, 51)),
    ("地府跑北俱/win1_20261212_183917_973.png", "女魃墓", (6, 6)),
    ("win1_20261221_203521_898.png", "东海岩洞", (86, 30)),
    ("win1_20261221_203601_774.png", "东海湾", (64, 16)),
    ("win1_20261221_203617_110.png", "傲来国", (123, 88)),
    ("win1_20261221_203816_735.png", "花果山", (24, 103)),
    ("win1_20261221_204952_139.png", "花果山", (3, 8)),
    ("win1_20261221_204240_517.png", "北俱芦洲", (154, 115)),
    ("win1_20261221_203902_744.png", "北俱芦洲", (193, 5)),
    ("win1_20261221_203927_281.png", "长寿郊外", (159, 167)),
    ("win1_20261221_203954_886.png", "长寿村", (136, 50)),
])
def test_tab_projection_against_hover(name, scene, coord):
    frame = shot(name)
    panel = locate_tab(frame)
    assert panel.scene == scene
    left, top, right, bottom = panel.bounds
    areas = panel.close_areas()
    title, mode = areas[0]
    cross, button = areas[-1]
    assert mode == "right" and button == "left"
    assert title.x <= left+32 and title.x+title.width >= cross.x-8
    header = areas[1][0]
    assert header.y == top-38 and header.width >= 48
    for u in (header.x, header.center()[0], header.x+header.width-1):
        for v in (top-37, top-30, top-21):
            assert panel.close_box_at(u, v, "right")
        assert not panel.close_box_at(u, top-2, "right")
    assert not panel.close_box_at(cross.x, cross.y, "right")
    assert not panel.close_box_at(left+10, bottom+4, "right")
    assert not panel.close_box_at(right-10, bottom+4, "right")
    assert all(b.y+b.height <= top or b.y >= bottom or b.x >= right for b, _ in areas)
    if scene != "东海岩洞":
        assert not panel.close_box_at(right+3, top+200, "right")
        assert not panel.close_box_at(right+79, bottom+4, "right")
        assert panel.close_box_at(right+35, bottom-8, "right")
        assert not panel.close_box_at(right+35, top+185, "right")
    # 首次身份确认后，模拟公告同时遮挡标题和路径。
    covered = frame.copy()
    covered[:panel.bounds[1]] = 0
    assert locate_tab(covered) is None
    assert locate_tab(covered, panel) == panel
    assert locate_tab(np.roll(covered, 10, axis=1), panel) is None
    assert locate_tab(np.zeros_like(frame), panel) is None
    tip = cursor_tip(frame)
    assert read_hover(frame, tip) == coord
    assert max(abs(a-b) for a, b in zip(panel.project(*coord), tip)) <= 2
    for point in WORLD.scene(scene)["points"]:
        if point["position_status"] == "verified":
            panel.project(*WORLD.position(point["id"]))
        else:
            with pytest.raises(ValueError, match="地点坐标未确认"):
                WORLD.position(point["id"])


def test_diyu_entrance_reads_label_but_keeps_calibrated_ring():
    frame = shot("跑商/win1_20261212_182727_279.png")
    vision = Mock()
    vision.reader.return_value.boxes = None
    panel = locate_tab(frame)
    u, v = panel.project(48, 326)
    assert map_area(frame, panel, 48, 326, vision) == (u-2, v-2, u+2, v+2)
    vision.reader.assert_called_once()


def test_covered_map_path_is_not_a_confirmed_panel():
    assert locate_tab(shot("win1_20261221_203755_264.png")) is None


def test_map_after_single_line_ocr_falls_back_without_boxes():
    from types import SimpleNamespace

    frame = shot("地府跑北俱/win1_20261212_183653_825.png")
    vision = Mock()
    vision.reader.return_value = SimpleNamespace(txts=("地府货商",), scores=(.99,))
    panel = locate_tab(frame)
    u, v = panel.project(68, 50)
    assert map_area(frame, panel, 68, 50, vision) == (u-4, v-4, u+4, v+4)
    assert vision.reader.call_args.kwargs["use_det"] is True


def test_wrong_tab_never_clicks():
    capture = Mock(origin=(0, 0), exit_event=Event())
    capture.bot.vision = Vision()
    capture.bot.vision.detect = Mock(return_value=[])
    capture.get_frame.side_effect = [shot("地府跑北俱/win1_20261212_183623_150.png"),
                                     shot("地府跑北俱/win1_20261212_183653_825.png")]
    interaction = Mock()
    with pytest.raises(RuntimeError, match="地图发生变化"):
        Walker(capture, interaction).start_walk("guojing", 48, 326)
    interaction.click.assert_not_called()


@pytest.mark.parametrize("retry", [True, False])
def test_only_relocate_before_submission(retry):
    from mhxy.core.recovery import TargetChanged

    capture = Mock(origin=(0, 0), exit_event=Event())
    capture.bot.vision.reader.return_value.boxes = None
    capture.bot.vision.read_scene.return_value = "大唐国境"
    capture.bot.vision.captcha.return_value = False
    capture.bot.vision.detect.return_value = []
    panel = shot("跑商/win1_20261212_182727_279.png")
    empty = np.zeros_like(panel)
    capture.get_frame.side_effect = [empty, panel, panel, panel, empty]
    interaction = Mock()
    interaction.click.side_effect = [TargetChanged("丢失光标") if retry else RuntimeError("结果未知"), None]
    walker = Walker(capture, interaction)
    if retry:
        walker.start_walk("guojing", 48, 326)
        assert interaction.click.call_count == 2
    else:
        with pytest.raises(RuntimeError, match="结果未知"):
            walker.start_walk("guojing", 48, 326)
        interaction.click.assert_called_once()
    interaction.press_tab.assert_called_once()


def test_map_recomputes_area_when_dragged_before_click():
    from mhxy.core.recovery import TargetChanged

    capture = Mock(origin=(0, 0), exit_event=Event())
    vision = capture.bot.vision
    vision.read_scene.return_value = "长安城"
    vision.captcha.return_value = False
    vision.detect.return_value = []
    vision.reader.return_value.boxes = None
    vision.reader.return_value.txts = ("长安货商",)
    vision.reader.return_value.scores = (.99,)
    frame = shot("跑商/win1_20261212_182509_282.png")
    shifted = np.roll(frame, 12, axis=1)
    capture.get_frame.side_effect = [frame, frame, shifted]
    walker = Walker(capture, Mock())
    walker.interaction.click.side_effect = [TargetChanged(), None]
    walker.close_map = Mock()
    walker.start_walk("changan", 396, 172)
    first, second = walker.interaction.click.call_args_list
    l, t, r, b = first.kwargs["map_area"]
    assert second.kwargs["map_area"] == (l+12, t, r+12, b)
    walker.close_map.assert_called_once_with(locate_tab(shifted))
    walker.interaction.press_tab.assert_not_called()


@pytest.mark.parametrize("scene,pos,label", [
    ("长安城", (299, 114), "长安商人"),
    ("长安城", (396, 172), "长安货商"),
    ("长安城", (280, 43), "驿站老板"),
    ("地府", (146, 4), "大唐国境"),
])
def test_local_label_search(scene, pos, label):
    images = {"长安城": "跑商/win1_20261212_182509_282.png",
              "大唐国境": "跑商/win1_20261212_182727_279.png",
              "地府": "地府跑北俱/win1_20261212_183653_825.png"}
    frame = shot(images[scene])
    panel = locate_tab(frame)
    x, y = panel.project(*pos)
    l, t, r, b = panel.bounds
    left, top = max(l, x-48), max(t, y-17)
    box = (np.array([[x-15, y-8], [x+6, y-8], [x+6, y+1], [x-15, y+1]]) - (left, top))*3
    vision = Mock()
    result = vision.reader.return_value
    result.boxes, result.txts, result.scores = [box], [label], [.97]
    target = map_area(frame, panel, *pos, vision)
    shape = vision.reader.call_args.args[0].shape[:2]
    assert target[0] < target[2] and target[1] < target[3]
    if scene == "长安城":
        assert shape == (68, 216) and not vision.reader.call_args.kwargs["use_det"]
        assert target == ((x-11, y-20, x+9, y-16) if label == "驿站老板" else (x-8, y-7, x+6, y-3))
    else:
        assert shape == ((min(b, y+18)-top)*3, (min(r, x+49)-left)*3)
    fallback = map_area(np.zeros_like(frame), panel, *pos, vision)
    assert map_area(frame, panel, *pos, vision, coordinate_only=True) == fallback
    assert (target == fallback) == (scene == "地府")
    result.txts = ["其他目标"]
    assert map_area(frame, panel, *pos, vision) == fallback
    result.txts, result.scores, result.boxes = [label]*2, [.99]*2, [box]*2
    assert map_area(frame, panel, *pos, vision) == fallback


def test_ticket_walk_to_entrance_and_merchant(monkeypatch):
    from itertools import count
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=count(0, .5)))
    nav = Navigator()
    nav.carrying_ticket = True
    nav.next_frame = Mock()
    nav.frame = shot("地府跑北俱/win1_20261212_183644_621.png")
    assert "guojing.diyu_entrance.to_diyu" in nav.routes
    nav.npc_vision = Vision()
    nav.in_map = lambda scene: nav.npc_vision.read_scene(nav.frame) == WORLD.scene(scene)["name"]
    merchant = Mock()
    merchant.center.return_value = (271, 263)
    nav._npc = Mock(side_effect=lambda name, *args: None if name == "portal" else merchant)
    nav.walker = Mock()
    frames = iter(["183647_687", "183644_621", "183647_687", "183650_760", "183659_957", "183659_957"])

    def wait(check, **kwargs):
        for stamp in frames:
            assert nav.walker.start_walk.call_count == (2 if stamp == "183659_957" else 1)
            nav.frame = shot(f"地府跑北俱/win1_20261212_{stamp}.png")
            if result := check():
                return result

    nav.wait_until = wait
    nav.goto("diyu.merchant", start="大唐国境")
    assert [c.args for c in nav.walker.start_walk.call_args_list] == [
        ("guojing", 48, 326), ("diyu", 88, 8)]
    nav._npc.assert_called_with("merchant")
    assert sum(c.args[0] == "merchant" for c in nav._npc.call_args_list) == 2


def test_title_pair_and_projection():
    frame = np.zeros((480, 640, 3), np.uint8)
    title = template("maps/titles/长安城.png")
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


@pytest.mark.parametrize("mode", ["auto", "right", "left"])
def test_walk_clicks_once_and_confirms_twice(mode):
    capture = Mock(origin=(100, 50), exit_event=Event())
    capture.get_frame.return_value = np.full((480, 640, 3), 180 if mode == "left" else 30, np.uint8)
    interaction = Mock()
    vision = capture.bot.vision
    vision.detect.return_value = []
    vision.read_position.return_value = ("长安城", 30, 50)
    vision.read_scene.return_value = "长安城"
    vision.read_location.side_effect = [
        ("长安城", (385, 268)), ("长安城", None),
        ("长安城", (385, 268)), ("长安城", (386, 268)),
        ("长安城", (386, 268)), ("长安城", (386, 268)),
    ]
    panels = [None] + [changan_panel()] * (2 if mode == "auto" else 3) + [None]
    if mode == "left":
        from mhxy.core.recovery import TargetChanged
        interaction.click.side_effect = [None, TargetChanged(), TargetChanged(), None]
        panels[-1:-1] = [changan_panel(), changan_panel()]
    with patch("mhxy.core.navigation.walker.locate_tab", side_effect=panels):
        assert Walker(capture, interaction).walk("长安城", 385, 268) == ("长安城", 386, 268)
    click = interaction.click.call_args_list[0]
    assert click.kwargs["map_target"] == (385, 268)
    l, t, r, b = click.kwargs["map_area"]
    u, v = click.args
    assert l <= u <= r and t <= v <= b and l < r and t < b
    interaction.press_tab.assert_called_once_with()
    assert interaction.click.call_count == {"auto": 1, "right": 2, "left": 4}[mode]
    if mode != "auto":
        x, y = interaction.click.call_args.args
        assert interaction.click.call_args.kwargs["key"] == mode
        assert (53 <= y <= 108 or 388 <= y <= 393 or 419 <= y <= 421) if mode == "right" else (586 <= x <= 594 and 57 <= y <= 65)
        assert changan_panel().close_box_at(x, y, mode)
        assert not changan_panel().close_box_at(x, 425, "right")


def test_merchant_switches_to_visual_approach_before_stopping():
    walker = Walker(Mock(origin=(0, 0), exit_event=Event()), Mock())
    walker.vision.read_location.side_effect = [("长安城", (406, 172)), ("长安城", (403, 172))]
    walker.wait = lambda check, *_: check(None) or check(None)
    assert walker._wait_arrival("长安城", 396, 172, 7, 90, approach=True) is None
    assert walker.vision.read_location.call_count == 2


def test_walk_retries_stopped_character_once():
    capture = Mock(origin=(100, 50), exit_event=Event())
    walker = Walker(capture, Mock())
    walker.start_walk = Mock()
    stuck = ("长安城", (448, 170))
    arrived = ("长安城", (399, 172))
    walker.vision.read_location.side_effect = [stuck, stuck, arrived, arrived]
    walker.wait = lambda check, *_: check(None) or check(None) or check(None)
    with patch("mhxy.core.navigation.walker.monotonic", side_effect=[0, 1, 6]):
        assert walker._wait_arrival("长安城", 396, 172, 7, 90) == ("长安城", 399, 172)
    walker.start_walk.assert_called_once_with("长安城", 396, 172, coordinate_only=True)


def test_wrong_map_replans_from_confirmed_scene():
    from mhxy.core.recovery import InteractionTimeout
    nav = Navigator()
    nav.frame = Mock()
    nav.npc_vision = Mock()
    nav.npc_vision.read_scene.return_value = "大唐国境"
    nav.in_map = Mock(return_value=False)
    nav.wait_until = lambda check, **kwargs: check() or check()
    nav._transfer = Mock(side_effect=[InteractionTimeout("过图超时"), None])
    nav.goto("地府", start="无名城")
    assert [call.args[1] for call in nav._transfer.call_args_list] == ["帮派", "地府"]


@pytest.mark.parametrize("pid,start", [
    ("changan.merchant", "changan"), ("changan.station", "changan"),
    ("aolai.goods_merchant", "aolai"), ("diyu.merchant", "guojing"),
])
def test_visible_target_skips_map_even_at_edge_or_after_transfer(pid, start):
    from ok.feature.Box import Box
    nav = Navigator()
    nav.next_frame = nav.sleep = nav._transfer = Mock()
    nav.in_map = Mock(return_value=True)
    nav.walker = Mock()
    nav.npc_vision = Mock()
    box = Box(105, 90, 45, 76)
    nav._npc = Mock(return_value=box)
    assert nav.goto(pid, start=start) is box
    assert not nav.walker.mock_calls
    if WORLD.points[pid]["yolo_class"] == "merchant":
        nav._npc.assert_any_call(WORLD.points[pid]["name"], "merchant")


@pytest.mark.parametrize("x,skip", [(158, True), (60, False)])
def test_portal_checks_position_before_opening_map(x, skip):
    from ok.feature.Box import Box
    nav = Navigator()
    nav.next_frame = nav.click_target = nav._wait = Mock()
    nav.frame = np.zeros((480, 640, 3), np.uint8)
    nav.executor = Mock()
    nav.walker = Mock()
    nav.in_map = lambda key: key == "jiaowai"
    nav.npc_vision = Mock()
    nav.npc_vision.read_position.return_value = ("长寿郊外", x, 166)
    nav._target = Mock(return_value=Box(280, 150, 90, 50))
    edge = next(e for e in WORLD.links["jiaowai"] if e["from"] == "jiaowai.changshou_entrance")
    nav._transfer(edge, "长寿村")
    assert nav.walker.start_walk.call_count == int(not skip)
    assert nav._target.call_args.kwargs.get("probe", False) == skip


@pytest.mark.parametrize("moving", [False, True])
def test_nearby_station_name_avoids_reopening_map_only_when_still(moving):
    nav = Navigator()
    nav.frame = np.random.default_rng(21).integers(0, 80, (480, 640, 3), dtype=np.uint8)
    nav.frame[160:340, 160:480] = 30
    nav.frame[273:288, 292:354] = (0, 225, 225)
    nav.in_map = Mock(return_value=True)
    nav.npc_vision = Mock()
    nav.npc_vision.detect.return_value = []
    nav.npc_vision.reader.return_value = Mock(txts=("驿站老板",), scores=(.99,))
    nav.next_frame = Mock()
    nav.sleep = Mock()
    nav.walker = Mock()
    nav._target = Mock()
    with patch("mhxy.core.navigation.navigator.scene_still", return_value=not moving):
        box = nav._approach("jiaowai.station")
    if moving:
        nav.walker.start_walk.assert_called_once()
    else:
        nav.walker.start_walk.assert_not_called()
        assert box.name == "驿站老板"


def test_missing_merchant_rewalks_once_only_on_clear_scene():
    from mhxy.core.recovery import InteractionTimeout
    nav = Navigator()
    nav.frame = Mock()
    nav.next_frame = Mock()
    nav.walker = Mock()
    nav.in_map = Mock(return_value=True)
    nav.npc_vision = Mock()
    nav.npc_vision.detect.return_value = []
    nav.npc_vision.captcha.return_value = False
    nav._target = Mock(side_effect=[InteractionTimeout("停错位置"), "货商"])
    assert nav._approach("diyu.goods_merchant") == "货商"
    assert nav.walker.start_walk.call_count == 2
    nav.npc_vision.captcha.return_value = True
    nav._target.side_effect = InteractionTimeout("战斗")
    with pytest.raises(InteractionTimeout):
        nav._approach("diyu.goods_merchant")
    assert nav.walker.start_walk.call_count == 3


@pytest.mark.parametrize("method", ["walk", "start_walk"])
def test_reject_unmapped_scene_and_changed_origin(method):
    capture = Mock(origin=(100, 50), exit_event=Event())
    interaction = Mock()
    walker = Walker(capture, interaction)
    with pytest.raises(ValueError):
        getattr(walker, method)("帮派", 100, 100)
    capture.get_frame.assert_not_called()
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
    with patch("mhxy.core.device.calibration.ROOT", tmp_path):
        rows = check_grid(capture)
    assert len(rows) == 9
    assert rows[4]["actual"] == [320, 240]
    assert mouse.move_verified.call_count == 9
    mouse.mouse_click.assert_not_called()

@pytest.mark.parametrize("scene", [m["name"] for m in WORLD.maps.values()])
def test_map_only_label(scene):
    from mhxy.core.vision.detector import Vision

    vision = Vision()
    from mhxy.core.navigation.world import WORLD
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


@pytest.mark.parametrize("stamp,scene", [
    ("203236_096", "大唐国境"), ("203546_437", "东海湾"), ("203614_044", "傲来国"),
    ("203813_668", "花果山"), ("203853_543", "北俱芦洲"), ("203921_147", "长寿郊外"),
    ("203951_818", "长寿村"), ("205307_218", "地府"),
])
def test_real_map_header_without_coordinates(stamp, scene):
    vision = Vision()
    vision.reader = Mock()
    assert vision.read_location(shot(f"win1_20261221_{stamp}.png")) == (scene, None)
    vision.reader.assert_not_called()


@pytest.mark.parametrize("pid", list(WORLD.points))
def test_every_point_can_approach_without_player_coordinates(pid):
    nav = Navigator()
    nav.walker = Mock()
    nav.walker.walk.return_value = None
    nav._target = Mock()
    key = pid.split(".")[0]
    scene = WORLD.scene(key)
    if scene["supports_tab_map"] and WORLD.points[pid]["position_status"] != "verified":
        with pytest.raises(ValueError, match="地点坐标未确认"):
            nav._approach(pid)
        assert not nav.walker.mock_calls
        nav._target.assert_not_called()
        return
    assert nav._approach(pid) is nav._target.return_value
    if not scene["supports_tab_map"]:
        assert not nav.walker.mock_calls
    elif key == "changan":
        nav.walker.walk.assert_called_once()
    else:
        nav.walker.start_walk.assert_called_once_with(key, *WORLD.position(pid))
    assert nav._target.call_args.args == (pid,)


def test_coordinate_ocr_failure_keeps_map_but_not_position():
    vision = Vision()
    vision.reader = Mock(return_value=Mock(txts=("长安城[3?,12]",), scores=(.8,)))
    frame = shot("win1_20261221_202655_421.png")
    assert vision.read_scene(frame) == "长安城"
    vision.reader.assert_not_called()
    assert vision.read_position(frame) is None
    vision.reader.assert_called_once()


def test_walking_loses_coordinates_without_resubmitting():
    capture = Mock(origin=(0, 0), exit_event=Event())
    vision = capture.bot.vision
    vision.read_position.return_value = ("长安城", 12, 34)
    vision.read_location.return_value = ("长安城", None)
    walker = Walker(capture, Mock())
    walker.start_walk = Mock()
    assert walker.walk("长安城", 299, 114) is None
    walker.start_walk.assert_called_once_with("长安城", 299, 114)


@pytest.mark.parametrize("arrived", [True, False])
def test_transfer_timeout_rechecks_without_resubmitting(arrived):
    from mhxy.core.recovery import InteractionTimeout

    nav = Navigator()
    nav._transfer = Mock(side_effect=InteractionTimeout("过图超时"))
    end = "大唐国境" if arrived else "长安城"
    nav.current_map = Mock(side_effect=["长安城", end, end])
    nav.wait_until = lambda check, **kwargs: check() or check() or check()
    if arrived:
        nav.goto("guojing", start="changan")
    else:
        with pytest.raises(InteractionTimeout, match="复核未确认"):
            nav.goto("guojing", start="changan")
    nav._transfer.assert_called_once()
    assert nav.current_map.call_count == 3


@pytest.mark.parametrize("offset", [-2, 0, 2, 3])
def test_changan_location_offset(offset):
    vision = Vision()
    vision.reader = Mock(return_value=Mock(txts=("长安城[390,262]",), scores=(.9955,)))
    frame = np.zeros((480, 640, 3), np.uint8)
    glyph = vision.map_font["changan"]
    x = 16 + 19 + offset
    frame[27:40, x:x+glyph.shape[1]] = glyph[:, :, None]*255
    expected = ("长安城", 390, 262) if abs(offset) <= 2 else None
    assert vision.read_position(frame) == expected


def test_start_map_recovers_after_blank_frame():
    nav = Navigator()
    nav.next_frame = Mock()
    nav.frame = Mock()
    nav.npc_vision = Mock()
    nav.npc_vision.read_scene.side_effect = [None, "长安城", "长安城"]
    nav.wait_until = lambda check, **kwargs: check() or check()
    nav._transfer = Mock()
    nav.goto("guojing")
    nav._transfer.assert_called_once()


def test_walk_to_entrance_clicks_only_stable_nearby_portal():
    from ok.feature.Box import Box

    nav = Navigator()
    nav.frame = np.zeros((480, 640, 3), np.uint8)
    nav.walker = Mock()
    nav.executor = Mock()
    nav.npc_vision = Mock()
    nav.npc_vision.is_battle_scene.return_value = False
    nav._click_once = Mock()
    nav.in_map = lambda key: WORLD.scene(key)["id"] == ("diyu" if nav._click_once.called else "guojing")
    far = Box(10, 100, 43, 64)
    moving = Box(375, 135, 43, 64)
    near = Box(334, 133, 43, 64)
    nav._npc = Mock()

    def wait(check, **kwargs):
        for _ in range(8):
            if result := check():
                return result
        pytest.fail("未确认传送点或地府")

    nav.wait_until = wait
    nav.next_frame = Mock()
    nav._step_aside = Mock()
    nav.npc_vision.captcha.return_value = False
    nav.sleep = Mock()
    nav.f9_used = True  # 前面的 NPC 已经用过 F9
    with patch("mhxy.core.interaction.npc.monotonic", side_effect=[0, 1.3, 2, 3.3, 4]), patch(
            "mhxy.core.interaction.npc.scene_still", side_effect=[False, True]):
        nav._npc.side_effect = [far, far, None, None, None, moving, near, near]
        nav.goto("diyu", start="guojing")
    nav._step_aside.assert_called_once()
    nav.executor.interaction.press_f9.assert_called_once()
    nav._click_once.assert_called_once_with(near, "地府入口")
    assert nav._npc.call_count == 8


def test_diyu_entrance_waits_until_stopped_to_step_then_hide():
    nav = Navigator()
    nav.executor = Mock()
    nav.npc_vision = Mock()
    nav.npc_vision.detect.return_value = []
    nav.npc_vision.is_battle_scene.return_value = False
    nav.in_map = lambda scene: scene == "guojing"
    nav._npc = Mock(return_value=None)
    nav._step_aside = nav.executor.interaction.step
    nav.npc_vision.captcha.return_value = False
    nav.sleep = Mock()

    def wait(check, **kwargs):
        nav.frame = shot("地府跑北俱/win1_20261212_183644_621.png")
        assert check() is None
        nav.frame = shot("地府跑北俱/win1_20261212_183647_687.png")
        assert check() is None
        nav._step_aside.assert_not_called()
        nav.executor.interaction.press_f9.assert_not_called()
        for _ in range(3):
            assert check() is None
        assert [c[0] for c in nav.executor.interaction.method_calls] == ["step", "press_f9"]
        return True

    nav.wait_until = wait
    with patch("mhxy.core.interaction.npc.monotonic", side_effect=[0, 1.3, 2, 3.3, 4]):
        nav._target("guojing.diyu_entrance", portal_destination="地府")


def test_scene_motion_on_diyu_screenshots():
    from mhxy.core.checks import scene_still

    def frame(stamp):
        return shot(f"地府跑北俱/win1_20261212_{stamp}.png")

    first = frame("183653_825")
    assert not scene_still(frame("183650_760"), first)
    assert scene_still(first, frame("183656_890"))
    assert not scene_still(np.zeros_like(first), np.zeros_like(first))

@pytest.mark.parametrize("visible", [True, False])
def test_resume_at_diyu_entrance(visible):
    from ok.feature.Box import Box

    nav = Navigator()
    nav.next_frame = Mock()
    nav.frame = shot("地府跑北俱/win1_20261212_183647_687.png")
    nav.walker = Mock()
    nav.executor = Mock()
    nav.npc_vision = Mock()
    nav.npc_vision.is_battle_scene.return_value = False
    nav._click_once = Mock()
    nav.in_map = lambda key: WORLD.scene(key)["id"] == ("diyu" if nav._click_once.called else "guojing")
    near = Box(341, 137, 36, 58, name="portal")
    nav._npc = Mock(side_effect=[near, near] if visible else [None, None, near, near])
    nav.wait_until = lambda check, **kwargs: check() or check()
    nav.goto("diyu", start="guojing")
    nav.walker.start_walk.assert_not_called()
    nav.npc_vision.is_battle_scene.assert_not_called()
    nav.executor.interaction.press_f9.assert_not_called()
    nav._click_once.assert_called_once_with(near, "地府入口")


def test_diyu_map_with_cursor_on_top_border():
    frame = shot("地府跑北俱/win1_20261212_183653_825.png").copy()
    panel = locate_tab(frame)
    assert panel.scene == "地府"
    frame[54:76, 390:405] = 0
    assert locate_tab(frame) == panel


@pytest.mark.parametrize("window, repeats", [(None, 1), ("地图窗口", 0), ("对话窗口", 0)])
def test_tab_retry_only_on_clear_scene(window, repeats):
    capture, interaction = Mock(), Mock()
    walker = Walker(capture, interaction)
    walker.vision.detect.return_value = [{"name": window}] if window else []
    walker.vision.read_scene.return_value = "地府"
    walker.vision.captcha.return_value = False
    panel = Mock()
    walker.wait = lambda check, *_: check(None) or check(None) or check(None) or check(None)
    with patch("mhxy.core.navigation.walker.locate_tab", side_effect=[None, None, None, panel]), patch(
            "mhxy.core.navigation.walker.monotonic", side_effect=[0, 2, 3, 4]):
        assert walker._wait_for_map("地府") is panel
    assert interaction.press_tab.call_count == repeats


def test_tab_rejects_identical_but_wrong_title_and_path():
    frame = shot("地府跑北俱/win1_20261212_183653_825.png")
    panel = locate_tab(frame)
    x, y = panel.bounds[0] - 10 + 232 - 14, panel.bounds[1] - 56
    wrong = frame[y:y+14, x:x+28][:, ::-1].copy()
    frame[y:y+14, x:x+28] = wrong
    frame[y+29:y+43, x-188:x-160] = wrong
    assert locate_tab(frame) is None

def test_tab_with_broadcast_over_path():
    path = Path(__file__).resolve().parents[1] / "train/annotation/npc/npc-v3_capture_1761.png"
    if not path.exists():
        pytest.skip("缺少公告遮挡截图")
    frame = cv2.imdecode(np.fromfile(path, np.uint8), 1)
    assert locate_tab(frame).scene == "北俱芦洲"
    frame[48:83, 92:130] = 0
    assert locate_tab(frame) is None


def test_portal_relocate_before_press_does_not_reopen_map():
    from mhxy.core.recovery import TargetChanged
    from ok.feature.Box import Box

    nav = Navigator()
    nav.walker = Mock()
    nav.executor = Mock()
    nav.frame = np.zeros((480, 640, 3), np.uint8)
    nav.next_frame = Mock()
    nav.sleep = Mock()
    nav.npc_vision = Mock()
    nav.npc_vision.captcha.return_value = False
    nav.in_map = lambda key: key == "aolai"
    nav._target = Mock(side_effect=[Box(280, 150, 90, 50), Box(340, 160, 90, 50)])
    nav._click_once = Mock(side_effect=[TargetChanged("画面移动"), True])
    nav._wait = Mock()
    nav._transfer(next(e for e in WORLD.links["aolai"] if e["from"] == "aolai.huaguo_entrance"), "花果山")
    nav.walker.start_walk.assert_called_once()
    nav.executor.interaction.press_f9.assert_called_once()
    assert [c.args[0].x for c in nav._click_once.call_args_list] == [280, 340]


@pytest.mark.parametrize("sent", [True, False])
def test_no_tab_entrance_retries_only_before_press(sent):
    from mhxy.core.recovery import TargetChanged
    from mhxy.core.recovery import InteractionTimeout
    from ok.feature.Box import Box

    nav = Navigator()
    nav.executor = Mock()
    nav.frame = np.zeros((480, 640, 3), np.uint8)
    nav.next_frame = Mock()
    nav.npc_vision = Mock()
    nav.npc_vision.captcha.return_value = False
    nav.in_map = lambda key: key == "guild"
    nav._target = Mock(side_effect=[Box(400, 344, 98, 60), Box(402, 344, 98, 60)])
    nav._click_once = Mock()
    nav._wait = Mock()
    edge = next(e for e in WORLD.links["guild"] if e["from"] == "guild.changan_entrance")
    if sent:
        nav._wait.side_effect = InteractionTimeout("未确认过图")
        with pytest.raises(InteractionTimeout):
            nav._transfer(edge, "长安城")
        nav._click_once.assert_called_once()
    else:
        nav._click_once.side_effect = [TargetChanged("尚未发送"), None]
        nav._transfer(edge, "长安城")
        assert [c.args[0].x for c in nav._click_once.call_args_list] == [400, 402]


def test_portal_landmark_skips_tab_but_still_requires_ring():
    nav = Navigator()
    nav.frame = np.zeros((480, 640, 3), np.uint8)
    nav.npc_vision = Mock()
    pid = "aolai.huaguo_entrance"
    nav.npc_vision.locate.return_value = pid
    nav.in_map = Mock(return_value=True)
    nav._near_portal = Mock(return_value=False)
    nav.executor, nav.walker = Mock(), Mock()
    nav._target = Mock(return_value=True)  # 等光圈时已经过图
    nav.click_target = Mock()
    edge = next(e for e in WORLD.links["aolai"] if e["from"] == pid)
    nav._transfer(edge, "花果山")
    nav._target.assert_called_once_with(pid, portal_destination="花果山", nearby=True)
    nav.walker.start_walk.assert_not_called()
    nav.click_target.assert_not_called()


@pytest.mark.parametrize("same_scene, captcha", [(False, False), (True, True)])
def test_portal_relocation_cancelled_when_scene_unsafe(same_scene, captcha):
    from mhxy.core.recovery import TargetChanged
    from ok.feature.Box import Box

    nav = Navigator()
    nav.frame = np.zeros((480, 640, 3), np.uint8)
    nav.npc_vision = Mock()
    nav.npc_vision.captcha.return_value = captcha
    nav.in_map = Mock(return_value=same_scene)
    nav.next_frame = nav.sleep = Mock()
    nav._near_portal = Mock(return_value=True)
    nav._target = Mock(return_value=Box(280, 150, 90, 50))
    nav._click_once = Mock(side_effect=TargetChanged("点击前目标改变"))
    nav.executor, nav.walker = Mock(), Mock()
    edge = next(e for e in WORLD.links["aolai"] if e["from"] == "aolai.huaguo_entrance")
    with pytest.raises(TargetChanged):
        nav._transfer(edge, "花果山")
    nav._click_once.assert_called_once()
    nav._target.assert_called_once()
    nav.walker.start_walk.assert_not_called()
    nav.executor.interaction.press_f9.assert_not_called()


def test_narrow_map_close_spans_title_and_accepts_partial_occlusion():
    frame = shot("地府跑北俱/win1_20261212_183917_973.png")
    panel = locate_tab(frame)
    left, top = panel.bounds[:2]
    x, y = left-10+157-21, top-56
    title, key = panel.close_areas()[0]
    assert key == "right" and title.x < x < title.x + title.width < panel.close_areas()[-1][0].x
    frame[y:y+14, x+17:x+22] = 255 - frame[y:y+14, x+17:x+22]
    assert locate_tab(frame) == panel
    frame[y+29:y+43, x+62:x+104] = 0
    assert locate_tab(frame) is None


def test_panel_frame_recovers_after_brief_occlusion():
    frame = shot("地府跑北俱/win1_20261212_183917_973.png")
    panel = locate_tab(frame)
    capture = Mock(origin=(0, 0), exit_event=Event())
    capture.get_frame.side_effect = [np.zeros_like(frame), frame]
    walker = Walker(capture, Mock())
    walker.vision.read_scene.return_value = None
    assert walker._panel_frame(panel, allow_closed=True) is frame
    walker.interaction.click.assert_not_called()


@pytest.mark.parametrize("left,top", [(48, 110), (28, 135)])
def test_map_close_rectangles_follow_panel(left, top):
    panel = changan_panel(left, top)
    bottom = panel.bounds[3]
    for box, key in panel.close_areas():
        x, y = box.x, box.y
        r, b = x+box.width-1, y+box.height-1
        assert box.width > 1 and box.height > 1
        if key == "right":
            assert (x, y) in [(left+31, top-57), (left+246, top-38)]
        else:
            assert (x, y) == (left+538, top-53)
        for u, v in [(x, y), (r, b), (x, b), (r, y)]:
            assert panel.close_box_at(u, v, key)
        for u, v in [(x-1, y), (r+1, b), (x, y-1), (r, b+1)]:
            hit = panel.close_box_at(u, v, key)
            if hit:
                # 标题和路径栏相接，越过公共边界会进入相邻矩形。
                assert key == "right" and {hit.y, box.y} == {top-57, top-38}
                assert v in (top-39, top-38)
    assert panel.close_box_at(left+246, top-21, "right")
    for x, y in [(421, 107), (410, 108), (440, 105), (393, 106)]:
        assert not panel.close_box_at(left+x-48, top+y-110, "right")
    assert not panel.close_box_at(left+480, top-20, "right")
    assert panel.close_box_at(left+24, top, "right") is None
    assert panel.close_box_at(left+24, bottom+18, "right") is None


@pytest.mark.parametrize("tip,expected", [((220, 180), "header"), ((370, 403), "side"),
                                         ((155, 405), "header"), ((320, 75), "title")])
def test_close_uses_nearest_large_area_not_thin_bottom(tip, expected):
    from time import monotonic
    from mhxy.core.interaction.window import close_window

    panel = locate_tab(shot("win1_20261221_203617_110.png"))
    areas = panel.close_areas()
    capture = Mock(origin=(50, 30))
    capture.bot.hardware.last_tip = (capture.origin, tip, monotonic())
    attempt = Mock()
    with patch("mhxy.core.interaction.window.choices", side_effect=lambda boxes, **kw: boxes[-1:]):
        close_window(areas, attempt, capture, include_title=True)
    box, button, retry = attempt.call_args.args
    assert button == "right" and not retry
    assert box is areas[{"title": 0, "header": 1, "side": -2}[expected]][0]
    assert not panel.close_box_at(503, 106, "right")
    assert not panel.close_box_at(555, 106, "right")


def test_map_close_can_pick_top_title_from_below_header():
    from time import monotonic
    from mhxy.core.interaction.window import close_window

    panel = changan_panel()
    areas = panel.close_areas()
    capture = Mock(origin=(0, 0))
    capture.bot.hardware.last_tip = (capture.origin, (340, 210), monotonic())
    attempt = Mock()
    with patch("mhxy.core.interaction.window.choices", side_effect=lambda boxes, **kw: boxes[:1]):
        close_window(areas, attempt, capture, include_title=True)
    attempt.assert_called_once_with(areas[0][0], "right", False)


def test_close_rechecks_same_map_before_one_cross_click(monkeypatch):
    from mhxy.core.navigation.walker import Walker
    panel = changan_panel()
    walker = Walker(Mock(), Mock())
    walker._panel_frame = Mock()
    walker._scene_visible = Mock(return_value=True)
    walker.vision.captcha.return_value = False
    walker.vision.detect.return_value = []
    monkeypatch.setattr("mhxy.core.navigation.walker.monotonic", Mock(side_effect=[0, .3, 1.1]))
    monkeypatch.setattr("mhxy.core.navigation.walker.locate_tab", Mock(side_effect=[panel, panel, panel, None]))

    def wait(check, *args):
        for count in (1, 2, 2):
            assert not check(Mock())
            assert walker.interaction.click.call_count == count
        assert check(Mock())

    walker.wait = wait
    walker.close_map(panel)
    assert [c.kwargs["key"] for c in walker.interaction.click.call_args_list] == ["right", "left"]
    assert walker.interaction.click.call_args.args == panel.close_areas()[-1][0].center()


def test_chat_notice_blocks_only_covered_region():
    from ok.feature.Box import Box
    from mhxy.core.interaction.click import npc_box
    from mhxy.core.interaction.click import box_bounds
    from mhxy.core.recovery import TargetChanged
    from mhxy.core.vision.scene import chat_top

    frame = shot("win1_20261221_202729_161.png")
    assert chat_top(frame) == 337
    point = WORLD.points["yandong.donghai_entrance"]
    with pytest.raises(TargetChanged, match="聊天"):
        npc_box(Box(4, 376, 69, 58), point, frame=frame)
    visible = npc_box(Box(240, 376, 100, 58), point, frame=frame)
    assert box_bounds(visible)[0] >= 274
    assert chat_top(shot("win1_20261221_203918_079.png")) is None


def test_clipped_portal_waits_for_full_ring(monkeypatch):
    from ok.feature.Box import Box
    nav = Navigator()
    nav.frame = np.zeros((480, 640, 3), np.uint8)
    nav.in_map = lambda scene: scene == "yandong"
    nav.npc_vision = Mock()
    nav.npc_vision.captcha.return_value = False
    partial = Box(4, 376, 69, 58)
    full = Box(244, 380, 106, 50)
    nav._npc = Mock(side_effect=[partial, partial, full, full])
    nav.wait_until = lambda check, **kw: check() or check() or check() or check()
    monkeypatch.setattr("mhxy.core.interaction.npc.portal_glow_matches", lambda *a: True)
    assert nav._target("yandong.donghai_entrance", portal_destination="东海湾") is full


def test_beiju_transfer_dialog_and_return():
    from mhxy.core.navigation.navigator import plan_route
    for start, end, npc, prompt in [
        ("北俱芦洲", "长寿村", "didun_gui", "西牛贺洲"),
        ("长寿村", "北俱芦洲", "station", "北俱芦洲"),
    ]:
        route = plan_route(start, end, carrying_ticket=True, allowed=Navigator.routes)
        assert [scene for scene, _ in route] == ["长寿郊外", end]
        edge, = [e for _, e in route if e["action"] == "talk_transfer"]
        assert WORLD.points[edge["from"]]["yolo_class"] == npc
        assert edge["prompt"] == prompt
        assert edge["option_text"] == "是的，我要去"

@pytest.mark.parametrize("state", ["visible", "missing", "moving", "arrived"])
def test_walk_portal_timeout_rechecks_current_scene(state):
    from mhxy.core.recovery import InteractionTimeout
    from ok.feature.Box import Box

    nav = Navigator()
    nav.walker = Mock()
    nav.executor = Mock()
    nav.next_frame = nav.sleep = Mock()
    nav.npc_vision = Mock()
    nav.npc_vision.captcha.return_value = False
    nav.in_map = lambda key: key == "yandong"
    nav.frame = np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    if state == "moving":
        nav.sleep = Mock(side_effect=lambda _: setattr(nav, "frame", 255-nav.frame))
    second = {"visible": Box(310, 380, 100, 50), "arrived": True}.get(state)
    nav._target = Mock(side_effect=[Box(2, 373, 90, 65), second])
    nav.click_target = Mock()
    nav._wait = Mock(side_effect=[InteractionTimeout("未确认过图"), True])
    edge = next(e for e in WORLD.links["yandong"] if e["from"] == "yandong.donghai_entrance")
    if state in ("moving", "missing"):
        with pytest.raises(InteractionTimeout):
            nav._transfer(edge, "东海湾")
    else:
        nav._transfer(edge, "东海湾")
    nav.walker.start_walk.assert_called_once()
    assert nav.click_target.call_count == (2 if state == "visible" else 1)
    if state == "visible":
        assert nav.click_target.call_args.args[1] is second


def test_moved_portal_relocated_before_long_timeout(monkeypatch):
    from ok.feature.Box import Box

    nav = Navigator()
    nav.executor = nav.walker = Mock()
    nav.next_frame = nav.sleep = Mock()
    nav.frame = np.random.default_rng(1).integers(0, 255, (480, 640, 3), dtype=np.uint8)
    nav._near_portal = nav._can_relocate = Mock(return_value=True)
    left, center = Box(16, 374, 98, 62), Box(287, 374, 98, 62)
    nav._target = Mock(side_effect=[left, center])
    nav._npc = Mock(return_value=center)
    nav.click_target = Mock()
    nav.in_map = lambda key: key == ("yandong" if nav.click_target.call_count < 2 else "东海湾")
    now = 0
    monkeypatch.setattr("mhxy.core.navigation.navigator.monotonic", lambda: now)

    def wait(check, *args, **kwargs):
        nonlocal now
        while now < 5:
            now += .5
            if check():
                return
        pytest.fail("光圈停稳后仍在等待")

    nav._wait = wait
    edge = next(e for e in WORLD.links["yandong"] if e["from"] == "yandong.donghai_entrance")
    nav._transfer(edge, "东海湾")
    assert [c.args[1] for c in nav.click_target.call_args_list] == [left, center]
    nav.walker.start_walk.assert_not_called()


def test_retry_existing_tab_without_toggling():
    capture = Mock(origin=(0, 0), exit_event=Event())
    vision = capture.bot.vision
    vision.captcha.return_value = False
    vision.detect.return_value = [{"name": "地图窗口"}]
    vision.read_scene.return_value = "大唐国境"
    vision.reader.return_value.boxes = None
    capture.get_frame.return_value = shot("跑商/win1_20261212_182727_279.png")
    walker = Walker(capture, Mock())
    walker.close_map = Mock()
    walker.start_walk("guojing", 48, 326)
    walker.interaction.press_tab.assert_not_called()
    walker.interaction.click.assert_called_once()
    walker.close_map.assert_called_once()
