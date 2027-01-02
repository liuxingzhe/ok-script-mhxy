from unittest.mock import Mock

import numpy as np
import pytest

from mhxy.config.npc_labels import NPC_IDS
from mhxy.core.interaction.npc import NpcInteraction
from mhxy.core.navigation.world import WORLD, is_merchant
from mhxy.core.recovery import InteractionTimeout
from ok.feature.Box import Box


@pytest.fixture
def npc():
    task = NpcInteraction()
    task.walker = Mock()
    task.executor = Mock()
    task.sleep = Mock()
    task.frame = np.full((480, 640, 3), 95, np.uint8)
    task.in_map = Mock(return_value=True)
    task.click = Mock(return_value=True)
    task.next_frame = Mock()
    task.npc_vision = Mock()
    task.npc_vision.detect.return_value = []
    task.npc_vision.captcha.return_value = False
    task.npc_vision.read_position.return_value = ("长安城", 299, 114)
    task._target = Mock()
    task.click_box = Mock(return_value=True)
    task.wait_until = Mock(return_value="我要交易")
    return task


@pytest.mark.parametrize("name,score,accepted", [
    ("地府商人", .99, True), ("地府货商", .99, False),
    ("灵霄阁商地府商人", .99, False), ("地府商人", .65, False),
])
def test_merchant_reads_only_name_below_body(npc, name, score, accepted):
    npc.npc_vision.detect.return_value = [dict(name="merchant", confidence=.875, xyxy=(225, 189, 275, 283))]
    reader = npc.npc_vision.reader
    reader.return_value.txts, reader.return_value.scores = (name,), (score,)
    assert (npc._npc("地府商人", "merchant") is not None) == accepted
    assert reader.call_args.args[0].shape == (99, 276, 3)
    assert reader.call_args.kwargs == dict(use_det=False, use_cls=False)


def test_direct_interaction_without_offset(npc):
    npc._npc = Mock(return_value=Box(200, 100, 40, 80))
    npc._walk_to("changan.merchant")
    assert npc.interact("changan.merchant", Mock(), "失败") == "我要交易"
    npc.walker.walk.assert_called_once_with("changan", 299, 114, tolerance=7, approach=True)
    npc.executor.interaction.press_f9.assert_not_called()
    npc.click.assert_not_called()
    npc.click_box.assert_called_once()


@pytest.mark.parametrize("visible,position,move", [
    (True, (299, 114), True), (False, (299, 114), True), (False, (299, 116), True),
    (False, (293, 115), True),
])
def test_step_before_hiding_players(npc, visible, position, move):
    npc.npc_vision.locate.return_value = "changan.merchant"
    npc._npc = Mock(side_effect=[None, visible])
    npc.npc_vision.read_position.return_value = ("长安城", *position)
    npc._walk_to("changan.merchant")
    assert npc.executor.interaction.press_f9.called == (not visible)
    assert npc.click.called == move


@pytest.mark.parametrize("x", [110, 320])
def test_reacquire_after_failed_dialog(npc, x):
    npc.wait_until.side_effect = [None, "给我些任务"]
    npc._target.side_effect = [Box(x, 120, 44, 80), Box(240, 150, 44, 80)]
    npc.npc_vision.detect.return_value = [
        dict(name="vault_manager", xyxy=(x, 120, x+44, 200), confidence=.98)]
    assert npc.interact("vault.manager", lambda: None, "失败") == "给我些任务"
    npc.click.assert_called_once()
    u, v = npc.click.call_args.args
    assert 44 <= abs(u-x-22) <= 66 and abs(v-200) <= 22
    assert [c.args[0].x for c in npc.click_box.call_args_list] == [x, 240]
    npc.npc_vision.read_position.assert_not_called()


def test_invisible_target_does_not_move(npc):
    npc._target.side_effect = InteractionTimeout()
    with pytest.raises(InteractionTimeout):
        npc.interact("changan.merchant", Mock(), "失败")
    npc.click.assert_not_called()
    npc.click_box.assert_not_called()


@pytest.mark.parametrize("obstacle", ["对话窗口", "vault_manager", "portal", None])
def test_step_aside_only_once(npc, obstacle):
    npc.wait_until.return_value = None
    npc._target.return_value = Box(110, 120, 44, 80)
    hits = [dict(name="vault_manager", xyxy=(110, 120, 154, 200), confidence=.98)]
    if obstacle:
        hits.append(dict(name=obstacle, xyxy=(0, 0, 640, 480), confidence=.98))
    npc.npc_vision.detect.return_value = hits
    with pytest.raises(InteractionTimeout):
        npc.interact("vault.manager", lambda: None, "失败")
    assert npc.click.call_count == (0 if obstacle else 1)
    assert npc.click_box.call_count == (1 if obstacle else 3)
    assert npc.executor.interaction.press_f9.call_count == (0 if obstacle else 1)


def test_ground_miss_reacquires_shifted_merchant(npc):
    old, new = Box(279, 137, 38, 77), Box(320, 174, 38, 77)
    npc._target.side_effect = [old, new]
    npc._npc = Mock(return_value=new)
    npc.wait_until.side_effect = [None, "我要交易"]
    assert npc.interact("changan.goods_merchant", lambda: None, "未确认") == "我要交易"
    first, retry = [c.args[0] for c in npc.click_box.call_args_list]
    assert first.center() == old.center() and retry.center() == new.center()
    # 长安货商在 world_map.json 中取检测框中央 40%，重试进一步收窄。
    assert (first.width, first.height) == (16, 31)
    assert (retry.width, retry.height) == (8, 10)
    npc.click.assert_not_called()


def test_late_dialog_never_reclicks(npc):
    npc.wait_until.return_value = None
    assert npc.interact("changan.goods_merchant", lambda: "我要交易", "未确认") == "我要交易"
    npc.click_box.assert_called_once()
    npc.click.assert_not_called()


@pytest.mark.parametrize("width,height", [(14, 14), (44, 80), (72, 16), (41, 41)])
def test_all_click_boxes_use_same_area(npc, width, height):
    from mhxy.core.device.ch9329 import CH9329Interaction

    interaction = Mock(spec=CH9329Interaction)
    npc.executor.interaction = interaction
    box = Box(100, 100, width, height)
    npc._click_once(box, "确认")
    interaction.click.assert_called_once_with(*box.center(), option_box=box, key="left")
    npc.click_box.assert_not_called()
    npc.executor.reset_scene.assert_called_once()


def test_merchant_retry_waits_for_walk_to_stop(npc, monkeypatch):
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[0., .5, 1., 1.5]))
    del npc._target
    npc._npc = Mock(return_value=Box(280, 130, 38, 77))
    npc.npc_vision.read_position.side_effect = [("长安城", x, 114) for x in (299, 300, 301, 301)]
    npc.wait_until.side_effect = lambda check, **kw: check() or check() or check() or check()
    assert npc._target("changan.merchant") is npc._npc.return_value
    assert npc.npc_vision.read_position.call_count == 4


def test_stationary_merchant_miss_does_not_click_ground(npc):
    npc._target.return_value = Box(280, 130, 38, 77)
    npc._npc = Mock(return_value=npc._target.return_value)
    npc.wait_until.return_value = None
    with pytest.raises(InteractionTimeout):
        npc.interact("changan.merchant", lambda: None, "未打开对话")
    assert npc._target.call_count == npc.click_box.call_count == 3
    npc.click.assert_not_called()


def test_merchant_moves_before_press(npc):
    from mhxy.core.recovery import TargetChanged
    npc._target.return_value = Box(280, 130, 38, 77)
    npc.click_box.side_effect = [TargetChanged(), True]
    assert npc.interact("changan.merchant", lambda: None, "未打开对话") == "我要交易"
    assert npc._target.call_count == 2
    npc.click.assert_not_called()


def test_changan_still_position_accepts_two_visible_frames(npc):
    del npc._target
    npc.npc_vision.read_position.return_value = ("长安城", 295, 115)
    npc.npc_vision.detect.side_effect = [
        [dict(name="merchant", confidence=.502, xyxy=(389, 190, 411, 248))],
        [dict(name="merchant", confidence=.591, xyxy=(388, 191, 412, 249))],
    ]
    npc.wait_until.side_effect = lambda check, **kw: check() or check()
    assert npc._target("changan.merchant").center() == (400, 220)


def test_stopped_without_portal_does_not_wait_full_timeout(npc, monkeypatch):
    del npc._target
    npc.f9_used = True
    npc.in_map.side_effect = lambda name: name == "diyu"
    npc.npc_vision.is_battle_scene.return_value = False
    npc.frame = np.random.default_rng(8).integers(0, 255, npc.frame.shape, dtype=np.uint8)
    npc.wait_until.side_effect = lambda check, **kw: check() or check()
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[1, 6]))
    with pytest.raises(InteractionTimeout, match="停步后未找到"):
        npc._target("diyu.guojing_entrance", portal_destination="大唐国境")
    npc.click_box.assert_not_called()


def test_driver_approach_relocates_partial_merchant_once(npc, monkeypatch):
    del npc._target
    npc.npc_vision.read_position.return_value = None
    npc.frame = np.random.default_rng(1).integers(0, 255, npc.frame.shape, dtype=np.uint8)
    small, visible = Box(146, 38, 23, 30), Box(129, 95, 60, 73)
    npc._npc = Mock(side_effect=[small, small, visible, visible])
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[0, .5, 2, 2.5]))
    npc.wait_until.side_effect = lambda check, **kw: check() or check() or check() or check()
    assert npc._target("aolai.goods_merchant", walking=True) is visible
    npc.click_box.assert_called_once()


@pytest.mark.parametrize("pid", [pid for pid, p in WORLD.points.items() if is_merchant(p)])
def test_approaching_merchant_steps_early_and_relocates(npc, monkeypatch, pid):
    del npc._target
    npc.npc_vision.read_position.return_value = None
    far, near, new = [Box(x, 160, 40, 80) for x in (410, 370, 210)]
    npc._npc = Mock(side_effect=[far, near, None, new, new])
    actions = npc.executor.interaction
    npc._walk_beside = actions.step
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[0, .2, 2, 3, 3.6]))
    monkeypatch.setattr("mhxy.core.interaction.npc.scene_still", lambda *args: True)

    def wait(check, **kwargs):
        assert check() is None
        actions.step.assert_not_called()
        assert check() is None
        actions.step.assert_called_once_with(near, -1)
        assert check() is None
        assert check() is None
        return check()

    npc.wait_until.side_effect = wait
    assert npc._target(pid, walking=True) is new
    assert [c[0] for c in actions.method_calls] == ["step", "press_f9"]


@pytest.mark.parametrize("pid,centers", [
    ("vault.manager", (430, 390)),     # 总管也有交易用途
    ("diyu.merchant", (370, 395)),     # 正在远离
    ("diyu.merchant", (480, 440)),     # 仍在远处
])
def test_no_early_step_outside_merchant_approach(npc, pid, centers):
    del npc._target
    npc.npc_vision.read_position.return_value = None
    npc._npc = Mock(side_effect=[Box(x-20, 160, 40, 80) for x in centers])
    npc._walk_beside = Mock()
    npc.wait_until.side_effect = lambda check, **kw: check() or check() or True
    npc._target(pid, walking=True)
    npc._walk_beside.assert_not_called()


def test_walking_merchant_requires_stable_background(npc, monkeypatch):
    del npc._target
    npc._npc = Mock(return_value=Box(260, 130, 38, 77))
    npc.npc_vision.read_position.return_value = None
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[0., .02, .5, 1.]))
    background = np.random.default_rng(7).integers(0, 255, npc.frame.shape, dtype=np.uint8)
    moved = np.roll(background, 10, axis=1)

    def wait(check, **kwargs):
        npc.frame = background
        assert check() is None
        assert check() is None  # 相邻重复帧
        npc.frame = moved
        assert check() is None  # 检测框没变，背景还在移动
        return check()

    npc.wait_until.side_effect = wait
    assert npc._target("diyu.merchant", walking=True) is npc._npc.return_value
    npc._npc.assert_called_with("merchant")


@pytest.mark.parametrize("repeat", [True, False])
def test_ground_changed_reselects_once(npc, monkeypatch, repeat):
    from mhxy.core.recovery import TargetChanged
    import mhxy.core.interaction.npc as module

    save = Mock()
    monkeypatch.setattr(module, "save_timeout", save)
    monkeypatch.setattr(module, "scene_still", lambda *_: True)
    npc.click.side_effect = [TargetChanged(), TargetChanged() if repeat else True]
    box = Box(290, 155, 48, 80)
    if repeat:
        with pytest.raises(TargetChanged):
            npc._walk_beside(box)
        save.assert_called_once()
    else:
        assert npc._walk_beside(box)
        save.assert_not_called()
    first, second = npc.click.call_args_list
    assert max(abs(a-b) for a, b in zip(first.args, second.args)) >= 24


def test_ground_changed_stops_on_new_map(npc, monkeypatch):
    from mhxy.core.recovery import TargetChanged
    monkeypatch.setattr("mhxy.core.interaction.npc.save_timeout", Mock())
    npc.click.side_effect = TargetChanged()
    npc.in_map.return_value = False
    with pytest.raises(TargetChanged):
        npc._walk_beside(Box(290, 155, 48, 80))
    npc.click.assert_called_once()


@pytest.mark.parametrize("hidden", [True, False])
def test_tab_walk_steps_aside_once_then_relocates(npc, monkeypatch, hidden):
    del npc._target
    npc.frame = np.random.default_rng(7).integers(0, 255, npc.frame.shape, dtype=np.uint8)
    npc.f9_used = True
    npc.npc_vision.read_position.return_value = None
    covered = None if hidden else Box(300, 160, 40, 80)
    exposed = Box(220, 160, 40, 80)
    npc._npc = Mock(side_effect=[covered, covered, exposed, exposed])
    npc._walk_beside = Mock(return_value=True)
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[0, 1.3, 2, 2.6]))

    def wait(check, **kwargs):
        assert check() is None
        npc._walk_beside.assert_not_called()
        assert check() is None
        npc._walk_beside.assert_called_once()
        assert check() is None
        return check()

    npc.wait_until.side_effect = wait
    assert npc._target("diyu.merchant", walking=True) is exposed
    npc._walk_beside.assert_called_once()


def test_no_step_while_walking(npc, monkeypatch):
    del npc._target
    npc.f9_used = True
    npc.npc_vision.read_position.return_value = None
    npc._walk_beside = Mock()
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[0, 1.3]))

    def wait(check, **kwargs):
        assert check() is None
        npc.frame = np.random.default_rng(8).integers(0, 255, npc.frame.shape, dtype=np.uint8)
        assert check() is None
        return True

    npc.wait_until.side_effect = wait
    npc._target("diyu.merchant", walking=True)
    npc._walk_beside.assert_not_called()


def test_diyu_step_then_f9_only_if_still_hidden(npc, monkeypatch):
    del npc._target
    npc.f9_used = True  # 之前的入口已按过 F9
    npc.npc_vision.read_position.return_value = None
    npc.frame = np.random.default_rng(4).integers(0, 255, npc.frame.shape, dtype=np.uint8)
    npc._step_aside = Mock(return_value=True)
    visible = Box(210, 160, 40, 80)
    npc._npc = Mock(side_effect=[None]*6 + [visible, visible])
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[0, 1.3, 2, 2.1, 2.2, 2.3, 3, 3.5]))

    def wait(check, **kwargs):
        assert check() is None
        assert check() is None
        npc._step_aside.assert_called_once()
        npc.executor.interaction.press_f9.assert_not_called()
        assert check() is None
        npc.executor.interaction.press_f9.assert_called_once()
        for _ in range(4):
            assert check() is None
        return check()

    npc.wait_until.side_effect = wait
    assert npc._target("diyu.goods_merchant", walking=True) is visible
    npc._step_aside.assert_called_once()
    npc.executor.interaction.press_f9.assert_called_once()


def test_merchant_hidden_after_missed_click_steps_then_reacquires(npc):
    npc.frame = np.random.default_rng(11).integers(0, 255, npc.frame.shape, dtype=np.uint8)
    npc._step_aside = Mock(return_value=True)
    old, new = Box(224, 187, 49, 96), Box(365, 162, 48, 82)
    npc._target.side_effect = [InteractionTimeout("暂时被挡"), new]
    npc.wait_until.side_effect = [None, "我要交易"]
    assert npc.interact("diyu.merchant", lambda: None, "失败", located=old) == "我要交易"
    npc._step_aside.assert_called_once()
    npc.executor.interaction.press_f9.assert_called_once()
    first, second = [c.args[0] for c in npc.click_box.call_args_list]
    assert first.center() == old.center()
    assert max(abs(a-b) for a,b in zip(second.center(), new.center())) <= 1
    assert second.width < first.width


def test_merchant_retry_never_walks_into_dialog(npc):
    npc.wait_until.return_value = None
    npc.npc_vision.detect.return_value = [{"name": "对话窗口"}]
    npc._target.return_value = Box(224, 187, 49, 96)
    with pytest.raises(InteractionTimeout):
        npc.interact("diyu.merchant", lambda: None, "失败")
    npc.click.assert_not_called()
    npc.click_box.assert_called_once()


@pytest.mark.parametrize("options, seconds", [
    ({}, 4), ({"retry": True}, 2), ({"walking": True}, 90),
])
def test_merchant_wait_budget(npc, options, seconds):
    del npc._target
    npc._target("diyu.merchant", **options)
    assert npc.wait_until.call_args.kwargs["time_out"] == seconds


def test_merchant_dialog_wait_is_short(npc):
    npc.interact("diyu.goods_merchant", Mock(), "未确认", located=Box(224, 187, 49, 96))
    assert npc.wait_until.call_args.kwargs["time_out"] == 2.5


def test_f9_expires_after_step_even_without_coordinates(npc, monkeypatch):
    del npc._target
    npc.npc_vision.read_position.return_value = None
    npc._npc = Mock(return_value=None)
    npc.wait_until.side_effect = lambda check, **kw: check() or True
    monkeypatch.setattr("mhxy.core.interaction.npc.nearby_ground", lambda *args: (234, 258))
    npc._target("jiaowai.station", nearby=True)
    npc._target("jiaowai.station", nearby=True)
    npc.executor.interaction.press_f9.assert_called_once()
    assert npc._step_aside()
    npc._target("jiaowai.station", nearby=True)
    assert npc.executor.interaction.press_f9.call_count == 2


def test_f9_reapplies_after_position_change(npc):
    del npc._target
    npc._npc = Mock(return_value=None)
    npc.npc_vision.read_position.return_value = ("长安城", 299, 114)
    npc.wait_until.side_effect = lambda check, **kw: check() or check() or True
    npc._target("changan.merchant", nearby=True)
    npc.npc_vision.read_position.return_value = ("长安城", 300, 114)
    npc._target("changan.merchant", nearby=True)
    assert npc.executor.interaction.press_f9.call_count == 2


def test_f9_expires_on_background_shift_but_not_local_animation(npc):
    del npc._target
    npc._npc = Mock(return_value=None)
    npc.npc_vision.read_position.return_value = None
    npc.frame = np.random.default_rng(7).integers(0, 255, npc.frame.shape, dtype=np.uint8)
    npc.wait_until.side_effect = lambda check, **kw: check() or check() or True
    npc._target("changshou.merchant", nearby=True)
    npc.frame = npc.frame.copy()
    npc.frame[165:300, 265:375] = 0
    npc._target("changshou.merchant", nearby=True)
    npc.executor.interaction.press_f9.assert_called_once()
    npc.frame = np.roll(npc.frame, (60, -40), axis=(0, 1))
    npc._target("changshou.merchant", nearby=True)
    assert npc.executor.interaction.press_f9.call_count == 2


@pytest.mark.parametrize("moving", [True, False])
def test_navigation_steps_before_f9_at_crowded_landmark(npc, monkeypatch, moving):
    del npc._target
    npc._npc = Mock(return_value=None)
    npc.npc_vision.locate.return_value = "jiaowai.station"
    npc.npc_vision.read_position.return_value = None
    actions = npc.executor.interaction
    npc._step_aside = actions.step
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[0, 1.3, 2]))
    monkeypatch.setattr("mhxy.core.interaction.npc.scene_still", lambda *args: False)
    monkeypatch.setattr("mhxy.core.interaction.npc.scene_shifted", lambda *args: moving)
    npc.wait_until.side_effect = lambda check, **kw: check() or check() or check() or True
    npc._target("jiaowai.station", walking=True)
    assert [c[0] for c in actions.method_calls] == ([] if moving else ["step", "press_f9"])


def test_missing_npc_uses_small_terrain_box_only_after_f9(npc, monkeypatch):
    del npc._target
    npc._npc = Mock(return_value=None)
    npc._named_npc = Mock(return_value=None)
    npc.npc_vision.read_position.return_value = None
    monkeypatch.setattr("mhxy.core.interaction.npc.scene_still", lambda *args: True)
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[0, .5, 1.8]))
    center = Mock(return_value=(347, 184))
    monkeypatch.setattr("mhxy.core.interaction.npc.terrain_npc_center", center)

    def wait(check, **kwargs):
        assert check() is None
        npc.executor.interaction.press_f9.assert_called_once()
        center.assert_not_called()
        assert check() is None
        return check()

    npc.wait_until.side_effect = wait
    box = npc._target("changshou.merchant", nearby=True)
    assert box.center() == (347, 184) and (box.width, box.height) == (20, 32)


def test_landmark_reveals_target_before_using_new_box(npc, monkeypatch):
    del npc._target
    target = Box(210, 160, 40, 80)
    npc._npc = Mock(side_effect=[None, None, target, target])
    monkeypatch.setattr("mhxy.core.interaction.npc.stalls_visible", lambda frame: True)

    def wait(check, **kwargs):
        for _ in range(3):
            assert check() is None
        return check()

    npc.wait_until.side_effect = wait
    assert npc._target("aolai.station", nearby=True) is target
    assert [c[0] for c in npc.executor.interaction.method_calls] == ["press_f9", "press_alt_h"]
    npc.click.assert_not_called()


def test_station_hidden_by_stalls_then_players(npc, monkeypatch):
    del npc._target
    npc.frame = np.random.default_rng(4).integers(0, 255, npc.frame.shape, dtype=np.uint8)
    actions = npc.executor.interaction
    npc._step_aside = actions.step
    npc.f9_used = True
    target = Box(210, 160, 40, 80)
    npc._npc = Mock(side_effect=[None]*6 + [target, target])
    monkeypatch.setattr("mhxy.core.interaction.npc.stalls_visible", lambda frame: True)
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[0, 1, 2.3, 3, 4, 5, 6, 6.5]))

    def wait(check, **kwargs):
        for _ in range(7):
            assert check() is None
        return check()

    npc.wait_until.side_effect = wait
    assert npc._target("aolai.station", walking=True) is target
    assert [c[0] for c in actions.method_calls] == ["press_alt_h", "step", "press_f9"]


def test_guard_keeps_walking_then_steps_and_hides_players(npc, monkeypatch):
    del npc._target
    npc.frame = np.random.default_rng(7).integers(0, 255, npc.frame.shape, dtype=np.uint8)
    actions = npc.executor.interaction
    npc._step_aside = actions.step
    early = Box(300, 65, 40, 80)
    exposed = Box(380, 160, 40, 80)
    npc._npc = Mock(side_effect=[early, early, None, None, None, None, None, exposed, exposed])
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[0, .1, .2, 1.5, 2, 2.3, 3, 3.1, 3.6]))

    def wait(check, **kwargs):
        for _ in range(8):
            assert check() is None
        return check()

    npc.wait_until.side_effect = wait
    assert npc._target("guojing.guard", walking=True) is exposed
    assert [c[0] for c in actions.method_calls] == ["step", "press_f9"]


@pytest.mark.parametrize("pid", list(WORLD.points))
def test_missing_world_target_steps_before_f9(npc, monkeypatch, pid):
    del npc._target
    npc.frame = np.random.default_rng(17).integers(0, 255, npc.frame.shape, dtype=np.uint8)
    npc._npc = Mock(return_value=None)
    npc.npc_vision.read_position.return_value = None
    npc.npc_vision.is_battle_scene.return_value = False
    npc.in_map.side_effect = lambda scene: scene == pid.split(".")[0]
    actions = npc.executor.interaction
    npc._step_aside = actions.step
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=range(0, 20, 2)))

    def wait(check, **kwargs):
        for _ in range(3):
            assert check() is None
        actions.press_f9.assert_called_once()
        return True

    npc.wait_until.side_effect = wait
    portal = WORLD.points[pid]["type"] == "portal"
    npc._target(pid, walking=not portal and WORLD.navigation(pid) == "tab",
                portal_destination="目标地图" if portal else None)
    assert [c[0] for c in actions.method_calls] == ["step", "press_f9"]


def test_interaction_override_only_changes_one_merchant(npc, monkeypatch):
    import json
    from mhxy.core.navigation.world import MAP_FILE, WORLD, WorldMap

    data = json.loads(MAP_FILE.read_text(encoding="utf-8-sig"))
    point = next(p for m in data["maps"] for p in m["points"] if p["id"] == "diyu.merchant")
    point["interaction"] = {"attempts": 1, "timeout": 1.25}
    rules = WorldMap(data).interactions
    assert rules["diyu.goods_merchant"] == WORLD.interactions["diyu.goods_merchant"]
    assert rules["diyu.merchant"]["option"] == rules["diyu.goods_merchant"]["option"]
    monkeypatch.setattr(WORLD, "interactions", rules)
    npc.wait_until.return_value = None
    npc._prepare_retry = Mock(return_value=True)
    with pytest.raises(InteractionTimeout):
        npc.interact("diyu.merchant", lambda: None, "未确认", located=Box(210, 180, 35, 70))
    assert npc.wait_until.call_args.kwargs["time_out"] == 1.25
    npc._prepare_retry.assert_not_called()


def test_configured_trade_requires_unique_matching_title(monkeypatch):
    from mhxy.core.navigation.world import WORLD
    from mhxy.task.business.shop import merchant_option

    pid = "aolai.goods_merchant"
    monkeypatch.setitem(WORLD.interactions[pid], "option", "买卖(货物)")
    title = Box(100, 205, 60, 15, name="傲来货商")
    option = Box(80, 265, 80, 18, name="买卖(货物)")
    boxes = [title, option]
    assert merchant_option(boxes) is option
    assert merchant_option(boxes, pid) is option
    assert merchant_option(boxes, "aolai.merchant") is None
    boxes.append(Box(100, 205, 60, 15, name="傲来商人"))
    assert merchant_option(boxes, pid) is None


def test_boatman_uses_station_class_and_keeps_visible_name():
    point = WORLD.points["donghai.boatman"]
    assert point["name"] == "船夫"
    assert point["yolo_class"] == NPC_IDS["驿站老板"] == "station"
    assert all(NPC_IDS[name] == "station" for name in ("船夫", "东海湾船夫", "boatman"))


def test_boatman_relocates_after_missed_dialog(npc):
    old, new = Box(193, 165, 38, 79), Box(452, 180, 38, 79)
    npc.wait_until.side_effect = [None, "送我到傲来国"]
    npc._target.return_value = new
    assert npc.interact("donghai.boatman", lambda: None, "失败", located=old) == "送我到傲来国"
    npc._target.assert_called_once_with("donghai.boatman", walking=True)
    assert [c.args[0].center() for c in npc.click_box.call_args_list] == [old.center(), new.center()]


def test_portal_side_is_only_a_direction_hint():
    from mhxy.core.vision.scene import portal_side
    frame = np.zeros((480, 640, 3), np.uint8)
    frame[19:25, 450:510] = (240, 140, 30)
    assert portal_side(frame) is None
    frame[85:97, 534:595] = (240, 140, 30)
    assert portal_side(frame) == 1
    frame[85:97, 30:91] = (240, 140, 30)
    assert portal_side(frame) is None


def test_tracker_overlaps_portal_hide_once_and_click_visible_strip(npc, monkeypatch):
    from mhxy.core.interaction.click import npc_box, box_bounds

    del npc._target
    npc.in_map.side_effect = lambda scene: scene == "aolai"
    npc.npc_vision.is_battle_scene.return_value = False
    portal = Box(444, 86, 95, 56, name="portal")
    npc._npc = Mock(return_value=portal)
    monkeypatch.setattr("mhxy.core.interaction.npc.stalls_visible", lambda frame: True)
    monkeypatch.setattr("mhxy.core.interaction.npc.portal_glow_matches", lambda *args: True)
    npc.wait_until.side_effect = lambda check, **kw: check() or check() or check() or check()
    box = npc._target("aolai.huaguo_entrance", portal_destination="花果山")
    assert [c[0] for c in npc.executor.interaction.method_calls] == ["press_alt_h", "press_f9"]
    assert box_bounds(npc_box(box, WORLD.points["aolai.huaguo_entrance"])) == (468, 100, 514, 107)


@pytest.mark.parametrize("pid,destination", [
    ("aolai.huaguo_entrance", "花果山"), ("huaguo.land_god", None),
    ("diyu.merchant", None), ("vault.manager", None), ("guild.driver", None),
])
@pytest.mark.parametrize("blocked", [False, True])
def test_crowded_target_hides_once_without_ground_click(npc, monkeypatch, pid, destination, blocked):
    npc.npc_vision.captcha.return_value = blocked
    del npc._target
    npc.in_map.side_effect = lambda scene: scene == pid.split(".")[0]
    npc._npc = Mock(return_value=None)
    npc._step_aside = Mock()
    npc.npc_vision.is_battle_scene.return_value = False
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[0, 1.3, 2, 3.4]))

    def wait(check, **kwargs):
        for _ in range(4):
            assert check() is None
        return True

    npc.wait_until.side_effect = wait
    npc._target(pid, walking=not destination, portal_destination=destination)
    assert npc.executor.interaction.press_f9.call_count == int(not blocked)
    npc._step_aside.assert_not_called()


def test_scattered_terrain_visible_between_players():
    from mhxy.core.checks import scene_still

    rng = np.random.default_rng(42)
    before = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    after = before.copy()
    after[::3] = 0
    for x in (56, 200, 344):
        for y in (104, 248):
            after[y:y+24, x:x+48] = before[y:y+24, x:x+48]
    assert scene_still(before, after)
    assert not scene_still(before, np.roll(after, 5, axis=1))
    after[:, 320:] = 0
    assert not scene_still(before, after)


def test_portal_behind_tracker_requires_both_arcs_and_fresh_frames(npc):
    from mhxy.core.interaction.click import CLICK, box_bounds, npc_box
    from mhxy.core.vision.scene import tracker_portal
    del npc._target
    npc.in_map.side_effect = lambda scene: scene == "aolai"
    npc._npc = Mock(return_value=None)
    npc.frame[96:104, 529:595] = (240, 140, 30)
    assert tracker_portal(npc.frame, CLICK["tracker"]) is None
    npc.frame[135:140, 523:559] = (240, 140, 30)
    def wait(check, **kwargs):
        assert check() is None
        return check()
    npc.wait_until.side_effect = wait
    ring = npc._target("aolai.huaguo_entrance", portal_destination="花果山")
    l, t, r, b = box_bounds(npc_box(ring, WORLD.points["aolai.huaguo_entrance"]))
    assert 529 < l < r < 595 and 96 < t < b < CLICK["tracker"][1]
    npc.frame[96:104, 529:595] = 0
    assert tracker_portal(npc.frame, CLICK["tracker"]) is None


@pytest.fixture
def bound_device(npc):
    from ok.task.task import BaseTask
    from mhxy.core.device.ch9329 import CH9329Interaction

    npc.executor.interaction = Mock(spec=CH9329Interaction)
    npc.click = BaseTask.click.__get__(npc)
    npc.check_interval = Mock(return_value=True)
    npc.logger = Mock()
    return npc.executor.interaction


@pytest.mark.parametrize("key", ["left", "right"])
def test_point_click_uses_bound_device_once(npc, key, bound_device):
    assert npc._click_once((224, 320), "测试", key=key, after_sleep=.1)
    bound_device.click.assert_called_once()
    assert bound_device.click.call_args.args == (224, 320)
    assert bound_device.click.call_args.kwargs["key"] == key
    npc.executor.reset_scene.assert_called_once()
    npc.sleep.assert_called_once_with(.1)
    npc.click_box.assert_not_called()


def test_uncertain_input_never_falls_back(npc, bound_device):
    bound_device.click.side_effect = RuntimeError("未确认点击")
    with pytest.raises(RuntimeError, match="未确认点击"):
        npc._click_once((224, 320), "测试")
    bound_device.click.assert_called_once()
    npc.click_box.assert_not_called()


@pytest.mark.parametrize("sample,pid,expected", [
    (546, "guojing.diyu_entrance", (198, 81)),
    (560, "guojing.diyu_entrance", (365, 102)),
    (1502, "aolai.huaguo_entrance", (494, 119)),
    (1689, "aolai.huaguo_entrance", (494, 109)),
])
def test_terrain_uses_two_landmarks_and_only_clicks_ring(npc, sample, pid, expected):
    from pathlib import Path
    import cv2
    from mhxy.core.vision.scene import terrain_portal
    from mhxy.core.interaction.click import npc_box, box_bounds
    path = Path(__file__).parents[1] / f"train/annotation/npc/npc-v3_capture_{sample:04d}.png"
    frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    point = WORLD.points[pid]
    anchors = point["terrain"]
    assert terrain_portal(frame, anchors) == expected
    assert terrain_portal(frame, dict(list(anchors.items())[:1])) is None
    other = "guojing.diyu_entrance" if pid.startswith("aolai") else "aolai.huaguo_entrance"
    assert terrain_portal(frame, WORLD.points[other]["terrain"]) is None

    del npc._target
    npc.frame = frame
    npc.in_map.side_effect = lambda scene: scene == WORLD.point_scene[pid]["id"]
    npc.f9_used = True
    npc.wait_until.side_effect = lambda check, **kw: check() or check()
    npc.npc_vision.detect.return_value = [{"name": "对话窗口"}]
    assert npc._target(pid, portal_destination="下一站", probe=True) is None
    npc.npc_vision.detect.return_value = []
    ring = npc._target(pid, portal_destination="下一站", probe=True)
    assert ring.center() == expected
    l, t, r, b = box_bounds(npc_box(ring, point, frame=frame))
    x, y = expected
    assert x-23 <= l < r <= x+23 and y-9 <= t < b <= y+9


def test_ghost_appears_during_walk_without_hiding_players(npc, monkeypatch):
    del npc._target
    npc.in_map.side_effect = lambda scene: scene == "beiju"
    npc._step_aside = Mock()
    ghost = Box(230, 242, 32, 79, name="地遁鬼")
    npc._npc = Mock(side_effect=[None, None, None, ghost, ghost])
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[0, .1, .2, .5, 1.1]))
    monkeypatch.setattr("mhxy.core.interaction.npc.scene_still", lambda *args: True)
    npc.wait_until.side_effect = lambda check, **kw: next(filter(None, (check() for _ in range(5))))
    assert npc._target("beiju.didun_gui", walking=True) is ghost
    npc.executor.interaction.press_f9.assert_not_called()
    npc._step_aside.assert_not_called()


def test_boatman_can_use_unique_name_at_left_edge(npc):
    npc.frame[329:344, 106:136] = (0, 70, 70)
    npc.npc_vision.reader.return_value = Mock(txts=("船夫",), scores=(.98,))
    point = WORLD.points["donghai.boatman"]
    assert npc._named_npc(point).center() == (122, 267)
    npc.frame[220:235, 260:290] = (0, 70, 70)
    assert npc._named_npc(point) is None


def test_station_uses_unique_yellow_name_only_after_stopping(npc, monkeypatch):
    from mhxy.core.vision.scene import npc_name_center

    del npc._target
    npc.frame[273:288, 292:354] = (0, 225, 225)
    npc.npc_vision.reader.return_value = Mock(txts=("驿站老板",), scores=(.98,))
    npc._step_aside = Mock()
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic", Mock(side_effect=[0, 1.3]))
    monkeypatch.setattr("mhxy.core.interaction.npc.scene_still", lambda *args: True)
    npc.wait_until.side_effect = lambda check, **kw: check() or check()
    assert npc._target("jiaowai.station", walking=True).center() == (324, 211)
    npc._step_aside.assert_not_called()
    npc.executor.interaction.press_f9.assert_not_called()
    assert npc_name_center(npc.frame, "长寿商人", npc.npc_vision) is None
    npc.frame[205:220, 200:262] = (0, 225, 225)
    assert npc_name_center(npc.frame, "驿站老板", npc.npc_vision) is None


def test_station_reserves_f9_until_arrival_despite_wrong_merchant(npc, monkeypatch):
    del npc._target
    actions = npc.executor.interaction
    npc._step_aside = actions.step
    npc.npc_vision.detect.return_value = [dict(name="merchant", confidence=.60, xyxy=(308, 160, 335, 242))]
    monkeypatch.setattr("mhxy.core.interaction.npc.monotonic",
                        Mock(side_effect=[0, .2, .6, 1.4, 24, 25.3, 27, 27.5, 28.2]))
    rng = np.random.default_rng(10)

    def wait(check, **kwargs):
        for _ in range(5):
            npc.frame = rng.integers(0, 255, npc.frame.shape, dtype=np.uint8)
            assert check() is None
            assert not actions.method_calls
        assert check() is None
        assert check() is None
        assert [call[0] for call in actions.method_calls] == ["step", "press_f9"]
        npc.npc_vision.detect.return_value = [dict(name="station", confidence=.85, xyxy=(220, 150, 265, 230))]
        assert check() is None
        return check()

    npc.wait_until.side_effect = wait
    assert npc._target("jiaowai.station", walking=True).center() == (242, 190)
    actions.press_f9.assert_called_once()
