"""执行 TAB 寻路，复核地图、落点与到达结果。"""
from random import randint
from time import monotonic

from mhxy.core.diagnostics import navigation_event, save_timeout
from mhxy.core.interaction.window import close_window
from mhxy.core.navigation.tab_map import PANELS, locate_tab, map_area
from mhxy.core.navigation.world import WORLD
from mhxy.core.recovery import InteractionTimeout, TargetChanged, recover
from mhxy.core.vision.window import has_window, window_hits


def _calibrated_scene(scene):
    data = WORLD.scene(scene)
    name = data["name"]
    if not data["supports_tab_map"] or (name != "长安城" and name not in PANELS):
        raise ValueError(f"尚未标定地图 {name}")
    return name


class Walker:
    def __init__(self, capture, interaction):
        self.capture = capture
        self.interaction = interaction
        self.vision = capture.bot.vision
        self.origin = None

    def frame(self):
        """读取寻路使用的游戏画面。"""
        frame = self.capture.get_frame()
        if frame is None and not self.capture.exit_event.is_set():
            frame = self.capture.get_frame(busy_wait=1)
        if frame is None or self.capture.exit_event.is_set():
            raise RuntimeError("未取得游戏画面")
        if self.origin is None:
            self.origin = self.capture.origin
        if self.origin is None or self.capture.origin != self.origin:
            raise RuntimeError("导航期间窗口位置改变")
        return frame

    def wait(self, check, timeout, reason):
        """在 timeout 秒内反复读取画面，失败时保留寻路原因。"""
        deadline = monotonic() + timeout
        frame = None
        while monotonic() < deadline:
            frame = self.frame()
            result = check(frame)
            if result:
                return result
        error = InteractionTimeout(reason)
        error.evidence = save_timeout(frame, reason, self.vision)
        raise error

    def walk(self, scene, x, y, tolerance=3, *, approach=False):
        """有坐标时确认到达。返回 None 表示已提交，调用方还必须确认画面目标。"""
        scene = _calibrated_scene(scene)
        position = self.vision.read_position(self.frame())
        if position is None:
            self.start_walk(scene, x, y)
            return None
        if position[0] != scene:
            raise RuntimeError(f"请从已关闭地图的{scene}画面开始")
        if self.arrived(position, scene, x, y, tolerance):
            if self.vision.read_position(self.frame()) == position:
                return position
            # 刚走进范围时可能还在移动，沿用到达验证，不重复开图。
        else:
            self.start_walk(scene, x, y)
        return self._wait_arrival(scene, x, y, tolerance, timeout=90, approach=approach)

    def _wait_arrival(self, scene, x, y, tolerance, timeout, *, approach=False):
        """有坐标时核对目标距离，无坐标时使用画面反馈判断。"""
        last = None
        stopped_at = monotonic()
        retried = False

        def reached(frame):
            nonlocal last, stopped_at, retried
            location = self.vision.read_location(frame)
            if location and location[0] != scene:
                raise RuntimeError(f"意外进入 {location[0]}")
            position = (scene, *location[1]) if location and location[1] is not None else None
            if location == (scene, None) or self.arrived(position, scene, x, y, tolerance):
                if approach:
                    # 进入商人附近后交给场景定位，保留到达前侧移的时间。
                    return scene, None
                last = None
                # 60 FPS 下连续两帧可能仍在同一格，跨过走路动画再确认。
                self.capture.exit_event.wait(.5)
                if self.vision.read_location(self.frame()) == location:
                    return location
            elif position:
                if position != last:
                    last, stopped_at = position, monotonic()
                elif monotonic() - stopped_at >= 5:
                    if retried:
                        reason = f"重新寻路后仍停在 {position}，目标 {(x, y)}"
                        save_timeout(frame, reason, self.vision)
                        raise RuntimeError(reason)
                    self.start_walk(scene, x, y, coordinate_only=True)
                    retried = True
                    last = None
            else:
                last = None

        name, pos = self.wait(reached, timeout, f"未确认到达 {scene} {(x, y)}")
        return (name, *pos) if pos is not None else None

    def _wait_for_map(self, scene):
        """等待目标地图面板可识别，取得实时投影参数。"""
        # TAB 是开关。仅在连续两帧确认仍在原场景且没有窗口时补按一次。
        retry_at = monotonic() + 2
        clear = 0

        def check(frame):
            nonlocal retry_at, clear
            panel = locate_tab(frame)
            if panel or retry_at is None or monotonic() < retry_at:
                return panel
            if has_window(self.vision.detect(frame, windows_only=True)):
                retry_at = None
            elif self.vision.read_scene(frame) == scene and not self.vision.captcha(frame):
                clear += 1
                if clear == 2:
                    self.interaction.press_tab()
                    retry_at = None
            else:
                clear = 0

        return self.wait(check, 6, f"无法确认{scene} TAB 地图")

    def _scene_visible(self, frame):
        return not any(hit["name"] == "地图窗口" for hit in window_hits(frame)) and self.vision.read_scene(frame)

    def _panel_frame(self, panel, *, allow_closed=False):
        """暂时漏识别时只换帧，绝不补点。"""
        for _ in range(4):
            frame = self.frame()
            current = locate_tab(frame, panel)
            if current == panel:
                return frame
            if current is not None:
                if not allow_closed and current.scene == panel.scene:
                    raise TargetChanged("地图已拖动，重新定位")
                raise RuntimeError("地图位置或名称已变化")
            if allow_closed and self._scene_visible(frame):
                return None
        raise RuntimeError("连续多帧无法确认地图窗口")

    def _check_panel(self, frame, panel, scene):
        """点击前检查地图身份、位置和遮挡。"""
        if panel is None or panel.scene != scene:
            raise RuntimeError("地图发生变化")
        if self.vision.captcha(frame) or has_window(
                h for h in self.vision.detect(frame, windows_only=True) if h["name"] != "地图窗口"):
            raise RuntimeError("地图被遮挡，停止导航")

    def start_walk(self, scene, x, y, *, coordinate_only=False):
        """只提交一次寻路。由调用方按坐标、过图或 NPC 身份确认到达。"""
        scene = _calibrated_scene(scene)
        frame = self.frame()
        if self.vision.read_scene(frame) != scene:
            raise RuntimeError(f"未确认当前场景为{scene}")
        panel = locate_tab(frame)
        if panel is None:
            if has_window(self.vision.detect(frame, windows_only=True)):
                raise RuntimeError("存在遮挡窗口，停止导航")
            self.interaction.press_tab()
            navigation_event("打开地图")
            panel = self._wait_for_map(scene)
            if panel.scene != scene:
                raise RuntimeError("地图发生变化")
        else:
            self._check_panel(frame, panel, scene)

        def submit(attempt):
            # 只有按键未发出才能重定位。窗口拖动后使用新投影和名称框。
            if attempt:
                frame = self.frame()
                current = locate_tab(frame, panel)
                self._check_panel(frame, current, scene)
            else:
                frame, current = self._panel_frame(panel), panel
            area = map_area(frame, current, x, y, self.vision, coordinate_only=coordinate_only)
            left, top, right, bottom = area
            self.interaction.click(randint(left, right), randint(top, bottom),
                                   map_target=(x, y), map_area=area, expected_panel=current)
            navigation_event("提交寻路")
            return current

        self.close_map(recover(f"{scene}地图选点", submit, errors=TargetChanged))

    def close_map(self, panel):
        """关闭当前地图后等待场景地名重新可读。"""
        def attempt(box, key, retry):
            if self._panel_frame(panel, allow_closed=True) is None:
                return False
            self.interaction.click(*box.center(), key=key, expected_panel=panel)
            return key

        areas = panel.close_areas()
        sent = close_window(areas, attempt, self.capture, include_title=True)
        if not sent:
            return
        cross = next((box for box, key in areas if key == "left"), None)
        deadline = monotonic() + 1

        def closed(frame):
            nonlocal cross
            current = locate_tab(frame, panel)
            if current is None:
                return self._scene_visible(frame)
            if sent == "right" and cross and current == panel and monotonic() >= deadline:
                self._check_panel(frame, current, panel.scene)
                attempt(cross, "left", True)
                cross = None
            return False

        self.wait(closed, 5, "地图未关闭")

    @staticmethod
    def arrived(position, scene, x, y, tolerance):
        """核对地图名称和两轴坐标偏差是否都在允许范围内。"""
        return (position is not None and position[0] == scene
                and max(abs(position[1]-x), abs(position[2]-y)) <= tolerance)
