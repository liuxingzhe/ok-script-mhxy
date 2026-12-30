import logging
import struct
from functools import wraps
from random import choice, randint, sample, uniform
from math import hypot
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

import cv2
import numpy as np
import serial

from mhxy.config.device import BAUD, PORT, SCREEN, WINDOW
from mhxy.core.vision import chat_top, locations, single_window, template
from mhxy.core.tab_map import locate_tab
from mhxy.core.ui_windows import same_windows
from mhxy.core.click import CLICK, box_bounds
from mhxy.core.world_map import WORLD
from mhxy.core.hover import read_hover
from mhxy.core.diagnostics import save_timeout
from mhxy.core.recovery import TargetChanged, confirm_window, recover


def cursor_tip(frame, origin=None):
    """唯一匹配游戏光标时返回箭头尖端位置。"""
    x = y = 0
    if origin is not None:
        # 保留边缘光标的完整模板，返回值仍是 HDMI 全屏坐标。
        h, w = template("cursor.png").shape[:2]
        left, top = origin
        x, y = max(0, left-w), max(0, top-h)
        frame = frame[y:top+WINDOW[1]+h, x:left+WINDOW[0]+w]
    hits = locations(frame, "cursor.png", .97)
    if not hits and origin is not None:
        # 贴近右边或下边时，游戏会裁掉光标尾部。只在边缘窄带找箭头前段。
        right, bottom = left + WINDOW[0] - x, top + WINDOW[1] - y
        hits = list({(i+l, j+t) for l, t in ((right-w, top-y), (left-x, bottom-h))
                     for i, j in locations(frame[t:bottom, l:right], "cursor.png", .96, rows=13, cols=13)})
    if len(hits) != 1:
        return None
    left, top, _, _ = cv2.boundingRect(template("cursor.png")[:, :, 3])
    return x + hits[0][0] + left, y + hits[0][1] + top


def within_map_target(actual, target, radius):
    """按地图格分别校验悬停坐标的横纵误差。"""
    return actual is not None and all(abs(a-b) <= limit for a, b, limit in zip(actual, target, radius))


def name_highlight(before, after, *, on_map=False):
    """只认原来黄色字笔画上发生的变色。地图变白，场景 NPC 变红。"""
    if not before.size:
        return False
    yellow = cv2.inRange(before, (0, 110, 130), (150, 255, 255))
    yellow &= cv2.subtract(before[:, :, 1], before[:, :, 0]) > 30
    if on_map:
        changed = cv2.inRange(after, (150, 150, 150), (255, 255, 255))
    else:
        changed = cv2.inRange(after, (0, 0, 85), (90, 65, 255))
    strokes = yellow & changed
    _, _, w, h = cv2.boundingRect(strokes)
    return w >= 18 and h >= 6 and 35 <= cv2.countNonZero(strokes) < w*h*.65


class MerchantMoved(TargetChanged):
    """按下前商人位置失效，尚未发送按键。"""


class CursorLost(TargetChanged):
    """仅在发送按键之前抛出。"""


def retry_cursor(func):
    """按键发出前丢失光标时检查地图并尝试归位。"""
    @wraps(func)
    def run(mouse, *args, **kwargs):
        def relocate(attempt, error):
            _, frame = mouse._cursor_frame()
            panel = locate_tab(mouse.reference, kwargs.get("expected_panel")) if mouse.reference is not None else None
            if mouse.reference is not None and locate_tab(frame, panel) != panel:
                raise TargetChanged("光标丢失期间地图已变化")
            mouse._recover_cursor(frame)
            if attempt:
                raise TargetChanged("目标处光标不可见，已回到游戏中央，未点击") from error

        return recover("光标定位", lambda _: func(mouse, *args, **kwargs),
                       errors=CursorLost, verify=relocate)
    return run


class Mouse:
    screen_width, screen_height = SCREEN

    def __init__(self, camera, vision, exit_event):
        self.camera = camera
        self.vision = vision
        self.exit_event = exit_event
        self.port = None
        self.origin = None  # 游戏窗口左上角在 HDMI 全屏中的像素坐标
        self.reference = None  # 当前操作的参考帧，用于核对地图等目标
        self.last_target = None  # 窗口原点、目标点、时间和点击范围
        self.last_tip = None  # 窗口原点、实测光标尖端和采样时间
        self.trace = None  # 当前交互的现场记录
        self._checks = ThreadPoolExecutor(1, thread_name_prefix="cursor-check")

    def close(self):
        """释放光标核对线程和串口。"""
        self._checks.shutdown()
        if self.port:
            self.port.close()
            self.port = None

    def _send(self, command, payload):
        """发送一条 CH9329 报文并校验设备应答。"""
        if self.port is None:
            self.port = serial.Serial(PORT, BAUD, timeout=.5, write_timeout=.5)
        message = bytes([0x57, 0xAB, 0, command, len(payload)]) + payload
        self.port.reset_input_buffer()
        self.port.write(message + bytes([sum(message) & 255]))
        reply = self.port.read(7)
        if reply[:6] != bytes([0x57, 0xAB, 0, command | 0x80, 1, 0]) or sum(reply[:6]) & 255 != reply[6]:
            raise RuntimeError("CH9329 串口应答异常")

    def press_tab(self):
        """发送一次 TAB 切换地图。"""
        self._key(0x2B)

    def focus_window(self, origin, full):
        """打开 TAB 前单击标题栏空白处，不在游戏内点地面。"""
        left, top = origin
        dx, dy, w, h = CLICK["focus"]
        x, y = left+dx, top+dy
        if y < 10:
            raise RuntimeError("标题栏不完整，无法激活游戏")
        strip = full[y-6:y+h+6, x-6:x+w+15]
        kernel = np.ones((13, 22), np.uint8)
        contrast = cv2.dilate(strip, kernel) - cv2.erode(strip, kernel)
        blank = np.flatnonzero(contrast[6:6+h, 11:11+w].max(axis=2) < 32)
        if not blank.size:
            raise RuntimeError("未找到标题栏空白处")
        row, col = divmod(int(choice(blank)), w)
        x, y = x+col, y+row
        area = (slice(y-8, y+22), slice(x-8, x+22))
        self._move(x, y)
        if self.exit_event.wait(.2):
            raise RuntimeError("已停止")
        # HDMI 有时仍返回移动前的画面。只复核新帧，激活点击仍只发送一次。
        for _ in range(3):
            sample = self.camera.capture_hdmi()
            if sample is None:
                raise RuntimeError("无法复核标题栏")
            actual, _ = single_window(self.vision, sample[0], rescan=True)
            if actual != origin:
                raise RuntimeError("激活前窗口位置改变")
            # 标题栏使用系统箭头，按移动前后的局部差异复核箭头尖端。
            diff = cv2.absdiff(full[area], sample[0][area]).max(axis=2)
            u, v, w, h = cv2.boundingRect((diff > 55).astype("uint8"))
            if 5 <= u <= 11 and 5 <= v <= 11 and 7 <= w <= 18 and 12 <= h <= 23:
                break
            if self.exit_event.wait(.06):
                raise RuntimeError("已停止")
        else:
            raise RuntimeError("未确认标题栏上的系统光标，取消激活")
        self._click_button("left")
        if not self.exit_event.wait(.12):
            # 避开地图上边框、标题和路径栏。
            self._move(x + randint(-24, 24), top + randint(170, 210))

    def press_f9(self):
        """切换玩家显示状态。"""
        self._key(0x42)

    def press_alt_h(self):
        """切换摊位显示状态。"""
        self._key(0x0B, modifier=0x04)

    def enter_quantity(self, count):
        """数量栏只输入数字，提交前由交易流程复读数量和总额。"""
        if type(count) is not int or not 1 <= count <= 99:
            raise ValueError("交易数量必须为一到两位正整数")
        self._key(0x4D)  # End
        self._key(0x2A)  # Backspace
        self._key(0x2A)
        for digit in str(count):
            self._key(0x27 if digit == "0" else 0x1D + int(digit))

    def _key(self, code, modifier=0):
        """发送键码和修饰键，结束时释放所有按键。"""
        if self.exit_event.is_set():
            raise RuntimeError("已停止")
        try:
            self._send(2, bytes([modifier, 0, code, 0, 0, 0, 0, 0]))
            self.exit_event.wait(.08)
        finally:
            self._send(2, bytes(8))

    def _move(self, x, y):
        """将 HDMI 全屏像素转换为绝对鼠标坐标，只移动不点击。"""
        if not (0 <= x < self.screen_width and 0 <= y < self.screen_height):
            raise RuntimeError("修正坐标越界")
        self._send(4, struct.pack("<BBHHB", 2, 0, x*4096//self.screen_width, y*4096//self.screen_height, 0))

    def _glide(self, start, x, y):
        """二次贝塞尔弧线，起步和收尾缓动。短距离微调直接落点。"""
        sx, sy = start
        dx, dy = x-sx, y-sy
        distance = hypot(dx, dy)
        left, top = self.origin
        # 每段只采样一次，保持段内速度平滑，终点不变。
        bend = uniform(.10, .18)
        interval = uniform(.014, .018)
        cx = min(max(sx + dx*.5 - dy*bend, left), left + WINDOW[0]-1)
        cy = min(max(sy + dy*.5 + dx*bend, top), top + WINDOW[1]-1)
        steps = 1 if distance < 12 else min(24, 4 + round(distance / 24))
        begin = monotonic()
        for i in range(1, steps+1):
            if self.exit_event.wait(max(0, begin + (i-1)*interval - monotonic())):
                raise RuntimeError("已停止")
            t = i / steps
            t = t*t*(3-2*t)
            a, b, c = (1-t)**2, 2*t*(1-t), t*t
            self._move(round(a*sx + b*cx + c*x), round(a*sy + b*cy + c*y))

    def _settled(self, previous):
        # 丢掉采集链路中仍在播放的轨迹尾帧，避免用中途位置反向修正。
        """等待移动后的游戏光标，排除尚未变化的旧落点。"""
        self.exit_event.wait(.1)
        start = monotonic()
        last = None
        while monotonic() - start < 2 and not self.exit_event.is_set():
            sample = self.camera.capture_hdmi()
            if sample is None:
                last = None
                self.exit_event.wait(.016)
                continue
            frame = sample[0]
            tip = cursor_tip(frame, self.origin)
            # 微调可能被游戏取整。消化尾帧后允许原位读数，由外层累加修正，不能直接点击。
            if tip is not None and last is not None and max(abs(tip[0]-last[0]), abs(tip[1]-last[1])) <= 1 and (tip != previous or monotonic() - start >= .2):
                self._record_hover(tip)
                return tip, frame
            last = tip
        if self.exit_event.is_set():
            raise RuntimeError("已停止")
        raise CursorLost("无法确认光标新位置")

    def _cursor_frame(self, *, rescan=True):
        """并行检查同一张全屏新帧，保留唯一窗口和唯一光标约束。"""
        def read():
            sample = self.camera.capture_hdmi()
            if sample is None:
                return None, None
            full = sample[0]
            if not rescan:
                return self.origin, (cursor_tip(full, self.origin), self._game_frame(full))
            pending = self._checks.submit(cursor_tip, full, self.origin)
            actual, window = single_window(self.vision, full, rescan=True)
            tip = pending.result()
            return actual, (tip, window["frame"]) if window is not None else None

        tip, frame = confirm_window(self.origin, read, self.exit_event)
        self._record_hover(tip)
        return tip, frame

    def _game_frame(self, full):
        """按窗口原点从全屏裁出游戏区域。"""
        left, top = self.origin
        return full[top:top+WINDOW[1], left:left+WINDOW[0]]

    def _record_hover(self, tip):
        """将全屏落点转换为游戏内坐标，供监控和交互记录使用。"""
        if tip is None:
            self.last_tip = None
            return
        local = tip[0]-self.origin[0], tip[1]-self.origin[1]
        self.last_tip = self.origin, local, monotonic()
        if self.trace is not None:
            self.trace.data["实际落点"] = local

    def _verified_frame(self, expected):
        """提交点击前核对当前画面和预期目标。"""
        for _ in range(4):
            tip, frame = self._cursor_frame()
            if tip == expected:
                return tip, frame
        reason = f"点击前光标未确认：预计 {expected}，实测 {tip}"
        if tip is None:
            raise CursorLost(reason)
        if self.trace is None:
            save_timeout(frame, reason, self.vision)
        raise TargetChanged(reason)

    def _start_cursor(self):
        # 光标短暂漏检时先取新帧，不立即把鼠标拉回中央。
        """获取移动起点，找不到光标时尝试归位。"""
        for _ in range(3):
            tip, frame = self._cursor_frame()
            if tip is not None:
                return tip, frame
        return self._recover_cursor(frame)

    def _recovery_points(self):
        """随机打乱中央三个区域，横向至少错开 24 像素。"""
        cx = self.origin[0] + WINDOW[0]//2
        cy = self.origin[1] + WINDOW[1]//2
        for dx in sample((-56, 0, 56), 3):
            yield cx + dx + randint(-16, 16), cy + randint(-48, 48)

    def _recover_cursor(self, frame):
        """只移动不点击，确认光标后立即结束归位。"""
        self.last_target = None
        panel = locate_tab(frame)
        for x, y in self._recovery_points():
            if self.vision.captcha(frame) or self.exit_event.is_set():
                raise RuntimeError("画面异常或已停止，取消光标归位")
            self._move(x, y)
            if self.exit_event.wait(.12):
                raise RuntimeError("已停止")
            previous = None
            for _ in range(4):
                tip, frame = self._cursor_frame()
                if locate_tab(frame, panel) != panel:
                    raise RuntimeError("归位期间地图发生变化")
                if not tip or max(abs(tip[0]-x), abs(tip[1]-y)) > 40:
                    previous = None
                    continue
                if previous and max(abs(tip[0]-previous[0]), abs(tip[1]-previous[1])) <= 2:
                    return tip, frame
                previous = tip
        save_timeout(frame, "光标归位后仍未定位", self.vision)
        raise RuntimeError("光标归位后仍未定位，取消移动")

    def _click_bounds(self, x, y, tolerance, option_box):
        """计算允许的最终落点，给定有效框时按框限制。"""
        left, top = self.origin
        if option_box is not None:
            l, t, r, b = box_bounds(option_box)
            x1, y1, x2, y2 = left+l, top+t, left+r, top+b
            if not (left <= x1 <= x2 < left+WINDOW[0] and top <= y1 <= y2 < top+WINDOW[1]):
                raise ValueError("点击区域越界")
        else:
            x1, x2 = max(left, x-tolerance), min(left+WINDOW[0]-1, x+tolerance)
            y1, y2 = max(top, y-tolerance), min(top+WINDOW[1]-1, y+tolerance)

        return x1, y1, x2, y2

    @retry_cursor
    def move_verified(self, x, y, *, tolerance=2, option_box=None, randomize=False, preview_bounds=None):
        """只移动光标并复核位置，返回实际落点和游戏画面。"""
        if self.origin is None:
            raise RuntimeError("尚未定位窗口")
        left, top = self.origin
        if not (left <= x < left + WINDOW[0] and top <= y < top + WINDOW[1]):
            raise ValueError("目标在游戏窗口外")
        x1, y1, x2, y2 = self._click_bounds(x, y, tolerance, option_box)
        if preview_bounds:
            l, t, r, b = preview_bounds
            if l <= x-left <= r and t <= y-top <= b:
                x1, y1 = max(x1, left+l), max(y1, top+t)
                x2, y2 = min(x2, left+r), min(y2, top+b)

        def inside(point):
            return x1 <= point[0] <= x2 and y1 <= point[1] <= y2

        def adjust(pos, lo, hi):
            # 越界只修到最近的安全边缘内侧，已在范围内的轴保持不动。
            pad = min(2, (hi-lo)//2)
            if pos < lo:
                return lo+pad-pos
            return hi-pad-pos if pos > hi else 0

        self.errors = []
        tip, window = self._start_cursor()
        if option_box is not None or randomize:
            if inside(tip):
                x, y = tip
            else:
                x, y = randint(x1, x2), randint(y1, y2)
        bounds = preview_bounds or (x1-left, y1-top, x2-left, y2-top)
        self.last_target = (self.origin, (x-left, y-top), monotonic(), bounds)
        if self.trace is not None:
            self.trace.data.update(预计落点=self.last_target[1], 修正误差=self.errors)
        # 右侧留出可识别的箭头前段，完整保留关窗安全区。
        command_x, command_y = min(x, left + WINDOW[0] - 16), y
        frame = None
        for _ in range(4):
            if self.exit_event.is_set():
                raise RuntimeError("已停止")
            if not inside(tip):
                if frame is None:
                    self._glide(tip, command_x, command_y)
                else:
                    # 旧帧或误识别会让偏差反复累加。越出游戏区前重新定位，不发送该指令。
                    if not (left <= command_x < left + WINDOW[0] and top <= command_y < top + WINDOW[1]):
                        raise CursorLost(f"修正超出游戏窗口，重新定位：光标 {tip}，指令 {(command_x, command_y)}")
                    self._move(command_x, command_y)
                tip, frame = self._settled(tip)
            dx, dy = x-tip[0], y-tip[1]
            self.errors.append((dx, dy))
            if inside(tip):
                break
            command_x += adjust(tip[0], x1, x2)
            command_y += adjust(tip[1], y1, y2)
        else:
            raise TargetChanged("光标修正三次仍超差")
        if self.trace is not None:
            self.trace.data["修正次数"] = len(self.errors)-1
        if frame is None:
            return tip, window
        return tip, self._game_frame(frame)

    def _aim_map(self, panel, target, aim=None, area=None):
        """用悬停显示的地图坐标修正鼠标偏差。"""
        left, top = self.origin
        start = panel.project(*target)
        radius = WORLD.map_radius(panel.scene, target)
        dx, dy = (round(n*s) for n, s in zip(radius, panel.scale))
        l, t, r, b = panel.bounds
        preview = (max(l, start[0]-dx), max(t, start[1]-dy),
                   min(r-1, start[0]+dx), min(b-1, start[1]+dy))
        u, v = aim or start
        for attempt in range(4):
            # 首次投影只需接近目标，实际游戏坐标由悬停数字确认。
            tip, frame = self.move_verified(left+u, top+v, tolerance=3 if attempt == 0 else 1, preview_bounds=area or preview)
            if locate_tab(frame, panel) not in (None, panel):
                raise TargetChanged("移动后地图已变化")
            # 光标可轻微抖动，连续两帧读到同一游戏坐标即可。
            anchor = tip
            previous = actual = local = None
            for _ in range(5):
                tip, frame = self._cursor_frame(rescan=False)
                # 悬停坐标稳定后直接使用本次落点。
                current = locate_tab(frame, panel)
                if self.exit_event.is_set():
                    raise RuntimeError("已停止")
                if current is not None and current != panel:
                    raise TargetChanged("地图已变化")
                if current is None or tip is None:
                    previous = None
                    continue
                if max(abs(tip[0]-anchor[0]), abs(tip[1]-anchor[1])) > 3:
                    previous = None
                    continue
                local = tip[0]-left, tip[1]-top
                actual = read_hover(frame, local)
                if actual is not None and previous == actual:
                    break
                previous = actual
            else:
                # 地图边缘可能不弹坐标框。移回有效区域后仍需连续两帧确认坐标。
                if attempt == 0 and area and local and actual is None and tip is not None:
                    x1, y1, x2, y2 = area
                    if not (x1 <= local[0] <= x2 and y1 <= local[1] <= y2):
                        u, v = start
                        continue
                reason = (f"地图悬停未识别到唯一光标，目标 {target}" if tip is None else
                          f"地图悬停未稳定，最后光标 {local}，读数 {actual}，目标 {target}")
                save_timeout(frame, reason, self.vision)
                if tip is None:
                    raise CursorLost(reason)
                raise TargetChanged(reason)
            if area is not None:
                x1, y1, x2, y2 = area
                if not (x1 <= local[0] <= x2 and y1 <= local[1] <= y2):
                    # 只修正越界的轴，保留框内的随机落点。
                    u = min(max(local[0], x1), x2)
                    v = min(max(local[1], y1), y2)
                    continue
            if within_map_target(actual, target, radius):
                return tip, frame, actual
            # 仅用投影差值修正当前光标，避免重复投影到原来的错误位置。
            ax, ay = panel.project(*actual)
            u, v = local[0]+start[0]-ax, local[1]+start[1]-ay
            l, t, r, b = panel.bounds
            if not (l <= u < r and t <= v < b) or max(abs(u-start[0]), abs(v-start[1])) > 8:
                raise TargetChanged("地图坐标修正越界，取消点击")
        raise TargetChanged("地图悬停坐标修正三次仍超差")

    @retry_cursor
    def mouse_click(self, x, y, button="left", *, map_target=None, map_area=None, option_box=None, expected_panel=None):
        """移动并验证落点，确认后发送按键并返回光标尖端。"""
        if button not in ("left", "right") or self.origin is None or self.reference is None:
            raise RuntimeError("缺少窗口原点或按键不支持")
        # CH9329Interaction 已在新帧检查验证码，不再对旧决策帧重复 OCR。
        panel = locate_tab(self.reference, expected_panel)
        if expected_panel is not None and panel != expected_panel:
            raise TargetChanged("点击前地图位置或内容已变化")
        if option_box is not None and panel is not None:
            raise RuntimeError("地图打开时不能点击对话选项")
        if map_target is not None:
            # 名称框只决定首次瞄准位置，悬浮数字始终与地点原坐标比较。
            aim = x-self.origin[0], y-self.origin[1]
            if button != "left" or panel is None or any(
                abs(a-b) > round(limit*scale + .5)
                for a, b, scale, limit in zip(aim, panel.project(*map_target), panel.scale,
                                               WORLD.map_radius(panel.scene, map_target))
            ):
                raise RuntimeError("未确认目标地图和投影位置")
            tip, _, actual = self._aim_map(panel, map_target, aim, map_area)
            if self.trace is not None:
                self.trace.data.update(地图=panel.scene, 目标坐标=map_target, 悬浮坐标=actual)
        else:
            if panel is not None:
                option_box = panel.close_box_at(x-self.origin[0], y-self.origin[1], button)
                if option_box is None:
                    raise RuntimeError("地图点击缺少悬停校验目标")
            tip, frame = self.move_verified(x, y, tolerance=CLICK["point_tolerance"], option_box=option_box, randomize=True)
            if getattr(option_box, "scene_target", False) is True:
                px, py = tip[0]-self.origin[0], tip[1]-self.origin[1]
                if px < 274 and py >= 270 and py >= (chat_top(frame) or 480):
                    raise TargetChanged("移动后聊天消息挡住目标，重新定位")
            if panel is not None:
                if locate_tab(frame, panel) != panel:
                    raise TargetChanged("关窗前地图已变化")
            elif not same_windows(self.reference, frame):
                raise TargetChanged("鼠标移动期间窗口已变化，取消点击")
        if self.exit_event.is_set():
            raise RuntimeError("已停止")
        if self.trace is not None:
            self.trace.data["点击状态"] = "尝试发送，结果未知"
        self._click_button(button)
        if getattr(option_box, "name", None) == "关闭窗口":
            logging.getLogger("mhxy.background").info(
                "%s关窗 已发送 %s 范围 %s 实际落点 %s",
                panel.scene + "地图" if panel else "交易窗口", button, box_bounds(option_box),
                (tip[0]-self.origin[0], tip[1]-self.origin[1]))
        if self.trace is not None:
            self.trace.clicked = True
            self.trace.data["点击状态"] = "已发送"
        return tip

    def escape_battle(self):
        """战斗中只允许点击经过复核的逃跑按钮。"""
        _, frame = self._cursor_frame()
        target = self.vision.escape_button(frame)
        if not target or self.vision.captcha(frame):
            raise RuntimeError("未确认逃跑按钮或存在验证码")
        x, y = target
        left, top = self.origin
        # 场内可能是剑形光标，移到按钮右半部后再核对箭头和菜单。
        self._move(left+x+randint(12, 18), top+y+randint(-3, 3))
        tip, _ = self._settled(None)
        if not (6 <= tip[0]-left-x <= 22 and abs(tip[1]-top-y) <= 7):
            raise RuntimeError("光标不在逃跑按钮内")
        _, final = self._verified_frame(tip)
        if self.vision.captcha(final) or self.vision.escape_button(final) != target or self.exit_event.is_set():
            raise RuntimeError("逃跑前战斗菜单变化")
        self._click_button("left")

    def _click_button(self, button):
        """发送鼠标按下报文并保证随后释放。"""
        if self.exit_event.is_set():
            raise RuntimeError("已停止")
        try:
            self._send(5, bytes([1, 2 if button == "right" else 1, 0, 0, 0]))
            sleep(.05)
        finally:
            self._send(5, bytes([1, 0, 0, 0, 0]))
