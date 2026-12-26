import struct
from random import randint
from math import hypot
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep

import cv2
import serial

from mhxy.config.device import BAUD, PORT, SCREEN, WINDOW
from mhxy.core.vision import diyu_entrance_visible, locations, portal_glow_matches, template
from mhxy.core.tab_map import locate_tab
from mhxy.core.hover import read_hover
from mhxy.core.checks import scene_still
from mhxy.core.diagnostics import save_timeout


def cursor_tip(frame):
    hits = locations(frame, "cursor.png", .97)
    if len(hits) != 1:
        return None
    left, top, _, _ = cv2.boundingRect(template("cursor.png")[:, :, 3])
    return hits[0][0] + left, hits[0][1] + top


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


class TargetChanged(RuntimeError):
    """按下前发现目标变化，可以换新帧重新定位，尚未发送点击。"""


class MerchantMoved(TargetChanged):
    """按下前商人位置失效，尚未发送按键。"""


class Mouse:
    screen_width, screen_height = SCREEN

    def __init__(self, camera, vision, exit_event):
        self.camera = camera
        self.vision = vision
        self.exit_event = exit_event
        self.port = None
        self.origin = None
        self.reference = None
        self.last_target = None
        self.trace = None
        self._checks = ThreadPoolExecutor(1, thread_name_prefix="cursor-check")

    def close(self):
        self._checks.shutdown()
        if self.port:
            self.port.close()
            self.port = None

    def _send(self, command, payload):
        if self.port is None:
            self.port = serial.Serial(PORT, BAUD, timeout=.5, write_timeout=.5)
        message = bytes([0x57, 0xAB, 0, command, len(payload)]) + payload
        self.port.reset_input_buffer()
        self.port.write(message + bytes([sum(message) & 255]))
        reply = self.port.read(7)
        if reply[:6] != bytes([0x57, 0xAB, 0, command | 0x80, 1, 0]) or sum(reply[:6]) & 255 != reply[6]:
            raise RuntimeError("CH9329 串口应答异常")

    def press_tab(self):
        self._key(0x2B)

    def focus_window(self, origin, full):
        """打开 TAB 前单击标题栏空白处，不在游戏内点地面。"""
        left, top = origin
        y = top - 42
        if y < 10:
            raise RuntimeError("标题栏不完整，无法激活游戏")
        for offset in (420, 470):
            x = left + offset + randint(-15, 15)
            area = (slice(y-8, y+22), slice(x-8, x+22))
            if full[y-6:y+7, x-6:x+16].std(axis=(0, 1)).max() < 12:
                break
        else:
            raise RuntimeError("未找到标题栏空白处")
        self._move(x, y)
        if self.exit_event.wait(.2):
            raise RuntimeError("已停止")
        sample = self.camera.capture_hdmi()
        if sample is None:
            raise RuntimeError("无法复核标题栏")
        windows = self.vision.extract_windows(sample[0], rescan=True)
        if len(windows) != 1 or (windows[0]["left"], windows[0]["top"]) != origin:
            raise RuntimeError("激活前窗口位置改变")
        # 标题栏使用系统箭头，按移动前后的局部差异复核箭头尖端。
        diff = cv2.absdiff(full[area], sample[0][area]).max(axis=2)
        u, v, w, h = cv2.boundingRect((diff > 55).astype("uint8"))
        if not (5 <= u <= 11 and 5 <= v <= 11 and 7 <= w <= 18 and 12 <= h <= 23):
            raise RuntimeError("未确认标题栏上的系统光标，取消激活")
        self._click_button("left")
        if not self.exit_event.wait(.12):
            self._move(x + randint(-24, 24), top + randint(48, 88))

    def press_f9(self):
        self._key(0x42)

    def _key(self, code):
        if self.exit_event.is_set():
            raise RuntimeError("已停止")
        try:
            self._send(2, bytes([0, 0, code, 0, 0, 0, 0, 0]))
            self.exit_event.wait(.08)
        finally:
            self._send(2, bytes(8))

    def _move(self, x, y):
        if not (0 <= x < self.screen_width and 0 <= y < self.screen_height):
            raise RuntimeError("修正坐标越界")
        self._send(4, struct.pack("<BBHHB", 2, 0, x*4096//self.screen_width, y*4096//self.screen_height, 0))

    def _glide(self, start, x, y):
        """二次贝塞尔弧线，起步和收尾缓动。短距离微调直接落点。"""
        sx, sy = start
        dx, dy = x-sx, y-sy
        distance = hypot(dx, dy)
        left, top = self.origin
        cx = min(max(sx + dx*.5 - dy*.14, left), left + WINDOW[0]-1)
        cy = min(max(sy + dy*.5 + dx*.14, top), top + WINDOW[1]-1)
        steps = 1 if distance < 12 else min(24, 4 + round(distance / 24))
        begin = monotonic()
        for i in range(1, steps+1):
            if self.exit_event.wait(max(0, begin + (i-1)*.016 - monotonic())):
                raise RuntimeError("已停止")
            t = i / steps
            t = t*t*(3-2*t)
            a, b, c = (1-t)**2, 2*t*(1-t), t*t
            self._move(round(a*sx + b*cx + c*x), round(a*sy + b*cy + c*y))

    def _settled(self, previous):
        # 丢掉采集链路中仍在播放的轨迹尾帧，避免用中途位置反向修正。
        self.exit_event.wait(.1)
        deadline = monotonic() + 2
        last = None
        while monotonic() < deadline and not self.exit_event.is_set():
            sample = self.camera.capture_hdmi()
            if sample is None:
                break
            frame = sample[0]
            tip = cursor_tip(frame)
            if tip is not None and tip != previous and tip == last:
                return tip, frame
            last = tip
        raise RuntimeError("无法确认光标新位置")

    def _cursor_frame(self):
        """并行检查同一张全屏新帧，保留唯一窗口和唯一光标约束。"""
        sample = self.camera.capture_hdmi()
        if sample is None or self.exit_event.is_set():
            raise RuntimeError("没有定位帧或已停止")
        full = sample[0]
        pending = self._checks.submit(cursor_tip, full)
        windows = self.vision.extract_windows(full, rescan=True)
        tip = pending.result()
        if len(windows) != 1 or (windows[0]["left"], windows[0]["top"]) != self.origin:
            raise RuntimeError("未确认唯一游戏窗口或窗口已移动")
        if self.trace is not None and self.trace.data.get("预计落点") is not None:
            self.trace.record("hover", windows[0]["frame"], sample[1], self.origin)
            self.trace.data["实际落点"] = None if tip is None else (tip[0]-self.origin[0], tip[1]-self.origin[1])
            self.trace.data["修正次数"] = max(0, len(self.errors)-1)
        return tip, windows[0]["frame"]

    def _verified_frame(self, expected):
        tip, frame = self._cursor_frame()
        if tip is None:
            raise RuntimeError("点击前未识别到唯一光标")
        if tip != expected:
            raise RuntimeError(f"点击前光标已移动：{expected} → {tip}")
        return tip, frame

    def _start_cursor(self):
        tip, frame = self._cursor_frame()
        if tip is not None:
            return tip, frame
        # 仅在起步丢失光标时唤醒一次。悬停和按下前的复核不允许移动。
        cx = self.origin[0] + WINDOW[0]//2
        cy = self.origin[1] + WINDOW[1]//2
        if self.last_target and self.last_target[0] == self.origin:
            u, v = self.last_target[1]
            cx = self.origin[0] + min(max(u, 16), WINDOW[0]-17)
            cy = self.origin[1] + min(max(v, 16), WINDOW[1]-17)
        panel = locate_tab(frame)
        for dx in (-12, 12, 0):
            if self.vision.blocked(frame) or self.exit_event.is_set():
                raise RuntimeError("画面异常或已停止，取消光标归位")
            self._move(cx+dx, cy)
            if self.exit_event.wait(.12):
                raise RuntimeError("已停止")
            tip, frame = self._cursor_frame()
            if locate_tab(frame) != panel:
                raise RuntimeError("归位期间地图发生变化")
            if tip and max(abs(tip[0]-cx), abs(tip[1]-cy)) <= 40:
                current, frame = self._cursor_frame()
                if locate_tab(frame) != panel:
                    raise RuntimeError("归位期间地图发生变化")
                if current == tip:
                    return tip, frame
        raise RuntimeError("光标归位后仍未定位，取消移动")

    def move_verified(self, x, y, *, tolerance=2, option_box=None, randomize=False):
        """只移动光标并复核位置，返回实际落点和游戏画面。"""
        if self.origin is None:
            raise RuntimeError("尚未定位窗口")
        left, top = self.origin
        if not (left <= x < left + WINDOW[0] and top <= y < top + WINDOW[1]):
            raise ValueError("目标在游戏窗口外")
        if option_box is not None:
            box = option_box
            mx, my = box.width//7, box.height//6
            if box.name == "传送点":
                mx, my = max(0, (box.width-5)//2), max(0, (box.height-5)//2)
            elif box.height >= 40 and box.height > box.width:
                # 人物框两侧、头饰和脚边常有透明区域，随机落在躯干内。
                mx, my = box.width//3, box.height//3
            x1, x2 = left+box.x+mx, left+box.x+box.width-mx-1
            y1, y2 = top+box.y+my, top+box.y+box.height-my-1
            if not (left <= x1 <= x2 < left+WINDOW[0] and top <= y1 <= y2 < top+WINDOW[1]):
                raise ValueError("点击区域越界")
        else:
            x1, x2 = max(left, x-tolerance), min(left+WINDOW[0]-1, x+tolerance)
            y1, y2 = max(top, y-tolerance), min(top+WINDOW[1]-1, y+tolerance)

        def inside(point):
            return x1 <= point[0] <= x2 and y1 <= point[1] <= y2

        def adjust(pos, lo, hi):
            # 越界只修到最近的安全边缘内侧，已在范围内的轴保持不动。
            pad = min(2, (hi-lo)//2)
            if pos < lo:
                return lo+pad-pos
            return hi-pad-pos if pos > hi else 0

        tip, window = self._start_cursor()
        if option_box is not None or randomize:
            if inside(tip):
                x, y = tip
            else:
                x, y = randint(x1, x2), randint(y1, y2)
        self.last_target = (self.origin, (x-left, y-top), monotonic())
        self.errors = []
        if self.trace is not None:
            self.trace.data.update(预计落点=self.last_target[1], 修正误差=self.errors)
        command_x, command_y = x, y
        frame = None
        for _ in range(4):
            if self.exit_event.is_set():
                raise RuntimeError("已停止")
            if not inside(tip):
                if frame is None:
                    self._glide(tip, x, y)
                else:
                    self._move(command_x, command_y)
                tip, frame = self._settled(tip)
            dx, dy = x-tip[0], y-tip[1]
            self.errors.append((dx, dy))
            if inside(tip):
                break
            command_x += adjust(tip[0], x1, x2)
            command_y += adjust(tip[1], y1, y2)
        else:
            raise RuntimeError("光标修正三次仍超差")
        if frame is None:
            return tip, window
        windows = self.vision.extract_windows(frame, rescan=True)
        if len(windows) != 1 or (windows[0]["left"], windows[0]["top"]) != self.origin:
            raise RuntimeError("光标移动后窗口已变化")
        return tip, windows[0]["frame"]

    def _hover_frame(self, tip, panel):
        _, frame = self._verified_frame(tip)
        if locate_tab(frame) != panel or self.vision.blocked(frame):
            raise RuntimeError("地图已变化或被遮挡")
        return frame

    def _aim_map(self, panel, target):
        left, top = self.origin
        start = u, v = panel.project(*target)
        for attempt in range(4):
            # 首次投影只需接近目标，实际游戏坐标由悬停数字确认。
            tip, frame = self.move_verified(left+u, top+v, tolerance=3 if attempt == 0 else 1)
            if locate_tab(frame) != panel:
                raise RuntimeError("移动后地图已变化")
            # 轨迹尾帧可能晚到。只观察，不补发移动；光标和游戏坐标都必须连续稳定。
            anchor = tip
            previous = None
            for _ in range(5):
                tip, frame = self._cursor_frame()
                if locate_tab(frame) != panel or self.vision.blocked(frame):
                    raise RuntimeError("地图已变化或被遮挡")
                if tip is None:
                    previous = None
                    continue
                if max(abs(tip[0]-anchor[0]), abs(tip[1]-anchor[1])) > 3:
                    reason = f"地图悬停时光标偏移过大：{anchor} → {tip}，目标 {target}"
                    save_timeout(frame, reason, self.vision)
                    raise TargetChanged(reason)
                local = tip[0]-left, tip[1]-top
                actual = read_hover(frame, local)
                if actual is not None and previous == (tip, actual):
                    break
                previous = (tip, actual)
            else:
                reason = (f"地图悬停未识别到唯一光标，目标 {target}" if tip is None else
                          f"地图悬停未稳定，最后光标 {local}，读数 {actual}，目标 {target}")
                save_timeout(frame, reason, self.vision)
                raise TargetChanged(reason)
            dx, dy = target[0]-actual[0], target[1]-actual[1]
            if max(abs(dx), abs(dy)) <= 1:
                return tip, frame, actual
            # 仅用投影差值修正当前光标，避免重复投影到原来的错误位置。
            ax, ay = panel.project(*actual)
            u, v = local[0]+start[0]-ax, local[1]+start[1]-ay
            l, t, r, b = panel.bounds
            if not (l <= u < r and t <= v < b) or max(abs(u-start[0]), abs(v-start[1])) > 8:
                raise RuntimeError("地图坐标修正越界，取消点击")
        raise RuntimeError("地图悬停坐标修正三次仍超差")

    def _merchant_highlighted(self, final, u, v):
        """光标遮挡商人时，重查原框和同一位置的名字笔画。"""
        if not scene_still(self.reference, final):
            return False
        merchants = [h for h in self.vision.detect(self.reference) if h["name"] == "商人"]
        if len(merchants) != 1:
            return False
        l, t, r, b = merchants[0]["xyxy"]
        if not (l+(r-l)//3 <= u < r-(r-l)//3 and t+(b-t)//3 <= v < b-(b-t)//3):
            return False
        center = (l+r)//2
        area = (slice(b, b+22), slice(max(0, center-40), center+40))
        return name_highlight(self.reference[area], final[area])

    def _same_target(self, final, u, v, box=None):
        cx, cy = box.center() if box is not None else (u, v)
        def centered(hit):
            x1, y1, x2, y2 = hit["xyxy"]
            return abs((x1+x2)/2-cx) <= 5 and abs((y1+y2)/2-cy) <= 5

        old, new = self.vision.detect(self.reference), self.vision.detect(final)
        if any(h["name"].endswith("窗口") for h in old + new):
            return False
        targets = [h for h in old if centered(h)]
        if len(targets) != 1:
            return False
        hit = targets[0]
        current = [h for h in new if centered(h) or h["name"] == hit["name"]]
        if current:
            if len(current) != 1 or current[0]["name"] != hit["name"]:
                return False
            x1, y1, x2, y2 = current[0]["xyxy"]
            if not (x1 < u < x2 and y1 < v < y2):
                return False
            if centered(current[0]):
                return True
        # 悬停气泡可挡住 NPC 或改变检测框，复核原框脚下的名字。
        bottom = hit["xyxy"][3]
        area = (slice(bottom, bottom+22), slice(max(0, u-40), u+40))
        before, after = self.reference[area], final[area]
        return name_highlight(before, after)

    def mouse_click(self, x, y, button="left", *, map_target=None, option_box=None):
        if button not in ("left", "right") or self.origin is None or self.reference is None:
            raise RuntimeError("缺少窗口原点或按键不支持")
        panel = locate_tab(self.reference)
        if option_box is not None and panel is not None:
            raise RuntimeError("地图打开时不能点击对话选项")
        if map_target is not None:
            if button != "left" or panel is None or panel.project(*map_target) != (x-self.origin[0], y-self.origin[1]):
                raise RuntimeError("未确认目标地图和投影位置")
            tip, window, actual = self._aim_map(panel, map_target)
            x, y = tip
        else:
            if panel is not None and not panel.can_close(x-self.origin[0], y-self.origin[1], button):
                raise RuntimeError("地图点击缺少悬停校验目标")
            tip, window = self.move_verified(x, y, tolerance=4, option_box=option_box, randomize=True)
            x, y = tip
        if self.vision.blocked(window) or self.exit_event.is_set():
            raise RuntimeError("点击前画面异常或任务已停止")
        _, final = self._verified_frame(tip)
        # 鼠标覆盖目标右下角，复查其左侧背景，防止对话消失后误点。
        left, top = self.origin
        u, v = x - left, y - top
        region = (slice(max(0, v-16), v+12), slice(max(0, u-28), u-2))
        if u < 12 or v < 4:
            raise RuntimeError("目标过于靠近边界")
        patch = final[region]
        reference = self.reference[region]
        if panel is not None:
            if locate_tab(final) != panel:
                raise RuntimeError("点击前地图已变化")
            if map_target is not None:
                if read_hover(final, (u, v)) != actual or self.vision.blocked(final):
                    raise RuntimeError("点击前悬停坐标变化或地图被遮挡")
                # 光标移入会高亮地图标签。只比较坐标已稳定后的两帧。
                patch = patch[-10:]
                reference = window[region][-10:]
                if cv2.absdiff(patch, reference).mean() > 30:
                    # 延迟高亮时再取一帧；不能以文字颜色代替悬停坐标。
                    label = (slice(max(0, v-14), v+8), slice(max(0, u-40), u+40))
                    if name_highlight(self.reference[label], final[label], on_map=True):
                        reference = patch
                        final = self._hover_frame(tip, panel)
                        if read_hover(final, (u, v)) != actual:
                            raise RuntimeError("高亮后悬停坐标变化")
                        patch = final[region][-10:]
        diff = cv2.absdiff(patch, reference)
        if diff.mean() > 30 and panel is None:
            # 相邻目标间移动时，上一帧的箭头可能正好盖住复核区。
            old = cursor_tip(self.reference)
            if old:
                h, w = template("cursor.png").shape[:2]
                if old[0]+w >= u-28 and old[0] < u-2 and old[1]+h >= v-16 and old[1] < v+12:
                    # 左侧被挡时改看目标正上方，两个光标都不能覆盖复核区。
                    if v >= 22 and (old[0]+w < u-10 or old[1] >= v):
                        above = (slice(v-22, v-3), slice(u-10, u+16))
                        diff = cv2.absdiff(final[above], self.reference[above])
        if getattr(option_box, "name", None) == "传送点":
            hits = self.vision.detect(final)
            if self.vision.blocked(final) or any(h["name"].endswith("窗口") for h in hits):
                raise TargetChanged("传送点被遮挡")
            portals = [h["xyxy"] for h in hits if h["name"] == "传送点"]
            if portals:
                if len(portals) != 1:
                    raise TargetChanged("传送点不唯一")
                l, t, r, b = portals[0]
                if not (l <= u < r and t <= v < b):
                    raise TargetChanged("光标偏离传送点")
            elif not (self.vision.read_scene(final) == "大唐国境" and diyu_entrance_visible(final)
                      and portal_glow_matches(self.reference, final, u, v)):
                raise TargetChanged("未确认原位置的传送光圈")
        elif getattr(option_box, "name", None) == "商人躯干":
            # 即便局部像素没变也必须验证实测尖端仍在唯一商人的躯干内。
            if self.vision.blocked(final):
                raise RuntimeError("点击前画面异常，取消商人点击")
            hits = self.vision.detect(final)
            merchants = [h for h in hits if h["name"] == "商人"]
            if len(merchants) > 1 or any(h["name"].endswith("窗口") for h in hits):
                raise MerchantMoved("点击前商人不唯一或被遮挡")
            if merchants:
                l, t, r, b = merchants[0]["xyxy"]
                if not (l+(r-l)//3 <= u < r-(r-l)//3 and t+(b-t)//3 <= v < b-(b-t)//3):
                    raise MerchantMoved("点击前光标偏离商人躯干")
            elif not self._merchant_highlighted(final, u, v):
                raise MerchantMoved("商人框消失且未确认原地名字高亮")
        elif diff.mean() > 30:
            # NPC 待机动画和悬停高亮会改变像素，复核两帧的目标中心与类别。
            if panel or not self._same_target(final, u, v, option_box):
                raise TargetChanged("点击前目标附近画面已变化")
        if self.exit_event.is_set():
            raise RuntimeError("已停止")
        if self.trace is not None:
            self.trace.data["点击状态"] = "尝试发送，结果未知"
        self._click_button(button)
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
        if self.exit_event.is_set():
            raise RuntimeError("已停止")
        try:
            self._send(5, bytes([1, 2 if button == "right" else 1, 0, 0, 0]))
            sleep(.05)
        finally:
            self._send(5, bytes([1, 0, 0, 0, 0]))
