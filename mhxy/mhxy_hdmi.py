"""双机入口：复用 mhxy 的采集、识别和 CH9329，不经过 Windows 键鼠。"""
import os
import sys
from concurrent.futures import TimeoutError
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
from ok.device.capture_methods.base import BaseCaptureMethod
from ok.device.interaction_methods.base import BaseInteraction
from ok.task.TaskExecutor import TaskExecutor
from ok.util.GlobalConfig import GlobalConfig

from mhxy.mhxy_config import ROOT, config
from mhxy.mhxy_receive import Task


class HdmiCapture(BaseCaptureMethod):
    """将 HDMI 原帧裁成唯一完整的游戏窗口，记录同一帧的全屏原点。"""

    name = "HDMI"
    foreground_only = True

    def __init__(self, bot, exit_event, window_size):
        super().__init__()
        self.bot = bot
        self.exit_event = exit_event
        self.window_size = window_size
        self.origin = self.frame_id = None

    def connected(self):
        return not self.exit_event.is_set()

    def do_get_frame(self):
        previous = self.frame_id
        self.origin = None
        snapshot = self.bot.capture.capture_hdmi(with_metadata=True)
        if snapshot is None or self.exit_event.is_set():
            return None
        full, frame_id, _ = snapshot
        if previous is not None and frame_id <= previous:
            return None
        self.frame_id = frame_id
        return self.crop_window(full)

    def crop_window(self, full):
        """按旧版窗口锚点裁剪；实时采集和离线原帧共用。"""
        self.origin = None
        hardware = self.bot.hardware
        if full.shape[:2] != (hardware.screen_height, hardware.screen_width):
            return None
        windows = self.bot.vision.extract_windows(full)
        if len(windows) != 1:
            return None
        window = windows[0]
        if (window["width"], window["height"]) != self.window_size:
            return None
        x, y = window["left"], window["top"]
        w, h = self.window_size
        if not (0 <= x <= hardware.screen_width - w and 0 <= y <= hardware.screen_height - h):
            return None
        self.origin = x, y
        return window["frame"]


class CH9329Interaction(BaseInteraction):
    """目前只接入领票所需的点击；每个决策帧最多提交一次。"""

    def __init__(self, capture, *, enabled=False):
        super().__init__(capture)
        self.enabled = enabled
        self.last_click_frame = None

    def click(self, x=-1, y=-1, *, key="left", **_):
        if not self.enabled or self.capture.exit_event.is_set():
            raise RuntimeError("CH9329 输入未启用或已停止")
        origin, frame_id = self.capture.origin, self.capture.frame_id
        width, height = self.capture.window_size
        if origin is None or frame_id == self.last_click_frame or not (0 <= x < width and 0 <= y < height):
            raise RuntimeError("点击没有有效的新决策帧，或坐标越界")
        frame = self.capture.get_frame()
        if frame is None or self.capture.origin != origin:
            raise RuntimeError("点击前无法确认原窗口位置，已取消")
        bot = self.capture.bot
        vision = bot.vision
        if (vision.match_template(frame, "paoshang/captcha_buttons.png", threshold=0.80)[0]
                or vision.is_battle_scene(frame)
                or vision.match_text(frame, "请鼠标点选移动着的", threshold=0.8, single_line=True,
                                     roi=vision.roi_from_ratio(frame, (.21, .27, .58, .35)))[0]):
            raise RuntimeError("发现验证码或战斗，停止并等待人工处理")
        if self.capture.exit_event.is_set():
            raise RuntimeError("CH9329 输入已停止")
        self.last_click_frame = self.capture.frame_id
        if bot.hardware.mouse_click(origin[0] + int(x), origin[1] + int(y), button=key) is None:
            raise RuntimeError("CH9329 未确认点击，停止且不重复提交")


def run_receive(capture, interaction):
    """通过 ok-script 的单任务后端覆盖运行现有领票任务。"""
    device = SimpleNamespace(capture_method=None, interaction=None, hwnd_window=None)
    executor = TaskExecutor(device, exit_event=capture.exit_event, global_config=GlobalConfig(None),
                            config={"ocr": config["ocr"]})
    try:
        task = Task(executor, None)
        task.npc_vision = capture.bot.vision
        future = executor.submit(task.run, name=task.name, capture=capture, interaction=interaction).future
        # Windows 下短间隔回到主线程，确保 Ctrl+C 能在任务运行期间被处理。
        while not future.done():
            try:
                return future.result(timeout=.25)
            except TimeoutError:
                pass
        return future.result()
    finally:
        executor.stop()
        if executor.thread is not None:
            executor.wait_until_done()


def preview(vision, frame):
    """输出识别结果并保存标注；绘图不改原帧。"""
    hits = vision.detect(frame)
    print(f"YOLO 目标数={len(hits)}")
    for hit in hits:
        print(f"{hit['name']}  {hit['confidence']:.3f}  {hit['xyxy']}")
    dest = ROOT / "logs" / "hdmi-preview.png"
    dest.parent.mkdir(exist_ok=True)
    annotated = vision.draw_debug(frame, {"hits": dict(enumerate(hits))})
    if not cv2.imwrite(str(dest), annotated):
        raise RuntimeError(f"无法保存预览：{dest.resolve()}")
    print(f"只读预览：{dest.resolve()}")
    return dest


def open_hdmi(exit_event):
    """构造旧版设备适配对象，此时不打开采集卡或串口。"""
    root = Path(os.getenv("MHXY_LEGACY_ROOT") or ROOT.parent / "mhxy").resolve()
    if not (root / "core" / "robot.py").is_file():
        raise RuntimeError(f"找不到旧版 mhxy：{root}；请设置 MHXY_LEGACY_ROOT")
    if str(root) not in sys.path:
        sys.path.append(str(root))
    import core
    if Path(core.__file__).resolve().parent != root / "core":
        raise RuntimeError(f"导入的 core 不属于旧版 mhxy：{core.__file__}")
    from utils.settings import HDMI_GAME_WINDOW_HEIGHT, HDMI_GAME_WINDOW_WIDTH

    return HdmiCapture(core.bot, exit_event, (HDMI_GAME_WINDOW_WIDTH, HDMI_GAME_WINDOW_HEIGHT))


def hdmi_preview(capture):
    """只取一张 HDMI 游戏画面，不发送输入。"""
    vision = capture.bot.vision
    vision.warmup_yolo()
    frame = capture.get_frame()
    if frame is None:
        raise RuntimeError("未收到 HDMI 画面，或画面中没有且仅有一个完整游戏窗口")
    print(f"HDMI 帧号={capture.frame_id} 窗口原点={capture.origin}")
    return preview(vision, frame)


def main():
    """默认只采集和识别一帧；明确选择领票才启用串口输入。"""
    args = sys.argv[1:]
    offline = len(args) == 2 and args[0] == "--image"
    if args not in ([], ["--receive"]) and not offline:
        raise SystemExit("用法：python -m mhxy.mhxy_hdmi [--image 截图路径 | --receive]")
    capture = open_hdmi(Event())
    bot = capture.bot
    try:
        if offline:
            image = Path(args[1])
            if not image.is_file() or not (data := image.read_bytes()):
                raise SystemExit(f"无法读取截图：{image}")
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None and frame.shape[:2] != capture.window_size[::-1]:
                frame = capture.crop_window(frame)
                if frame is not None:
                    print(f"离线 HDMI 窗口原点={capture.origin}")
            if frame is None:
                raise SystemExit("需要游戏窗口截图，或含且仅含一个完整窗口的 HDMI 原帧")
            preview(bot.vision, frame)
        elif args:
            bot.vision.warmup_yolo()
            print("双机领票会向被控机发送真实点击。请确保只有一个完整可见的游戏窗口；Ctrl+C 停止。", flush=True)
            run_receive(capture, CH9329Interaction(capture, enabled=True))
        else:
            hdmi_preview(capture)
    except KeyboardInterrupt:
        raise SystemExit("已停止") from None
    finally:
        bot.close()


if __name__ == "__main__":
    main()
