"""双机入口：使用本项目的采集、识别和 CH9329，不经过 Windows 键鼠。"""
from concurrent.futures import TimeoutError
from pathlib import Path
from threading import Event
from types import SimpleNamespace

import cv2
import numpy as np
from ok.task.TaskExecutor import TaskExecutor
from ok.util.GlobalConfig import GlobalConfig

from mhxy.config.mhxy_config import ROOT, config
from mhxy.core.ch9329 import CH9329Interaction
from mhxy.core.calibration import check_grid
from mhxy.core.tab_map import Walker, locate_tab
from mhxy.core.hdmi import open_hdmi
from mhxy.task.paoshang import Task


def run_receive(capture, interaction, task_type=Task, *, receive_only=True):
    """通过 ok-script 的单任务后端覆盖运行现有领票任务。"""
    device = SimpleNamespace(capture_method=None, interaction=None, hwnd_window=None)
    executor = TaskExecutor(device, exit_event=capture.exit_event, global_config=GlobalConfig(None),
                            config={"ocr": config["ocr"]})
    try:
        task = task_type(executor, None)
        task.npc_vision = capture.bot.vision
        task.receive_only = receive_only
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
    """默认只预览；导航与领票会发送实际输入。"""
    from argparse import ArgumentParser

    parser = ArgumentParser(description="梦幻西游 HDMI 采集和输入")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--image", type=Path, help="离线预览截图")
    modes.add_argument("--check-point", nargs=2, type=int, metavar=("X", "Y"),
                       help="只移动光标，验证游戏窗口内的坐标")
    modes.add_argument("--paoshang", "--changan", action="store_true", help="长安领票、两家比价，经驿站到大唐国境，发送真实输入")
    modes.add_argument("--receive", action="store_true", help="执行真实领票点击")
    modes.add_argument("--navigate-vault", action="store_true",
                       help="从长安走到帮派主管，再经车夫前往金库；到达即停")
    modes.add_argument("--check-grid", action="store_true", help="九点光标测试，只移动")
    modes.add_argument("--walk", nargs=2, type=int, metavar=("X", "Y"), help="在长安城按 TAB 并真实点击地图")
    parser.add_argument("--project", nargs=2, type=int, metavar=("X", "Y"), help="在离线地图截图预览目标")
    args = parser.parse_args()
    if args.project and not args.image:
        parser.error("--project 需要 --image")
    capture = open_hdmi(Event())
    bot = capture.bot
    try:
        if args.check_grid:
            check_grid(capture)
        elif args.walk:
            interaction = CH9329Interaction(capture, enabled=True)
            print(Walker(capture, interaction).walk("长安城", *args.walk))
        elif args.check_point:
            x, y = args.check_point
            if capture.get_frame() is None:
                raise RuntimeError("未定位到完整游戏窗口")
            left, top = capture.origin
            bot.hardware.origin = capture.origin
            tip, _ = bot.hardware.move_verified(left+x, top+y)
            actual = (tip[0]-left, tip[1]-top)
            print(f"目标={(x, y)} 实测={actual} 误差={(actual[0]-x, actual[1]-y)}")
        elif args.image:
            image = args.image
            if not image.is_file() or not (data := image.read_bytes()):
                raise SystemExit(f"无法读取截图：{image}")
            frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if frame is not None and frame.shape[:2] != capture.window_size[::-1]:
                frame = capture.crop_window(frame)
                if frame is not None:
                    print(f"离线 HDMI 窗口原点={capture.origin}")
            if frame is None:
                raise SystemExit("需要游戏窗口截图，或含且仅含一个完整窗口的 HDMI 原帧")
            if args.project:
                panel = locate_tab(frame)
                if panel is None:
                    raise SystemExit("未识别已标定的 TAB 地图")
                point = panel.project(*args.project)
                print(f"{panel.scene} 地图范围={panel.bounds} 游戏坐标={args.project} 像素={point}")
                cv2.drawMarker(frame, point, (0, 0, 255), markerSize=13, thickness=2)
            preview(bot.vision, frame)
        elif args.navigate_vault:
            from mhxy.core.world_map import WORLD
            from mhxy.task.paoshang import VaultNavigation

            interaction = CH9329Interaction(capture, enabled=True)
            Walker(capture, interaction).walk(WORLD.scene("changan")["name"], *WORLD.position("changan.guild_manager"))
            run_receive(capture, interaction, task_type=VaultNavigation)
        elif args.paoshang:
            bot.vision.warmup_yolo()
            run_receive(capture, CH9329Interaction(capture, enabled=True), receive_only=False)
        elif args.receive:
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
