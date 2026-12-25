from pathlib import Path
import cv2
import numpy as np
from mhxy.config.mhxy_config import ROOT
from mhxy.core.ch9329 import CH9329Interaction
from mhxy.core.calibration import check_grid
from mhxy.core.tab_map import Walker, locate_tab

RUN_POINT = (320, 240)  # check_point 使用窗口像素
RUN_WALK = (385, 268)  # walk 使用长安城地图坐标
RUN_IMAGE = r""  # image 使用截图路径
RUN_PROJECT = None  # image 可改成地图坐标，例如 (397, 181)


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


def debug(capture, mode, run_task):
    bot = capture.bot
    if mode == "preview":
        return hdmi_preview(capture)
    if mode == "check_grid":
        check_grid(capture)
    elif mode == "walk":
        interaction = CH9329Interaction(capture, enabled=True)
        print(Walker(capture, interaction).walk("长安城", *RUN_WALK))
    elif mode == "check_point":
        x, y = RUN_POINT
        if capture.get_frame() is None:
            raise RuntimeError("未定位到完整游戏窗口")
        left, top = capture.origin
        bot.hardware.origin = capture.origin
        tip, _ = bot.hardware.move_verified(left+x, top+y)
        actual = (tip[0]-left, tip[1]-top)
        print(f"目标={(x, y)} 实测={actual} 误差={(actual[0]-x, actual[1]-y)}")
    elif mode == "image":
        image = Path(RUN_IMAGE)
        if not image.is_file() or not (data := image.read_bytes()):
            raise SystemExit(f"无法读取截图：{image}")
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None and frame.shape[:2] != capture.window_size[::-1]:
            frame = capture.crop_window(frame)
            if frame is not None:
                print(f"离线 HDMI 窗口原点={capture.origin}")
        if frame is None:
            raise SystemExit("需要游戏窗口截图，或含且仅含一个完整窗口的 HDMI 原帧")
        if RUN_PROJECT:
            panel = locate_tab(frame)
            if panel is None:
                raise SystemExit("未识别已标定的 TAB 地图")
            point = panel.project(*RUN_PROJECT)
            print(f"{panel.scene} 地图范围={panel.bounds} 游戏坐标={RUN_PROJECT} 像素={point}")
            cv2.drawMarker(frame, point, (0, 0, 255), markerSize=13, thickness=2)
        preview(bot.vision, frame)
    elif mode == "navigate_vault":
        from mhxy.core.world_map import WORLD
        from mhxy.task.paoshang import VaultNavigation

        interaction = CH9329Interaction(capture, enabled=True)
        Walker(capture, interaction).walk(WORLD.scene("changan")["name"], *WORLD.position("changan.guild_manager"))
        run_task(capture, interaction, task_type=VaultNavigation)
    else:
        raise ValueError(f"未知模式 {mode!r}")
