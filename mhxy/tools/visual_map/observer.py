"""正式跑商只读旁路。只消费最新决策帧，定位结果仅给监控和日志。"""
import csv
from collections import deque
import logging
from datetime import datetime
from functools import wraps
from threading import Event, Thread
from time import monotonic

from mhxy.config.mhxy_config import GPS_MONITOR, ROOT

LOGS = ROOT / "mhxy/logs/gps"
logger = logging.getLogger("mhxy.background")


def observe_gps(run):
    @wraps(run)
    def monitored(task, *args, **kwargs):
        capture = getattr(task, "gps_capture", None)
        if not GPS_MONITOR or capture is None:
            return run(task, *args, **kwargs)
        stop = Event()
        try:
            Thread(target=watch, args=(task, capture, stop), name="GPS", daemon=True).start()
        except RuntimeError:
            logger.exception("GPS 线程启动失败，继续跑商")
        try:
            return run(task, *args, **kwargs)
        finally:
            stop.set()
            capture.gps_status = (0, "")
            capture.gps_panel = None
    return monitored


def watch(task, capture, stop):
    """每秒最多两次。跳过旧帧，避免识别、文件读写阻塞任务线程。"""
    try:
        from .atlas import BASE, IDS, MAPS, window_hits
        from .layer import MapLayer
        from .arena import Arena
        from .dual import DualGPS, GPS, NEW
        from mhxy.core.vision.scene import map_label
        from mhxy.core.vision.templates import template_group
        import numpy as np

        layer = MapLayer()
        names = {p["id"]: p["name"] for m in MAPS for p in [m, *m["points"]]}
        if not (BASE/'frames/0_1_004800.png').exists():
            capture.gps_notice = "缺少本地 GPS 图库或角色模板"
            logger.warning("GPS 缺少本地图库或角色模板，跳过只读定位")
            return
        gps = DualGPS() if (NEW/'links.json').exists() else GPS()
        arena = Arena()
        font = {k: (im > 127).astype(np.uint8) for k, im in template_group("maps/names").items()}
        LOGS.mkdir(parents=True, exist_ok=True)
        trail = deque(maxlen=80)
        previous = last = trail_key = None
        last_sample = 0
        while not stop.wait(.5):
            seq = capture.frame_id
            frame = capture.decision_frame
            if frame is None or seq is None or seq == last or seq != capture.frame_id:
                continue
            last = seq
            now = datetime.now()
            start = monotonic()
            target = getattr(task, "navigation_target", None)
            label = map_label(frame, font)
            scene = IDS.get(label[0]) if label else None
            tile = pos = goal = None
            x = y = distance = part = matches = ""
            if not scene or scene != previous:
                status = "等待地图稳定"
            elif arena.matches(frame):
                status = "战斗暂停"
            elif window_hits(frame):
                status = "窗口遮挡"
            elif not ((BASE/scene/'features.npz').exists() or
                      isinstance(gps, DualGPS) and (NEW/scene/'features.npz').exists()):
                status = "缺少图库"
            else:
                gps.load(scene)
                gps.prefer_local = target in gps.points and '-1' not in gps.points[target]
                hit = gps.locate(frame)
                status = "未定位"
                if hit:
                    part, origin, matches = hit
                    goal = gps.points.get(target, {}).get(str(part))
                    foot = gps.player.at(frame)
                    status = "仅地形"
                    if foot is not None:
                        pos = origin + foot
                        if goal is not None:
                            distance = round(float(np.linalg.norm(pos-goal)))
                        if part == -1:
                            x, y = np.round(pos / [20, -20], 1)
                            status = "地图定位"
                        else:
                            x, y = pos
                            status = "局部像素"
            if pos is None or trail_key != (scene, part) or start-last_sample > 2:
                trail.clear()
            if pos is not None:
                trail.append(pos)
            trail_key, last_sample = (scene, part), start
            if part != "" and getattr(capture, "gps_visible", False):
                try:
                    tile = layer.draw(scene, part, origin, pos, goal, trail, gps.points)
                except Exception:
                    logger.exception("GPS 底图加载失败")
                    layer = MapLayer()
            previous = scene
            if stop.is_set():
                return
            text = f"GPS {status}"
            if x != "":
                text += f" ({x},{y})"
            if distance != "":
                text += f" 距目标 {distance}px"
            capture.gps_status = (start, text)
            capture.gps_panel = (start, tile, names.get(scene, "等待地图"), status,
                                 names.get(target, target or "—"), x, y, distance, matches, seq)
            path = LOGS / f"{now:%Y-%m-%d}.csv"
            with path.open("a", encoding="utf-8-sig", newline="") as out:
                writer = csv.writer(out)
                if not out.tell():
                    writer.writerow("时间 帧号 地图 导航目标 状态 图块 X Y 距离像素 匹配点 耗时毫秒".split())
                writer.writerow([now.isoformat(timespec="milliseconds"),seq,scene,target,status,part,
                                 x,y,distance,matches,round((monotonic()-start)*1000)])
    except Exception:
        capture.gps_notice = "GPS 监控已停，请查看后台日志"
        logger.exception("GPS 监控已停，跑商继续")
