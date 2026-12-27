"""脚本机实时监视。共享采集结果，预览刷新不等待 YOLO。"""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep
import logging

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QLabel

from mhxy.config.device import WINDOW
from mhxy.core.mouse import cursor_tip
from mhxy.core.camera import FrameRate


logger = logging.getLogger("mhxy.background")
PREVIEW_FPS = 15
YOLO_FPS = 5


def read_view(bot, after, earliest=0):
    # 先限频再取最新帧，避免排队显示旧图。
    sleep(max(0, earliest - monotonic()))
    sample = bot.capture.wait_frame(after, timeout=1)
    if sample is None:
        return "HDMI 未收到新帧，请检查采集卡、设备编号和占用"
    full, number, stamp = sample
    windows = bot.vision.extract_windows(full)
    if len(windows) != 1:
        return None
    window = windows[0]
    frame = window["frame"]
    origin = window["left"], window["top"]
    last = bot.hardware.last_target
    target = last[1] if last and last[0] == origin and 0 <= stamp-last[2] <= 3 else None
    bounds = last[3] if target and len(last) > 3 else None
    return frame, number, stamp, origin, target, bounds


def preview_tip(frame, previous):
    """只在当前帧复核上次光标附近；失配时等待后台全图定位。"""
    if previous is None:
        return None
    x, y = previous
    left, top = max(0, x-24), max(0, y-24)
    tip = cursor_tip(frame[top:y+54, left:x+54])
    return (left+tip[0], top+tip[1]) if tip else None


def render(frame, number, hits, tip, target, stats, bounds=None):
    w, h = WINDOW
    pixmap = QPixmap(w, h + 56)
    pixmap.fill(QColor("#131922"))
    with QPainter(pixmap) as pen:
        pen.drawImage(0, 0, QImage(frame.data, w, h, frame.strides[0], QImage.Format_BGR888))
        for hit in hits:
            x, y, r, b = hit["xyxy"]
            label = f"{hit['name']} {hit['confidence']:.0%}"
            width = pen.fontMetrics().horizontalAdvance(label) + 6
            lx, ly = min(x, w-width), max(0, y-21)
            pen.setPen(QColor("#58ff75"))
            pen.drawRect(x, y, r-x, b-y)
            pen.fillRect(lx, ly, width, 21, QColor(0, 0, 0, 190))
            pen.drawText(lx+3, ly+16, label)
        pen.setPen(QPen(QColor("#00ffff"), 2))
        if tip:
            x, y = tip
            pen.drawEllipse(x-8, y-8, 16, 16)
            pen.drawPoint(x, y)
        pen.drawText(10, h+21, f"光标 {tip or '未识别'}")
        if bounds:
            l, t, r, b = bounds
            pen.setPen(QColor("#ffdd00"))
            pen.drawRect(l, t, r-l, b-t)
        pen.setPen(QPen(QColor("#ff5050"), 2))
        if target:
            x, y = target
            pen.drawLine(x-12, y, x+12, y)
            pen.drawLine(x, y-12, x, y+12)
        pen.drawText(160, h+21, f"目标 {target or '—'}")
        pen.setPen(Qt.white)
        if tip and target:
            pen.drawText(315, h+21, f"偏差 ({target[0]-tip[0]}, {target[1]-tip[1]}) px")
        pen.drawText(490, h+21, f"识别 {len(hits)}   帧 {number}")
        pen.drawText(10, h+45, stats)
    return pixmap


def monitor(capture, task):
    app = QApplication.instance() or QApplication([])
    view = QLabel("正在连接 HDMI…")
    title = "梦幻西游 · HDMI " + ("任务监视" if task else "只读预览")
    view.setWindowTitle(title + " · 正在加载 YOLO，尚未操作游戏")
    view.setText("正在连接 HDMI 并加载 YOLO…")
    view.setAlignment(Qt.AlignCenter)
    view.setFixedSize(WINDOW[0], WINDOW[1]+56)
    view.show()
    stop, bot = capture.exit_event, capture.bot
    rate = FrameRate()
    job = inference = overlay = None
    cursor_job = tip = last_origin = None
    next_cursor = next_yolo = 0.
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = pool.submit(read_view, bot, 0)
        # 相机连接和模型首次加载并行，主线程继续处理窗口消息。
        warmup = pool.submit(bot.vision.warmup_yolo)
        started = monotonic()
        try:
            while view.isVisible():
                app.processEvents()
                if not view.isVisible() or (job and job.done()):
                    break
                if warmup is not None and warmup.done():
                    warmup.result()
                    warmup = None
                    logger.info("YOLO 预热完成，耗时 %.2f 秒", monotonic()-started)
                    view.setWindowTitle(title + " · 等待游戏窗口和首次识别")
                if inference and inference.done():
                    overlay = (*source, inference.result())
                    inference = None
                if cursor_job and cursor_job.done():
                    tip = cursor_job.result() if cursor_origin == last_origin else None
                    cursor_job = None
                if pending.done():
                    next_view = monotonic() + 1 / PREVIEW_FPS
                    result = pending.result()
                    if result is None or isinstance(result, str):
                        message = result or "HDMI 已收到画面，未定位到唯一完整的游戏窗口\n请检查输入画面、游戏标题栏和底部工具栏"
                        if view.text() != message:
                            logger.warning(message.replace("\n", "，"))
                            view.setText(message)
                        overlay = tip = last_origin = None
                        after = bot.capture.sequence
                    else:
                        frame, after, stamp, origin, target, bounds = result
                        now = monotonic()
                        rate.tick(now)
                        if origin != last_origin:
                            tip = None
                            last_origin = origin
                        tip = preview_tip(frame, tip)
                        if cursor_job is None and now >= next_cursor:
                            cursor_origin = origin
                            cursor_job = pool.submit(cursor_tip, frame)
                            next_cursor = now + (.25 if tip else .05)
                        if warmup is None and inference is None and now >= next_yolo:
                            next_yolo = now + 1 / YOLO_FPS
                            source = (origin, stamp, after)
                            inference = pool.submit(bot.vision.detect, frame)
                        # 旧框只供显示，不参与任务决策。窗口移动或超过 350 ms 即隐藏。
                        hits, label = [], "加载中" if warmup is not None else "—"
                        if overlay and overlay[0] == origin and now-overlay[1] <= .35:
                            hits, label = overlay[3], str(overlay[2])
                        stats = (f"HDMI {bot.capture.rate.fps:.1f} FPS    预览 {rate.fps:.1f} FPS"
                                 f"    帧龄 {(now-stamp)*1000:.0f} ms    YOLO 帧 {label}")
                        view.setPixmap(render(frame, after, hits, tip, target, stats, bounds))
                        if overlay and overlay[0] == origin and job is None:
                            view.setWindowTitle(title)
                            if task:
                                logger.info("首次识别完成，启动任务")
                                job = pool.submit(task, capture)
                    pending = pool.submit(read_view, bot, after, next_view)
                sleep(.01)
            if not view.isVisible():
                logger.info("监控窗口已关闭，请求停止")
                stop.set()
            if job and job.done():
                job.result()
                logger.info("任务正常结束")
        except Exception:
            stop.set()
            raise
        finally:
            stop.set()
            view.close()
