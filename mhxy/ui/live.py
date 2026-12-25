"""脚本机实时监视。独立定位窗口，共享采集卡和 YOLO。"""
from concurrent.futures import ThreadPoolExecutor
from time import sleep

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QLabel

from mhxy.config.device import WINDOW
from mhxy.core.mouse import cursor_tip
from mhxy.core.vision import Vision


def read_view(bot, locator):
    sample = bot.capture.capture_hdmi()
    if sample is None:
        return None
    full, number, stamp = sample
    windows = locator.extract_windows(full)
    if len(windows) != 1:
        return None
    window = windows[0]
    frame = window["frame"]
    last = bot.hardware.last_target
    target = None
    if last and last[0] == (window["left"], window["top"]) and 0 <= stamp-last[2] <= 3:
        target = last[1]
    return frame, number, bot.vision.detect(frame), cursor_tip(frame), target


def render(frame, number, hits, tip, target):
    w, h = WINDOW
    pixmap = QPixmap(w, h + 32)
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
    return pixmap


def monitor(capture, task):
    app = QApplication.instance() or QApplication([])
    view = QLabel("正在连接 HDMI…")
    view.setWindowTitle("梦幻西游 · HDMI " + ("任务监视" if task else "只读预览"))
    view.setAlignment(Qt.AlignCenter)
    view.setFixedSize(WINDOW[0], WINDOW[1]+32)
    view.show()
    locator = Vision()
    stop = capture.exit_event
    job = None
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(read_view, capture.bot, locator)
        try:
            while view.isVisible():
                app.processEvents()
                if not view.isVisible() or (job and job.done()):
                    break
                if pending.done():
                    result = pending.result()
                    if result is None:
                        view.setText("等待唯一完整的游戏窗口…")
                    else:
                        view.setPixmap(render(*result))
                        if task and job is None:
                            job = pool.submit(task, capture)
                    pending = pool.submit(read_view, capture.bot, locator)
                sleep(.015)
        finally:
            stop.set()
            view.close()
        if job:
            job.result()
