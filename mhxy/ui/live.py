"""脚本机实时监视。共享采集结果，预览刷新不等待 YOLO。"""
from concurrent.futures import ThreadPoolExecutor
from time import monotonic, sleep
import logging

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPen, QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QPushButton, QWidget
from mhxy.config.mhxy_config import GPS_MONITOR

from mhxy.config.device import WINDOW
from mhxy.config.npc_labels import NPC_NAMES
from mhxy.core.device.camera import FrameRate
from mhxy.core.vision.scene import TerrainOverlay
from mhxy.core.vision.detector import single_window


logger = logging.getLogger("mhxy.background")
PREVIEW_FPS = 15  # 监控画面的目标刷新率，独立于 HDMI 采集帧率
YOLO_FPS = 5  # 监控层的目标检测频率
STATUS_HEIGHT = 104  # 监控窗口下方状态栏高度，单位像素
TERRAIN = QColor('#76baff')
PORTAL = QColor('#ef96ff')
DETECTION, CURSOR, AREA, TARGET = (QColor(c) for c in ("#58ff75", "#00ffff", "#ffdd00", "#ff5050"))


def read_view(bot, after, earliest=0):
    # 先限频再取最新帧，避免排队显示旧图。
    """取指定帧号后的游戏画面和对应的点击目标。"""
    sleep(max(0, earliest - monotonic()))
    sample = bot.capture.wait_frame(after, timeout=1)
    if sample is None:
        return "HDMI 未收到新帧，请检查采集卡、设备编号和占用"
    full, number, stamp = sample
    origin, window = single_window(bot.vision, full)
    if window is None:
        return None
    last = bot.hardware.last_target
    target = last[1] if last and last[0] == origin and 0 <= stamp-last[2] <= 3 else None
    bounds = last[3] if target and len(last) > 3 else None
    return window["frame"], number, stamp, origin, target, bounds


def preview_tip(last, origin, now):
    """仅显示操作时测得的近期落点，不从预览帧查找光标。"""
    if last and last[0] == origin and 0 <= now-last[2] <= .35:
        return last[1]


def render(frame, number, hits, tip, target, stats, bounds=None, terrain=None):
    """将识别结果、光标和点击范围绘制到监控画面。"""
    w, h = WINDOW
    pixmap = QPixmap(w, h + STATUS_HEIGHT)
    pixmap.fill(QColor("#131922"))
    with QPainter(pixmap) as pen:
        pen.drawImage(0, 0, QImage(frame.data, w, h, frame.strides[0], QImage.Format_BGR888))
        def draw_box(x, y, width_px, height_px, label, color):
            width = pen.fontMetrics().horizontalAdvance(label) + 6
            lx, ly = min(x, w-width), max(0, y-21)
            pen.setPen(color)
            pen.drawRect(x, y, width_px, height_px)
            pen.fillRect(lx, ly, width, 21, QColor(0, 0, 0, 190))
            pen.drawText(lx+3, ly+16, label)
        for hit in hits:
            x, y, r, b = hit["xyxy"]
            draw_box(x, y, r-x, b-y, f"{NPC_NAMES.get(hit['name'], hit['name'])} {hit['confidence']:.0%}", DETECTION)

        summary = "蓝框 地形匹配"
        if terrain:
            scores = []
            for i, (score, rect) in enumerate(terrain.matches, 1):
                scores.append(f"{i}号 {score:.2f}")
                if rect:
                    draw_box(*rect, f"地形{i} {score:.2f}", TERRAIN)
            summary = f"{terrain.name}  " + "  ".join(scores)
            if terrain.center:
                x, y = terrain.center
                pen.setPen(QPen(PORTAL, 2))
                pen.drawEllipse(x-18, y-12, 36, 24)
                pen.drawText(x-23, y-16, "推算入口")
        pen.setPen(TERRAIN)
        pen.drawText(10, h+90, summary)
        pen.setPen(PORTAL)
        result = f"推算入口 {terrain.center or '未确认'}  帧 {terrain.number}" if terrain else "紫圈 推算入口"
        pen.drawText(375, h+90, result)
        pen.setPen(QPen(CURSOR, 2))
        if tip:
            x, y = tip
            pen.drawEllipse(x-8, y-8, 16, 16)
            pen.drawPoint(x, y)
        pen.drawText(10, h+21, f"光标 {tip or '—'}")
        if bounds:
            l, t, r, b = bounds
            pen.setPen(AREA)
            pen.drawRect(l, t, r-l, b-t)
        pen.setPen(QPen(TARGET, 2))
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

        # 图例放在游戏画面外，颜色和形状与上面的标注一致。
        for i, (color, label) in enumerate(((DETECTION, "识别结果"), (AREA, "可点击范围"),
                                            (TARGET, "预计落点"), (CURSOR, "实际光标"))):
            x, y = 16 + i * (w // 4), h + 64
            pen.setPen(QPen(color, 2))
            if color == CURSOR:
                pen.drawEllipse(x-6, y-6, 12, 12)
            elif color == TARGET:
                pen.drawLine(x-6, y, x+6, y)
                pen.drawLine(x, y-6, x, y+6)
            else:
                pen.drawRect(x-6, y-5, 12, 10)
            pen.drawText(x+13, y+5, label)
    return pixmap


class TaskView(QWidget):
    """左侧保持原始预览尺寸，右侧只显示后台已完成的 GPS 快照。"""
    def __init__(self, capture, enabled):
        super().__init__()
        self.capture = capture
        capture.gps_panel = None
        capture.gps_status = (0, "")
        capture.gps_notice = ""
        self.game = QLabel(self)
        self.game.setAlignment(Qt.AlignCenter)
        self.game.setFixedSize(WINDOW[0], WINDOW[1]+STATUS_HEIGHT)
        self.setStyleSheet("QWidget {background:#121b25;color:#e4edf5;font:14px 'Microsoft YaHei';}"
                           "QPushButton {background:#22384b;border-radius:5px;}"
                           "QPushButton:hover {background:#30526c;}")
        self.panel = QLabel(self)
        self.panel.setGeometry(WINDOW[0],0,520,self.game.height())
        self.panel.setAlignment(Qt.AlignCenter)
        self.panel.hide()
        self.setFixedSize(self.game.size())
        self.last_panel = None
        if enabled:
            self.toggle = QPushButton(self)
            self.toggle.setGeometry(10,self.game.height()+4,150,30)
            self.toggle.setCheckable(True)
            self.toggle.toggled.connect(self.show_map)
            self.toggle.setChecked(True)

    def show_map(self, visible):
        self.capture.gps_visible = visible
        self.panel.setVisible(visible)
        self.setFixedSize(self.game.width() + (520 if visible else 0),self.game.height()+38)
        self.toggle.setText("隐藏 GPS 地图" if visible else "显示 GPS 地图")
        self.last_panel = None
        self.refresh_map()

    def refresh_map(self, message=""):
        if self.panel.isHidden():
            return
        data = getattr(self.capture, "gps_panel", None)
        if message or not data or monotonic()-data[0] > 2:
            self.last_panel = None
            self.panel.setText(message or getattr(self.capture, "gps_notice", "") or "等待最新 GPS 定位")
            return
        if data is self.last_panel:
            return
        self.last_panel = data
        _, tile, scene, status, target, x, y, distance, matches, seq = data
        pix = QPixmap(self.panel.size())
        pix.fill(QColor("#16212d"))
        with QPainter(pix) as pen:
            def label(left, top, text, color="#e4edf5", size=15):
                font = pen.font()
                font.setPixelSize(size)
                pen.setFont(font)
                pen.setPen(QColor(color))
                pen.drawText(left, top, text)

            label(18,34,scene,size=21)
            label(170,33,status,"#63dfcb")
            label(340,33,f"匹配点 {matches or '—'}   帧 {seq}","#a3bbcc",13)
            if tile is not None:
                pen.drawImage(10,55,QImage(tile.data,500,370,tile.strides[0],QImage.Format_BGR888))
            else:
                label(185,240,"等待地图更新" if matches else status)
            label(18,454,"●  人物与轨迹","#36daff")
            label(202,454,"◇  目标","#ffbc3c")
            label(364,454,"□  当前视野")
            label(18,478,"●  参考点       ○  配置落脚点","#a5cdbb",13)
            coord = f"({x}, {y})" if x != "" else "—"
            dist = f"{distance} px" if distance != "" else "—"
            if status == "地图定位" and distance != "":
                dist += f"  ≈ {distance/20:.1f} 格"
            for left, name, value in [(18,"人物位置",coord),(185,"导航目标",target),(340,"直线距离",dist)]:
                label(left,503,name,"#9ab2c4",14)
                label(left,537,value)
        self.panel.setPixmap(pix)


def monitor(capture, task):
    """显示任务监控窗口，结束时通知预览线程退出。"""
    app = QApplication.instance() or QApplication([])
    view = TaskView(capture, bool(task) and GPS_MONITOR)
    title = "梦幻西游 · HDMI " + ("任务监视" if task else "只读预览")
    view.setWindowTitle(title + " · 正在加载 YOLO，尚未操作游戏")
    view.game.setText("正在连接 HDMI 并加载 YOLO…")
    view.show()
    stop, bot = capture.exit_event, capture.bot
    rate = FrameRate()
    job = inference = overlay = None
    next_yolo = 0.
    with ThreadPoolExecutor(max_workers=3) as pool:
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
                if pending.done():
                    next_view = monotonic() + 1 / PREVIEW_FPS
                    result = pending.result()
                    if result is None or isinstance(result, str):
                        view.refresh_map("等待游戏窗口")
                        message = result or "HDMI 已收到画面，请保持一个完整的游戏窗口和可见的标题栏\n首次定位或移动窗口后，请露出底部工具栏以便校准"
                        if view.game.text() != message:
                            logger.warning(message.replace("\n", "，"))
                            view.game.setText(message)
                        overlay = None
                        after = bot.capture.sequence
                    else:
                        frame, after, stamp, origin, target, bounds = result
                        now = monotonic()
                        rate.tick(now)
                        tip = preview_tip(bot.hardware.last_tip, origin, now)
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
                        terrain = capture.terrain_overlay
                        if not isinstance(terrain, TerrainOverlay) or not terrain.visible(origin, after, now):
                            terrain = None
                        view.game.setPixmap(render(frame, after, hits, tip, target, stats, bounds, terrain))
                        view.refresh_map()
                        if job is not None:
                            stamp_gps, status = getattr(capture, "gps_status", (0, ""))
                            view.setWindowTitle(title + (" · " + status if status and now-stamp_gps < 2 else ""))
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
