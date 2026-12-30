"""框架侧栏里的 HDMI 任务与预览页。"""
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel, QPushButton
from ok.ui.qt.widget.CustomTab import CustomTab

from mhxy.core.device.hdmi import open_hdmi, submit_hdmi
from mhxy.core.device.ch9329 import CH9329Interaction
from mhxy.task.paoshang import Task


class HdmiPreviewTab(CustomTab):
    name = "HDMI 跑商"
    add_after_default_tabs = False

    def __init__(self):
        super().__init__()
        self.job = None
        self.status = QLabel("读取一帧仅预览。启动跑商会通过 CH9329 操作被控机。")
        self.run_button = QPushButton("启动跑商")
        self.run_button.clicked.connect(self.toggle_task)
        self.status.setWordWrap(True)
        self.button = QPushButton("读取一帧")
        self.button.clicked.connect(self.refresh)
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for widget in (self.status, self.button, self.run_button, self.image):
            self.add_widget(widget)
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.show_result)

    def toggle_task(self):
        """从 HDMI 页启动或停止正式任务。"""
        if self.job is not None:
            self.job.cancel()
            self.run_button.setEnabled(False)
            self.status.setText("正在停止跑商…")
            return
        capture = None
        try:
            capture = open_hdmi(self.executor.exit_event)
            self.job = submit_hdmi(self.executor, capture, CH9329Interaction(capture, enabled=True), Task)
        except Exception as error:
            if capture is not None:
                capture.bot.close()
            self.status.setText(f"无法启动跑商：{error}")
            return
        self.job.future.add_done_callback(lambda _: capture.bot.close())
        self.image.clear()
        self.button.setEnabled(False)
        self.run_button.setText("停止跑商")
        self.status.setText("正在通过 HDMI 执行跑商…")
        self.timer.start()

    def refresh(self):
        """只在点击按钮后，把采集和推理交给执行器。"""
        if self.job is not None:
            return
        try:
            self.job = self.executor.submit(self.read_frame, name=self.name)
        except Exception as error:
            self.status.setText(f"无法开始预览：{error}")
            return
        self.image.clear()
        self.run_button.setEnabled(False)
        self.status.setText("正在读取 HDMI 画面…")
        self.button.setEnabled(False)
        self.timer.start()

    def read_frame(self):
        """读取单次预览图像，返回独立副本并释放设备。"""
        capture = open_hdmi(self.executor.exit_event)
        try:
            frame = capture.get_frame()
            if frame is None:
                raise RuntimeError("请确认 HDMI 画面中只有一个完整游戏窗口")
            vision = capture.bot.vision
            hits = vision.detect(frame)
            image = vision.draw_debug(frame, {"hits": dict(enumerate(hits))})
            h, w = image.shape[:2]
            return QImage(image.data, w, h, image.strides[0], QImage.Format.Format_BGR888).copy()
        finally:
            capture.bot.close()

    def show_result(self):
        """将后台读取结果或失败原因显示到页面。"""
        if not self.job.future.done():
            return
        self.timer.stop()
        job, self.job = self.job, None
        self.button.setEnabled(True)
        self.run_button.setEnabled(True)
        self.run_button.setText("启动跑商")
        if job.capture is not None:
            try:
                if not (job.cancel_requested or job.future.cancelled()):
                    job.future.result()
                self.status.setText("跑商已停止" if job.cancel_requested or job.future.cancelled() else "跑商已结束")
            except Exception as error:
                self.status.setText(f"跑商异常：{error}")
            return
        try:
            pixmap = QPixmap.fromImage(job.future.result())
            if pixmap.isNull():
                raise RuntimeError("标注图片无法加载")
            self.image.setPixmap(pixmap)
            self.status.setText("只读预览已更新")
        except Exception as error:
            self.status.setText(f"读取失败：{error}")
