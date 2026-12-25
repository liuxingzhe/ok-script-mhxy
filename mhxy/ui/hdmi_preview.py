"""框架侧栏里的 HDMI 只读预览页。"""
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel, QPushButton
from ok.ui.qt.widget.CustomTab import CustomTab

from mhxy.core.hdmi import open_hdmi
from mhxy.tools.debug_hdmi import hdmi_preview


class HdmiPreviewTab(CustomTab):
    name = "HDMI 预览"
    add_after_default_tabs = False

    def __init__(self):
        super().__init__()
        self.job = None
        self.status = QLabel("读取被控机画面并显示 YOLO 识别框。本页不发送键鼠输入。")
        self.status.setWordWrap(True)
        self.button = QPushButton("读取一帧")
        self.button.clicked.connect(self.refresh)
        self.image = QLabel()
        self.image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        for widget in (self.status, self.button, self.image):
            self.add_widget(widget)
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self.show_result)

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
        self.status.setText("正在读取 HDMI 画面…")
        self.button.setEnabled(False)
        self.timer.start()

    def read_frame(self):
        capture = open_hdmi(self.executor.exit_event)
        try:
            return hdmi_preview(capture)
        finally:
            capture.bot.close()

    def show_result(self):
        if not self.job.future.done():
            return
        self.timer.stop()
        job, self.job = self.job, None
        self.button.setEnabled(True)
        try:
            path = job.future.result()
            pixmap = QPixmap(str(path))
            if pixmap.isNull():
                raise RuntimeError("标注图片无法加载")
            self.image.setPixmap(pixmap)
            self.status.setText(f"只读预览已更新：{path}")
        except Exception as error:
            self.status.setText(f"读取失败：{error}")
