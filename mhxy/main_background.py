"""改好下方参数，直接运行。跑商会发送真实键鼠输入。"""
import os
import logging
from threading import Event

RUN_TASK = "paoshang"  # 任务名，见 config/mhxy_config.py 的 TASKS
RUN_PORT = "COM4"  # 家里 COM4
RUN_CAMERA = 0  # 采集设备序号，按本机连接情况设置

if __name__ == "__main__":
    # prepare_project 迁移记录时会间接加载设备配置，必须先设置串口和采集卡。
    os.environ["MHXY_PORT"] = RUN_PORT
    os.environ["MHXY_CAMERA"] = str(RUN_CAMERA)
    if __package__:
        from .main_gui import prepare_project
    else:
        from main_gui import prepare_project
    prepare_project()

from importlib import import_module
from types import SimpleNamespace
from ok.task.TaskExecutor import TaskExecutor
from ok.util.GlobalConfig import GlobalConfig

from mhxy.config.mhxy_config import ROOT, TASKS, config
from mhxy.config.device import CAMERA, PORT
from mhxy.core.device.ch9329 import CH9329Interaction
from mhxy.core.device.hdmi import open_hdmi, submit_hdmi


def run_task(capture, interaction, task_type):
    """绑定 HDMI 采集和交互设备，提交任务并等待执行结束。"""
    device = SimpleNamespace(capture_method=None, interaction=None, hwnd_window=None)
    executor = TaskExecutor(device, exit_event=capture.exit_event, global_config=GlobalConfig(None),
                            config={"ocr": config["ocr"]})
    try:
        return submit_hdmi(executor, capture, interaction, task_type).future.result()
    finally:
        executor.stop()
        if executor.thread is not None:
            executor.wait_until_done()


def main():
    """根据文件顶部参数启动后台任务和实时监控。"""
    if RUN_TASK not in TASKS:
        raise SystemExit(f"未知任务 {RUN_TASK!r}，可选任务：{', '.join(TASKS)}")
    task_type = import_module(f"mhxy.task.{RUN_TASK}").Task
    from mhxy.ui.live import monitor
    from PySide6.QtWidgets import QApplication, QMessageBox
    app = QApplication.instance() or QApplication([])

    logs = ROOT / "mhxy/logs"
    logs.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(logs / "background.log", encoding="utf8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logger = logging.getLogger("mhxy.background")
    logger.setLevel(logging.INFO)
    logger.addHandler(handler)
    try:
        logger.info("启动 %s，采集卡 %s，串口 %s", RUN_TASK, CAMERA, PORT)
        capture = open_hdmi(Event())
        try:
            monitor(capture, lambda cap: run_task(cap, CH9329Interaction(cap, enabled=True), task_type))
        finally:
            capture.bot.close()
    except KeyboardInterrupt:
        logger.info("键盘中断")
        raise SystemExit("已停止") from None
    except Exception as error:
        logger.exception("后台任务异常退出")
        QMessageBox.critical(app.activeWindow(), "梦幻西游 · 任务已停止", f"{error}\n\n日志目录 {logs}")
        raise
    finally:
        logger.removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    main()
