"""单窗口双机参数。家里设置 MHXY_PORT=COM4。"""
import os
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"  # 模板、模型和地图配置的根目录
SCREEN = (1920, 1080)  # 被控机完整桌面宽高，绝对鼠标定位使用此尺寸
WINDOW = (640, 480)  # 游戏内容区宽高，不含系统标题栏
# 标题图标左上角到游戏画面左上角，按 100% 缩放截图测量。
TITLE_OFFSET = (2, 51)
PORT = os.getenv("MHXY_PORT", "COM3")  # CH9329 串口名，可通过环境变量切换电脑
BAUD = 9600  # 串口波特率，应与硬件设置一致
CAMERA = int(os.getenv("MHXY_CAMERA", "0"))  # HDMI 采集卡的设备序号，从 0 开始
