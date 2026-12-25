"""单窗口双机参数。家里设置 MHXY_PORT=COM4。"""
import os
from pathlib import Path

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SCREEN = (1920, 1080)
WINDOW = (640, 480)
# 标题图标左上角到游戏画面左上角，按 100% 缩放截图测量。
TITLE_OFFSET = (2, 51)
PORT = os.getenv("MHXY_PORT", "COM3")
BAUD = 9600
CAMERA = int(os.getenv("MHXY_CAMERA", "0"))
