import os
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
default_window_title = re.compile(r"^梦幻西游\s*ONLINE\b", re.IGNORECASE)

SAVE_INTERACTIONS = "all"  # all 全部，error 仅失败，off 关闭 NPC 交互截图
if SAVE_INTERACTIONS not in ("all", "error", "off"):
    raise ValueError("SAVE_INTERACTIONS 只能是 all、error 或 off")

TASKS = ("paoshang",)  # 对应 mhxy/task/ 下的模块名

config = {
    "gui_title": "梦幻西游助手",
    "gui": {"type": "qt"},
    "config_folder": str(ROOT / "configs" / "mhxy"),
    "screenshots_folder": str(ROOT / "screenshots"),
    "custom_tabs": [["mhxy.ui.hdmi_preview", "HdmiPreviewTab"]],
    "onetime_tasks": [[f"mhxy.task.{name}", "Task"] for name in TASKS],
    "mcp": {"enabled": False, "artifact_directory": str(ROOT / "logs" / "mcp")},
    "ocr": {"default": {"lib": "onnxocr", "params": {"use_npu": False}}},
    "windows": {
        "title": os.getenv("MHXY_WINDOW_TITLE") or default_window_title,
        "capture_method": ["WGC", "BitBlt"],
        "start_exe": False,
    },
}
