import os
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
default_window_title = re.compile(r"^梦幻西游\s*ONLINE\b", re.IGNORECASE)

config = {
    "gui_title": "梦幻西游助手",
    "gui": {"type": "qt"},
    "config_folder": str(ROOT / "configs" / "mhxy"),
    "screenshots_folder": str(ROOT / "screenshots"),
    "custom_tabs": [["mhxy.mhxy_hdmi_tab", "HdmiTab"]],
    "onetime_tasks": [["mhxy.task.paoshang", "Task"]],
    "mcp": {"enabled": False, "artifact_directory": str(ROOT / "logs" / "mcp")},
    "ocr": {"default": {"lib": "onnxocr", "params": {"use_npu": False}}},
    "windows": {
        "title": os.getenv("MHXY_WINDOW_TITLE") or default_window_title,
        "capture_method": ["WGC", "BitBlt"],
        "start_exe": False,
    },
}
