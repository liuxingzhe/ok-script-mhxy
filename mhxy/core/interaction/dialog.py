"""固定选项先读模板。传送和普通菜单各自限定 OCR 的搜索范围。"""
import re

from mhxy.core.checks import text_at
from mhxy.core.interaction.click import DIALOG, dialog_roi
from mhxy.core.navigation.world import WORLD


def dialog_option(task, text):
    """在对话菜单内定位唯一匹配的选项。"""
    vision = getattr(task, "npc_vision", None)
    if vision is not None:
        option = text if isinstance(text, str) else text.pattern.strip("^$")
        box = vision.dialog_box(task.frame, option)
        if box is not None or option not in task.dialog_ocr:
            return box
    if isinstance(text, str):
        text = re.compile(re.escape(text))
    return task._unique(text, **dialog_roi("menu"))


def transfer_option(task, edge):
    label = edge["option_text"]
    pid = edge["from"]
    if edge["option_match"] == "contains":
        return task._dialog(label) or text_at(task.ocr(**dialog_roi("transfer_contains")), re.escape(label), DIALOG["transfer_contains"])
    boxes = task.ocr(**dialog_roi("transfer"))
    if edge.get("prompt"):
        if not text_at(boxes, edge["prompt"], DIALOG["transfer_prompt"]):
            return None
        if not text_at(boxes, WORLD.points[pid]["name"], DIALOG["title"]):
            return None
    # 短选项末尾的句号可能被 OCR 省略，仍要求完整匹配。
    suffix = r"[.。]?" if edge.get("allow_end_punctuation") else ""
    return text_at(boxes, "^" + re.escape(label) + suffix + "$", DIALOG["transfer_exact"])
