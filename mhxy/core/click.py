"""界面矩形用 x,y,宽,高；比例用左、上、右、下；落点边界含两端。"""
import json

from ok.feature.Box import Box
from mhxy.config.device import ASSETS


CLICK = json.loads((ASSETS / "click.json").read_text(encoding="utf-8-sig"))
DIALOG = CLICK["dialog_regions"]
for key, (x1, y1, x2, y2) in DIALOG.items():
    if not (0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480):
        raise ValueError(f"对话识别区域越界 {key}")


def dialog_roi(key):
    x, y, r, b = DIALOG[key]
    return dict(x=x/640, y=y/480, to_x=r/640, to_y=b/480)


SHOP = CLICK["shop"]
CLOSE = CLICK["close"]
GROUND = CLICK["ground"]


def check_ratio(values):
    l, t, r, b = values
    if not (0 <= l < r <= 1 and 0 <= t < b <= 1):
        raise ValueError(f"点击比例无效 {values}")


for ratio in (CLICK["dialog_ratio"], SHOP["ratio"], GROUND["screen_ratio"]):
    check_ratio(ratio)


def box_bounds(box):
    l, t, r, b = getattr(box, "click_ratio", CLICK["dialog_ratio"])
    x, y, w, h = box.x, box.y, box.width, box.height
    return x+round(w*l), y+round(h*t), x+round(w*r)-1, y+round(h*b)-1


def shop_box(dx, dy, key, name, slot=None):
    if slot is None:
        x, y, w, h = SHOP[key]
    else:
        x, y = SHOP[key]
        x += SHOP["step"] * (slot % 5)
        y += SHOP["step"] * (slot // 5)
        w, h = SHOP["cell"]
    box = Box(dx+x, dy+y, w, h, name=name)
    box.click_ratio = SHOP["ratio"]
    return box
