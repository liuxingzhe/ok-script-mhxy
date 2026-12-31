"""界面矩形用 x,y,宽,高；比例用左、上、右、下；落点边界含两端。"""
import json
from random import choice, randint

import cv2

from mhxy.config.device import ASSETS
from mhxy.core.checks import check_ratio
from mhxy.core.navigation.world import WORLD, is_merchant
from mhxy.core.recovery import TargetChanged
from mhxy.core.vision.scene import chat_top
from mhxy.core.vision.window import tracker_open
from ok.feature.Box import Box


CLICK = json.loads((ASSETS / "click.json").read_text(encoding="utf-8-sig"))
DIALOG = CLICK["dialog_regions"]  # 对话文字的识别范围，使用游戏画面像素
for key, (x1, y1, x2, y2) in DIALOG.items():
    if not (0 <= x1 < x2 <= 640 and 0 <= y1 < y2 <= 480):
        raise ValueError(f"对话识别区域越界 {key}")


def dialog_roi(key):
    """将对话区域的像素边界换成 OCR 接口所需的比例。"""
    x, y, r, b = DIALOG[key]
    return dict(x=x/640, y=y/480, to_x=r/640, to_y=b/480)


SHOP = CLICK["shop"]  # 商品格与交易按钮相对交易窗口的布局
CLOSE = CLICK["close"]  # 各类窗口允许关闭的位置和按键
GROUND = CLICK["ground"]  # 人物错位时可选的地面区域


for ratio in (CLICK["dialog_ratio"], SHOP["ratio"], GROUND["screen_ratio"]):
    check_ratio(ratio)


def box_bounds(box):
    """计算允许落点的像素边界，右边和下边也可取。"""
    l, t, r, b = getattr(box, "click_ratio", CLICK["dialog_ratio"])
    x, y, w, h = box.x, box.y, box.width, box.height
    return x+round(w*l), y+round(h*t), x+round(w*r)-1, y+round(h*b)-1


def shop_box(dx, dy, key, name, slot=None):
    """从交易窗偏移和格号计算商品或按钮的点击框。"""
    if slot is None:
        x, y, w, h = SHOP[key]
    else:
        x, y = SHOP[key]
        x += SHOP["step"] * (slot % 5)
        y += SHOP["step"] * (slot // 5)
        w, h = SHOP["cell"]
    box = Box(dx+x, dy+y, w, h, name=name)
    box.click_ratio = (0, 0, 1, 1) if key == "buy_input" else SHOP["ratio"]
    return box


def behind_tracker(box):
    x, y = CLICK["tracker"]
    return box.x + box.width > x and box.y + box.height > y


def occluded(frame, box, portal):
    """等待边缘的半圈进入视野，避开聊天框内完全遮住的目标。"""
    if portal and box.x < 10 and box.y > 300 and box.width < 90:
        return True
    if box.x + box.width <= 274 and box.y > 270:
        top = chat_top(frame)
        return top is not None and box.y >= top
    return False


def npc_box(box, point, retry=False, *, frame=None):
    """根据识别框和地点配置计算落点范围，重试时可收紧范围。"""
    if not isinstance(box, Box):
        return box
    key = "portal_click_ratio" if point["type"] == "portal" or box.name == "portal" else "npc_click_ratio"
    portal_center = box.center() if key == "portal_click_ratio" else None
    box.click_ratio = point.get("npc_click_ratio", WORLD.click[key])
    if is_merchant(point):
        if box.width < 10 or box.height < 20:
            raise RuntimeError("商人检测框过小，取消点击")
        l, t, r, b = box_bounds(box)
        w, h = r-l+1, b-t+1
        if retry:
            max_w, max_h = WORLD.click["merchant_retry_size"]
            w, h = min(w, max_w), min(h, max_h)
        x, y = (l+r+1)//2, (t+b+1)//2
        box = Box(x-w//2, y-h//2, w, h, name="商人躯干")
        box.click_ratio = (0, 0, 1, 1)
    if behind_tracker(box) and tracker_open(frame) is not False:
        # 任务追踪保持展开，NPC 和传送圈均只点露出的部分。
        l, t, r, b = box_bounds(box)
        x, y = CLICK["tracker"]
        if r >= x and b >= y:
            if (x-l)*(b-t+1) >= (y-t)*(r-l+1):
                r = x-1
            else:
                b = y-1
            if r-l < 3 or b-t < 3:
                raise TargetChanged("任务追踪栏遮住目标")
            box = Box(l, t, r-l+1, b-t+1, name=box.name)
            box.click_ratio = (0, 0, 1, 1)
    if frame is not None and box.x < 274 and box.y + box.height > 270:
        # 优先保留聊天框右边或上边的可点击部分，不在频道按钮上按下。
        l, t, r, b = box_bounds(box)
        top = chat_top(frame)
        if top is not None and l < 274 and b >= top:
            if (r-273)*(b-t+1) > (top-t)*(r-l+1):
                l = 274
            else:
                b = top-1
        if l < 54:
            b = min(b, 419)
        if r-l < 3 or b-t < 3:
            raise TargetChanged("左下聊天区域遮住目标")
        box = Box(l, t, r-l+1, b-t+1, name=box.name)
        box.click_ratio = (0, 0, 1, 1)
    box.scene_target = True
    box.portal_center = portal_center
    return box


def nearby_ground(frame, box, hits, avoid=None, side=None):
    """在 NPC 脚边两侧采样，避开界面、检测框和纹理复杂的区域。"""
    height, width = frame.shape[:2]
    cx, foot = box.center()[0], box.y + box.height
    radius = max(box.width, box.height // 2)
    low, high = [round(radius*n) for n in GROUND["side"]]
    vertical = round(radius*GROUND["vertical"])
    l, t, r, b = GROUND["screen_ratio"]
    for _ in range(32):
        x = cx + (side or choice((-1, 1))) * randint(low, high)
        y = foot + randint(-vertical, vertical)
        if avoid and abs(x-avoid[0]) < 24 and abs(y-avoid[1]) < 24:
            continue
        if not (width*l < x < width*r and height*t < y < height*b):
            continue
        if any(l-10 <= x <= r+10 and t-10 <= y <= b+20 for l, t, r, b in (h["xyxy"] for h in hits)):
            continue
        patch = cv2.cvtColor(frame[y-9:y+10, x-9:x+10], cv2.COLOR_BGR2GRAY)
        if patch.mean() > 25 and patch.std() < 16:
            return x, y
