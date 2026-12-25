"""双机单次路线：领票、采集两家报价、驿站过图。"""
import json
import re

from mhxy.config.goods import REFERENCE_PRICES
from mhxy.config.mhxy_config import ROOT
from mhxy.core.tab_map import Walker
from mhxy.core.world_map import WORLD
from mhxy.task.paoshang import Task
from ok.feature.Box import Box


def compare_prices(first, second):
    return {name: {"长安货商": first[name], "长安商人": second[name],
                   "低价方": "同价" if first[name] == second[name] else
                   ("长安货商" if first[name] < second[name] else "长安商人")}
            for name in first if name in second}


def text_at(boxes, pattern, bounds):
    left, top, right, bottom = bounds
    matches = []
    for box in boxes:
        x, y = box.center()
        if left <= x < right and top <= y < bottom and re.search(pattern, box.name):
            matches.append(box)
    return matches[0] if len(matches) == 1 else None


def shop_origin(boxes):
    title = text_at(boxes, "^货商$", (130, 25, 250, 100))
    if not title:
        return None
    x, y = title.center()
    dx, dy = x - 187, y - 52
    if not text_at(boxes, "^单价$", (dx+145, dy+303, dx+193, dy+330)):
        return None
    if not (-20 <= dx <= 20 and -15 <= dy <= 28):
        return None
    return dx, dy


def selected_price(frame, boxes, slot):
    origin = shop_origin(boxes)
    if origin is None:
        return None
    dx, dy = origin
    selected = []
    for index in range(4):
        x = dx + 58 + 51 * index
        border = frame[dy+68:dy+74, x+5:x+46]
        if ((border[:, :, 2] > 240) & (border[:, :, 1] > 155)).sum(axis=1).max() >= 35:
            selected.append(index)
    if selected != [slot]:
        return None
    value = text_at(boxes, r"^[1-9][0-9]{0,5}$", (dx+195, dy+306, dx+306, dy+331))
    return int(value.name) if value else None


def stable(check):
    previous = None

    def confirm():
        nonlocal previous
        value = check()
        matched = value and value == previous
        previous = value
        return value if matched else None

    return confirm


class ChanganRoute(Task):
    def run(self):
        self.walker = Walker(self.executor.method, self.executor.interaction)
        self.f9_used = False
        self.next_frame()
        if not self._scene("长安城"):
            raise RuntimeError("请从长安城开始")
        if not self._has_ticket():
            self._walk_to("changan.guild_manager")
            self._go_to_vault("长安城")
            self._receive_ticket()
            self._return_to_changan()
        first = self._shop("changan.goods_merchant")
        second = self._shop("changan.merchant")
        prices = compare_prices(first, second)
        if not prices:
            raise RuntimeError("两家没有可比商品")
        self.log_info(f"长安比价 {prices}")
        path = ROOT / "logs" / "changan-prices.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps({"长安货商": first, "长安商人": second, "比价": prices},
                                   ensure_ascii=False, indent=2), encoding="utf8")
        self._walk_to("changan.station")
        self._talk_transfer("changan.station")
        return prices

    def _walk_to(self, pid):
        x, y = WORLD.position(pid)
        # 在 NPC 旁边停下，减少角色遮挡。
        self.walker.walk("长安城", x, y - 5)
        self.next_frame()

    def _target(self, pid):
        scene = pid.split(".")[0]
        point = WORLD.points[pid]
        previous = None
        misses = 0

        def detect():
            nonlocal previous, misses
            if not self._scene(scene):
                previous = None
                return None
            box = self._npc(point["yolo_class"])
            if box is None:
                previous = None
                misses += 1
                if misses == 3 and not self.f9_used and point["type"] == "npc":
                    self.f9_used = True
                    self.executor.interaction.press_f9()
                return None
            x, y = box.center()
            last = previous
            previous = (x, y)
            if last and max(abs(last[0]-x), abs(last[1]-y)) <= 4:
                return box
            return None

        return self._wait(detect, f"未稳定识别 {point['name']}", timeout=16)

    def _enter_guild(self, option):
        self._click_once(self._target("changan.guild_manager"), "帮派主管")
        self._click_once(self._wait(lambda: self._dialog(option), "未确认回帮派选项"), option)

    def _enter_vault(self, option):
        self._click_once(self._target("guild.driver"), "帮派车夫")
        self._click_once(self._wait(lambda: self._dialog(option), "未确认金库选项"), option)

    def _talk_transfer(self, pid):
        scene = pid.split(".")[0]
        edge, = [link for link in WORLD.outgoing(scene, True) if link["from"] == pid]
        self._click_once(self._target(pid), WORLD.points[pid]["name"])

        def option():
            boxes = self.ocr()
            if edge.get("prompt"):
                if not text_at(boxes, edge["prompt"], (60, 232, 560, 268)):
                    return None
                if not text_at(boxes, "驿站老板", (80, 200, 215, 230)):
                    return None
            return text_at(boxes, "^" + re.escape(edge["option_text"]) + "$", (62, 270, 310, 390))

        self._click_once(self._wait(option, "未确认传送目的地及选项"), edge["option_text"])
        self._wait(stable(lambda: self._scene(edge["to_map"])), "未确认传送到达", timeout=20)

    def _return_to_changan(self):
        self.next_frame()
        receipt = text_at(self.ocr(), "给你银票", (60, 230, 570, 292))
        if receipt:
            self._click_once(receipt, "关闭领票提示")
        self._talk_transfer("vault.automaton")
        self._click_once(self._target("guild.changan_exit"), "帮派出口")
        self._wait(stable(lambda: self._scene("长安城")), "未返回长安", timeout=25)

    def _stock(self):
        origin = shop_origin(self.ocr())
        if origin is None:
            return None
        dx, dy = origin
        items = {}
        for name in REFERENCE_PRICES["长安城"]:
            point = self.npc_vision.goods_icon(self.frame[dy+69:dy+124, dx+57:dx+263], name)
            if point:
                items[name] = point[0] // 51
        if len(set(items.values())) != len(items):
            return None
        return items if items else None

    def _shop(self, pid):
        self._walk_to(pid)
        name = WORLD.points[pid]["name"]
        self._click_once(self._target(pid), name)

        def trade():
            boxes = self.ocr()
            if text_at(boxes, f"^{name}$", (80, 200, 215, 231)):
                return text_at(boxes, "^我要交易$", (60, 265, 214, 300))

        self._click_once(self._wait(trade, f"未确认{name}对话"), "我要交易")
        stock = self._wait(stable(self._stock), "商品列表不稳定")
        prices = {}
        for item, slot in stock.items():
            if self._stock() != stock:
                raise RuntimeError("商品列表变化，停止比价")
            dx, dy = shop_origin(self.ocr())
            self._click_once(Box(dx+58+51*slot, dy+71, 50, 50, name=item), item)
            # 移出商品区，避免光标和说明框干扰价格识别。
            mouse = self.executor.method.bot.hardware
            left, top = self.executor.method.origin
            mouse.move_verified(left+320, top+297)

            def quote():
                return selected_price(self.frame, self.ocr(), slot)

            prices[item] = self._wait(stable(quote), f"{item}单价未确认", timeout=12)
            if self._stock() != stock:
                raise RuntimeError("商品刷新，丢弃本次报价")
        dx, dy = shop_origin(self.ocr())
        self._click_once(Box(dx+576, dy+45, 14, 14, name="关闭货商"), "关闭货商")
        self._wait(lambda: self._scene("长安城") and shop_origin(self.ocr()) is None, "货商窗口未关闭")
        return prices
