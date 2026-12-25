"""跑商任务：领票、长安比价、驿站过图。"""
import json
import re

from ok.feature.Box import Box
from ok.task.task import BaseTask

from mhxy.config.goods import REFERENCE_PRICES
from mhxy.config.mhxy_config import ROOT
from mhxy.core.tab_map import Walker
from mhxy.core.world_map import WORLD
from mhxy.core.navigator import plan_route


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


class Task(BaseTask):
    receive_only = True
    npc_vision = None
    f9_used = False

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "跑商"
        self.description = "从长安帮派主管、帮派车夫或金库白虎堂总管附近开始领票。"
        self.add_first_run_alert("此任务卡使用本机游戏窗口。双机请先用 HDMI 预览，不要从这张卡操作被控机。")
        self.npc_vision = None  # 双机模式使用本地 YOLO。

    def reset_to_start(self):
        """不盲目关窗或走位；起点由用户准备，再由画面验证。"""
        pass

    def verify_start_state(self):
        return self._has_ticket() or self._start_map() is not None

    def _start_map(self):
        if self._scene("长安城") and self._npc(WORLD.points["changan.guild_manager"]["name"]) is not None:
            return "长安城"
        if self._driver() is not None:
            return "帮派"
        if self._scene("金库") and self._npc(WORLD.points["vault.manager"]["name"]) is not None:
            return "金库"
        return None

    def _driver(self):
        if not self._scene("guild"):
            return None
        point = WORLD.points["guild.driver"]
        # 帮派内唯一的商人框即车夫，名字可能被人物遮挡。
        if getattr(self, "npc_vision", None) is not None:
            return self._npc(point["yolo_class"])
        labels = [point["name"], *point.get("aliases", [])]
        pattern = re.compile(r"^(?:" + "|".join(map(re.escape, labels)) + r")$")
        return self._unique(pattern)

    def _unique(self, text, **roi):
        """只点击唯一识别到的目标。"""
        boxes = self.ocr(match=text, **roi)
        return boxes[0] if len(boxes) == 1 else None

    def _npc(self, text, yolo_class=None):
        """双机模式用唯一 YOLO 框定位；通用类别额外核对 NPC 名字。"""
        vision = getattr(self, "npc_vision", None)
        if vision is None:
            return self._unique(text)
        frame = self.frame
        hits = vision.detect(frame)
        if any(hit["name"] in {"地图窗口", "对话窗口", "输入窗口", "飞行旗窗口"} for hit in hits):
            return None
        matches = [hit for hit in hits if hit["name"] == (yolo_class or text)]
        if len(matches) != 1:
            return None
        hit = matches[0]
        x1, y1, x2, y2 = hit["xyxy"]
        height, width = frame.shape[:2]
        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            return None
        if yolo_class:
            label = self._unique(text)
            if label is None:
                return None
            _, ly = label.center()
            if not (label.x < x2 and x1 < label.x + label.width
                    and y1 - (y2 - y1) <= ly <= y2 + (y2 - y1)):
                return None
        return Box(x1, y1, x2 - x1, y2 - y1, name=hit["name"], confidence=hit["confidence"])

    def _scene(self, scene):
        data = WORLD.scene(scene)
        names = [data["name"], *data["aliases"], *data["ocr_aliases"]]
        pattern = re.compile(r"^(?:" + "|".join(re.escape(name) for name in names) + r")(?:$|[\[(（【\s\d])")
        return bool(self.ocr(x=10/640, y=25/480, to_x=150/640, to_y=43/480, match=pattern))

    def _has_ticket(self):
        return bool(self.ocr(x=.75, y=.10, to_x=.999, to_y=.50,
                             match=re.compile(r"白虎(?:堂)?任务|为帮派赚够")))

    def _ticket_received(self):
        return self._has_ticket() or self._unique(
            re.compile(r"给你银票"), x=.05, y=.45, to_x=.95, to_y=.94
        ) is not None

    def _dialog(self, text):
        vision = getattr(self, "npc_vision", None)
        if vision is not None:
            option = text if isinstance(text, str) else text.pattern.strip("^$")
            return vision.dialog_box(self.frame, option)
        if isinstance(text, str):
            text = re.compile(re.escape(text))
        return self._unique(text, x=.05, y=.45, to_x=.95, to_y=.94)

    def _wait(self, condition, reason, timeout=8):
        result = self.wait_until(condition, time_out=timeout, settle_time=0)
        if not result:
            raise RuntimeError(reason)
        return result

    def _click_once(self, box, label):
        if not self.click_box(box, after_sleep=0):
            raise RuntimeError(f"{label}未执行，停止以免重复提交")

    def run(self):
        if not self.receive_only:
            return self.run_paoshang()
        self.next_frame()
        if self._has_ticket():
            return True
        current = self._start_map()
        if current is None:
            raise RuntimeError("请确保长安帮派主管名称可见，或站在帮派车夫、金库白虎堂总管附近")

        self._go_to_vault(current)
        return self._receive_ticket()

    def _go_to_vault(self, current):
        for target, edge in plan_route(current, "金库"):
            if edge["from"] == "changan.guild_manager":
                self._enter_guild(edge["option_text"])
            elif edge["from"] == "guild.driver":
                self._enter_vault(edge["option_text"])
            else:
                raise RuntimeError(f"未支持的领票路段：{current} → {target}")
            self._wait(lambda: self._scene(target), f"未确认进入{target}")


    def _enter_guild(self, option):
        if self.npc_vision is not None:
            manager = self._target("changan.guild_manager")
        else:
            manager = self._npc(WORLD.points["changan.guild_manager"]["name"])
        if manager is None:
            raise RuntimeError("帮派主管识别不唯一")
        self._click_once(manager, "帮派主管")
        self._click_once(self._wait(lambda: self._dialog(option), "未确认回帮派选项"), option)

    def _enter_vault(self, option):
        if self.npc_vision is not None:
            driver = self._target("guild.driver")
        else:
            driver = self._wait(self._driver, "未唯一识别帮派车夫")
        self._click_once(driver, "帮派车夫")
        self._click_once(self._wait(lambda: self._dialog(option), "未确认金库选项"), option)

    def _merchant_menu(self):
        # 两种身份都有领票选项，必须同时核对商人身份。
        receive = self._dialog("给我些任务")
        if receive is None:
            return None
        apply = self._dialog(re.compile(r"^申请成为商人$"))
        merchant = self._dialog("我暂时不想做商人")
        if (apply is None) == (merchant is None):
            return None
        return apply, receive

    def _receive_ticket(self):
        self._click_once(self._wait(lambda: self._npc(WORLD.points["vault.manager"]["name"]), "未唯一识别白虎堂总管"),
                         "白虎堂总管")
        apply, receive = self._wait(self._merchant_menu, "未确认领票选项和商人身份")
        if apply is not None:
            self._click_once(apply, "申请成为商人")
            reopened = False

            def confirmed_menu():
                nonlocal reopened
                menu = self._merchant_menu()
                if menu is not None:
                    return menu[1] if menu[0] is None else None
                if not reopened and self._scene("金库") and not self._dialog("给我些任务"):
                    manager = self._npc(WORLD.points["vault.manager"]["name"])
                    if manager is not None:
                        reopened = True
                        self._click_once(manager, "重新打开白虎堂总管对话")
                return None

            receive = self._wait(confirmed_menu, "未确认成为商人，停止领票，不重复申请")
        if self._has_ticket():
            return True
        self._click_once(receive, "给我些任务")
        self._wait(self._ticket_received,
                   "领票结果未确认。请人工核对银票或商人资格，不重复领取")
        self.log_info("已确认领取白虎任务")
        return True


    def run_paoshang(self):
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


class VaultNavigation(Task):
    """仅验证过图，抵达金库后停止。"""

    def run(self):
        self.next_frame()
        start = self._start_map()
        if start is None:
            raise RuntimeError("未识别到达点的 NPC，停止导航")
        self._go_to_vault(start)
        self._wait(lambda: self._npc(WORLD.points["vault.manager"]["name"]), "未确认到达白虎堂总管附近")
        return True
