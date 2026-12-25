"""跑商任务：领票、长安比价、驿站过图。"""
import json
import re
from random import randint

from ok.feature.Box import Box
from ok.task.task import BaseTask

from mhxy.config.goods import REFERENCE_PRICES
from mhxy.config.mhxy_config import ROOT
from mhxy.core.tab_map import Walker, locate_tab
from mhxy.core.world_map import WORLD
from mhxy.core.navigator import Navigator, stable, text_at


def compare_prices(first, second):
    return {name: {"长安货商": first[name], "长安商人": second[name],
                   "低价方": "同价" if first[name] == second[name] else
                   ("长安货商" if first[name] < second[name] else "长安商人")}
            for name in first if name in second}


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


class Task(Navigator, BaseTask):
    carrying_ticket = True  # 全程使用禁飞路线，包括领票前。
    receive_only = True
    npc_vision = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "跑商"
        self.description = "从长安帮派主管、帮派车夫或金库白虎堂总管附近开始领票。"
        self.add_first_run_alert("此任务卡使用本机游戏窗口。双机请先用 HDMI 预览，不要从这张卡操作被控机。")
        self.npc_vision = None  # 双机模式使用本地 YOLO。

    def bind_hdmi(self, capture):
        self.npc_vision = capture.bot.vision
        self.receive_only = False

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
        if self._scene("vault") and self._npc(WORLD.points["vault.manager"]["name"]) is not None:
            return WORLD.scene("vault")["name"]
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

    def _scene(self, scene):
        name = WORLD.scene(scene)["name"]
        if self.npc_vision is not None:
            return self.npc_vision.read_scene(self.frame) == name
        pattern = re.compile(rf"^{re.escape(name)}(?:\[[0-9]{{1,3}}[,，][0-9]{{1,3}}\])?$")
        return len(self.ocr(x=18/640, y=25/480, to_x=137/640, to_y=43/480, match=pattern)) == 1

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

    def run(self):
        if not self.receive_only:
            return self.run_paoshang()
        self.next_frame()
        if self._has_ticket():
            return True
        current = self._start_map()
        if current is None:
            raise RuntimeError("请确保长安帮派主管名称可见，或站在帮派车夫、金库白虎堂总管附近")

        self.goto("vault", start=current)
        return self._receive_ticket()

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
        apply, receive = self.interact("vault.manager", self._merchant_menu, "未确认领票选项和商人身份")
        if apply is not None:
            reopened = False

            def confirmed_menu():
                nonlocal reopened
                menu = self._merchant_menu()
                if menu is not None:
                    return menu[1] if menu[0] is None else None
                if self.ocr(match=re.compile("贡献太少|没有权限变更你的职位"),
                            x=60/640, y=232/480, to_x=570/640, to_y=292/480):
                    raise RuntimeError("帮派贡献不足，白虎堂总管无法授予商人职位，请联系帮主")
                if not reopened and self._scene("vault") and not self._dialog("给我些任务"):
                    if self.npc_vision is not None:
                        if any(h["name"].endswith("窗口") for h in self.npc_vision.detect(self.frame)):
                            return None
                        # 申请结果 OCR 期间对话可能已关闭，重新定位后再点。
                        manager = self._target("vault.manager")
                    else:
                        manager = self._npc(WORLD.points["vault.manager"]["name"])
                    if manager is not None:
                        reopened = True
                        self._click_once(manager, "重新打开白虎堂总管对话")
                return None

            receive = self.select(apply, "申请成为商人", confirmed_menu, "未确认成为商人，停止领票，不重复申请")
        if self._has_ticket():
            return True
        self.select(receive, "给我些任务", self._ticket_received, "领票结果未确认。请人工核对银票或商人资格，不重复领取")
        self.log_info("已确认领取白虎任务")
        return True

    def run_paoshang(self):
        self.walker = Walker(self.executor.method, self.executor.interaction)
        self.f9_used = False
        self.next_frame()
        self._dismiss_open_window()
        if not self._has_ticket():
            self.goto("vault.manager")
            self._receive_ticket()
            self._close_receipt()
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
        self.goto("guojing")
        return prices

    def _dismiss_open_window(self):
        panel = locate_tab(self.frame)
        if panel:
            self.walker.close_map(panel)
        else:
            boxes = self.ocr()
            if shop_origin(boxes):
                self._close_shop()
            elif (text_at(boxes, "^长安(货商|商人)$", (80, 200, 215, 231))
                  and text_at(boxes, "^我要交易$", (60, 265, 214, 300))):
                leave = text_at(boxes, "^[路跳]过啦[！!。]?$", (60, 290, 214, 330))
                self._click_once(leave or Box(581, 236, 14, 14, name="关闭对话"), "关闭商人对话")
                self._wait(lambda: not self._unique("我要交易") and self._scene("changan"),
                           "商人对话未关闭")
            else:
                return
        self.next_frame()

    def _close_receipt(self):
        self.next_frame()
        receipt = text_at(self.ocr(), "给你银票", (60, 230, 570, 292))
        if receipt:
            self._click_once(receipt, "关闭领票提示")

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
        # 公告会横穿商品栏。未识别的格子必须确实为空，不能把遮挡当作缺货。
        occupied = {i for i in range(4) if
                    self.frame[dy+74:dy+81, dx+63+51*i:dx+96+51*i].std() > 25}
        if len(items) != len(occupied) or set(items.values()) != occupied:
            return None
        return items if items else None

    def _shop(self, pid):
        name = WORLD.points[pid]["name"]

        def trade():
            boxes = self.ocr()
            if text_at(boxes, f"^{name}$", (80, 200, 215, 231)):
                return text_at(boxes, "^我要交易$", (60, 265, 214, 300))

        stock = self.talk(pid, "我要交易", find=trade, confirm=stable(self._stock))
        return self._quotes(stock)

    def _quotes(self, stock):
        prices = {}
        # 打开交易窗口时已连续确认货架。悬停期间只核对选中框和单价。
        origin = shop_origin(self.ocr())
        if origin is None:
            raise RuntimeError("无法确认货商窗口位置")
        dx, dy = origin
        for item, slot in sorted(stock.items(), key=lambda pair: pair[1]):
            x = dx + 58 + 51*slot + randint(19, 31)
            y = dy + 71 + randint(12, 38)
            self._click_once(Box(x-1, y-1, 2, 2, name=item), item)

            def quote():
                return selected_price(self.frame, self.ocr(), slot)

            self.sleep(.15)
            self.next_frame()
            if quote() is None:
                # 长说明框可能盖住单价，只在当前列移到下一行的空白处。
                capture = self.executor.method
                left, top = capture.origin
                capture.bot.hardware.move_verified(left+x, top+dy+randint(133, 150), tolerance=5)
            prices[item] = self._wait(stable(quote), f"{item}单价未确认", timeout=12)
        self._close_shop(stock)
        return prices

    def _close_shop(self, stock=None):
        origin = shop_origin(self.ocr())
        if origin is None:
            raise RuntimeError("无法确认货商窗口位置")
        dx, dy = origin
        # 货架与行囊间的深色边框，避开两侧物品和下方交易按钮。
        x, y = dx + 320, dy + randint(135, 165)
        if stock is not None:
            # 顺路移到关窗位置，让最后一个图标露出，再核对整排。
            capture = self.executor.method
            left, top = capture.origin
            capture.bot.hardware.move_verified(left+x, top+y, tolerance=4)
            dx, dy = self._wait(lambda: self._stock() == stock and shop_origin(self.ocr()),
                                "商品刷新，丢弃本次报价", timeout=15)
            x, y = x + dx - origin[0], y + dy - origin[1]
        # 取光标尖端上方的边框，避开箭头自身。
        if self.frame[y-16:y-6, x-5:x+5].max() < 80:
            if not self.click(x, y, key="right", name="右键关闭货商"):
                raise RuntimeError("货商窗口右键未执行")
        else:
            self._click_once(Box(dx+576, dy+45, 14, 14, name="关闭货商"), "关闭货商")
        self._wait(lambda: self._scene("长安城") and shop_origin(self.ocr()) is None, "货商窗口未关闭")


class VaultNavigation(Task):
    """仅验证过图，抵达金库后停止。"""

    def run(self):
        self.next_frame()
        start = self._start_map()
        if start is None:
            raise RuntimeError("未识别到达点的 NPC，停止导航")
        self.goto("vault", start=start)
        self._wait(lambda: self._npc(WORLD.points["vault.manager"]["name"]), "未确认到达白虎堂总管附近")
        return True
