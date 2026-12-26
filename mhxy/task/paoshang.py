"""跑商任务：领票、长安比价、驿站过图。"""
import json
import re
from random import choice
from uuid import uuid4
from time import time

from ok.feature.Box import Box
from ok.task.task import BaseTask

from mhxy.config.goods import CAPACITY, REFERENCE_PRICES, SECOND_REFRESH, can_buy
from mhxy.core.records import append_record, local_time, period, price_book
from mhxy.core.trade import best_sale, market_cycle, phase
from mhxy.config.mhxy_config import ROOT
from mhxy.core.tab_map import Walker, locate_tab
from mhxy.core.window_close import close_areas, close_window
from mhxy.core.world_map import WORLD
from mhxy.core.navigator import Navigator, plan_route
from mhxy.core.checks import stable, text_at
from mhxy.core.shop_digits import amount, stock_count
from mhxy.core.diagnostics import save_timeout


def compare_prices(first, second, left="长安货商", right="长安商人"):
    return {name: {left: first[name], right: second[name],
                   "低价方": "同价" if first[name] == second[name] else
                   (left if first[name] < second[name] else right)}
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


def shop_numbers(boxes, stock, frame=None, vision=None):
    origin = shop_origin(boxes)
    if origin is None:
        return None
    dx, dy = origin

    def number(x, y, width, height):
        box = text_at(boxes, r"^[0-9]{1,7}$", (dx+x, dy+y, dx+x+width, dy+y+height))
        if frame is None:
            return int(box.name) if box else None
        crop = frame[dy+y:dy+y+height, dx+x:dx+x+width]
        value = stock_count(crop) if width == 37 else amount(crop)
        if value is not None:
            return value if not box or value == int(box.name) else None
        if box:
            return int(box.name)
        result = vision.reader(crop, use_det=False, use_cls=False)
        if (result.txts and len(result.txts) == 1 and result.scores[0] >= .95
                and re.fullmatch(r"[0-9]{1,7}", result.txts[0])):
            return int(result.txts[0])

    cash = number(195, 390, 112, 24)
    if cash is None or cash != number(465, 390, 113, 24):
        return None
    counts = {item: number(58+51*slot, 69, 37, 21) for item, slot in stock.items()}
    return cash, {item: n for item, n in counts.items() if n is not None and n <= 180}


def cargo_slots(frame, boxes, vision):
    dx, dy = shop_origin(boxes)
    bag = frame[dy+69:dy+274, dx+327:dx+583]
    cargo = {}
    for items in REFERENCE_PRICES.values():
        for item in items:
            point = vision.goods_icon(bag, item)
            if not point:
                continue
            col, row = point[0]//51, point[1]//51
            x, y = dx+329+51*col, dy+70+51*row
            count = text_at(boxes, r"^[1-9][0-9]?$", (x, y, x+28, y+20))
            if count and int(count.name) <= CAPACITY:
                cargo[item] = (row*5+col, int(count.name))
    return cargo


def leave_diyu(cash, cargo, quotes=()):
    local = REFERENCE_PRICES["地府"]
    if not local.keys() & cargo.keys():
        return False
    if sum(n for _, n in cargo.values()) >= CAPACITY:
        return True
    # 两家本轮价格齐全时用实际最低价，否则沿用低余额估算。
    prices = [min(shop.values()) for shop in quotes if shop]
    return cash < min(prices) if len(prices) == 2 else cash * 2 < min(local.values())


def price_covered(frame, dx, dy):
    # 商品说明会使单价栏的浅色底变暗。
    return (frame[dy+312:dy+324, dx+202:dx+295] > 130).mean() < .6


def selected_price(frame, boxes, slot, *, selling=False, origin=None):
    origin = origin or shop_origin(boxes)
    if origin is None:
        return None
    dx, dy = origin
    selected = []
    if selling:
        dx += 271
    for index in range(20 if selling else 4):
        x = dx + 58 + 51 * (index % 5)
        y = dy + 68 + 51 * (index // 5)
        border = frame[y:y+7, x+5:x+46]
        if selling:
            # 上一格的下边框也在搜索范围内，须同时确认左边框。
            side = frame[y+9:y+48, x-4:x+6]
            if ((side[:, :, 2] > 240) & (side[:, :, 1] > 155)).sum(axis=0).max() < 32:
                continue
        # 选中框为金色，光标悬停的白框不算选中。
        gold = (border[:, :, 2] > 230) & (border[:, :, 1] > 155) & (border[:, :, 0] < 190)
        if gold.sum(axis=1).max() >= 35:
            selected.append(index)
    if selected != [slot]:
        return None
    value = text_at(boxes, r"^[1-9][0-9]{0,5}$", (dx+195, dy+306, dx+306, dy+331))
    price = amount(frame[dy+306:dy+331, dx+195:dx+306])
    if price is not None:
        return price if 0 < price < 1000000 and (not value or price == int(value.name)) else None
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
        if not self.receive_only:  # 保留双机续跑的持票调试设置
            return True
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
        self.ticket_id = uuid4().hex
        append_record(ROOT / "mhxy/logs/trades", time(), 票号=self.ticket_id, 操作="领票", 地图="金库")
        self.log_info("已确认领取白虎任务")
        return True

    def _escape_battle(self):
        self.executor.interaction.escape_battle()
        self.log_info("已提交逃跑，等待白虎任务重新出现")
        self._wait(stable(lambda: not self.npc_vision.blocked(self.frame) and self._has_ticket()),
                   "逃跑后未确认恢复白虎任务，停止重复操作", timeout=60)

    def _transfer(self, edge, destination):
        if edge["from"] == "aolai.huaguo_exit":
            self._sample_market("aolai.merchant")
        for attempt in range(3):
            try:
                return Navigator._transfer(self, edge, destination)
            except RuntimeError:
                if edge["action"] != "walk_exit" or attempt == 2 or self.npc_vision is None:
                    raise
                self.next_frame()
                if not self.npc_vision.is_battle_scene(self.frame):
                    raise
                self._escape_battle()
                if self._scene(destination):
                    return
                if not self._scene(edge["from"].split(".")[0]):
                    raise RuntimeError("逃跑后所在地图不符")

    def run_paoshang(self):
        self.walker = Walker(self.executor.method, self.executor.interaction)
        self.f9_used = False
        self.next_frame()
        if self.npc_vision.is_battle_scene(self.frame) is True:
            self._escape_battle()
            self.next_frame()
        self.ticket_id = None
        leave = self._dismiss_open_window() is True
        scene = self.npc_vision.read_scene(self.frame)
        north = plan_route("地府", "北俱", carrying_ticket=True, allowed=Navigator.routes)
        if leave:
            return self._depart_north()
        if scene in ("大唐国境", "傲来国", "花果山", "北俱芦洲"):
            latest = max((ROOT / "mhxy/logs/trades").glob("*.jsonl"), default=None)
            if latest:
                rows = latest.read_text(encoding="utf8").splitlines()
                last = json.loads(rows[-1]) if rows else {}
                if scene == "大唐国境":
                    leave = last.get("操作") == "前往北俱"
                elif last.get("操作") == "买入" and last.get("商人ID", "").startswith("aolai."):
                    if last["银票"] < min(REFERENCE_PRICES["傲来国"].values()) // 2:
                        self.log_info("傲来已补货，下一站长寿村")
                        return
                    return self._market("aolai", "长寿村")
                elif last.get("操作") == "卖出" and last.get("商人ID", "").startswith("beiju.") and last.get("清仓"):
                    return self._restock()
        if leave or any(scene == name for name, _ in north[1:]):
            if scene != "北俱芦洲":
                self.goto("北俱芦洲")
            return self._sell_north()
        if scene in ("大唐国境", "地府"):
            if not self._has_ticket():
                raise RuntimeError("未确认白虎任务，停止续走")
        else:
            if not self._has_ticket():
                self.goto("vault.manager")
                self._receive_ticket()
                self._close_receipt()
            self._market("changan", "地府")
        return self._market("diyu", "北俱芦洲")

    def _market(self, key, destination):
        scene = WORLD.scene(key)["name"]
        a, b = (key + "." + role for role in WORLD.scene(key)["market_order"])
        first_name, second_name = WORLD.points[a]["name"], WORLD.points[b]["name"]
        start = time()
        logs = ROOT / "mhxy/logs"
        history = logs / "prices"
        book = price_book(history, start, SECOND_REFRESH)

        direct = key == "aolai" and can_buy(scene, "盐", book.get(a, {}).get("买价", {}).get("盐"))
        pid = b if a in book and b not in book and not direct else a
        if pid == b:
            self.log_info(f"本轮{first_name}已采集，直接从{second_name}继续")
        for attempt in range(2):
            observed = {}
            active = None
            for shop in (pid, b if pid == a else a):
                previous = book.get(shop)
                if observed and previous and (shop == a or cargo.keys() - REFERENCE_PRICES[scene].keys() <= previous["卖价"].keys()):
                    observed[shop] = (previous["买价"], previous["库存"],
                                      {k: v for k, v in previous["卖价"].items() if k in cargo}, previous["记录时间"])
                    self.log_info(f"复用本轮{WORLD.points[shop]['name']}报价，库存为上次观测值")
                    break
                if active:
                    self._close_shop(slots)
                buy, balance, stock, current, sell, slots = self._shop(shop, previous)
                other = book.get(b if shop == a else a, {}).get("买价")
                if key == "diyu" and leave_diyu(balance, current, (buy, other)):
                    self._close_shop(slots)
                    self._depart_north()
                    return {}
                active = shop
                now = time()
                if (market_cycle(start) != market_cycle(now)
                        or (current and phase(start, now-start, SECOND_REFRESH) == "跨二刷")):
                    self._close_shop()
                    if attempt:
                        raise RuntimeError("重采再次跨刷新，丢弃两家报价")
                    self.log_info(f"比价跨刷新，从{WORLD.points[shop]['name']}重新采集")
                    start, pid = now, shop
                    book = price_book(history, start, SECOND_REFRESH)
                    break
                previous = previous or {}
                append_record(history, now, 大刷=period(now), 二刷设置=SECOND_REFRESH,
                              阶段=phase(now, 0, SECOND_REFRESH), 地图=scene, 商人ID=shop,
                              商人=WORLD.points[shop]["name"], 库存=stock,
                              买价={} if previous.get("买价", {}) == buy else buy,
                              卖价={k: v for k, v in sell.items() if k not in previous.get("卖价", {})})
                cash, cargo = balance, current
                observed[shop] = buy, stock, sell, local_time(now)
                if key == "aolai" and len(observed) == 1:
                    price = buy.get("盐")
                    if "盐" not in cargo and can_buy(scene, "盐", price) and price <= cash:
                        live = self._quote("盐", slots["盐"])
                        if can_buy(scene, "盐", live) and live <= cash:
                            self._buy_max(shop, "盐", slots, cash, live, now)
                            cash, _, cargo = self._shop_state(shop, slots)
                    if cash < min(REFERENCE_PRICES[scene].values()) // 2 or sum(n for _, n in cargo.values()) >= CAPACITY:
                        self._close_shop()
                        return {}
            if len(observed) == 2:
                break
        first, left, sale1, left_time = observed[a]
        second, right, sale2, right_time = observed[b]
        quotes = {first_name: first, second_name: second}
        inventory = {first_name: left, second_name: right}
        resale = {first_name: sale1, second_name: sale2}
        sales = {}
        for item, (_, quantity) in cargo.items():
            offer = best_sale(resale, item, quantity)
            if offer and item in sale1 and item in sale2:
                sales[item] = {"商人": offer.merchant, "单价": offer.price,
                               "数量": quantity, "金额": offer.total}
        prices = compare_prices(first, second, first_name, second_name)
        recorded = local_time(now)
        append_record(logs / "trades", now, 票号=self.ticket_id, 操作="核对", 地图=scene,
                      银票=cash, 持货={item: n for item, (_, n) in cargo.items()})
        self.log_info(f"{scene}比价 {prices}，行囊高价方 {sales}，当前银票 {cash}")
        before = cash
        cash = self._purchase(scene, observed, cash, cargo, now, active, slots)
        path = history / f"{key}-prices.json"
        path.write_text(json.dumps({**quotes, "比价": prices, "库存": inventory, "银票": cash,
                                    "报价时间": recorded, first_name+"库存时间": left_time, second_name+"库存时间": right_time,
                                    "卖价": resale, "行囊高价方": sales, "下一站": destination},
                                   ensure_ascii=False, indent=2), encoding="utf8")
        if key == "diyu" and (cargo.keys() & REFERENCE_PRICES[scene].keys() or cash < before):
            self._depart_north()
        return prices

    def _purchase(self, scene, observed, cash, cargo, quoted_at, active=None, slots=None):
        # 同一货架每件商品只尝试一次，数量由游戏的最大数量按钮决定。
        fallback = scene == "地府" and not (cargo.keys() & REFERENCE_PRICES["长安城"].keys())
        # 优先选相对本地基准价折扣最大的商品，同折扣优先单价低、当前店。
        offers = [(price, pid, item) for pid, (buy, _, _, _) in observed.items()
                  for item, price in buy.items() if can_buy(scene, item, price, fallback=fallback)
                  and not (scene == "傲来国" and (item in cargo or (item != "盐" and len(observed) < 2)))]
        base = REFERENCE_PRICES[scene]
        offers.sort(key=lambda row: (row[2] != "盐", row[0] / base[row[2]], row[0], row[1] != active))
        for price, pid, item in offers:
            if price > cash:
                continue
            if market_cycle(time()) != market_cycle(quoted_at):
                self.log_info("货架已刷新，停止使用上一轮报价")
                break
            if active != pid:
                if active:
                    self._close_shop()
                slots = self._open_shop(pid)
                active = pid
            cash = self._balance(pid)
            if item not in slots or cash < price:
                continue
            live = self._quote(item, slots[item])
            if live > price:
                self.log_info(f"{item}报价 {price}，现价 {live}，跳过涨价商品")
                continue
            self.log_info(f"{pid}直接买入{item}，现价 {live}")
            balance = self._buy_max(pid, item, slots, cash, live, quoted_at)
            if balance is not None:
                cash = balance
        if active:
            self._close_shop()
        return cash

    def _buy_max(self, pid, item, slots, cash, price, quoted_at):
        origin = shop_origin(self.ocr())
        if origin is None:
            return None
        dx, dy = origin
        self._click_once(Box(dx+74, dy+340, 62, 12, name="最大数量"), "最大数量")
        self.sleep(.2)  # 避开点击前残留的默认数量 1

        def order():
            boxes = self.ocr()
            if (shop_origin(boxes) != origin or selected_price(self.frame, boxes, slots[item]) != price
                    or (self._stock(boxes) or {}).get(item) != slots[item]):
                return None
            return amount(self.frame[dy+390:dy+414, dx+195:dx+307]) == cash

        if not self.wait_until(stable(order), time_out=3, settle_time=0) or market_cycle(time()) != market_cycle(quoted_at):
            self.log_info(f"{item}报价或银票已变化，跳过")
            return None
        self._click_once(Box(dx+101, dy+396, 37, 12, name="确定买入"), "确定买入")
        balance = self._balance(pid, before=cash)
        append_record(ROOT / "mhxy/logs/trades", time(), 票号=self.ticket_id, 操作="买入",
                      商人ID=pid, 商品=item, 单价=price, 银票=balance)
        self.log_info(f"{item}按最大数量买入，最新银票 {balance}")
        return balance

    def _sample_market(self, pid):
        history = ROOT / "mhxy/logs/prices"
        start = time()
        cached = price_book(history, start, SECOND_REFRESH).get(pid)
        if cached:
            return
        buy, cash, stock, _, sell, slots = self._shop(pid)
        now = time()
        scene = WORLD.scene(pid.split(".")[0])["name"]
        if market_cycle(start) != market_cycle(now) or phase(start, now-start, SECOND_REFRESH) == "跨二刷":
            self._close_shop()
            raise RuntimeError("询价跨刷新，停止使用旧报价")
        append_record(history, now, 大刷=period(now), 二刷设置=SECOND_REFRESH,
                      阶段=phase(now, 0, SECOND_REFRESH), 地图=scene,
                      商人ID=pid, 商人=WORLD.points[pid]["name"], 库存=stock, 买价=buy, 卖价=sell)
        self.log_info(f"{pid} 买价 {buy}，行囊卖价 {sell}，银票 {cash}")
        self._close_shop(slots)

    def _depart_north(self):
        append_record(ROOT / "mhxy/logs/trades", time(), 票号=self.ticket_id, 操作="前往北俱")
        self.goto("北俱芦洲")
        return self._sell_north()

    def _sell_north(self, opened=None):
        """北俱只询问地府货的行囊卖价，不点当地货架。"""
        offers = {}
        active = None
        history = ROOT / "mhxy/logs/prices"
        book = price_book(history, time(), SECOND_REFRESH)
        for pid in sorted(("beiju.goods_merchant", "beiju.merchant"), key=lambda p: (p != opened, p in book)):
            cached = book.get(pid, {}).get("卖价", {})
            if active and items <= cached.keys():
                offers[pid] = cached
                break
            if active:
                self._close_shop()
            stock = self._stock() if pid == opened else self._open_shop(pid)
            active = pid
            cash, _, cargo = self._shop_state(pid, stock)
            items = cargo.keys() & REFERENCE_PRICES["地府"].keys()
            if not items:
                self._close_shop()
                self.log_info("北俱行囊未确认地府货物，停止交易")
                return
            offers[pid] = {item: self._quote(item, cargo[item][0], selling=True) for item in sorted(items)}
            now = time()
            append_record(history, now, 大刷=period(now), 二刷设置=SECOND_REFRESH,
                          阶段=phase(now, 0, SECOND_REFRESH), 地图="北俱芦洲", 商人ID=pid,
                          商人=WORLD.points[pid]["name"], 库存={}, 买价={}, 卖价=offers[pid])
        for item in sorted(items):
            if not all(item in prices for prices in offers.values()):
                raise RuntimeError(f"{item}两家报价不完整，停止卖出")
            offer = best_sale(offers, item, cargo[item][1])
            if active != offer.merchant:
                self._close_shop()
                active = offer.merchant
                stock = self._open_shop(active)
            cash, _, current = self._shop_state(active, stock)
            if item not in current or current[item][1] != offer.quantity:
                raise RuntimeError(f"{item}数量已变化，停止卖出")
            slot = current[item][0]
            live = self._quote(item, slot, selling=True)
            if live < offer.price:
                raise RuntimeError(f"{item}卖价下降，停止卖出")
            offer = best_sale({active: {item: live}}, item, offer.quantity)
            self._sell_max(active, item, slot, cash, offer, cleared=len(current) == 1)
        self._close_shop()
        self._restock()

    def _restock(self):
        pid = "aolai.merchant"
        book = price_book(ROOT / "mhxy/logs/prices", time(), SECOND_REFRESH)
        prices = book.get(pid, {}).get("买价", {})
        other = book.get("aolai.goods_merchant", {}).get("买价", {})
        if prices and other and not any(can_buy("傲来国", item, price)
                                        for shop in (prices, other) for item, price in shop.items()):
            self.log_info("傲来本轮均超限，建议直接前往长寿村")
            return
        return self._market("aolai", "长寿村")

    def _sell_max(self, pid, item, slot, cash, offer, *, cleared=False):
        origin = shop_origin(self.ocr())
        if origin is None:
            raise RuntimeError("未确认卖出窗口")
        dx, dy = origin
        self._click_once(Box(dx+345, dy+340, 62, 12, name="最大数量"), "最大数量")

        def order():
            boxes = self.ocr()
            return (shop_origin(boxes) == origin
                    and selected_price(self.frame, boxes, slot, selling=True) == offer.price
                    and amount(self.frame[dy+334:dy+359, dx+465:dx+578]) == offer.quantity
                    and amount(self.frame[dy+362:dy+387, dx+465:dx+578]) == offer.total
                    and amount(self.frame[dy+390:dy+414, dx+465:dx+578]) == cash)

        self._wait(stable(order), f"{item}卖出数量、总额或银票未确认", timeout=6)
        self._click_once(Box(dx+372, dy+396, 37, 12, name="确定卖出"), "确定卖出")
        balance = self._balance(pid, before=cash, expected=cash+offer.total)
        append_record(ROOT / "mhxy/logs/trades", time(), 票号=self.ticket_id, 操作="卖出",
                      商人ID=pid, 商品=item, 单价=offer.price, 数量=offer.quantity, 银票=balance, 清仓=cleared)

    def _balance(self, pid, before=None, *, expected=None):
        dismissed = False

        def read():
            nonlocal dismissed
            boxes = self.ocr()
            if before is not None:
                self._check_merchant_notice(boxes)
                receipt = text_at(boxes, r"卖出|出售|买入了|买到了|购买了|买下了|购得|购买成功|交易成功|你花费了", (55, 130, 585, 355))
                dialogs = [h for h in self.npc_vision.detect(self.frame) if h["name"] == "对话窗口"]
                if receipt or dialogs:
                    if not dismissed and len(dialogs) <= 1:
                        if not receipt:
                            # 仅点击对话正文上部，避开交易窗口下方的确认按钮。
                            l, t, r, b = dialogs[0]["xyxy"]
                            receipt = Box((l+r)//2-10, t+(b-t)//4, 20, 8, name="交易提示")
                        self._click_once(receipt, "关闭卖出提示" if expected else "关闭买入提示")
                        dismissed = True
                    return None
            values = shop_numbers(boxes, {}, self.frame, self.npc_vision)
            if values and (values[0] == expected if expected is not None else before is None or values[0] < before):
                return (values[0],)  # 余额为零也是有效结果

        return self._wait(stable(read), f"{WORLD.points[pid]['name']}银票未确认", timeout=8)[0]

    def _dismiss_open_window(self):
        panel = locate_tab(self.frame)
        if panel:
            self.walker.close_map(panel)
        else:
            boxes = self.ocr()
            self._check_merchant_notice(boxes)
            if shop_origin(boxes):
                if self._scene("地府"):
                    cash, _, cargo = self._shop_state("diyu.merchant", {})
                    if leave_diyu(cash, cargo):
                        self._close_shop()
                        return True
                self._close_shop()
            elif (text_at(boxes, r"^(长安|地府|北俱)(货商|商人)$", (80, 200, 215, 231))
                  and text_at(boxes, "^我要交易$", (60, 265, 214, 300))):
                leave = self._dialog("路过啦") or text_at(boxes, "^[路跳]过啦[！!。]?$", (60, 290, 214, 330))
                self._click_once(leave or Box(581, 236, 14, 14, name="关闭对话"), "关闭商人对话")
                self._wait(lambda: not self._unique("我要交易") and self.npc_vision.read_scene(self.frame) in REFERENCE_PRICES,
                           "商人对话未关闭")
            else:
                return
        self.next_frame()

    def _close_receipt(self):
        self.next_frame()
        receipt = text_at(self.ocr(), "给你银票", (60, 230, 570, 292))
        if receipt:
            self._click_once(receipt, "关闭领票提示")

    def _check_merchant_notice(self, boxes):
        notice = text_at(boxes, r"没有业务往来|不再是商人|商人(?:资格|身份).{0,6}取消|不是本帮商人",
                         (60, 230, 570, 300))
        if notice:
            reason = f"商人拒绝交易「{notice.name}」，可能因长时间未交易失去商人资格，已停止跑商"
            save_timeout(self.frame, reason, self.npc_vision)
            raise RuntimeError(reason)

    def _stock(self, boxes=None):
        if boxes is None:
            boxes = self.ocr()
        self._check_merchant_notice(boxes)
        origin = shop_origin(boxes)
        if origin is None:
            return None
        dx, dy = origin
        items = {}
        for name in REFERENCE_PRICES.get(self.npc_vision.read_scene(self.frame), {}):
            point = self.npc_vision.goods_icon(self.frame[dy+69:dy+124, dx+57:dx+263], name)
            if point:
                items[name] = point[0] // 51
        # 公告会横穿商品栏。未识别的格子必须确实为空，不能把遮挡当作缺货。
        occupied = {i for i in range(4) if
                    self.frame[dy+74:dy+81, dx+63+51*i:dx+96+51*i].std() > 25}
        if len(items) != len(occupied) or set(items.values()) != occupied:
            return None
        return items if items else None

    def _open_shop(self, pid):
        name = WORLD.points[pid]["name"]

        def trade():
            boxes = self.ocr()
            self._check_merchant_notice(boxes)
            if text_at(boxes, f"^{name}$", (80, 200, 215, 231)):
                return self._dialog("我要交易") or text_at(boxes, "^我要交易$", (60, 265, 214, 300))

        return self.talk(pid, "我要交易", find=trade, confirm=stable(self._stock))

    def _shop_state(self, pid, stock):
        name = WORLD.points[pid]["name"]
        def numbers():
            boxes = self.ocr()
            values = shop_numbers(boxes, {}, self.frame, self.npc_vision)
            if values:
                return values[0], {}, cargo_slots(self.frame, boxes, self.npc_vision)

        return self._wait(stable(numbers), f"{name}银票或行囊未连续确认", timeout=12)

    def _shop(self, pid, cached=None):
        stock = self._open_shop(pid)
        cash, counts, cargo = self._shop_state(pid, stock)
        scene = WORLD.scene(pid.split(".")[0])["name"]
        if scene == "地府" and leave_diyu(cash, cargo):
            return {}, cash, counts, cargo, {}, stock
        resale = {}
        for item, (slot, _) in sorted(cargo.items(), key=lambda pair: pair[1]):
            if item in REFERENCE_PRICES[scene]:
                continue
            if cached and item in cached["卖价"]:
                resale[item] = cached["卖价"][item]
                continue
            resale[item] = self._quote(item, slot, selling=True)
        if cached and cached["买价"].keys() == stock.keys():
            prices = cached["买价"]
        else:
            prices = self._quotes(stock)
        return prices, cash, counts, cargo, resale, stock

    def _quote(self, item, slot, *, selling=False, origin=None):
        origin = origin or shop_origin(self.ocr())
        if origin is None:
            raise RuntimeError("无法确认货商窗口位置")
        dx, dy = origin
        x = dx + (334 if selling else 63) + 51*(slot % 5)
        y = dy + (75 if selling else 76) + 51*(slot // 5)
        self._click_once(Box(x, y, 41, 41, name=item), item)
        if selling and hasattr(self.executor.method, "bot"):
            self.executor.method.bot.hardware.clear_tooltip(x+20, dy+289)
        obscured = misses = 0

        def quote():
            nonlocal obscured, misses
            if self.frame is None:
                return None
            # 先核对选中框并匹配单价数字。仅连续漏读时调用全窗口 OCR。
            price = selected_price(self.frame, (), slot, selling=selling, origin=origin)
            if not price:
                misses += 1
                if misses >= 3:
                    price = selected_price(self.frame, self.ocr(), slot, selling=selling)
            if obscured >= 2:
                return price
            if price or not price_covered(self.frame, dx + (271 if selling else 0), dy):
                obscured = 0
                return price
            obscured += 1
            if obscured == 2:
                # 货架下行为空，行囊则移至格子下沿外的文字带。
                capture = self.executor.method
                left, top = capture.origin
                capture.bot.hardware.move_verified(left+x+20, top+dy+(289 if selling else 145), tolerance=3)

        label = "行囊卖价" if selling else "单价"
        return self._wait(stable(quote), f"{item}{label}未确认", timeout=10 if selling else 12)

    def _quotes(self, stock):
        origin = shop_origin(self.ocr())
        if origin is None:
            raise RuntimeError("无法确认货商窗口位置")
        prices = {}
        for item, slot in sorted(stock.items(), key=lambda pair: pair[1]):
            price = self._quote(item, slot, origin=origin)
            # 超出攻略正常波动范围时，先移开提示框，在当前店重新读数字。
            base = next(goods[item] for goods in REFERENCE_PRICES.values() if item in goods)
            if price * 4 < base * 3:
                capture = self.executor.method
                left, top = capture.origin
                capture.bot.hardware.move_verified(left+origin[0]+84+51*slot, top+origin[1]+145, tolerance=3)
                price = self._wait(stable(lambda: selected_price(self.frame, (), slot, origin=origin)),
                                   f"{item}低价未确认", timeout=3)
            prices[item] = price
        return prices

    def _close_shop(self, stock=None):
        origin = shop_origin(self.ocr())
        if origin is None:
            raise RuntimeError("无法确认货商窗口位置")
        dx, dy = origin
        areas = close_areas(dx+583, dy+52, (dx+248, dx+391), dy+425)
        if len(areas) == 3 and choice((True, False)):
            areas[0], areas[1] = areas[1], areas[0]

        def same_shop():
            pos = shop_origin(self.ocr())
            return pos and abs(pos[0]-dx) <= 3 and abs(pos[1]-dy) <= 3

        def attempt(x, y, key, retry):
            if retry:
                self.next_frame()
                if not same_shop():
                    raise RuntimeError("关窗期间货商窗口已变化")
            if stock is not None:
                capture = self.executor.method
                left, top = capture.origin
                capture.bot.hardware.move_verified(left+x, top+y, tolerance=4, randomize=True)
                self._wait(lambda: self._stock() == stock and same_shop(),
                           "商品刷新或窗口变化，丢弃本次报价", timeout=15)
            if not self.click(x, y, key=key, name="关闭货商"):
                raise RuntimeError("货商窗口关闭点击未执行")

        close_window(areas, attempt)
        self._wait(lambda: self.npc_vision.read_scene(self.frame) in REFERENCE_PRICES and shop_origin(self.ocr()) is None, "货商窗口未关闭")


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

