"""HDMI 跑商主流程、本机领票和金库导航调试。"""
import re
from uuid import uuid4
from time import time

import cv2
import numpy as np

from mhxy.core.ui_windows import shop_anchor

from ok.feature.Box import Box
from ok.task.task import BaseTask

from mhxy.config.goods import CAPACITY, REFERENCE_PRICES, SECOND_REFRESH, TICKET_GOAL, can_buy
from mhxy.core.records import (
    append_record, data_folder, latest_trade, local_time, period, price_book,
    resume_trade, save_comparison, save_price, save_trade, shelf_prices,
)
from mhxy.core.trade import best_sale, market_cycle, phase
from mhxy.config.mhxy_config import ROOT
from mhxy.core.tab_map import Walker, locate_tab
from mhxy.core.click import CLICK, CLOSE, DIALOG, dialog_roi, shop_box
from mhxy.core.window_close import close_areas, close_window
from mhxy.core.world_map import WORLD, is_merchant
from mhxy.core.navigator import Navigator
from mhxy.core.checks import stable, text_at
from mhxy.core.shop_digits import amount, stock_count
from mhxy.core.diagnostics import save_timeout


VAULT = WORLD.interactions["vault.manager"]
MERCHANTS = {p["name"]: pid for pid, p in WORLD.points.items() if is_merchant(p)}
MERCHANT_TITLE = re.compile("^(?:" + "|".join(map(re.escape, MERCHANTS)) + ")$")


def merchant_option(boxes, pid=None, button=None):
    """只接受唯一商人标题和对应的交易选项，恢复时也按配置核对身份。"""
    title = text_at(boxes, MERCHANT_TITLE, DIALOG["title"])
    if not title or (pid is not None and MERCHANTS[title.name] != pid):
        return None
    option = WORLD.interactions[MERCHANTS[title.name]]["option"]
    return text_at([button] if button else boxes, f"^{re.escape(option)}$", DIALOG["trade"])


def record_price(ticket, pid, item, price, selling=False):
    if isinstance(ticket, str) and pid:
        save_price(data_folder(ROOT, "prices"), time(), ticket, pid,
                   WORLD.scene(pid.split(".")[0])["name"], WORLD.points[pid]["name"],
                   item, price, selling, SECOND_REFRESH)


def buy_offers(scene, quotes, active=None, cargo=()):
    fallback = scene == "地府" and not set(cargo).intersection(REFERENCE_PRICES["长安城"])
    base = REFERENCE_PRICES[scene]
    offers = [(price, pid, item) for pid, prices in quotes.items()
              for item, price in prices.items() if can_buy(scene, item, price, fallback=fallback)]
    return sorted(offers, key=lambda row: (row[0] / base[row[2]], row[0], row[1] != active))


def first_shop(scene, a, b, book, selling, state):
    """先补缺价。两家都有报价时直接去成交方，现场仍核对余额和持货。"""
    cargo = state.get("持货") or {}
    for pid in (a, b):
        if pid not in book or (selling and not cargo.keys() <= book[pid]["卖价"].keys()):
            return pid
    if selling:
        if cargo:
            item = next(iter(cargo))
            return max((a, b), key=lambda pid: book[pid]["卖价"][item])
        return a
    cash = state.get("银票")
    offers = buy_offers(scene, {pid: book[pid]["买价"] for pid in (a, b)})
    return next((pid for price, pid, _ in offers if cash is None or price <= cash), a)


def compare_prices(first, second, left="长安货商", right="长安商人"):
    return {name: {left: first[name], right: second[name],
                   "低价方": "同价" if first[name] == second[name] else
                   (left if first[name] < second[name] else right)}
            for name in first if name in second}


def shop_origin(boxes=(), *, frame=None):
    if frame is not None:
        anchor = shop_anchor(cv2.cvtColor(frame[:120], cv2.COLOR_BGR2GRAY))
        if not anchor:
            return None
        dx, dy = anchor[0] - 168, anchor[1] - 44
        return (dx, dy) if -20 <= dx <= 20 and -15 <= dy <= 28 else None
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


def shop_numbers(boxes, stock, frame=None, vision=None, *, origin=None):
    origin = origin or shop_origin(boxes)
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


def cargo_slots(frame, boxes, vision, *, target=None, origin=None):
    """开窗时看全包，点最大数量后只核对目标商品所在格。"""
    dx, dy = origin or shop_origin(boxes)
    bag = frame[dy+69:dy+274, dx+327:dx+583]
    cargo = {}
    items = (target,) if target else (item for goods in REFERENCE_PRICES.values() for item in goods)
    for item in items:
        point = vision.goods_icon(bag, item)
        if not point:
            continue
        col, row = point[0]//51, point[1]//51
        quantity = None
        if not target or item == "铃铛":
            # 只复用已有 OCR，数量不参与买卖决策。
            x, y = dx+329+51*col, dy+70+51*row
            count = text_at(boxes, r"^[1-9][0-9]?$", (x, y, x+28, y+20))
            if count and int(count.name) <= CAPACITY:
                quantity = int(count.name)
            # 普通铃铛同图标，需确认有数量角标。
            elif item == "铃铛" and stock_count(frame[y:y+21, x:x+37]) is None:
                continue
        cargo[item] = (row*5+col, quantity)
    return cargo


def holdings(cargo):
    return {item: quantity for item, (_, quantity) in cargo.items()}


def purchase_route(scene):
    """空仓时按当前区域采购，长安无合适商品再去地府。"""
    if scene in ("北俱芦洲", "花果山"):
        return [("beiju", "长安城")]
    if scene in ("大唐国境", "地府"):
        return [("diyu", "北俱芦洲")]
    return [("changan", "北俱芦洲"), ("diyu", "北俱芦洲")]


def sale_market(cargo):
    return "changan" if cargo.keys() & REFERENCE_PRICES["北俱芦洲"].keys() else "beiju"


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


def refresh_wait(now, selling):
    """预留 15 秒采价，刷新后再等 2 秒让新报价生效。"""
    remaining = [(10 - now) % 600]
    if selling and SECOND_REFRESH:
        minute, second = map(int, SECOND_REFRESH.split(":"))
        remaining.append((minute * 60 + second - now) % 600)
    return max((delay + 2 for delay in remaining if 0 < delay <= 15), default=0)


class Task(Navigator, BaseTask):
    carrying_ticket = True  # 全程使用禁飞路线，包括领票前。

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "跑商"
        self.description = "通过 HDMI 识别游戏画面，领票、比价、买卖和过图。"

    def ocr(self, *args, **kwargs):
        # 仅复用同一决策帧的全图结果，带区域或过滤条件的调用独立识别。
        if args or kwargs or getattr(self, "npc_vision", None) is None:
            return super().ocr(*args, **kwargs)
        frame = self.frame
        frame_id = self.executor.method.frame_id
        cached = getattr(self, "_frame_ocr", None)
        if cached is None or cached[0] is not frame or cached[1] != frame_id:
            self._frame_ocr = frame, frame_id, super().ocr(frame=frame)
        return self._frame_ocr[2]

    def bind_hdmi(self, capture):
        self.npc_vision = capture.bot.vision

    def run(self):
        state = self._resume()
        if state.get("操作") == "交票待确认":
            return self._confirm_submission()
        while True:
            self._check_battle()
            scene = self.require_map()
            cargo = state.get("持货") or {}
            if (state.get("银票") or 0) >= TICKET_GOAL:
                return self._submit_ticket()
            if cargo:
                self._sell_goods(scene, cargo)
            elif not self._buy_goods(scene):
                self.log_info(f"{scene}本轮没有合适商品，停止采购")
                return

            updated = latest_trade(data_folder(ROOT, "trades"))
            if updated.get("票号") != self.ticket_id or updated.get("待确认交易"):
                raise RuntimeError("未确认本票交易结果，停止重复提交")
            if (updated.get("持货") or {}).keys() == cargo.keys() and updated.get("银票") == state.get("银票"):
                raise RuntimeError("交易后行囊和银票均未变化，停止重复交易")
            state = updated

    def _check_battle(self):
        self.next_frame()
        if self.npc_vision.is_battle_scene(self.frame):
            self._escape_battle()
            self.next_frame()

    def _resume(self):
        if self.npc_vision is None:
            raise RuntimeError("跑商需要 HDMI，请通过 main_background.py 启动")
        self.walker = Walker(self.executor.method, self.executor.interaction)
        self.f9_used = False
        folder = data_folder(ROOT, "trades")
        saved = resume_trade(folder, time())
        self.ticket_id = saved.get("票号") or uuid4().hex
        if saved.get("操作") == "交票待确认":
            return saved
        self._check_battle()
        bag = self._dismiss_open_window()
        pending = saved.get("待确认交易")
        if pending and bag is None:
            pid = pending.get("商人ID")
            if pid not in MERCHANTS.values() or not self.in_map(pid.split(".")[0]):
                raise RuntimeError("上次交易未确认，请打开交易窗口后重启核对行囊，避免重复交易")
            slots = self._open_shop(pid)
            _, _, bag = self._shop_state(pid, slots)
            self._close_shop(slots)
        if bag is not None:
            saved = latest_trade(folder)
            saved["持货"] = holdings(bag)
        if not self._has_ticket():
            if saved.get("持货") or pending or (saved.get("银票") or 0) >= TICKET_GOAL:
                raise RuntimeError("未确认白虎任务，请展开任务追踪核对")
            self.goto("vault.manager")
            self._receive_ticket()
            self._close_receipt()
            return {}
        return saved

    def _sell_goods(self, scene, cargo):
        market = sale_market(cargo)
        target = WORLD.scene(market)["name"]
        self.log_info(f"{scene} 持货 {cargo}，前往{target}核对并卖出")
        save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "前往卖货",
                   地图=scene, 持货=cargo, 下一站=target)
        self._market(market, None)

    def _buy_goods(self, scene):
        for market, destination in purchase_route(scene):
            if self._market(market, destination) is None:
                return True
        return False

    def _submit_ticket(self):
        pid = "vault.manager"
        located = self.goto(pid)
        if not self.in_map("vault") or not self._has_ticket():
            raise RuntimeError("交票前未确认金库和白虎任务，请展开任务追踪")
        label = VAULT["receive"]
        option = self.interact(pid, lambda: self._dialog(label), "未确认总管交票选项", located=located)
        save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "交票待确认",
                   地图=WORLD.scene("vault")["name"])
        self._click_once(option, label)
        return self._confirm_submission()

    def _confirm_submission(self):
        """提交后只读画面。重启也不自动重发交票操作。"""
        self.log_info("交票待确认，如出现成语验证请手动完成，并保持任务追踪展开")

        def finished():
            if self.npc_vision.captcha(self.frame) or not self.in_map("vault"):
                self.sleep(.4)
                return False
            if not self.ocr(x=.75, y=.10, to_x=.999, to_y=.50, match=re.compile("任务追踪")):
                return False
            return not self._has_ticket()

        self._wait(stable(finished), "交票结果未确认，请核对任务追踪，不重复提交", timeout=120)
        save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "已交票",
                   地图=WORLD.scene("vault")["name"], 持货={}, 银票=None)
        return True

    def reset_to_start(self):
        """不盲目关窗或走位；起点由用户准备，再由画面验证。"""
        pass

    def verify_start_state(self):
        return self._has_ticket() or self.current_map() is not None

    def _driver(self):
        if not self.in_map("guild"):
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

    def _has_ticket(self):
        return bool(self.ocr(x=.75, y=.10, to_x=.999, to_y=.50,
                             match=re.compile(r"白虎(?:堂)?任务|为帮派赚够")))

    def _ticket_received(self):
        return self._has_ticket() or self._unique(
            re.compile(re.escape(VAULT["receipt"])), **dialog_roi("menu")
        ) is not None

    def _dialog(self, text):
        vision = getattr(self, "npc_vision", None)
        if vision is not None:
            option = text if isinstance(text, str) else text.pattern.strip("^$")
            box = vision.dialog_box(self.frame, option)
            if box is not None or option not in VAULT.values():
                return box
        if isinstance(text, str):
            text = re.compile(re.escape(text))
        return self._unique(text, **dialog_roi("menu"))

    def _merchant_menu(self):
        # 两种身份都有领票选项，必须同时核对商人身份。
        receive = self._dialog(VAULT["receive"])
        if receive is None:
            return None
        apply = self._dialog(re.compile("^" + re.escape(VAULT["apply"]) + "$"))
        merchant = self._dialog(VAULT["active"])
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
                            **dialog_roi("receipt")):
                    raise RuntimeError("帮派贡献不足，白虎堂总管无法授予商人职位，请联系帮主")
                if not reopened and self.in_map("vault") and not self._dialog(VAULT["receive"]):
                    if self.npc_vision is not None:
                        if any(h["name"].endswith("窗口") for h in self.npc_vision.detect(self.frame, windows_only=True)):
                            return None
                        # 申请结果 OCR 期间对话可能已关闭，重新定位后再点。
                        manager = self._target("vault.manager")
                    else:
                        manager = self._npc(WORLD.points["vault.manager"]["name"])
                    if manager is not None:
                        reopened = True
                        self.click_target("vault.manager", manager)
                return None

            receive = self.select(apply, VAULT["apply"], confirmed_menu, "未确认成为商人，停止领票，不重复申请")
        if self._has_ticket():
            return True
        self.select(receive, VAULT["receive"], self._ticket_received, "领票结果未确认。请人工核对银票或商人资格，不重复领取")
        self.ticket_id = uuid4().hex
        save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "领票", 地图="金库")
        self.log_info("已确认领取白虎任务")
        return True

    def _escape_battle(self):
        self.executor.interaction.escape_battle()
        self.log_info("已提交逃跑，等待白虎任务重新出现")
        self._wait(stable(lambda: not self.npc_vision.blocked(self.frame) and self._has_ticket()),
                   "逃跑后未确认恢复白虎任务，停止重复操作", timeout=60)

    def _transfer(self, edge, destination):
        for attempt in range(3):
            try:
                Navigator._transfer(self, edge, destination)
                break
            except RuntimeError:
                if edge["action"] != "walk_exit" or attempt == 2 or self.npc_vision is None:
                    raise
                self.next_frame()
                if not self.npc_vision.is_battle_scene(self.frame):
                    raise
                self._escape_battle()
                if self.in_map(destination):
                    break
                if not self.in_map(edge["from"].split(".")[0]):
                    raise RuntimeError("逃跑后所在地图不符")
        if isinstance(getattr(self, "ticket_id", None), str):
            save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "过图",
                       地图=destination, 入口=edge["from"])

    def _market(self, key, destination, *, retry_sale=True, opened=None):
        scene = WORLD.scene(key)["name"]
        a, b = (key + "." + role for role in WORLD.scene(key)["market_order"])
        first_name, second_name = WORLD.points[a]["name"], WORLD.points[b]["name"]
        start = time()
        if delay := refresh_wait(start, not destination):
            if opened:
                self._close_shop(opened[1])
                opened = None
            self.log_info(f"即将刷新，等待 {delay:.1f} 秒再与商人对话")
            self.sleep(delay)
            start = time()
        history = data_folder(ROOT, "prices")
        trades = data_folder(ROOT, "trades")
        book = price_book(history, start, SECOND_REFRESH, selling=not destination)

        state = resume_trade(trades, start)
        pid = opened[0] if opened else first_shop(scene, a, b, book, not destination, state)
        for attempt in range(2):
            observed = {}
            active = None
            for shop in (pid, b if pid == a else a):
                previous = book.get(shop)
                if observed and previous and (destination or cargo.keys() <= previous["卖价"].keys()):
                    observed[shop] = (previous["买价"], previous["库存"],
                                      {k: v for k, v in previous["卖价"].items() if k in cargo}, previous["记录时间"])
                    self.log_info(f"复用本轮{WORLD.points[shop]['name']}报价，库存为上次观测值")
                    break
                if active:
                    self._close_shop(slots)
                if opened:
                    buy, balance, stock, current, sell, slots = self._shop(shop, previous, selling=True, slots=opened[1])
                    opened = None
                elif destination:
                    buy, balance, stock, current, sell, slots = self._shop(shop, previous)
                else:
                    buy, balance, stock, current, sell, slots = self._shop(shop, previous, selling=True)
                if destination and balance >= TICKET_GOAL:
                    self._close_shop(slots)
                    return
                if current and destination:
                    market = sale_market(current)
                    save_trade(trades, time(), self.ticket_id, "前往卖货", 地图=scene,
                               商人ID=shop, 银票=balance, 持货=holdings(current),
                               下一站=WORLD.scene(market)["name"])
                    if market == key:
                        # 已确认当前商人身份，直接在原窗口核对行囊、补采卖价。
                        self._market(key, None, opened=(shop, slots))
                    else:
                        self._close_shop(slots)
                    return
                if not destination and (not current or sale_market(current) != key):
                    self._close_shop(slots)
                    self.log_info("行囊已变化，按最新持货重新判断去向")
                    return
                active = shop
                now = time()
                delay = refresh_wait(now, not destination)
                if (delay or market_cycle(start) != market_cycle(now)
                        or (current and phase(start, now-start, SECOND_REFRESH) == "跨二刷")):
                    self._close_shop()
                    if attempt:
                        raise RuntimeError("重采再次跨刷新，丢弃两家报价")
                    self.log_info(f"报价即将或已经刷新，关闭旧窗口，等待 {delay:.1f} 秒后重新对话")
                    if delay:
                        self.sleep(delay)
                        now = time()
                    start, pid = now, shop
                    book = price_book(history, start, SECOND_REFRESH, selling=not destination)
                    break
                previous = previous or {}
                append_record(history, now, 来源="整店", 票号=self.ticket_id,
                              大刷=period(now), 二刷设置=SECOND_REFRESH,
                              阶段=phase(now, 0, SECOND_REFRESH), 地图=scene, 商人ID=shop,
                              商人=WORLD.points[shop]["name"], 库存=stock,
                              买价={} if previous.get("买价", {}) == buy else buy,
                              卖价={k: v for k, v in sell.items() if k not in previous.get("卖价", {})})
                cash, cargo = balance, current
                observed[shop] = buy, stock, sell, local_time(now)
            if len(observed) == 2:
                break
        first, left, sale1, left_time = observed[a]
        second, right, sale2, right_time = observed[b]
        quotes = {first_name: first, second_name: second}
        inventory = {first_name: left, second_name: right}
        resale = {first_name: sale1, second_name: sale2}
        sales = {}
        preferred = {WORLD.points[active]["name"]: observed[active][2], **resale}
        for item, (_, quantity) in cargo.items():
            # 同价时留在当前商店。
            offer = best_sale(preferred, item, quantity)
            if offer and item in sale1 and item in sale2:
                sales[item] = {"商人": offer.merchant, "单价": offer.price,
                               "数量": quantity, "金额": offer.total}
        prices = compare_prices(first, second, first_name, second_name)
        recorded = local_time(now)
        save_trade(trades, now, self.ticket_id, "核对", 地图=scene,
                   商人ID=active, 银票=cash, 持货=holdings(cargo))
        self.log_info(f"{scene}比价 {prices}，行囊高价方 {sales}，当前银票 {cash}")
        before = cash
        if destination:
            cash = self._purchase(scene, observed, cash, cargo, now, active, slots)
        else:
            cash = self._sell(active, (a, b), sales, cash, quoted_at=now, cargo=cargo)
            if cash is None:
                if retry_sale:
                    return self._market(key, destination, retry_sale=False)
                raise RuntimeError("卖出时再次跨刷新，已停止提交")
        save_comparison(history, key, {
            **quotes, "比价": prices, "库存": inventory, "银票": cash, "报价时间": recorded,
            first_name+"库存时间": left_time, second_name+"库存时间": right_time,
            "卖价": resale, "行囊高价方": sales, "下一站": destination,
        })
        if destination and (cash < before or cash >= TICKET_GOAL):
            return
        return prices

    def _sell(self, active, shops, sales, cash, *, quoted_at=None, cargo=None):
        if not sales:
            self._close_shop()
            raise RuntimeError("未取得两家收购价")
        # 同一商人的商品一起卖，优先在当前窗口完成。
        current_name = WORLD.points[active]["name"]
        for item, offer in sorted(sales.items(), key=lambda pair: pair[1]["商人"] != current_name):
            pid = next(p for p in shops if WORLD.points[p]["name"] == offer["商人"])
            if active != pid:
                self._close_shop()
                self._open_shop(pid)
                active = pid
                cargo = None
            if cargo is None:
                cash, _, cargo = self._shop_state(pid, {})
            if item not in cargo:
                self.log_info(f"行囊已无{item}，跳过卖出")
                continue
            slot = cargo[item][0]
            price = self._quote(item, slot, selling=True)
            record_price(self.ticket_id, pid, item, price, selling=True)
            if price < offer["单价"]:
                raise RuntimeError(f"{item}收购价已降低，取消提交")
            origin = shop_origin(frame=self.frame)
            if origin is None:
                raise RuntimeError("卖出前交易窗口未确认")
            dx, dy = origin
            selection = self.frame
            self._click_once(shop_box(dx, dy, "sell_max", "最大数量"), "最大数量")

            def ready():
                return (shop_origin(frame=self.frame) == (dx, dy)
                        and selected_price(self.frame, (), slot, selling=True, origin=origin) == price
                        and cargo_slots(self.frame, (), self.npc_vision, target=item, origin=origin).get(item, (-1,))[0] == slot)

            self._wait_max_change(selection, dx + 271, dy)
            self._wait(stable(ready), f"未确认卖出{item}", timeout=3)
            now = time()
            if quoted_at is not None and (market_cycle(now) != market_cycle(quoted_at)
                                          or phase(quoted_at, now-quoted_at, SECOND_REFRESH) == "跨二刷"):
                self._close_shop()
                return None
            save_trade(data_folder(ROOT, "trades"), now, self.ticket_id, "准备卖出",
                       地图=WORLD.scene(pid.split(".")[0])["name"], 商人ID=pid, 商品=item,
                       单价=price, 银票=cash, 持货=holdings(cargo))
            self._click_once(shop_box(dx, dy, "sell_confirm", "确定卖出"), "确定卖出")
            before = cash
            cash = self._balance(pid, before=cash, selling=True)
            save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "卖出",
                       地图=WORLD.scene(pid.split(".")[0])["name"], 商人ID=pid, 商品=item,
                       单价=price, 成交前银票=before, 银票=cash, 持货=holdings(cargo))
            # 最大数量卖出后直接看行囊，避免用旧数量推断是否已售清。
            cash, _, cargo = self._shop_state(pid, {})
            if cash >= TICKET_GOAL:
                break
        self._close_shop()
        return cash

    def _purchase(self, scene, observed, cash, cargo, quoted_at, active=None, slots=None):
        # 同一货架每件商品只尝试一次，数量由游戏的最大数量按钮决定。
        offers = buy_offers(scene, {pid: data[0] for pid, data in observed.items()}, active, cargo)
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
                cash, _, cargo = self._shop_state(pid, slots)
            if cash >= TICKET_GOAL:
                save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "核对",
                           地图=scene, 商人ID=pid, 银票=cash)
                break
            if item not in slots or cash < price:
                continue
            live = self._quote(item, slots[item])
            record_price(self.ticket_id, pid, item, live)
            if live > price:
                self.log_info(f"{item}报价 {price}，现价 {live}，跳过涨价商品")
                continue
            self.log_info(f"{pid}直接买入{item}，现价 {live}")
            balance = self._buy_max(pid, item, slots, cash, live, quoted_at)
            if balance is not None:
                cash = balance
                if cash <= 0:
                    break
        if active:
            self._close_shop()
        return cash

    def _wait_max_change(self, selection, dx, dy):
        # 只比较数量栏的深色笔画。只能交易一件时画面不变，超时后继续核对订单。
        def digits(frame):
            return frame[dy+337:dy+353, dx+200:dx+248, 1] < 90

        before = digits(selection)
        self.wait_until(lambda: np.count_nonzero(digits(self.frame) != before) >= 10,
                        time_out=.2, settle_time=0)

    def _buy_max(self, pid, item, slots, cash, price, quoted_at):
        origin = shop_origin(frame=self.frame)
        if origin is None:
            return None
        dx, dy = origin
        selection = self.frame
        self._click_once(shop_box(dx, dy, "buy_max", "最大数量"), "最大数量")
        self._wait_max_change(selection, dx, dy)

        def order():
            if (shop_origin(frame=self.frame) != origin or selected_price(self.frame, (), slots[item], origin=origin) != price
                    or (self._stock(origin=origin) or {}).get(item) != slots[item]):
                return None
            return amount(self.frame[dy+390:dy+414, dx+195:dx+307]) == cash

        if not self.wait_until(stable(order), time_out=3, settle_time=0) or market_cycle(time()) != market_cycle(quoted_at):
            self.log_info(f"{item}报价或银票已变化，跳过")
            return None
        save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "准备买入",
                   地图=WORLD.scene(pid.split(".")[0])["name"], 商人ID=pid, 商品=item, 单价=price, 银票=cash)
        self._click_once(shop_box(dx, dy, "buy_confirm", "确定买入"), "确定买入")
        balance = self._balance(pid, before=cash)
        save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "买入",
                   地图=WORLD.scene(pid.split(".")[0])["name"], 商人ID=pid, 商品=item,
                   单价=price, 成交前银票=cash, 银票=balance, 下一站=WORLD.scene(sale_market({item: None}))["name"])
        self.log_info(f"{item}按最大数量买入，最新银票 {balance}")
        return balance

    def _balance(self, pid, before=None, *, selling=False):
        dismissed = False
        attempts = 0

        def read():
            nonlocal dismissed, attempts
            attempts += 1
            origin = shop_origin(frame=self.frame)
            if before is not None:
                dialogs = [h for h in self.npc_vision.detect(self.frame, windows_only=True) if h["name"] == "对话窗口"]
                boxes = self.ocr(**dialog_roi("trade_receipt")) if dialogs or not origin or attempts >= 3 else ()
                self._check_merchant_notice(boxes)
                receipt = text_at(boxes, r"卖出了|出售成功|卖出成功|买入了|买到了|购买了|买下了|购得|购买成功|交易成功|你花费了", DIALOG["trade_receipt"])
                if receipt or dialogs:
                    if not dismissed and len(dialogs) <= 1:
                        if not receipt:
                            # 仅点击对话正文上部，避开交易窗口下方的确认按钮。
                            l, t, r, b = dialogs[0]["xyxy"]
                            sx, sy = CLOSE["receipt_ratio"]
                            w, h = CLOSE["receipt_size"]
                            receipt = Box(l+int((r-l)*sx)-w//2, t+int((b-t)*sy), w, h, name="交易提示")
                        self._click_once(receipt, "关闭卖出提示" if selling else "关闭买入提示")
                        dismissed = True
                    return None
            values = shop_numbers((), {}, self.frame, self.npc_vision, origin=origin)
            if values and (before is None or (values[0] > before if selling else values[0] < before)):
                return (values[0],)  # 余额为零也是有效结果

        return self._wait(stable(read), f"{WORLD.points[pid]['name']}银票未确认", timeout=8)[0]

    def _dismiss_open_window(self):
        panel = locate_tab(self.frame)
        if panel:
            self.walker.close_map(panel)
        else:
            if shop_origin(frame=self.frame):
                _, _, cargo = self._shop_state(None, {})
                self._close_shop()
                return cargo
            boxes = self.ocr(**dialog_roi("merchant"))
            self._check_merchant_notice(boxes)
            if trade := merchant_option(boxes):
                leave = text_at(boxes, "^[路跳]过啦[！!。]?$", DIALOG["leave"])
                self._click_once(leave or Box(*CLOSE["dialog_cross"], name="关闭对话"), "关闭商人对话")
                self._wait(lambda: not self._unique(trade.name, **dialog_roi("trade")) and self.current_map() in REFERENCE_PRICES,
                           "商人对话未关闭")
            else:
                return
        self.next_frame()

    def _close_receipt(self):
        self.next_frame()
        receipt = text_at(self.ocr(**dialog_roi("receipt")), re.escape(VAULT["receipt"]), DIALOG["receipt"])
        if receipt:
            self._click_once(receipt, "关闭领票提示")

    def _check_merchant_notice(self, boxes):
        notice = text_at(boxes, r"没有业务往来|不再是商人|商人(?:资格|身份).{0,6}取消|不是本帮商人",
                         DIALOG["notice"])
        if notice:
            reason = f"商人拒绝交易「{notice.name}」，可能因长时间未交易失去商人资格，已停止跑商"
            if isinstance(getattr(self, "ticket_id", None), str):
                save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "资格异常",
                           地图=self.current_map(), 原因=reason)
            save_timeout(self.frame, reason, self.npc_vision)
            raise RuntimeError(reason)

    def _stock(self, *, origin=None):
        origin = origin or shop_origin(frame=self.frame)
        if origin is None:
            self._check_merchant_notice(self.ocr(**dialog_roi("notice")))
            return None
        dx, dy = origin
        items = {}
        for name in REFERENCE_PRICES.get(self.current_map(), {}):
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
        option = WORLD.interactions[pid]["option"]

        def trade():
            button = self._dialog(option)
            boxes = self.ocr(**dialog_roi("title" if button else "merchant"))
            self._check_merchant_notice(boxes)
            return merchant_option(boxes, pid, button)

        return self.talk(pid, option, find=trade, confirm=stable(self._stock))

    def _shop_state(self, pid, stock):
        """余额、商品和格子连续一致即可。数量只做记录，不影响成交。"""
        previous = None

        def read():
            nonlocal previous
            origin = shop_origin(frame=self.frame)
            values = shop_numbers((), {}, self.frame, self.npc_vision, origin=origin)
            if not values:
                previous = None
                return None
            cash = values[0]
            cargo = cargo_slots(self.frame, (), self.npc_vision, origin=origin)
            last, previous = previous, (cash, cargo)
            if not last or last[0] != cash or last[1].keys() != cargo.keys():
                return None
            confirmed = {}
            for item, (slot, quantity) in cargo.items():
                old_slot, old_quantity = last[1][item]
                if old_slot != slot:
                    return None
                confirmed[item] = (slot, quantity if quantity == old_quantity else None)
            return cash, {}, confirmed

        name = WORLD.points[pid]["name"] if pid else "交易窗口"
        result = self._wait(read, f"{name}银票或行囊未确认", timeout=12 if pid else 3)
        cash, _, cargo = result
        if isinstance(getattr(self, "ticket_id", None), str):
            scene = WORLD.scene(pid.split(".")[0])["name"] if pid else self.current_map()
            save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "行囊核对",
                       地图=scene, 商人ID=pid, 银票=cash, 持货=holdings(cargo))
        return result

    def _shop(self, pid, cached=None, *, selling=False, slots=None):
        stock = self._open_shop(pid) if slots is None else slots
        cash, counts, cargo = self._shop_state(pid, stock)
        if cargo or selling:
            known = cached["卖价"] if cached and selling else {}
            resale = {item: known[item] for item in cargo if item in known}
            if selling and sale_market(cargo) == pid.split(".")[0]:
                for item, (slot, _) in cargo.items():
                    if item not in resale and sale_market({item: None}) == pid.split(".")[0]:
                        resale[item] = self._quote(item, slot, selling=True)
                        record_price(self.ticket_id, pid, item, resale[item], selling=True)
            return {}, cash, counts, cargo, resale, stock
        resale = {}
        if cached and cached["买价"].keys() == stock.keys():
            prices = cached["买价"]
        else:
            prices = self._quotes(stock, pid)
        return prices, cash, counts, cargo, resale, stock

    def _quote(self, item, slot, *, selling=False, origin=None):
        origin = origin or shop_origin(frame=self.frame)
        if origin is None:
            raise RuntimeError("无法确认货商窗口位置")
        dx, dy = origin
        grid = "sell_grid" if selling else "buy_grid"
        cell = shop_box(dx, dy, grid, item, slot)
        self._click_once(cell, item)
        obscured = misses = 0

        def quote():
            nonlocal obscured, misses
            # 先核对选中框并匹配单价数字。连续漏读时只读对应单价栏。
            price = selected_price(self.frame, (), slot, selling=selling, origin=origin)
            if not price:
                misses += 1
                if misses >= 3:
                    x = dx + 195 + (271 if selling else 0)
                    boxes = self.ocr(x=x/640, y=(dy+306)/480, to_x=(x+111)/640, to_y=(dy+331)/480)
                    price = selected_price(self.frame, boxes, slot, selling=selling, origin=origin)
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
                capture.bot.hardware.move_verified(left+cell.x+cell.width//2, top+dy+(289 if selling else 145), tolerance=3)

        label = "行囊卖价" if selling else "单价"
        return self._wait(stable(quote), f"{item}{label}未确认", timeout=10 if selling else 12)

    def _quotes(self, stock, pid=None):
        origin = shop_origin(frame=self.frame)
        if origin is None:
            raise RuntimeError("无法确认货商窗口位置")
        known = shelf_prices(data_folder(ROOT, "prices"), pid, time()) if pid else {}
        prices = {}
        for item, slot in sorted(stock.items(), key=lambda pair: pair[1]):
            if item in known:
                prices[item] = known[item]
                continue
            price = self._quote(item, slot, origin=origin)
            # 超出攻略正常波动范围时，先移开提示框，在当前店重新读数字。
            base = next(goods[item] for goods in REFERENCE_PRICES.values() if item in goods)
            if price * 4 < base * 3:
                capture = self.executor.method
                left, top = capture.origin
                capture.bot.hardware.move_verified(left+origin[0]+84+51*slot, top+origin[1]+145, tolerance=3)
                price = self._wait(stable(lambda: selected_price(self.frame, (), slot, origin=origin)),
                                   f"{item}低价未确认", timeout=3)
            record_price(self.ticket_id, pid, item, price)
            prices[item] = price
        return prices

    def _close_shop(self, stock=None):
        origin = shop_origin(frame=self.frame)
        if origin is None:
            raise RuntimeError("无法确认货商窗口位置")
        dx, dy = origin
        x, y = CLOSE["shop_cross"]
        areas = close_areas(dx+x, dy+y, tuple(dx+n for n in CLOSE["shop_title"]), dy+CLOSE["shop_footer"][2])

        def same_shop():
            pos = shop_origin(frame=self.frame)
            return pos and abs(pos[0]-dx) <= 3 and abs(pos[1]-dy) <= 3

        def attempt(x, y, key, retry):
            if retry:
                self.next_frame()
                if not same_shop():
                    raise RuntimeError("关窗期间货商窗口已变化")
            if stock is not None:
                capture = self.executor.method
                left, top = capture.origin
                capture.bot.hardware.move_verified(left+x, top+y, tolerance=CLICK["point_tolerance"], randomize=True)
                self._wait(lambda: self._stock() == stock and same_shop(),
                           "商品刷新或窗口变化，丢弃本次报价", timeout=15)
            if not self.click(x, y, key=key, name="关闭货商"):
                raise RuntimeError("货商窗口关闭点击未执行")

        close_window(areas, attempt)
        self._wait(lambda: self.current_map() in REFERENCE_PRICES and shop_origin(frame=self.frame) is None, "货商窗口未关闭")


class ReceiveTicket(Task):
    """本机 GUI 任务卡，仅领票。"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "跑商领票"
        self.description = "从长安帮派主管、帮派车夫或金库白虎堂总管附近开始领票。"
        self.add_first_run_alert("此任务卡使用本机游戏窗口。双机请先用 HDMI 预览，不要从这张卡操作被控机。")

    def run(self):
        self.next_frame()
        if self._has_ticket():
            return True
        self.goto("vault", start=self.require_map())
        return self._receive_ticket()


class VaultNavigation(Task):
    """仅验证过图，抵达金库后停止。"""

    def run(self):
        self.walker = Walker(self.executor.method, self.executor.interaction)
        self.goto("vault.manager")
        return True

