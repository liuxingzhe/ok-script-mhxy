"""HDMI 跑商主流程。"""
import re
from functools import partial
from uuid import uuid4
from time import time

import numpy as np

from mhxy.core.ui_windows import shop_origin
from mhxy.core.recovery import InteractionTimeout, NavigationBlocked, recover

from ok.feature.Box import Box
from ok.task.task import BaseTask

from mhxy.config.goods import (AOLAI_REFRESH_LEAD, CAPACITY, REFERENCE_PRICES, SECOND_REFRESH,
                               SELL_TO, TICKET_GOAL, can_buy)
from mhxy.core.records import (
    cycle_prices, save_shop, data_folder, latest_trade, period, price_book,
    resume_trade, save_price, save_trade, shelf_prices,
)
from mhxy.core.trade import (best_sale, buy_offers, compare_prices, compare_sales, first_shop, purchase_basket,
                             phase, preferred_seller, quote_valid, rush_sale, trial_items, until_refresh)
from mhxy.config.mhxy_config import ROOT
from mhxy.core.mouse import TargetChanged
from mhxy.core.tab_map import Walker, locate_tab
from mhxy.core.click import DIALOG, SHOP, dialog_roi, shop_box
from mhxy.core.window_close import WindowActions, close_receipt
from mhxy.config.ids import 地图, 人物, 传送点
from mhxy.core.world_map import WORLD, is_merchant
from mhxy.core.navigator import Navigator
from mhxy.core.checks import stable, text_at
from mhxy.core.shop_digits import amount, stock_count
from mhxy.core.diagnostics import Incident, InteractionTrace, monitor_run, save_timeout


TICKET_TEXT = re.compile(r"白虎(?:堂)?任务|为帮派赚够")  # 任务追踪中用于确认白虎任务的文字
VAULT = WORLD.interactions[人物.白虎堂总管]  # 白虎堂总管的领票、申请和回执配置
MERCHANTS = {p["name"]: pid for pid, p in WORLD.points.items() if is_merchant(p)}  # 对话标题到商人 ID 的反查表
MERCHANT_TITLE = re.compile("^(?:" + "|".join(map(re.escape, MERCHANTS)) + ")$")


def merchant_option(boxes, pid=None, button=None):
    """只接受唯一商人标题和对应的交易选项，恢复时也按配置核对身份。"""
    title = text_at(boxes, MERCHANT_TITLE, DIALOG["title"])
    if not title or (pid is not None and MERCHANTS[title.name] != pid):
        return None
    option = WORLD.interactions[MERCHANTS[title.name]]["option"]
    return text_at([button] if button else boxes, f"^{re.escape(option)}$", DIALOG["trade"])


def record_price(ticket, pid, item, price, selling=False, *, since=None):
    """记录实读单价。since 为采价开始时间，跨刷新时丢弃旧窗口报价。"""
    if isinstance(ticket, str) and pid:
        now = time()
        if since is not None and not quote_valid(since, now, SECOND_REFRESH):
            return  # 旧窗口的数字不能写进新一轮行情。
        save_price(data_folder(ROOT, "prices"), now, ticket, pid,
                   WORLD.point_scene[pid]["name"], WORLD.points[pid]["name"],
                   item, price, selling, SECOND_REFRESH)


def select_max(task, origin, *, selling=False):
    """买卖共用数量栏反馈。只能交易一件时画面不变，超时后继续核对订单。"""
    dx, dy = origin
    side = "sell" if selling else "buy"
    x, y, w, h = SHOP[f"{side}_quantity"]

    def digits():
        return task.frame[dy+y:dy+y+h, dx+x:dx+x+w, 1] < 90

    before = digits()
    button = shop_box(dx, dy, f"{side}_max", "最大数量")
    task._click_once(button, "最大数量")
    task.wait_until(lambda: np.count_nonzero(digits() != before) >= 10,
                    time_out=.2, settle_time=0)


def order_quantity(frame, origin, price, *, selling=False):
    """左右订单共用数量与总额复核，只读数字所在的左半栏。"""
    dx, dy = origin
    x = dx + (466 if selling else 195)
    count = amount(frame[dy+334:dy+358, x:x+40])
    if count and count <= CAPACITY and amount(frame[dy+362:dy+386, x:x+55]) == count * price:
        return count


def shop_numbers(boxes, stock, frame=None, vision=None, *, origin=None):
    """读取交易窗银票和可辨认的库存数量，漏读的数量不填零。"""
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
            # 没有现成文字时读角标字模，读不清仍保留货物和格子。
            x, y = dx+329+51*col, dy+70+51*row
            count = text_at(boxes, r"^[1-9][0-9]?$", (x, y, x+28, y+20))
            n = int(count.name) if count else stock_count(frame[y:y+21, x:x+37])
            if n and n <= CAPACITY:
                quantity = n
            elif item == "铃铛":  # 普通铃铛同图标，需确认有数量角标。
                continue
        cargo[item] = (row*5+col, quantity)
    return cargo


def holdings(cargo):
    """从行囊中去掉格子编号，保留商品名和可能未知的数量。"""
    return {item: quantity for item, (_, quantity) in cargo.items()}


RETURN_MARKETS = {"傲来国", "长寿村"}  # 返程采购涉及的地图名


def after_beiju(now, book):
    """快大刷或已换轮时回傲来核价，只有本轮已知报价都偏高才转长寿。"""
    if until_refresh(now) <= AOLAI_REFRESH_LEAD:
        return "傲来国"
    prices = [book[p]["买价"] for p in WORLD.market_pair(地图.傲来国) if p in book]
    if prices and not any(can_buy("傲来国", k, v) for shelf in prices for k, v in shelf.items()):
        return "长寿村"
    return "傲来国"


def purchase_route(scene):
    """空仓时按当前区域采购，长安无合适商品再去地府。"""
    if scene == "北俱芦洲":
        now = time()
        scene = after_beiju(now, price_book(data_folder(ROOT, "prices"), now, SECOND_REFRESH))
    elif scene == "花果山":
        scene = "傲来国"
    elif scene == "长寿郊外":
        scene = "长寿村"
    if scene in RETURN_MARKETS:
        return [(WORLD.scene(scene)["id"], SELL_TO[scene])]
    if scene in ("大唐国境", "地府"):
        return [(地图.地府, SELL_TO["地府"])]
    return [(地图.长安城, SELL_TO["长安城"]), (地图.地府, SELL_TO["地府"])]


def sale_market(cargo):
    """根据持货品种决定下一处卖货地图，返回地图 ID。"""
    for source, destination in SELL_TO.items():
        if cargo.keys() & REFERENCE_PRICES[source].keys():
            return WORLD.scene(destination)["id"]
    return 地图.北俱芦洲


def price_covered(frame, dx, dy):
    # 商品说明会使单价栏的浅色底变暗。
    """根据单价栏底色判断物品提示是否遮住数字。"""
    return (frame[dy+312:dy+324, dx+202:dx+295] > 130).mean() < .6


def selected_price(frame, boxes, slot, *, selling=False, origin=None):
    """核对唯一金色选中框和目标格，再读取对应买入或卖出单价。"""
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


def order_valid(start):
    """给移动鼠标并按下确认键预留一秒。"""
    return quote_valid(start, time() + 1, SECOND_REFRESH)


def refresh_wait(now):
    """预留 15 秒采价，刷新后再等 2 秒让新报价生效。"""
    remaining = [until_refresh(now)]
    if SECOND_REFRESH:
        minute, second = map(int, SECOND_REFRESH.split(":"))
        remaining.append((minute * 60 + second - now) % 600)
    return max((delay + 2 for delay in remaining if 0 < delay <= 15), default=0)


class Task(WindowActions, Navigator, BaseTask):
    carrying_ticket = True  # 全程使用禁飞路线，包括领票前。  # 限制导航只走跑商允许的路线

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.name = "跑商"
        self.description = "通过 HDMI 识别游戏画面，领票、比价、买卖和过图。"

    @property
    def frame(self):
        """获取当前任务帧，供本轮识别和监控复用。"""
        frame = super().frame
        if frame is None:
            error = RuntimeError("HDMI 取帧超时，请检查采集信号，并确保画面中只有一个完整的游戏窗口")
            incident = Incident("HDMI 取帧")
            incident.failure(error)
            frame = self.executor.next_frame(time_out=2)
            if not isinstance(frame, np.ndarray):
                raise error
            incident.finish("重试成功")
        return frame

    def ocr(self, *args, **kwargs):
        # 仅复用同一决策帧的全图结果，带区域或过滤条件的调用独立识别。
        """带区域参数时按指定范围识别，同一帧的默认全图结果可复用。"""
        if args or kwargs or getattr(self, "npc_vision", None) is None:
            return super().ocr(*args, **kwargs)
        frame = self.frame
        frame_id = self.executor.method.frame_id
        cached = getattr(self, "_frame_ocr", None)
        if cached is None or cached[0] is not frame or cached[1] != frame_id:
            self._frame_ocr = frame, frame_id, super().ocr(frame=frame)
        return self._frame_ocr[2]

    def bind_hdmi(self, capture, interaction):
        """让寻路与 NPC 识别共用当前 HDMI 设备。"""
        self.walker = Walker(capture, interaction)
        self.npc_vision = capture.bot.vision

    @monitor_run
    def run(self):
        """恢复当前票，按银票和持货选择交票、卖货或采购。"""
        state = self._resume()
        self._resume_window(state)
        self._set_tracker(True)
        active = self._ticket_active()
        cargo = state.get("持货")
        if not active and cargo and self.require_map() == WORLD.scene(sale_market(cargo))["name"]:
            # 追踪栏漏字时，留在卖货地。交易窗会重新核对商人资格、银票和行囊。
            self.log_info(f"追踪栏未读到白虎任务，仍有持货记录 {cargo}，先在本地商人处核对")
            state = {**state, "银票": None}
        elif not active:
            if (state.get("银票") or 0) >= TICKET_GOAL and self.in_map(地图.金库):
                save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "已交票", 地图=WORLD.scene(地图.金库)["name"])
            self.goto(人物.白虎堂总管)
            self._set_tracker(True)
            self._receive_ticket()
            state = {}
        self._set_tracker(False)

        folder = data_folder(ROOT, "trades")
        replanned = False
        while True:
            self.next_frame()
            scene = self.require_map()
            cargo = state.get("持货") or {}
            if (state.get("银票") or 0) >= TICKET_GOAL:
                return self._submit_ticket()
            try:
                if cargo:
                    self._sell_goods(scene, cargo)
                elif not self._buy_goods(scene):
                    self.log_info(f"{scene}本轮没有合适商品，停止采购")
                    return
            except NavigationBlocked as error:
                # 只有到达目标前的寻路失败可回到决策点。已提交的买卖、过图和交票不重放。
                if replanned:
                    raise
                incident = Incident("重新规划")
                incident.failure(error)
                self.next_frame()
                if self.npc_vision.captcha(self.frame):
                    raise
                panel = locate_tab(self.frame)
                if panel:
                    self.walker.close_map(panel)
                    self.next_frame()
                if self.npc_vision.detect(self.frame, windows_only=True):
                    raise
                saved = resume_trade(folder, time())
                if saved.get("票号") != self.ticket_id:
                    raise
                state, replanned = saved, True
                incident.finish("重新规划")
                continue

            updated = latest_trade(folder)
            if updated.get("票号") != self.ticket_id:
                raise RuntimeError("未确认本票交易结果，停止重复提交")
            if (updated.get("持货") or {}).keys() == cargo.keys() and updated.get("银票") == state.get("银票"):
                raise RuntimeError("交易后行囊和银票均未变化，停止重复交易")
            state, replanned = updated, False

    def _resume(self):
        """恢复票号及本地交易进度，供启动时核对。"""
        if self.npc_vision is None:
            raise RuntimeError("跑商需要绑定 HDMI，请从 HDMI 页或后台启动")
        now = time()
        state = resume_trade(data_folder(ROOT, "trades"), now)
        cycle_prices(data_folder(ROOT, "prices"), period(now))
        self.ticket_id = state.get("票号") or uuid4().hex  # 同一票的成交和过图记录共用此编号
        return state

    def _resume_window(self, state):
        """重启时先处理上次留下的单个窗口，绝不重放交易或对话选项。"""
        self.next_frame()
        windows = self.npc_vision.detect(self.frame, windows_only=True)
        if not windows:
            return
        if len(windows) != 1 or self.npc_vision.captcha(self.frame):
            raise RuntimeError("续跑时有遮挡或验证窗口，未发送操作")
        name = windows[0]["name"]
        if name == "地图窗口" and (panel := locate_tab(self.frame)):
            self.walker.close_map(panel)
        elif name == "交易窗口" and shop_origin(frame=self.frame) is not None:
            cash, cargo = self._shop_state(None)
            state.update(银票=cash, 持货=holdings(cargo))
            self._close_shop()
        elif name == "对话窗口" and (skip := self._dialog("路过啦")):
            self.select(skip, "路过啦", stable(lambda: not self.npc_vision.detect(self.frame, windows_only=True)),
                        "商人对话未关闭")
        else:
            raise RuntimeError(f"续跑时无法安全关闭{name}，未发送操作")

    def _sell_goods(self, scene, cargo):
        """先记录持货和下一站，再前往卖货市场核对回收价。"""
        market = sale_market(cargo)
        target = WORLD.scene(market)["name"]
        self.log_info(f"{scene} 持货 {cargo}，前往{target}核对并卖出")
        save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "前往卖货",
                   地图=scene, 持货=cargo, 下一站=target)
        if scene != target:
            self.goto(market, start=scene)
        self._market(market, None)

    def _buy_goods(self, scene):
        """依次尝试采购路线，所有市场都无合适商品时返回 False。"""
        for market, destination in purchase_route(scene):
            if scene == "北俱芦洲":
                self.log_info(f"北俱已售清，距大刷 {until_refresh(time()):.0f} 秒，去{WORLD.scene(market)['name']}采购")
                self.goto(market, start=scene)
                now = time()
                delay = until_refresh(now)
                if market == 地图.傲来国 and delay <= AOLAI_REFRESH_LEAD:
                    book = price_book(data_folder(ROOT, "prices"), now, SECOND_REFRESH)
                    if not any(can_buy("傲来国", "盐", book[p]["买价"].get("盐"))
                               for p in WORLD.market_pair(market) if p in book):
                        self.log_info(f"已回傲来，本轮没有已确认的低价盐，等 {delay+2:.1f} 秒看新价")
                        self.sleep(delay + 2)
            if self._market(market, destination) is None:
                return True
        return False

    def _submit_ticket(self):
        """向总管提交任务，确认任务结束后再记录交票。"""
        located = self.goto(人物.白虎堂总管)
        self._set_tracker(True)
        if not self.in_map(地图.金库) or not self._has_ticket():
            raise RuntimeError("交票前未确认金库和白虎任务，请展开任务追踪")
        label = VAULT["receive"]
        option = self.interact(人物.白虎堂总管, lambda: self._dialog(label), "未确认总管交票选项", located=located)
        self._click_once(option, label)
        self.log_info("如出现成语验证请手动完成，并保持任务追踪展开")
        self._ticket_active(after_submit=True)
        save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "已交票", 地图=WORLD.scene(地图.金库)["name"])
        return True

    def _ticket_active(self, *, after_submit=False):
        """只有任务追踪可读，才判断白虎任务是否消失。"""
        read = partial(self._read_ticket, after_submit=after_submit)
        def check(attempt):
            if attempt:
                self.next_frame()
                if self.npc_vision.captcha(self.frame):
                    self.log_info("请手动完成验证，等待验证窗口关闭")
                    self._wait(stable(lambda: not self.npc_vision.captcha(self.frame)),
                               "验证仍未完成，未发送操作", timeout=120)
                self._set_tracker(True)
            return self._wait(stable(read), "请展开任务追踪，核对白虎任务和验证窗口",
                              timeout=120 if after_submit else 4)

        status = recover("核对白虎任务", check, attempts=1 if after_submit else 2)
        return status == "有票"

    def _read_ticket(self, *, after_submit):
        """从右侧任务追踪判断有票或无票，画面不可靠时返回 None。"""
        if self.npc_vision.captcha(self.frame):
            self.sleep(.4)
            return None
        if after_submit and not self.in_map(地图.金库):
            return None
        boxes = self.ocr(x=.75, y=.10, to_x=.999, to_y=.50)
        text = "".join(box.name for box in boxes)
        if TICKET_TEXT.search(text):
            return None if after_submit else "有票"
        if "任务追踪" in text and any(box.y >= 135 and box.name.strip() for box in boxes):
            return "无票"
        return None

    def reset_to_start(self):
        """不盲目关窗或走位；起点由用户准备，再由画面验证。"""
        pass

    def verify_start_state(self):
        """检查任务追踪或当前地图能否提供启动依据。"""
        return self._has_ticket() or self.current_map() is not None

    def _unique(self, text, **roi):
        """只点击唯一识别到的目标。"""
        boxes = self.ocr(match=text, **roi)
        return boxes[0] if len(boxes) == 1 else None

    def _has_ticket(self):
        """只检查追踪区域是否出现白虎任务，未命中也可能是遮挡。"""
        return bool(self.ocr(x=.75, y=.10, to_x=.999, to_y=.50,
                             match=TICKET_TEXT))

    def _ticket_received(self):
        """匹配领票回执，供领票流程确认结果。"""
        return self._has_ticket() or self._unique(
            re.compile(re.escape(VAULT["receipt"])), **dialog_roi("menu")
        ) is not None

    def _dialog(self, text):
        """在对话菜单内定位唯一匹配的选项。"""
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
        """识别总管菜单中的申请商人和领取任务选项。"""
        receive = self._dialog(VAULT["receive"])
        if receive is None:
            return None
        apply = self._dialog(re.compile("^" + re.escape(VAULT["apply"]) + "$"))
        merchant = self._dialog(VAULT["active"])
        if (apply is None) == (merchant is None):
            return None
        return apply, receive

    def _receive_ticket(self):
        """通过总管菜单申请或领取任务，成功后启用新票号。"""
        apply, receive = self.interact(人物.白虎堂总管, self._merchant_menu, "未确认领票选项和商人身份")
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
                if not reopened and self.in_map(地图.金库) and not self._dialog(VAULT["receive"]):
                    if self.npc_vision is not None:
                        if any(h["name"].endswith("窗口") for h in self.npc_vision.detect(self.frame, windows_only=True)):
                            return None
                        # 申请结果 OCR 期间对话可能已关闭，重新定位后再点。
                        manager = self._target(人物.白虎堂总管)
                    else:
                        manager = self._npc(WORLD.points[人物.白虎堂总管]["name"])
                    if manager is not None:
                        reopened = True
                        self.click_target(人物.白虎堂总管, manager)
                return None

            receive = self.select(apply, VAULT["apply"], confirmed_menu, "未确认成为商人，停止领票，不重复申请")
        if self._has_ticket():
            return True
        self.select(receive, VAULT["receive"], self._ticket_received, "领票结果未确认。请人工核对银票或商人资格，不重复领取")
        self.ticket_id = uuid4().hex
        save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "领票", 地图="金库")
        self.log_info("已确认领取白虎任务")
        self.next_frame()
        receipt = self._unique(re.compile(re.escape(VAULT["receipt"])), **dialog_roi("receipt"))
        close_receipt(self, receipt, "领票")
        return True

    def _transfer(self, edge, destination):
        """执行一段过图，成功后记录目的地和出发点 ID。"""
        if edge["from"] == 传送点.花果山入口:
            self._sample_aolai()
        Navigator._transfer(self, edge, destination)
        if isinstance(getattr(self, "ticket_id", None), str):
            save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "过图",
                       地图=destination, 入口=edge["from"])

    def _sample_aolai(self):
        """地府货过境时只看沿路商人的货架，不碰行囊或交易按钮。"""
        start = time()
        state = resume_trade(data_folder(ROOT, "trades"), start)
        if (state.get("票号") != self.ticket_id
                or not REFERENCE_PRICES["地府"].keys() & (state.get("持货") or {}).keys()):
            return
        folder = data_folder(ROOT, "prices")
        pid = 人物.傲来商人
        # 到店立即对话。上次操作延迟开窗时，仍按最早开店时间判断报价是否有效。
        started = start

        def survey(attempt):
            nonlocal started
            if not attempt or shop_origin(frame=self.frame) is None:
                started = time()
            slots = self._open_shop(pid, passing=True)
            try:
                if not quote_valid(started, time(), SECOND_REFRESH):
                    raise InteractionTimeout("到店途中报价已刷新，重新开店")
                buy = self._quotes(slots, pid, since=started, fresh=True)
                now = time()
                if not buy or buy.keys() != slots.keys() or not quote_valid(started, now, SECOND_REFRESH):
                    raise InteractionTimeout("傲来货架未采全或报价已刷新")
                save_shop(folder, now, 票号=self.ticket_id, 大刷=period(now), 二刷设置=SECOND_REFRESH,
                          阶段=phase(now, 0, SECOND_REFRESH), 地图="傲来国", 商人ID=pid,
                          商人=WORLD.points[pid]["name"], 买价=buy, 卖价={})
            finally:
                self._close_shop()
            self.log_info(f"沿路傲来商人报价 {buy}，继续去北俱卖货")

        def prepare(attempt, error):
            self.log_info(f"傲来采价未完成，重新核对交易窗和商人菜单：{error}")
            self.next_frame()
            if not self.in_map(地图.傲来国) or self.npc_vision.captcha(self.frame):
                return False
            if shop_origin(frame=self.frame) is not None and not quote_valid(started, time(), SECOND_REFRESH):
                self._close_shop()

        try:
            recover("过境傲来采价", survey, attempts=3, prepare=prepare,
                    errors=(InteractionTimeout, TargetChanged, NavigationBlocked))
        except (InteractionTimeout, TargetChanged, NavigationBlocked) as error:
            # 尚未点击花果山入口，不能让过图超时逻辑误判为已离开傲来。
            raise RuntimeError(f"傲来商人采价未完成，停在傲来国：{error}") from error

    def _market(self, key, destination, *, retry=True, opened=None):
        """destination 指定买货后的去向，传 None 表示卖货。opened 用于复用已打开的交易窗。"""
        def requote():
            if not retry:
                raise RuntimeError("报价再次变化或跨刷新，已停止提交")
            self.log_info("报价变化或跨刷新，重新对话核价")
            return self._market(key, destination, retry=False)

        scene = WORLD.scene(key)["name"]
        a, b = WORLD.market_pair(key)
        first_name, second_name = WORLD.points[a]["name"], WORLD.points[b]["name"]
        start = time()
        if opened and not quote_valid(opened[3], start, SECOND_REFRESH):
            self._close_shop()
            opened = None
        delay = refresh_wait(start)
        # delay 包含刷新后的两秒。卖货还有至少五秒时，先看当前商人的回收价。
        if delay and (destination or delay < 7):
            if opened:
                self._close_shop()
                opened = None
            self.log_info(f"即将刷新，等待 {delay:.1f} 秒再与商人对话")
            self.sleep(delay)
            start = time()
        history = data_folder(ROOT, "prices")
        trades = data_folder(ROOT, "trades")
        # 卖货也需要本轮货架价来判断高价店，回收价仍按二刷阶段隔离。
        book = price_book(history, start, SECOND_REFRESH, selling=False if destination else None)

        state = resume_trade(trades, start)
        if state.get("票号") != self.ticket_id:
            state = {}
        pid = opened[0] if opened else first_shop(scene, a, b, book, not destination, state)
        salt_count = 0
        for attempt in range(2):
            observed = {}
            active = None
            # 返程本就要采两家货架，先分高低，行囊只在成交时逐件点一次。
            by_shelf = (not destination and retry and not refresh_wait(start)
                        and (scene in RETURN_MARKETS or preferred_seller(a, b, book) is not None))
            second_pid = b if pid == a else a
            for shop in (pid, second_pid):
                previous = book.get(shop)
                if observed and previous and (previous["买价"] if destination or by_shelf
                                              else cargo.keys() <= previous["卖价"].keys()):
                    observed[shop] = previous["买价"], {k: v for k, v in previous["卖价"].items() if k in cargo}
                    self.log_info(f"复用本轮{WORLD.points[shop]['name']}报价")
                    break
                if active:
                    self._close_shop()
                options = {}
                if by_shelf:
                    options["by_shelf"] = True
                if opened:
                    options["initial"] = opened[2]
                if salt_count:
                    options["supplement"] = True
                buy, balance, _, current, sell, slots = self._shop(
                    shop, previous, selling=not destination, since=start, slots=opened[1] if opened else None, **options)
                opened = None
                if destination and balance >= TICKET_GOAL:
                    self._close_shop()
                    return
                if salt_count:
                    if (balance != cash or set(current) != {"盐"}
                            or current["盐"][1] not in (None, salt_count)):
                        self._close_shop()
                        self.log_info("补货时银票或行囊已变化，按最新记录重新判断")
                        return
                    current = {"盐": (current["盐"][0], salt_count)}
                elif current and destination:
                    market = sale_market(current)
                    save_trade(trades, time(), self.ticket_id, "前往卖货", 地图=scene,
                               商人ID=shop, 银票=balance, 持货=holdings(current),
                               下一站=WORLD.scene(market)["name"])
                    if market == key:
                        # 已确认当前商人身份，直接在原窗口核对行囊、补采卖价。
                        self._market(key, None, opened=(shop, slots, (balance, current), start))
                    else:
                        self._close_shop()
                    return
                if not destination and (not current or sale_market(current) != key):
                    self._close_shop()
                    self.log_info("行囊已变化，按最新持货重新判断去向")
                    return
                active = shop
                now = time()
                delay = refresh_wait(now)
                if not destination and delay >= 4 and quote_valid(start, now, SECOND_REFRESH):
                    name = WORLD.points[shop]["name"]
                    urgent = {item: {"商人": name, "单价": sell[item]}
                              for item, (_, qty) in current.items()
                              if rush_sale(item, sell.get(item), qty, balance)}
                    if urgent:
                        self.log_info(f"距刷新 {delay-2:.1f} 秒，优先在{name}卖出 {urgent}")
                        if self._sell(shop, (a, b), urgent, balance, quoted_at=now, cargo=current, slots=slots) is None:
                            return requote()
                        return
                    self.log_info(f"{name}回收价 {sell} 未达抢卖条件，等刷新后再比较")
                if delay or not quote_valid(start, now, SECOND_REFRESH):
                    self._close_shop()
                    if salt_count:
                        return  # 已成交，带货出发，不在新一轮重新采购。
                    if attempt:
                        raise RuntimeError("重采再次跨刷新，丢弃两家报价")
                    self.log_info(f"报价即将或已经刷新，关闭旧窗口，等待 {delay:.1f} 秒后重新对话")
                    if delay:
                        self.sleep(delay)
                        now = time()
                    start, pid = now, shop
                    book = price_book(history, start, SECOND_REFRESH, selling=False if destination else None)
                    break
                previous = previous or {}
                save_shop(history, now, 票号=self.ticket_id,
                              大刷=period(now), 二刷设置=SECOND_REFRESH,
                              阶段=phase(now, 0, SECOND_REFRESH), 地图=scene, 商人ID=shop,
                              商人=WORLD.points[shop]["name"],
                              买价={} if previous.get("买价", {}) == buy else buy,
                              卖价={k: v for k, v in sell.items() if k not in previous.get("卖价", {})})
                cash, cargo = balance, current
                observed[shop] = buy, sell
                if by_shelf:
                    book[shop] = {"买价": buy or previous.get("买价", {}),
                                  "卖价": {**previous.get("卖价", {}), **sell}}
                # 另一家已有报价时直接走统一配货，避免在较贵的店抢先买盐。
                if (destination and scene == "傲来国" and len(observed) == 1 and second_pid not in book
                        and can_buy(scene, "盐", buy.get("盐")) and CAPACITY * buy["盐"] <= cash):
                    live = self._quote("盐", slots["盐"])
                    record_price(self.ticket_id, shop, "盐", live, since=now)
                    buy = {**buy, "盐": live}
                    observed[shop] = buy, sell
                    if not can_buy(scene, "盐", live) or CAPACITY * live > cash:
                        continue
                    remaining = self._buy(shop, "盐", slots, cash, live, now)
                    if remaining is None:
                        if not order_valid(now):
                            self._close_shop()
                            return requote()
                        continue
                    salt_count = (cash - remaining) // live
                    cash = remaining
                    if remaining == 0 or salt_count == CAPACITY:
                        self._close_shop()
                        return
            if len(observed) == 2:
                break
        first, sale1 = observed[a]
        second, sale2 = observed[b]
        resale = {first_name: sale1, second_name: sale2}
        sales = {}
        if not destination:
            local = {item: slot for item, slot in cargo.items() if sale_market({item: None}) == key}
            high = preferred_seller(a, b, book) if by_shelf else None
            seller = WORLD.points[high]["name"] if high else None
            sales = compare_sales(resale, local, WORLD.points[active]["name"], high=seller)
            if high:
                self.log_info(f"同款货架价较高，整批在{seller}核价卖出")
            elif by_shelf and not local.keys() <= sales.keys():
                self.log_info("货架价无法区分高低，沿用当前窗口比较两家回收价")
                return self._market(key, None, retry=False, opened=(active, slots, (cash, cargo), now))
        prices = compare_prices(first, second, first_name, second_name)
        # 若本次开店已写入相同行囊快照，不再重复追加流水。
        snapshot = latest_trade(trades)
        if not (snapshot.get("操作") == "行囊核对" and snapshot.get("票号") == self.ticket_id
                and snapshot.get("商人ID") == active and snapshot.get("银票") == cash
                and snapshot.get("持货") == holdings(cargo)):
            save_trade(trades, now, self.ticket_id, "核对", 地图=scene,
                       商人ID=active, 银票=cash, 持货=holdings(cargo))
        self.log_info(f"{scene}比价 {prices}，行囊高价方 {sales}，当前银票 {cash}")
        before = cash
        if destination:
            cash = self._purchase(scene, observed, cash, cargo, now, active, slots)
            if cash is None and not salt_count and not order_valid(now):
                return requote()
        else:
            cash = self._sell(active, (a, b), sales, cash, quoted_at=now, cargo=cargo,
                              observed=observed, slots=slots)
            if cash is None:
                return requote()
        if cash is None:
            return
        if destination and (salt_count or cash < before or cash >= TICKET_GOAL):
            return
        return prices

    def _sell(self, active, shops, sales, cash, *, quoted_at=None, cargo=None, observed=None, slots=None):
        """按回收报价安排卖出，优先处理当前窗口内的商品，成交后核对余额。"""
        if not sales:
            self._close_shop()
            raise RuntimeError("未取得两家收购价")
        # 同一商人的商品一起卖，优先在当前窗口完成。
        current_name = WORLD.points[active]["name"]
        for item, offer in sorted(sales.items(), key=lambda pair: pair[1]["商人"] != current_name):
            pid = next(p for p in shops if WORLD.points[p]["name"] == offer["商人"])
            if active != pid:
                self._close_shop()
                slots = self._open_shop(pid)
                active = pid
                cargo = None
            if cargo is None:
                cash, cargo = self._shop_state(pid)
            if item not in cargo:
                self.log_info(f"行囊已无{item}，跳过卖出")
                continue
            slot = cargo[item][0]
            price = self._quote(item, slot, selling=True)
            record_price(self.ticket_id, pid, item, price, selling=True, since=quoted_at)
            if quoted_at is not None:
                now = time()
                delay = refresh_wait(now)
                if not quote_valid(quoted_at, now, SECOND_REFRESH) or (
                        delay and (delay < 4 or not rush_sale(item, price, cargo[item][1], cash))):
                    self._close_shop()
                    if delay:
                        self.sleep(delay)
                    return None
            if offer["单价"] is not None and price < offer["单价"]:
                self.log_info(f"{item}收购价降至{price}，重新比较两家报价")
                self._close_shop()
                return None
            origin = shop_origin(frame=self.frame)
            if origin is None:
                raise RuntimeError("卖出前交易窗口未确认")
            dx, dy = origin
            select_max(self, origin, selling=True)

            def ready():
                if (shop_origin(frame=self.frame) != origin
                        or selected_price(self.frame, (), slot, selling=True, origin=origin) != price
                        or cargo_slots(self.frame, (), self.npc_vision, target=item, origin=origin).get(item, (-1,))[0] != slot):
                    return None
                count = order_quantity(self.frame, origin, price, selling=True)
                return count if cargo[item][1] in (None, count) else None

            quantity = self._wait(stable(ready), f"未确认卖出{item}的数量和总额", timeout=3)
            if quoted_at is not None and not order_valid(quoted_at):
                self._close_shop()
                return None
            self._click_once(shop_box(dx, dy, "sell_confirm", "确定卖出"), "确定卖出")
            before = cash
            cash = self._balance(pid, before=cash, selling=True, item=item)
            # 银票已增加，成交已确认。即使行囊复核超时，也要保存这笔成交。
            sold_at = time()
            remaining = None
            try:
                _, cargo = self._shop_state(pid, record=False)
                remaining = holdings(cargo)
            finally:
                save_trade(data_folder(ROOT, "trades"), sold_at, self.ticket_id, "卖出",
                           地图=WORLD.point_scene[pid]["name"], 商人ID=pid, 商品=item,
                           单价=price, 成交前银票=before, 银票=cash, 持货=remaining)
            if cash - before != price * quantity:
                raise InteractionTimeout(f"{item}实际入账与卖出总额不符，已记账，停止追加")
            if cash >= TICKET_GOAL:
                break
        scene = WORLD.point_scene[active]["name"]
        if (scene in RETURN_MARKETS and not cargo and cash < TICKET_GOAL
                and observed and all(observed[p][0] for p in shops)
                and quote_valid(quoted_at, time(), SECOND_REFRESH)):
            # 已售清，直接沿用当前窗口。采购自己复核实价，不能把采购中断当成卖价变化。
            balance = self._purchase(scene, observed, cash, cargo, quoted_at, active, slots)
            return cash if balance is None else balance
        self._close_shop()
        return cash

    def _trial(self, pid, prices, slots, cash, quoted_at):
        """同店各买一件，留在包里随货运走。右侧只读取单价。"""
        book = price_book(data_folder(ROOT, "prices"), quoted_at, SECOND_REFRESH, selling=True)
        bids = book.get(pid, {}).get("卖价", {})
        bought = set()
        for item, price in prices.items():
            if item in bids:
                continue
            if item not in slots or not order_valid(quoted_at) or refresh_wait(time()):
                return cash, bought, None
            live = self._quote(item, slots[item])
            record_price(self.ticket_id, pid, item, live, since=quoted_at)
            if live != price:
                return cash, bought, None
            balance = self._buy(pid, item, slots, cash, live, quoted_at, quantity=1)
            if balance is None:
                return cash, bought, None
            cash = balance
            bought.add(item)
        if bought:
            balance, bag = self._shop_state(pid, record=False)
            if balance != cash or bag.keys() != bought:
                raise InteractionTimeout("试买后银票或行囊不符，保留成交记录，停止追加")
            for item in prices:
                if item not in bought:
                    continue
                if not order_valid(quoted_at):
                    return cash, bought, None
                bids[item] = self._quote(item, bag[item][0], selling=True)
                record_price(self.ticket_id, pid, item, bids[item], selling=True, since=quoted_at)
        ratios = {item: 2 * bids[item] / price for item, price in prices.items()}
        self.log_info(f"{pid} 本地回收价 {bids}，回收价×2/买价 {ratios}")
        return cash, bought, {item: 2 * bids[item] for item in prices}

    def _purchase(self, scene, observed, cash, cargo, quoted_at, active=None, slots=None):
        """按报价选择可负担商品，换店时核对行囊，每笔成交后更新可用银票。"""
        purchased = sum(qty or 0 for _, qty in cargo.values())
        offers = buy_offers(scene, {pid: data[0] for pid, data in observed.items()}, active, cargo,
                            cash=cash, remaining=CAPACITY - purchased)
        compare = not cargo
        estimates = {}
        expected = set(cargo)
        while offers:
            capacity = CAPACITY - purchased
            basket = purchase_basket(scene, offers, cash, capacity, estimates)
            if not basket:
                break
            order = next((o for o in basket if o.merchant == active), basket[0])
            pid, item, price = order.merchant, order.item, order.price
            offers.remove((price, pid, item))
            if not order_valid(quoted_at):
                if active:
                    self._close_shop()
                return cash if expected else None
            if active != pid:
                if active:
                    self._close_shop()
                slots = self._open_shop(pid)
                active = pid
                balance, cargo = self._shop_state(pid)
                if set(cargo) != expected:
                    self.log_info("换店时行囊已变化，重新判断买卖方向")
                    self._close_shop()
                    return None
                if balance != cash:
                    cash = balance
                    offers.insert(0, (price, pid, item))
                    continue
            if cash >= TICKET_GOAL:
                save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "核对",
                           地图=scene, 商人ID=pid, 银票=cash)
                break
            trial = trial_items(scene, [(price, pid, item), *offers], cash, quoted_at, SECOND_REFRESH) if compare else {}
            compare = False
            if trial:
                cash, bought, estimates = self._trial(pid, trial, slots, cash, quoted_at)
                expected.update(bought)
                purchased += len(bought)
                if estimates is None or not order_valid(quoted_at):
                    self._close_shop()
                    return cash if bought else None
                offers = [(trial[k], pid, k) for k in trial] + [row for row in offers if row[2] not in trial]
                continue
            if item not in slots or cash < price:
                continue
            live = self._quote(item, slots[item])
            if not order_valid(quoted_at):
                self._close_shop()
                return cash if expected else None
            record_price(self.ticket_id, pid, item, live, since=quoted_at)
            if not can_buy(scene, item, live) or live > price:
                self.log_info(f"{item}报价 {price}，现价 {live}，跳过涨价商品")
                continue
            if live < price:
                offers.insert(0, (live, pid, item))
                continue
            self.log_info(f"本批计划 {[(o.item, o.quantity) for o in basket]}，预计余票 {cash-sum(o.total for o in basket)}")
            # 只有需要为其他商品保留预算时才手动填数量。
            options = {"capacity": capacity} if purchased else {}
            if order.quantity < min(capacity, cash // live):
                options["quantity"] = order.quantity
            balance = self._buy(pid, item, slots, cash, live, quoted_at, **options)
            if balance is None and not order_valid(quoted_at):
                self._close_shop()
                return cash if expected else None
            if balance is not None:
                expected.add(item)
                count, remainder = divmod(cash - balance, live)
                cash = balance
                if remainder or not 0 < count <= capacity:
                    self.log_info("成交件数未确认，停止补货并保留本次成交")
                    break
                purchased += count
                if cash <= 0 or purchased >= CAPACITY:
                    break
        if active:
            self._close_shop()
        return cash

    def _buy(self, pid, item, slots, cash, price, quoted_at, *, quantity=None, capacity=CAPACITY):
        """提交一次买入。quantity 指定试买件数，正常采购使用最大数量。"""
        if not can_buy(WORLD.point_scene[pid]["name"], item, price) or price > cash:
            return None
        origin = shop_origin(frame=self.frame)
        if origin is None:
            return None
        dx, dy = origin
        if quantity is None:
            select_max(self, origin)
        elif not 1 <= quantity <= capacity or quantity * price > cash:
            return None
        elif quantity > 1:
            self._click_once(shop_box(dx, dy, "buy_input", "买入数量"), "买入数量")
            self.executor.interaction.enter_quantity(origin, quantity)
            self.executor.reset_scene()

        def order():
            if (shop_origin(frame=self.frame) != origin or selected_price(self.frame, (), slots[item], origin=origin) != price
                    or (self._stock(origin=origin, target=item) or {}).get(item) != slots[item]):
                return None
            count = order_quantity(self.frame, origin, price)
            limit = min(capacity, cash // price)
            if not count or count > limit or (quantity is not None and count != quantity):
                return None
            if quantity is None and count < limit:
                x = dx + 58 + 51 * slots[item]
                if stock_count(self.frame[dy+69:dy+90, x:x+37]) != count:
                    return None
            return count if amount(self.frame[dy+390:dy+414, dx+195:dx+307]) == cash else None

        confirmed = self.wait_until(stable(order), time_out=3, settle_time=0)
        if not confirmed:
            reason = f"{item}买入单未确认，单价 {price}，数量 {quantity or '最大'}，银票 {cash}"
            save_timeout(self.frame, reason, self.npc_vision)
            self.log_info(reason)
            return None
        if not order_valid(quoted_at):
            return None
        self._click_once(shop_box(dx, dy, "buy_confirm", "确定买入"), "确定买入")
        balance = self._balance(pid, before=cash, item=item)
        save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "买入",
                   地图=WORLD.point_scene[pid]["name"], 商人ID=pid, 商品=item,
                   单价=price, 成交前银票=cash, 银票=balance, 下一站=WORLD.scene(sale_market({item: None}))["name"])
        if cash - balance != confirmed * price:
            raise InteractionTimeout(f"{item}实际扣款与计划总额不符，已记账，停止追加")
        self.log_info(f"{item}买入 {confirmed} 件，单价 {price}，最新银票 {balance}")
        return balance

    def _balance(self, pid, before=None, *, selling=False, item=None):
        """核对成交后的银票变化，恢复时只复核结果，避免再次提交。"""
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
                    if not dismissed:
                        dismissed = close_receipt(self, receipt, "卖出" if selling else "买入", dialogs)
                    return None
            values = shop_numbers((), {}, self.frame, self.npc_vision, origin=origin)
            if values and (before is None or (values[0] > before if selling else values[0] < before)):
                return (values[0],)  # 余额为零也是有效结果

        def balance(attempt):
            return self._wait(stable(read), f"{WORLD.points[pid]['name']}银票未确认", timeout=8)[0]

        def reconcile(attempt, error):
            if item is None or before is None:
                return None
            cash, cargo = self._shop_state(pid, record=False)
            changed = cash > before if selling else cash < before
            if changed and (item in cargo) != selling:
                return cash
            raise InteractionTimeout(f"{item}银票与行囊未能确认成交，停止重复提交")

        return recover(f"成交核对 {pid}", balance, attempts=1, verify=reconcile)

    def _check_merchant_notice(self, boxes):
        """检查商人资格异常提示，命中后保存现场并停止交易。"""
        notice = text_at(boxes, r"没有业务往来|不再是商人|商人(?:资格|身份).{0,6}取消|不是本帮商人",
                         DIALOG["notice"])
        if notice:
            reason = f"商人拒绝交易「{notice.name}」，可能因长时间未交易失去商人资格，已停止跑商"
            if isinstance(getattr(self, "ticket_id", None), str):
                save_trade(data_folder(ROOT, "trades"), time(), self.ticket_id, "资格异常",
                           地图=self.current_map(), 原因=reason)
            save_timeout(self.frame, reason, self.npc_vision)
            raise RuntimeError(reason)

    def _stock(self, *, origin=None, target=None):
        """返回商品到货架格号的映射。指定 target 时只复核该商品。"""
        origin = origin or shop_origin(frame=self.frame)
        if origin is None:
            boxes = self.ocr(**dialog_roi("notice"))
            self._check_merchant_notice(boxes)
            # 对话提示可能先于超时消失，在同一交互记录里保留第一张提示图。
            capture = getattr(self.executor, "method", None)
            hardware = getattr(getattr(capture, "bot", None), "hardware", None)
            trace = getattr(hardware, "trace", None)
            if (boxes and isinstance(trace, InteractionTrace) and "notice" not in trace.frames
                    and not self._dialog(trace.data["名称"])):
                trace.snapshot("notice", capture)
            return None
        dx, dy = origin
        shelf = self.frame[dy+69:dy+124, dx+57:dx+263]
        if target:
            point = self.npc_vision.goods_icon(shelf, target)
            return {target: point[0] // 51} if point else None
        items = {}
        for name in REFERENCE_PRICES.get(self.current_map(), {}):
            point = self.npc_vision.goods_icon(shelf, name)
            if point:
                items[name] = point[0] // 51
        # 公告会横穿商品栏。未识别的格子必须确实为空，不能把遮挡当作缺货。
        occupied = {i for i in range(4) if
                    self.frame[dy+74:dy+81, dx+63+51*i:dx+96+51*i].std() > 25}
        if len(items) != len(occupied) or set(items.values()) != occupied:
            return None
        return items if items else None

    def _open_shop(self, pid, *, passing=False):
        """与指定商人对话，等交易窗货架稳定后返回格号。"""
        option = WORLD.interactions[pid]["option"]

        def trade():
            button = self._dialog(option)
            boxes = self.ocr(**dialog_roi("title" if button else "merchant"))
            self._check_merchant_notice(boxes)
            return merchant_option(boxes, pid, button)

        confirm = stable(self._stock)
        if not passing:
            return self.talk(pid, option, find=trade, confirm=confirm)

        # 超时只限定本轮等候上限。开店后只读货架，不能再点击原菜单位置。
        timeout = WORLD.interactions[pid]["timeout"]

        def ready():
            if self.npc_vision.captcha(self.frame):
                raise RuntimeError("过境采价遇到验证，已停止点击")
            if not self.in_map(地图.傲来国):
                return None
            if shop_origin(frame=self.frame) is not None:
                return "货架"
            windows = self.npc_vision.detect(self.frame, windows_only=True)
            if not windows:
                return "场景"
            if len(windows) == 1 and windows[0]["name"] == "对话窗口":
                # 只有商人标题和选项都正确才重选，其他提示等它消失。
                return trade()

        state = self._wait(ready, "傲来商人提示仍在，未确认交易选项", timeout=timeout)
        if state == "货架":
            return self._wait(confirm, "傲来商人货架未稳定", timeout=timeout)
        if state == "场景":
            return self.talk(pid, option, find=trade, confirm=confirm, timeout=timeout)
        return self.select(state, option, confirm, "傲来商人交易窗未打开", timeout=timeout)

    def _shop_state(self, pid, *, record=True):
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
            return cash, confirmed

        name = WORLD.points[pid]["name"] if pid else "交易窗口"
        result = self._wait(read, f"{name}银票或行囊未确认", timeout=12 if pid else 3)
        cash, cargo = result
        if record and isinstance(getattr(self, "ticket_id", None), str):
            folder = data_folder(ROOT, "trades")
            prior = latest_trade(folder)
            if prior.get("票号") == self.ticket_id and prior.get("银票") == cash:
                missing = (prior.get("持货") or {}).keys() - cargo.keys()
                if missing:
                    raise InteractionTimeout(f"银票未变，行囊漏读疑似商品：{'、'.join(sorted(missing))}，保留原记录")
            scene = WORLD.point_scene[pid]["name"] if pid else self.current_map()
            save_trade(folder, time(), self.ticket_id, "行囊核对",
                       地图=scene, 商人ID=pid, 银票=cash, 持货=holdings(cargo))
        return result

    def _shop(self, pid, cached=None, *, selling=False, slots=None, initial=None, supplement=False,
              since=None, by_shelf=False):
        """返回买价、银票、库存、行囊、回收价和货架格号，缺价时才补采。"""
        started = time() if since is None else since
        stock = self._open_shop(pid) if slots is None else slots

        def read(stock, cached, state=None):
            cash, cargo = state if state is not None else self._shop_state(pid)
            # 对话或核对行囊时已跨刷新，交由 _market 关窗并重新对话。
            if not quote_valid(started, time(), SECOND_REFRESH):
                return {}, cash, {}, cargo, {}, stock
            if cash >= TICKET_GOAL and not selling:
                return {}, cash, {}, cargo, {}, stock
            resale = {}
            if selling or (cargo and not (supplement and set(cargo) == {"盐"})):
                known = cached["卖价"] if cached and selling else {}
                resale = {item: known[item] for item in cargo if item in known}
                market = WORLD.point_scene[pid]
                if not selling or sale_market(cargo) != market["id"]:
                    return {}, cash, {}, cargo, resale, stock
                if not by_shelf or refresh_wait(time()):
                    for item, (slot, _) in cargo.items():
                        if item not in resale and sale_market({item: None}) == WORLD.point_scene[pid]["id"]:
                            resale[item] = self._quote(item, slot, selling=True)
                            record_price(self.ticket_id, pid, item, resale[item], selling=True, since=started)
                if market["name"] not in RETURN_MARKETS or refresh_wait(time()):
                    return {}, cash, {}, cargo, resale, stock
            if cached and cached["买价"].keys() == stock.keys():
                prices = cached["买价"]
            else:
                prices = self._quotes(stock, pid, since=started)
            return prices, cash, {}, cargo, resale, stock

        def reopen(attempt, error):
            self.next_frame()
            if shop_origin(frame=self.frame) is not None:
                self._close_shop()
            elif (not self.in_map(WORLD.point_scene[pid]["id"]) or self.npc_vision.captcha(self.frame)
                  or self.npc_vision.detect(self.frame, windows_only=True)):
                return False
            if delay := refresh_wait(time()):
                self.sleep(delay)

        def quote(attempt):
            return read(self._open_shop(pid), None) if attempt else read(stock, cached, initial)

        return recover(f"采价 {pid}", quote, prepare=reopen, errors=(InteractionTimeout, TargetChanged))

    def _quote(self, item, slot, *, selling=False, origin=None):
        """读取指定格的稳定单价，提示遮住价格时移开光标。"""
        origin = origin or shop_origin(frame=self.frame)
        if origin is None:
            raise InteractionTimeout("无法确认货商窗口位置")
        dx, dy = origin
        grid = "sell_grid" if selling else "buy_grid"
        cell = shop_box(dx, dy, grid, item, slot)
        # 刚采完的商品仍处于选中状态时只复读单价，不再点一次。
        if not isinstance(self.frame, np.ndarray) or not selected_price(
                self.frame, (), slot, selling=selling, origin=origin):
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

    def _quotes(self, stock, pid=None, *, since=None, fresh=False):
        """默认复用本轮单价，过境采价指定 fresh 时逐格实读。"""
        origin = shop_origin(frame=self.frame)
        if origin is None:
            raise InteractionTimeout("无法确认货商窗口位置")
        started = time() if since is None else since
        known = shelf_prices(data_folder(ROOT, "prices"), pid, started) if pid and not fresh else {}
        prices = {}
        for item, slot in sorted(stock.items(), key=lambda pair: (pair[0] == "盐", pair[1])):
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
            record_price(self.ticket_id, pid, item, price, since=started)
            prices[item] = price
        return prices
