"""沿路采价、两店比较与买卖顺序。"""
from mhxy.config.goods import EXCLUSIVE_GOODS, REFERENCE_PRICES, SELL_TO, TICKET_GOAL, can_buy
from mhxy.config.ids import 人物, 地图
from mhxy.core.navigation.world import WORLD
from mhxy.core.recovery import InteractionTimeout, NavigationBlocked, TargetChanged, recover
from mhxy.core.vision.window import shop_origin
from mhxy.task.business import clock
from mhxy.task.business.records import (
    folder_for, latest_trade, price_book, record_price, record_quotes, resume_trade, save_trade, shelf_prices,
)
from mhxy.task.business.route import RETURN_MARKETS, sale_market
from mhxy.task.business.shop import ShopSnapshot, holdings
from mhxy.task.business.strategy import (
    compare_prices, compare_sales, first_shop, higher_shop, preferred_seller, rush_sale, trial_window,
)


def _begin(task, buying, opened):
    """在同一报价阶段内才可以沿用原窗。临近刷新仅给抢卖留时间。"""
    start = clock.time()
    delay = clock.refresh_wait(start)
    wait = delay and (buying or delay < 7)
    if opened and (wait or not clock.quote_valid(opened.opened_at, start, clock.SECOND_REFRESH)):
        task.shop.close()
        opened = None
    if wait:
        task.log_info(f"即将刷新，等待 {delay:.1f} 秒再与商人对话")
        task.sleep(delay)
        start = clock.time()
    return start, opened


def _salt_available(view):
    price = view.buy.get("盐")
    return (view.merchant == 人物.傲来商人 and not view.cargo and "盐" in view.slots
            and can_buy("傲来国", "盐", price, trial=True) and price <= view.cash
            and (can_buy("傲来国", "盐", price)
                 or (2 * price <= view.cash and trial_window(view.opened_at, clock.SECOND_REFRESH))))


def _record_state(ticket, scene, now, view):
    folder = folder_for("trades")
    snapshot = latest_trade(folder)
    cargo = holdings(view.cargo)
    if (snapshot.get("操作") == "行囊核对" and snapshot.get("票号") == ticket
            and snapshot.get("商人ID") == view.merchant and snapshot.get("银票") == view.cash
            and snapshot.get("持货") == cargo):
        return
    save_trade(folder, now, ticket, "核对", 地图=scene, 商人ID=view.merchant, 银票=view.cash, 持货=cargo)


def _sell_and_restock(task, scene, shops, sales, current, shelves):
    """卖完先看实物行囊。只有返程市场、行情仍有效且已清仓才接着买。"""
    sold = task.trade.sell(current, shops, sales)
    if sold is None:
        return None
    if scene == "傲来国" and not sold.cargo and sold.cash < TICKET_GOAL:
        if sold.merchant == 人物.傲来商人 and "盐" in sold.slots:
            return sold  # 原窗转采购，先看盐。
        task.shop.close()
    elif (scene in RETURN_MARKETS and not sold.cargo and sold.cash < TICKET_GOAL
            and shelves and all(shelves.values()) and clock.quote_valid(sold.opened_at, clock.time(), clock.SECOND_REFRESH)
            and not clock.refresh_wait(clock.time(), switching=True)):
        task.trade.purchase(scene, shelves, sold)
    else:
        task.shop.close()
    return sold.cash


class Market:
    def __init__(self, task):
        self.task = task

    def sample_aolai(self):
        """地府货过境时只看沿路商人的货架，不碰行囊或交易按钮。"""
        task = self.task
        state = resume_trade(folder_for("trades"), clock.time())
        if (state.get("票号") != task.ticket_id
                or not REFERENCE_PRICES["地府"].keys() & (state.get("持货") or {}).keys()):
            return
        pid = 人物.傲来商人
        # 到店立即对话。上次操作延迟开窗时，仍按最早开店时间判断报价是否有效。
        started = None

        def survey(attempt):
            nonlocal started
            if started is None or shop_origin(frame=task.frame) is None:
                started = clock.time()
            slots = task.shop.open(pid, passing=True)
            try:
                if not clock.quote_valid(started, clock.time(), clock.SECOND_REFRESH):
                    raise InteractionTimeout("到店途中报价已刷新，重新开店")
                buy = task.shop.quotes(slots, pid, since=started, fresh=True)
                now = clock.time()
                if not buy or buy.keys() != slots.keys() or not clock.quote_valid(started, now, clock.SECOND_REFRESH):
                    raise InteractionTimeout("傲来货架未采全或报价已刷新")
                record_quotes(task.ticket_id, now, pid, buy, {})
            finally:
                task.shop.close()
            task.log_info(f"沿路傲来商人报价 {buy}，继续去北俱卖货")

        def prepare(attempt, error):
            task.log_info(f"傲来采价未完成，重新核对交易窗和商人菜单：{error}")
            task.next_frame()
            if not task.in_map(地图.傲来国) or task.npc_vision.captcha(task.frame):
                return False
            if shop_origin(frame=task.frame) is not None and not clock.quote_valid(started, clock.time(), clock.SECOND_REFRESH):
                task.shop.close()

        try:
            recover("过境傲来采价", survey, attempts=3, prepare=prepare,
                    errors=(InteractionTimeout, TargetChanged, NavigationBlocked))
        except (InteractionTimeout, TargetChanged, NavigationBlocked) as error:
            # 尚未点击花果山入口，不能让过图超时逻辑误判为已离开傲来。
            raise RuntimeError(f"傲来商人采价未完成，停在傲来国：{error}") from error

    def run(self, key, destination):
        """按首窗实物确定买卖方向。报价变化时最多完整重采一次。"""
        task = self.task
        opened = None
        retry = True
        while True:
            result = _compare(self, key, destination, opened)
            if isinstance(result, ShopSnapshot):
                opened = result
                if not result.cargo and not destination:
                    destination = SELL_TO[WORLD.scene(key)["name"]]
                    task.log_info(f"首店确认空仓，银票 {result.cash}，原窗转采购，目的地{destination}")
                    continue
                if destination and result.cargo:
                    destination = None
                    continue
            elif result is REQUOTE:
                task.log_info("报价变化或跨刷新，重新对话核价")
                opened = None
            else:
                return result
            if not retry:
                raise RuntimeError("报价再次变化或跨刷新，已停止提交")
            retry = False

    def visit(self, pid, cached=None, *, selling=False, slots=None, initial=None,
              since=None, by_shelf=False, compare_with=None):
        """核对当前商人的银票、行囊和缺少的报价，返回本次开窗的快照。"""
        task = self.task
        started = clock.time() if since is None else since
        stock = task.shop.open(pid) if slots is None else slots

        def read(stock, cached, state=None):
            cash, cargo = state if state is not None else task.shop.state(pid)
            view = ShopSnapshot(pid, started, cash, cargo, stock)
            # 跨刷新时交由市场关窗重采。
            if not clock.quote_valid(started, clock.time(), clock.SECOND_REFRESH):
                return view
            if cash >= TICKET_GOAL and not selling:
                return view
            if selling or cargo:
                known = cached["卖价"] if cached and selling else {}
                view.sell = {item: known[item] for item in cargo if item in known}
                market = WORLD.point_scene[pid]
                if not selling or sale_market(cargo) != market["id"]:
                    return view
                urgent = clock.refresh_wait(clock.time(), switching=by_shelf and not compare_with)
                if not by_shelf or not stock or urgent:
                    for item, (slot, _) in cargo.items():
                        if item not in view.sell and sale_market({item: None}) == WORLD.point_scene[pid]["id"]:
                            view.sell[item] = task.shop.quote(item, slot, selling=True)
                            record_price(task.ticket_id, pid, item, view.sell[item], selling=True, since=started)
                if (not by_shelf and market["name"] not in RETURN_MARKETS) or not stock or urgent:
                    return view
            elif pid == 人物.傲来商人 and "盐" in stock and compare_with is not None:
                # 先读盐价，原窗直购或试一件。
                price = task.shop.quote("盐", stock["盐"])
                record_price(task.ticket_id, pid, "盐", price, since=started)
                view.buy["盐"] = price
                if _salt_available(view) or len(stock) == 1:
                    return view
            if cached and cached["买价"].keys() == stock.keys():
                view.buy = cached["买价"] | view.buy
            elif compare_with is not None and stock:
                goods = REFERENCE_PRICES[WORLD.point_scene[pid]["name"]]
                item = next((k for k in goods if k in stock and k not in EXCLUSIVE_GOODS
                             and (not compare_with or k in compare_with)), None)
                # 对方的样品已售罄，不再折返补比。采购只读本店现货。
                if not item and selling:
                    return view
                sample = {item: stock[item]} if item else stock
                view.buy = task.shop.quotes(sample, pid, since=started)
            else:
                view.buy = task.shop.quotes(stock, pid, since=started)
            return view

        def reopen(attempt, error):
            task.next_frame()
            if shop_origin(frame=task.frame) is not None:
                task.shop.close()
            elif (not task.in_map(WORLD.point_scene[pid]["id"]) or task.npc_vision.captcha(task.frame)
                  or task.npc_vision.detect(task.frame, windows_only=True)):
                return False
            if delay := clock.refresh_wait(clock.time()):
                task.sleep(delay)

        def quote(attempt):
            return read(task.shop.open(pid), None) if attempt else read(stock, cached, initial)

        return recover(f"采价 {pid}", quote, prepare=reopen, errors=(InteractionTimeout, TargetChanged))


# 只在确认旧窗已关闭且没有未核实提交时，允许从头采价。
REQUOTE = object()


def _redirect(task, view, key):
    """采购时发现行囊有货，记录真实去向。当地可卖时交还原窗口。"""
    target = sale_market(view.cargo)
    save_trade(folder_for("trades"), clock.time(), task.ticket_id, "前往卖货",
               地图=WORLD.scene(key)["name"], 商人ID=view.merchant, 银票=view.cash,
               持货=holdings(view.cargo), 下一站=WORLD.scene(target)["name"])
    if target == key:
        return view
    task.shop.close()


def _shop_book(shops, start, buying):
    folder = folder_for("prices")
    book = price_book(folder, start, clock.SECOND_REFRESH, selling=False if buying else None)
    partial = set()
    for pid in shops:
        if (not book.get(pid, {}).get("买价") and (prices := shelf_prices(folder, pid, start))
                and prices.keys() - EXCLUSIVE_GOODS):
            book.setdefault(pid, {"卖价": {}})["买价"] = prices
            partial.add(pid)
    return book, partial


def _compare(market, key, destination, opened):
    task = market.task
    scene = WORLD.scene(key)["name"]
    shops = WORLD.market_pair(key)
    start, opened = _begin(task, bool(destination), opened)
    book, partial = _shop_book(shops, start, destination)
    state = resume_trade(folder_for("trades"), start)
    if state.get("票号") != task.ticket_id:
        state = {}
    delay = clock.refresh_wait(start, switching=True)
    nearby = None
    if not opened and (delay or not any(pid in book for pid in shops) or
                       (all(pid in book for pid in shops) and not preferred_seller(*shops, book))):
        nearby = task.nearby_shop(shops)
        if nearby not in shops and state.get("操作") == "卖出":
            nearby = state.get("商人ID")

    def choose_first():
        shelf = book.get(人物.傲来商人, {}).get("买价", {})
        if destination and key == 地图.傲来国 and (
                not shelf or "盐" in shelf
                or (人物.傲来商人 in partial and "盐" not in shelf)):
            return 人物.傲来商人
        return opened.merchant if opened else first_shop(*shops, book, not destination, state, nearby)

    # 大刷后可能很快又到二刷。主动等刷新与窗口意外过期分开处理。
    for attempt in range(3):
        first = choose_first()
        if opened and opened.merchant != first:
            task.shop.close()
            opened = None
        if not attempt and destination and delay and nearby in shops and nearby != first:
            task.log_info(f"换店将跨刷新，原地等待 {delay:.1f} 秒")
            task.sleep(delay)
            start = clock.time()
            book, partial = _shop_book(shops, start, destination)
            first = choose_first()
        task.log_info(f"本轮先查{WORLD.points[first]['name']}")
        by_shelf = (not destination and not clock.refresh_wait(start)
                    and (preferred_seller(*shops, book) is not None
                         or not any(book.get(p, {}).get("卖价") for p in shops)))
        observed = {}
        current = None
        second = shops[1] if first == shops[0] else shops[0]
        for pid in (first, second):
            previous = book.get(pid)
            if current and previous and (previous["买价"] if destination or (by_shelf and current.buy)
                                         else current.cargo.keys() <= previous["卖价"].keys()):
                observed[pid] = previous
                task.log_info(f"复用本轮{WORLD.points[pid]['name']}报价")
                break
            if current:
                task.shop.close()
            other = second if pid == first else first
            reference = observed.get(other, book.get(other, {})).get("买价", {})
            view = market.visit(pid, previous, selling=not destination, since=start,
                                slots=opened.slots if opened else None,
                                initial=(opened.cash, opened.cargo) if opened else None,
                                by_shelf=by_shelf,
                                compare_with=reference if destination or by_shelf else None)
            opened = None
            if destination and view.cash >= TICKET_GOAL:
                task.shop.close()
                return
            if destination and view.cargo:
                return _redirect(task, view, key)
            elif not destination and not view.cargo and not current and scene in SELL_TO and view.cash < TICKET_GOAL:
                return view
            elif not destination and (not view.cargo or sale_market(view.cargo) != key):
                task.shop.close()
                task.log_info("行囊已变化，按最新持货重新判断去向")
                return
            current = view
            now = clock.time()
            direct = destination and _salt_available(view)
            switching = False
            if not direct and (destination or by_shelf):
                if reference:
                    high = higher_shop({pid: view.buy, other: reference})
                    switching = high == (pid if destination else other)
                else:
                    switching = pid == first
            delay = clock.refresh_wait(now, switching=switching)
            valid = clock.quote_valid(start, now, clock.SECOND_REFRESH)
            if not destination and delay >= 4 and valid:
                name = WORLD.points[pid]["name"]
                urgent = {item: {"商人": name, "单价": view.sell[item]}
                          for item, (_, qty) in view.cargo.items()
                          if rush_sale(item, view.sell.get(item), qty, view.cash)}
                if urgent:
                    task.log_info(f"距刷新 {delay-2:.1f} 秒，优先在{name}卖出 {urgent}")
                    if task.trade.sell(view, shops, urgent) is None:
                        return REQUOTE
                    task.shop.close()
                    return
                task.log_info(f"{name}回收价 {view.sell} 未达抢卖条件，等刷新后再比较")
            if delay or not valid:
                task.shop.close()
                if attempt == 2 or (attempt and not valid):
                    raise RuntimeError("重采再次跨刷新，丢弃两家报价")
                task.log_info(f"报价即将或已经刷新，关闭旧窗口，等待 {delay:.1f} 秒后重新对话")
                if delay:
                    task.sleep(delay)
                    now = clock.time()
                start, nearby = now, pid
                book, partial = _shop_book(shops, start, destination)
                break
            if direct:
                price = view.buy["盐"]
                if not can_buy(scene, "盐", price):
                    task.log_info(f"盐单价 {price}，先试一件核对回收价")
                    balance = task.trade.purchase(scene, {pid: {"盐": price}}, view)
                    if balance is None:
                        return REQUOTE
                    return None if balance < view.cash else {}
                task.log_info(f"盐单价 {price}，按最大数量买入，成交后直去长寿村")
                balance = task.trade.buy(pid, "盐", view.slots, view.cash, price, view.opened_at)
                task.shop.close()
                return REQUOTE if balance is None else None
            if view.buy and view.buy.keys() < view.slots.keys():
                partial.add(pid)  # 单价已经逐项保存，不能当成完整货架。
            else:
                partial.discard(pid)
                record_quotes(task.ticket_id, now, pid, view.buy, view.sell, previous)
            observed[pid] = {"买价": view.buy, "卖价": view.sell, "现货": view.slots.keys()}
            if by_shelf:
                previous = previous or {}
                book[pid] = {"买价": view.buy or previous.get("买价", {}),
                             "卖价": {**previous.get("卖价", {}), **view.sell}}
        if len(observed) == 2:
            return _deal(market, current, observed, now, buying=bool(destination),
                         shelf_book=book if by_shelf else None, partial=partial)


def _complete_low(market, view, low):
    """在低价店补齐货架。换店时必须重新核对余额和行囊。"""
    task = market.task
    same = view.merchant == low
    if not same:
        task.shop.close()
    full = market.visit(low, since=view.opened_at,
                        slots=view.slots if same else None, initial=(view.cash, view.cargo) if same else None)
    if full.cargo:
        task.shop.close()
        return None  # 换店发现持货，主流程按最新行囊重新选路。
    if full.cash >= TICKET_GOAL:
        task.shop.close()
        return None
    now = clock.time()
    if not full.buy or not clock.quote_valid(view.opened_at, now, clock.SECOND_REFRESH):
        task.shop.close()
        return REQUOTE
    record_quotes(task.ticket_id, now, low, full.buy, {})
    return full


def _deal(market, view, observed, now, *, buying, shelf_book, partial):
    task = market.task
    point = WORLD.point_scene[view.merchant]
    scene, key = point["name"], point["id"]
    a, b = WORLD.market_pair(key)
    shelves = {pid: data["买价"] for pid, data in observed.items()}
    prices = compare_prices(shelves[a], shelves[b], WORLD.points[a]["name"], WORLD.points[b]["name"])
    sales = {}
    if not buying:
        if partial:
            shelves = {}  # 售清后由采购流程复用本轮单价，只补低价店。
        local = {k: v for k, v in view.cargo.items() if sale_market({k: None}) == key}
        bids = {WORLD.points[pid]["name"]: data["卖价"] for pid, data in observed.items()}
        high = preferred_seller(a, b, shelf_book) if shelf_book is not None else None
        seller = WORLD.points[high]["name"] if high else None
        sales = compare_sales(bids, local, WORLD.points[view.merchant]["name"], high=seller)
        if shelf_book is not None and not high and not local.keys() <= sales.keys():
            task.log_info("同价或无同款，当前店核价卖出")
            sales = {item: {"商人": WORLD.points[view.merchant]["name"], "单价": None} for item in local}
        elif high:
            task.log_info(f"同款货架价较高，整批在{seller}核价卖出")
    _record_state(task.ticket_id, scene, now, view)
    task.log_info(f"{scene}比价 {prices}，行囊高价方 {sales}，当前银票 {view.cash}")
    if not buying:
        result = _sell_and_restock(task, scene, (a, b), sales, view, shelves)
        if result is None:
            return REQUOTE
        return result if isinstance(result, ShopSnapshot) else None
    high = higher_shop(shelves)
    low = (b if high == a else a) if high else view.merchant
    if not high:
        task.log_info("同价或缺货，就地选购，不再换店比价")
    if low in partial:
        view = _complete_low(market, view, low)
        if not isinstance(view, ShopSnapshot):
            return view
        shelves[low] = view.buy
    other = b if low == a else a
    if not high or any(can_buy(scene, k, v) and v <= view.cash for k, v in shelves[low].items()):
        shelves[other] = {}
    if high in partial and shelves[other]:
        # 高价店只读过一个样品。优先用本次看到的货架，避免为售罄商品折返。
        stock = observed[high].get("现货", REFERENCE_PRICES[scene].keys() - EXCLUSIVE_GOODS)
        cash = task.trade.purchase(scene, shelves, view, stock)
    else:
        cash = task.trade.purchase(scene, shelves, view)
    if cash is None:
        return REQUOTE if not clock.order_valid(view.opened_at) else None
    if cash >= view.cash and cash < TICKET_GOAL:
        task.log_info(f"{scene}本轮未成交，银票 {cash}，候选报价 {shelves}，基准价 {REFERENCE_PRICES[scene]}")
        return prices
