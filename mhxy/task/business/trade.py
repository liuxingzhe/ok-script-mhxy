"""买卖执行，确认后记录成交。"""
import numpy as np

from mhxy.config.goods import CAPACITY, TICKET_GOAL, can_buy
from mhxy.core.checks import stable, text_at
from mhxy.core.diagnostics import save_timeout
from mhxy.core.interaction.click import DIALOG, SHOP, dialog_roi, shop_box
from mhxy.core.interaction.window import close_receipt
from mhxy.core.navigation.world import WORLD
from mhxy.core.recovery import InteractionTimeout, recover
from mhxy.core.vision.digits import amount, stock_count
from mhxy.core.vision.window import shop_origin
from mhxy.task.business import clock
from mhxy.task.business.records import folder_for, price_book, record_price, save_trade
from mhxy.task.business.route import sale_market
from mhxy.task.business.shop import ShopSnapshot, cargo_slots, holdings, selected_price, shop_numbers
from mhxy.task.business.strategy import (
    buy_offers, cheaper_missing, higher_shop, premium_trial, purchase_basket, rush_sale, trial_items, trial_window,
)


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


class Trade:
    def __init__(self, task):
        self.task = task

    def sell(self, current: ShopSnapshot, shops, sales):
        """只执行卖出并交还当前窗口。报价失效时关窗并返回 None。"""
        active, quoted_at = current.merchant, current.opened_at
        cash, cargo, slots = current.cash, current.cargo, current.slots
        task = self.task
        if not sales:
            task.shop.close()
            raise RuntimeError("未取得两家收购价")
        # 同一商人的商品一起卖，优先在当前窗口完成。
        current_name = WORLD.points[active]["name"]
        for item, offer in sorted(sales.items(), key=lambda pair: pair[1]["商人"] != current_name):
            pid = next(p for p in shops if WORLD.points[p]["name"] == offer["商人"])
            if active != pid:
                task.shop.close()
                slots = task.shop.open(pid)
                active = pid
                cargo = None
            if cargo is None:
                cash, cargo = task.shop.state(pid)
            if item not in cargo:
                task.log_info(f"行囊已无{item}，跳过卖出")
                continue
            slot = cargo[item][0]
            price = task.shop.quote(item, slot, selling=True)
            record_price(task.ticket_id, pid, item, price, selling=True, since=quoted_at)
            if quoted_at is not None:
                now = clock.time()
                delay = clock.refresh_wait(now)
                if not clock.quote_valid(quoted_at, now, clock.SECOND_REFRESH) or (
                        delay and (delay < 4 or not rush_sale(item, price, cargo[item][1], cash))):
                    task.shop.close()
                    if delay:
                        task.sleep(delay)
                    return None
            if offer["单价"] is not None and price < offer["单价"]:
                task.log_info(f"{item}收购价降至{price}，重新比较两家报价")
                task.shop.close()
                return None
            origin = shop_origin(frame=task.frame)
            if origin is None:
                raise RuntimeError("卖出前交易窗口未确认")
            dx, dy = origin
            if cargo[item][1] != 1:
                select_max(task, origin, selling=True)

            def ready():
                if (shop_origin(frame=task.frame) != origin
                        or selected_price(task.frame, (), slot, selling=True, origin=origin) != price
                        or cargo_slots(task.frame, (), task.npc_vision, target=item, origin=origin).get(item, (-1,))[0] != slot):
                    return None
                count = order_quantity(task.frame, origin, price, selling=True)
                return count if cargo[item][1] in (None, count) else None

            quantity = task._wait(stable(ready), f"未确认卖出{item}的数量和总额", timeout=3)
            if quoted_at is not None and not clock.order_valid(quoted_at):
                task.shop.close()
                return None
            task._click_once(shop_box(dx, dy, "sell_confirm", "确定卖出"), "确定卖出")
            before = cash
            cash = self.balance(pid, before=cash, selling=True, item=item)
            # 银票已增加，成交已确认。即使行囊复核超时，也要保存这笔成交。
            sold_at = clock.time()
            remaining = None
            try:
                _, cargo = task.shop.state(pid, record=False)
                remaining = holdings(cargo)
            finally:
                save_trade(folder_for("trades"), sold_at, task.ticket_id, "卖出",
                           地图=WORLD.point_scene[pid]["name"], 商人ID=pid, 商品=item,
                           单价=price, 成交前银票=before, 银票=cash, 持货=remaining)
            if cash - before != price * quantity:
                raise InteractionTimeout(f"{item}实际入账与卖出总额不符，已记账，停止追加")
            if cash >= TICKET_GOAL:
                break
        return ShopSnapshot(active, quoted_at, cash, cargo, slots)

    def trial(self, pid, prices, slots, cash, quoted_at, existing=()):
        """同店各买一件，留在包里随货运走。右侧只读取单价。"""
        task = self.task
        if not clock.order_valid(quoted_at) or not trial_window(clock.time(), clock.SECOND_REFRESH, len(prices)):
            return cash, set(), None
        book = price_book(folder_for("prices"), quoted_at, clock.SECOND_REFRESH, selling=True)
        bids = book.get(pid, {}).get("卖价", {})
        bought = set()
        for item, price in prices.items():
            if item in bids:
                continue
            if item not in slots or not clock.order_valid(quoted_at) or clock.refresh_wait(clock.time()):
                return cash, bought, None
            live = task.shop.quote(item, slots[item])
            record_price(task.ticket_id, pid, item, live, since=quoted_at)
            if live != price:
                return cash, bought, None
            balance = self.buy(pid, item, slots, cash, live, quoted_at, quantity=1)
            if balance is None:
                return cash, bought, None
            cash = balance
            bought.add(item)
        if bought:
            balance, bag = task.shop.state(pid, record=False)
            if balance != cash or bag.keys() != bought.union(existing):
                raise InteractionTimeout("试买后银票或行囊不符，保留成交记录，停止追加")
            for item in prices:
                if item not in bought:
                    continue
                if not clock.order_valid(quoted_at):
                    return cash, bought, None
                bids[item] = task.shop.quote(item, bag[item][0], selling=True)
                record_price(task.ticket_id, pid, item, bids[item], selling=True, since=quoted_at)
        estimates = {item: 2 * bids[item] for item in prices}
        margins = {item: estimates[item] - price for item, price in prices.items()}
        task.log_info(f"{pid} 试价买入价 {prices}，本地回收价 {bids}，加成前预计每件利润 {margins}")
        return cash, bought, estimates

    def purchase(self, scene, shelves, current: ShopSnapshot, high_stock=None):
        """按可用资金和剩余货位逐笔执行，每次扣款后重算。"""
        active, quoted_at = current.merchant, current.opened_at
        cash, cargo, slots = current.cash, current.cargo, current.slots
        task = self.task
        high = higher_shop(shelves)
        missing = set()
        if high and not cargo:
            low = next(pid for pid in shelves if pid != high)
            missing = cheaper_missing(scene, shelves[low], shelves[high] if high_stock is None else high_stock)
            if missing:
                shelves = {low: shelves[low], high: {}}
        purchased = sum(qty or 0 for _, qty in cargo.values())
        offers = buy_offers(scene, shelves, active, cargo,
                            cash=cash, remaining=CAPACITY - purchased)
        compare = not cargo
        estimates = {}
        expected = set(cargo)
        before_second = clock.phase(quoted_at, 0, clock.SECOND_REFRESH) == "二刷前"
        probe = premium_trial(scene, shelves, cash, quoted_at, clock.SECOND_REFRESH) if compare else None

        def restock(pid, prices):
            available = [(p, pid, k) for k, p in prices.items() if can_buy(scene, k, p) and p <= cash]
            trial = None if available else premium_trial(scene, {pid: prices}, cash, quoted_at, clock.SECOND_REFRESH)
            return available, trial

        while offers or probe or missing:
            capacity = CAPACITY - purchased
            basket = [probe] if probe else purchase_basket(
                scene, offers, cash, capacity, estimates, before_second=before_second)
            if not basket:
                if (not missing or not capacity or not cash or not clock.order_valid(quoted_at)
                        or clock.refresh_wait(clock.time(), switching=True)):
                    break
                if active != high:
                    if active:
                        task.shop.close()
                    slots = task.shop.open(high)
                    active = high
                balance, bag = task.shop.state(high)
                if balance != cash or set(bag) != expected or not clock.order_valid(quoted_at):
                    task.shop.close()
                    return None
                stock = {k: slot for k, slot in slots.items() if k in missing}
                if not stock:
                    break
                missing.clear()
                task.log_info(f"低价店无合适追加订单，在{high}只查缺货品种 {list(stock)}")
                prices = task.shop.quotes(stock, high, since=quoted_at, fresh=True)
                shelves = {high: prices}
                offers, probe = restock(high, prices)
                compare = True
                continue
            order = next((o for o in basket if o.merchant == active), basket[0])
            pid, item, price = order.merchant, order.item, order.price
            if not probe:
                offers.remove((price, pid, item))
            if not clock.order_valid(quoted_at):
                if active:
                    task.shop.close()
                return cash if expected else None
            if active != pid:
                if active:
                    task.shop.close()
                slots = task.shop.open(pid)
                active = pid
                balance, cargo = task.shop.state(pid)
                if set(cargo) != expected:
                    task.log_info("换店时行囊已变化，重新判断买卖方向")
                    task.shop.close()
                    return None
                if balance != cash:
                    cash = balance
                    if probe:
                        probe = premium_trial(scene, shelves, cash, quoted_at, clock.SECOND_REFRESH)
                    else:
                        offers.insert(0, (price, pid, item))
                    continue
            if cash >= TICKET_GOAL:
                save_trade(folder_for("trades"), clock.time(), task.ticket_id, "核对",
                           地图=scene, 商人ID=pid, 银票=cash)
                break
            trial = {item: price} if probe else {}
            probe = None
            if item not in slots or cash < price:
                continue
            if compare:
                rows = [(price, pid, item), *offers]
                if trial:
                    rows.extend((p, pid, k) for k, p in shelves[pid].items()
                                if k != item and k in slots and can_buy(scene, k, p, trial=True))
                trial = trial_items(scene, rows, cash, quoted_at, clock.SECOND_REFRESH) or trial
            compare = False
            if trial:
                cash, bought, estimates = self.trial(pid, trial, slots, cash, quoted_at, expected)
                expected.update(bought)
                purchased += len(bought)
                if estimates is None or not clock.order_valid(quoted_at):
                    task.shop.close()
                    return cash if bought else None
                if item == "盐" and estimates[item] <= price:
                    task.log_info(f"盐估价 {estimates[item]} 不高于买价 {price}，不追加，改看本店其他商品")
                    rest = {k: slot for k, slot in slots.items() if k != item}
                    prices = task.shop.quotes(rest, pid, since=quoted_at) if rest else {}
                    shelves = {pid: prices}
                    offers, probe = restock(pid, prices)
                    compare = True
                    continue
                offers = [(trial[k], pid, k) for k in trial] + [row for row in offers if row[2] not in trial]
                continue
            live = task.shop.quote(item, slots[item])
            if not clock.order_valid(quoted_at):
                task.shop.close()
                return cash if expected else None
            record_price(task.ticket_id, pid, item, live, since=quoted_at)
            if not can_buy(scene, item, live, estimate=estimates.get(item)) or live > price:
                task.log_info(f"{item}报价 {price}，现价 {live}，跳过涨价商品")
                continue
            if live < price:
                offers.insert(0, (live, pid, item))
                continue
            task.log_info(f"本批计划 {[(o.item, o.quantity) for o in basket]}，预计余票 {cash-sum(o.total for o in basket)}")
            # 只有需要为其他商品保留预算时才手动填数量。
            options = {"capacity": capacity} if purchased else {}
            if not can_buy(scene, item, live):
                options["estimate"] = estimates[item]
            if order.quantity < min(capacity, cash // live):
                options["quantity"] = order.quantity
            balance = self.buy(pid, item, slots, cash, live, quoted_at, **options)
            missing.clear()
            if balance is None and not clock.order_valid(quoted_at):
                task.shop.close()
                return cash if expected else None
            if balance is not None:
                expected.add(item)
                count, remainder = divmod(cash - balance, live)
                cash = balance
                if remainder or not 0 < count <= capacity:
                    task.log_info("成交件数未确认，停止补货并保留本次成交")
                    break
                purchased += count
                if cash <= 0 or purchased >= CAPACITY:
                    break
        if active:
            task.shop.close()
        return cash

    def buy(self, pid, item, slots, cash, price, quoted_at, *, quantity=None, capacity=CAPACITY, estimate=None):
        """核对买入单后只提交一次。quantity 用于试买和需要预留预算的混合采购。"""
        task = self.task
        trial = quantity == 1 and trial_window(quoted_at, clock.SECOND_REFRESH)
        if not can_buy(WORLD.point_scene[pid]["name"], item, price, estimate=estimate, trial=trial) or price > cash:
            return None
        origin = shop_origin(frame=task.frame)
        if origin is None:
            return None
        dx, dy = origin
        if quantity is None:
            select_max(task, origin)
        elif not 1 <= quantity <= capacity or quantity * price > cash:
            return None
        elif quantity > 1:
            task._click_once(shop_box(dx, dy, "buy_input", "买入数量"), "买入数量")
            task.executor.interaction.enter_quantity(origin, quantity)
            task.executor.reset_scene()

        def order():
            if (shop_origin(frame=task.frame) != origin or selected_price(task.frame, (), slots[item], origin=origin) != price
                    or (task.shop.stock(origin=origin, target=item) or {}).get(item) != slots[item]):
                return None
            count = order_quantity(task.frame, origin, price)
            limit = min(capacity, cash // price)
            if not count or count > limit or (quantity is not None and count != quantity):
                return None
            if quantity is None and count < limit:
                x = dx + 58 + 51 * slots[item]
                if stock_count(task.frame[dy+69:dy+90, x:x+37]) != count:
                    return None
            return count if amount(task.frame[dy+390:dy+414, dx+195:dx+307]) == cash else None

        confirmed = task.wait_until(stable(order), time_out=3, settle_time=0)
        if not confirmed:
            reason = f"{item}买入单未确认，单价 {price}，数量 {quantity or '最大'}，银票 {cash}"
            save_timeout(task.frame, reason, task.npc_vision)
            task.log_info(reason)
            return None
        if not clock.order_valid(quoted_at):
            return None
        task._click_once(shop_box(dx, dy, "buy_confirm", "确定买入"), "确定买入")
        balance = self.balance(pid, before=cash, item=item)
        save_trade(folder_for("trades"), clock.time(), task.ticket_id, "买入",
                   地图=WORLD.point_scene[pid]["name"], 商人ID=pid, 商品=item,
                   单价=price, 成交前银票=cash, 银票=balance, 下一站=WORLD.scene(sale_market({item: None}))["name"])
        if cash - balance != confirmed * price:
            raise InteractionTimeout(f"{item}实际扣款与计划总额不符，已记账，停止追加")
        task.log_info(f"{item}买入 {confirmed} 件，单价 {price}，最新银票 {balance}")
        return balance

    def balance(self, pid, before=None, *, selling=False, item=None):
        """核对成交后的银票变化，恢复时只复核结果，避免再次提交。"""
        task = self.task
        dismissed = False
        attempts = 0

        def read():
            nonlocal dismissed, attempts
            attempts += 1
            origin = shop_origin(frame=task.frame)
            if before is not None:
                dialogs = [h for h in task.npc_vision.detect(task.frame, windows_only=True) if h["name"] == "对话窗口"]
                boxes = task.ocr(**dialog_roi("trade_receipt")) if dialogs or not origin or attempts >= 3 else ()
                task.shop.check_notice(boxes)
                receipt = text_at(boxes, r"卖出了|出售成功|卖出成功|买入了|买到了|购买了|买下了|购得|购买成功|交易成功|你花费了", DIALOG["trade_receipt"])
                if receipt or dialogs:
                    if not dismissed:
                        dismissed = close_receipt(task, receipt, "卖出" if selling else "买入", dialogs)
                    return None
            values = shop_numbers((), {}, task.frame, task.npc_vision, origin=origin)
            if values and (before is None or (values[0] > before if selling else values[0] < before)):
                return (values[0],)  # 余额为零也是有效结果

        def balance(attempt):
            return task._wait(stable(read), f"{WORLD.points[pid]['name']}银票未确认", timeout=8)[0]

        def reconcile(attempt, error):
            if item is None or before is None:
                return None
            cash, cargo = task.shop.state(pid, record=False)
            changed = cash > before if selling else cash < before
            if changed and (item in cargo) != selling:
                return cash
            raise InteractionTimeout(f"{item}银票与行囊未能确认成交，停止重复提交")

        return recover(f"成交核对 {pid}", balance, attempts=1, verify=reconcile)
