"""交易决策只依赖报价和时间，不操作游戏。金额单位为两。"""
from dataclasses import dataclass
from fractions import Fraction

from mhxy.config.goods import (BONUS_PERCENT, CAPACITY, REFERENCE_PRICES, RUSH_SELL_PERCENT,
                               SELL_TO, TICKET_GOAL, TRAVEL_SECONDS, TRIAL_GAP_PERCENT, can_buy)


def market_cycle(timestamp):
    """每十分钟的第 10 秒大刷。"""
    return int(timestamp - 10) // 600


def until_refresh(now):
    """距下一次大刷的秒数，刚刷新时返回完整一轮。"""
    return 600 - (now - 10) % 600


def phase(timestamp, seconds, second_refresh):
    """根据出发时间和耗时秒数判断是否跨过二刷或大刷。"""
    if second_refresh is None or seconds is None:
        return "时间未知"
    minute, second = map(int, second_refresh.split(":"))
    if not (0 <= minute < 10 and 0 <= second < 60):
        raise ValueError("二刷时间格式应为 00:00 到 09:59")
    elapsed = (timestamp - 10) % 600
    refresh = (minute*60 + second - 10) % 600
    if elapsed + seconds >= 600:
        return "跨大刷"
    if elapsed >= refresh:
        return "二刷后"
    return "跨二刷" if elapsed + seconds >= refresh else "二刷前"


def quote_valid(start, now, second_refresh):
    """已开的交易窗口不会跟随大刷或二刷更新。"""
    return (market_cycle(start) == market_cycle(now)
            and phase(start, 0, second_refresh) == phase(now, 0, second_refresh))


@dataclass(frozen=True)
class Order:
    merchant: str  # 报价方，与传入报价表的键一致
    item: str  # 游戏商品名称
    price: int  # 每件银两
    quantity: int | None  # 未读到数量时保留 None，仍可比较单价

    @property
    def total(self):
        """数量已知时计算总价，未知时不推算。"""
        return self.price * self.quantity if self.quantity is not None else None


def rush_sale(item, price, quantity, cash):
    """刷新前只抢卖能交票或达到高价线的货物。"""
    if not price or price <= 0:
        return False
    if quantity and cash + quantity * price >= TICKET_GOAL:
        return True
    base = next((goods[item] for goods in REFERENCE_PRICES.values() if item in goods), None)
    return base is not None and price * 100 >= base * RUSH_SELL_PERCENT


def best_sale(quotes, item, quantity):
    """卖价必须来自实际行囊报价，不能从货架买价反推。"""
    if type(quantity) is not int or quantity <= 0:
        quantity = None
    offers = (Order(shop, item, prices[item], quantity) for shop, prices in quotes.items()
              if type(prices.get(item)) is int and prices[item] > 0)
    return max(offers, key=lambda order: order.price, default=None)


def higher_shop(quotes):
    """两家同款商品至少有一项价差，且价差方向一致，才区分高低店。"""
    if len(quotes) != 2:
        return None
    (a, left), (b, right) = quotes.items()
    higher = {a if left[k] > right[k] else b for k in left.keys() & right.keys()
              if left[k] and right[k] and left[k] != right[k]}
    return higher.pop() if len(higher) == 1 else None


def preferred_seller(a, b, book):
    """货架价只用于选店，任何同阶段实测回收价反例都取消推断。"""
    if a not in book or b not in book:
        return None
    high = higher_shop({p: book[p]["买价"] for p in (a, b)})
    if high is None:
        return None
    low = b if high == a else a
    bids = book[high]["卖价"]
    if any(bids[item] < price for item, price in book[low]["卖价"].items() if item in bids):
        return None
    return high


def buy_offers(scene, quotes, active=None, cargo=(), *, cash=None, remaining=CAPACITY):
    """筛选并排序候选，返回按购买优先级排列的单价、商人 ID 和商品名。"""
    if remaining <= 0:
        return []
    base = REFERENCE_PRICES[scene]
    full = cash is not None and cash >= remaining * min(base.values())
    offers = [(price, pid, item) for pid, prices in quotes.items()
              for item, price in prices.items()
              if can_buy(scene, item, price)
              and (cash is None or price <= cash)
              and not (item == "盐" and item in cargo)
              and (scene != "傲来国" or item == "盐" or len(quotes) == 2)]
    high = higher_shop(quotes)

    def priority(row):
        price, pid, item = row
        # 无实测回收价时，以整批相对基准价的差额估算，不把货值当利润。
        count = min(remaining, cash // price) if full else 0
        saving = (base[item] - price) * count
        return (-BONUS_PERCENT.get((item, SELL_TO[scene]), 0), -saving, pid == high,
                price / base[item], -price if full else price, pid != active)

    return sorted(offers, key=priority)


def trial_items(scene, offers, cash, now, refresh):
    """只比较同店低于基准价且折扣接近的商品。"""
    if not offers or phase(now, 0, refresh) != "二刷后":
        return {}
    first, shop, item = offers[0]
    base = REFERENCE_PRICES[scene]
    if item == "盐" or first >= base[item]:
        return {}
    ratio = Fraction(first, base[item])
    gap = Fraction(TRIAL_GAP_PERCENT, 100)
    prices = {name: price for price, pid, name in offers
              if pid == shop and price < base[name] and abs(Fraction(price, base[name]) - ratio) <= gap
              and not any(k == name and p < price for p, _, k in offers)}
    if (len(prices) < 2 or sum(prices.values()) + max(prices.values()) > cash
            or until_refresh(now) <= 15 + 10 * len(prices)):
        return {}
    # 试买也占货位。本可满载时，不能因试买挤掉其余货物的预算。
    cheapest = min(p for p, _, _ in offers)
    if cheapest * CAPACITY <= cash < sum(prices.values()) + (CAPACITY-len(prices))*cheapest:
        return {}
    return prices


def first_shop(scene, a, b, book, selling, state):
    """先补缺价。两家都有报价时直接去成交方，现场仍核对余额和持货。"""
    cargo = state.get("持货") or {}
    cash = state.get("银票")
    if selling and (high := preferred_seller(a, b, book)):
        return high
    if scene == "傲来国" and not selling:
        # 能整车买盐才直接去盐店，混买按下方的整批计划选店。
        salt = [(price, pid) for pid in (a, b)
                if can_buy(scene, "盐", price := book.get(pid, {}).get("买价", {}).get("盐"))
                and cash is not None and CAPACITY * price <= cash]
        if salt:
            return min(salt, key=lambda row: row[0])[1]
    for pid in (a, b):
        if pid not in book or (selling and not cargo.keys() <= book[pid]["卖价"].keys()):
            return pid
    if selling:
        if cargo:
            item = next(iter(cargo))
            return max((a, b), key=lambda pid: book[pid]["卖价"][item])
        return a
    offers = buy_offers(scene, {pid: book[pid]["买价"] for pid in (a, b)}, cash=cash)
    if cash is not None:
        orders = purchase_basket(scene, offers, cash, CAPACITY)
        if orders:
            return orders[0].merchant
    return offers[0][1] if offers else a


def purchase_basket(scene, offers, cash, capacity, estimates=None):
    """每种货只取最低实价。试买后用本地回收价翻倍估价，未知时用基准价。"""
    estimates = estimates or {}
    cheapest = {}
    for price, pid, item in offers:
        if price <= cash and can_buy(scene, item, price) and (item not in cheapest or price < cheapest[item][0]):
            cheapest[item] = price, pid
    candidates = []
    for item, (price, pid) in cheapest.items():
        estimate = estimates.get(item, REFERENCE_PRICES[scene][item])
        if estimate <= price:
            continue
        bonus = BONUS_PERCENT.get((item, SELL_TO[scene]), 0)
        gain = estimate * (100 + bonus) // 100 - price
        candidates.append(dict(商人=pid, 商品=item, 单价=price, 数量上限=capacity, 参考差价=gain))
    return best_basket(candidates, cash, capacity)


def compare_prices(first, second, left="长安货商", right="长安商人"):
    """逐项对比两家都有报价的商品，同价时不指定低价方。"""
    return {name: {left: first[name], right: second[name],
                   "低价方": "同价" if first[name] == second[name] else
                   (left if first[name] < second[name] else right)}
            for name in first if name in second}


def compare_sales(resale, cargo, active, *, high=None):
    """高价店收整批货，已知实价作为下限。无法判断店别时逐件比价。"""
    if len(resale) != 2:
        return {}
    preferred = {active: resale[active], **resale}
    sales = {}
    for item, (_, quantity) in cargo.items():
        offer = best_sale(preferred, item, quantity)
        if high:
            sales[item] = {"商人": high, "单价": offer.price if offer else None}
            continue
        if not all(type(prices.get(item)) is int and prices[item] > 0 for prices in resale.values()):
            continue
        sales[item] = {"商人": offer.merchant, "单价": offer.price,
                       "数量": offer.quantity, "金额": offer.total}
    return sales


def plan_buy(scene, destination, quotes, cash, *, timestamp, second_refresh=None,
             resale=None, carried=0, inventory=None, goal=None):
    """比较同轮两家货架。resale 是各商人本地实测卖价，inventory 是余货件数。"""
    if scene == destination or destination not in REFERENCE_PRICES:
        raise ValueError("需要不同的买入地和卖出地")
    base = REFERENCE_PRICES[scene]
    seconds = TRAVEL_SECONDS.get((scene, destination))
    stage = phase(timestamp, seconds, second_refresh)
    result = {"目的地": destination, "预计路程秒": seconds, "阶段": stage, "候选": [], "排除": {}}
    if type(cash) is not int or cash <= 0 or type(carried) is not int or not 0 <= carried < CAPACITY:
        result["原因"] = "银票或可用容量不足"
        return result
    if goal and cash >= goal:
        result["原因"] = "已达交票金额"
        return result
    if len(quotes) != 2 or not all(quotes.values()):
        result["原因"] = "缺少两家商人的完整报价"
        return result
    capacity = CAPACITY - carried
    resale = resale or {}
    for item, benchmark in base.items():
        offers = [(prices[item], shop) for shop, prices in quotes.items() if item in prices]
        if not offers:
            continue
        if any(type(p) is not int or not 3*benchmark <= 4*p <= 6*benchmark for p, _ in offers):
            result["排除"][item] = "买价超出攻略波动范围，需重新核价"
            continue
        if inventory is not None:
            offers = [(p, shop) for p, shop in offers
                      if inventory.get(shop, {}).get(item, 0) > 0]
            if not offers:
                result["排除"][item] = "无库存"
                continue
        price, merchant = min(offers)
        if price >= benchmark:
            result["排除"][item] = "买价不低于基准"
            continue
        count = min(cash // price, capacity)
        if inventory is not None:
            count = min(count, inventory.get(merchant, {}).get(item, 0))
        if count <= 0 or item == "衣甲":
            result["排除"][item] = "不采购衣甲" if item == "衣甲" else "余货或银票不足"
            continue
        local = resale.get(merchant, {})
        sell = local.get(item)
        if stage == "二刷后" and (not sell or sell*2 <= price):
            result["排除"][item] = "缺少本地卖价" if not sell else "卖价翻倍未超过买价"
            continue
        if item == "木料":
            ratios = {k: 2*local[k]/p for k, p in quotes[merchant].items() if p and local.get(k)}
            if not (stage == "二刷前" and goal and cash*5 == goal*4 and base.keys() <= ratios.keys()
                    and ratios["鹿茸"] < 1.1 and ratios[item] > max(1.2, ratios["符"]*1.5)
                    and all(ratios[item] > ratios[k] for k in base if k != item)):
                result["排除"][item] = "木料条件不齐"
                continue
        bonus = 10 if item == "纸钱" else BONUS_PERCENT.get((item, destination), 0)
        # 距离和目的地溢价未知。只计算排序参考，绝不代替实际出售报价。
        estimate = (sell*2 if stage == "二刷后" else
                    price*105//100 if stage == "二刷前" else benchmark)
        estimate = estimate*(100+bonus)//100
        if not bonus and item not in ("夜明珠", "木料"):
            estimate = min(estimate, benchmark*18//10)
        result["候选"].append({"商人": merchant, "商品": item, "单价": price, "数量上限": count,
                             "金额上限": count*price, "加成%": bonus, "参考差价": estimate-price})
    # 资金受限时看单位本金收益，足够装满时看单件差价。
    def score(row):
        gain, price = row["参考差价"], row["单价"]
        full = row["数量上限"] == capacity
        return full, gain if full else gain/price, row["金额上限"]

    result["候选"].sort(key=score, reverse=True)
    basket = best_basket(result["候选"], cash, capacity)
    result["采购建议"] = [{"商人": o.merchant, "商品": o.item, "单价": o.price,
                         "数量": o.quantity, "金额": o.total} for o in basket]
    result["合计件数"] = sum(order.quantity for order in basket)
    result["余票"] = cash - sum(order.total for order in basket)
    return result


def best_basket(candidates, cash, capacity):
    """最多四种货、19 件。依次最大化件数、参考总差价、投入金额。"""
    best = (0, 0, 0)
    basket = []

    def search(index, cost, count, profit, orders):
        nonlocal best, basket
        if index == len(candidates) or count == capacity:
            if (count, profit, cost) > best:
                best, basket = (count, profit, cost), orders
            return
        row = candidates[index]
        price = row["单价"]
        limit = min(row["数量上限"], (cash-cost)//price, capacity-count)
        # 件数优先，最后一种货只需评估能装下的最大数量。
        for n in ((limit,) if index+1 == len(candidates) else range(limit, -1, -1)):
            batch = orders + [Order(row["商人"], row["商品"], price, n)] if n else orders
            search(index+1, cost+price*n, count+n, profit+n*row["参考差价"], batch)

    search(0, 0, 0, 0, [])
    return basket
