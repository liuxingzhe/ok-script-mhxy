"""交易决策只依赖报价和时间，不操作游戏。金额单位为两。"""
from dataclasses import dataclass
from fractions import Fraction

from mhxy.config.goods import (
    BONUS_PERCENT, CAPACITY, REFERENCE_PRICES, RUSH_SELL_PERCENT, SELL_TO, TICKET_GOAL, TRIAL_GAP_PERCENT,
    EXCLUSIVE_GOODS, PRE_REFRESH_MIN_RETURN, can_buy,
)
from mhxy.task.business.clock import phase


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
    higher = {a if left[k] > right[k] else b for k in (left.keys() & right.keys()) - EXCLUSIVE_GOODS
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


def lowest_offers(offers):
    """每件货保留最低报价。同价沿用调用方的店铺顺序，避免无谓换店。"""
    lowest = {}
    for price, shop, item in offers:
        if item not in lowest or price < lowest[item][0]:
            lowest[item] = price, shop
    return lowest


def trial_window(now, refresh, count=1):
    """仅使用二刷后新开的窗口，给试买、核价和追加留出时间。"""
    seconds = 15 + 10 * count
    return phase(now, seconds, refresh) == "二刷后"


def premium_trial(scene, shelves, cash, now, refresh):
    """优先试特产，预算充足看单价，普通预算看相对溢价。"""
    if not trial_window(now, refresh):
        return None
    high = higher_shop(shelves)
    base = REFERENCE_PRICES[scene]
    choices = []
    for pid, prices in shelves.items():
        if pid == high:
            continue
        for item, price in prices.items():
            if not can_buy(scene, item, price, trial=True):
                continue
            if item == "盐" and price <= cash and can_buy(scene, item, price):
                return None
            if not can_buy(scene, item, price) and 2 * price <= cash:
                choices.append(Order(pid, item, price, 1))
    full = cash >= CAPACITY * min(base.values())
    return min(choices, key=lambda o: (-BONUS_PERCENT.get((o.item, SELL_TO[scene]), 0),
                                       -o.price if full else 0,
                                       o.price / base[o.item]), default=None)


def trial_items(scene, offers, cash, now, refresh):
    """银票充足时比较高单价与高差价商品，普通预算只比较折扣接近的商品。"""
    if not offers:
        return {}
    first, shop, item = offers[0]
    base = REFERENCE_PRICES[scene]
    if item == "盐":
        return {}
    lowest = lowest_offers(offers)
    if first >= base[item]:
        # 超基准价先各试一件，至少留出一次追加的预算和时间。
        prices = {item: first}
        for name, (price, pid) in sorted(lowest.items(), key=lambda row: row[1][0] / base[row[0]]):
            if pid != shop or name in (item, "盐") or price < base[name]:
                continue
            if (sum(prices.values()) + price + max(price, *prices.values()) <= cash
                    and trial_window(now, refresh, len(prices) + 1)):
                prices[name] = price
        if len(prices) > 1:
            return prices
    if cash >= CAPACITY * min(base.values()) and trial_window(now, refresh, 2):
        others = [(p, k) for k, (p, pid) in lowest.items()
                  if pid == shop and k not in (item, "盐") and first + p + max(first, p) <= cash]
        if others:
            # 首选已是高单价时，拿预计单件差价最大的另一款对照。
            price, name = max(others, key=lambda row: (row[0] if row[0] > first else 0, base[row[1]] - row[0]))
            return {item: first, name: price}
    if first >= base[item]:
        return {}
    ratio = Fraction(first, base[item])
    gap = Fraction(TRIAL_GAP_PERCENT, 100)
    prices = {name: price for price, pid, name in offers
              if pid == shop and price == lowest[name][0] and price < base[name]
              and abs(Fraction(price, base[name]) - ratio) <= gap}
    cost = sum(prices.values())
    if (len(prices) < 2 or cost + max(prices.values()) > cash
            or not trial_window(now, refresh, len(prices))):
        return {}
    return prices


def cheaper_missing(scene, low, high_stock):
    """低价店只剩贵货时，另一家只看缺失的低单价货。"""
    base = REFERENCE_PRICES[scene]
    if not low or any(can_buy(scene, item, price) for item, price in low.items()):
        return set()
    floor = min(base[item] for item in low)
    return {item for item, value in base.items() if value < floor and item not in low
            and item in high_stock}


def first_shop(a, b, book, selling, state, nearby=None):
    """先补缺价。两家都有报价时直接去成交方，现场仍核对余额和持货。"""
    cargo = state.get("持货") or {}
    if high := preferred_seller(a, b, book):
        return high if selling else (b if high == a else a)
    if selling and cargo and any(book.get(p, {}).get("卖价") for p in (a, b)):
        for pid in (a, b):
            if not cargo.keys() <= book.get(pid, {}).get("卖价", {}).keys():
                return pid
        return max((a, b), key=lambda pid: book[pid]["卖价"][next(iter(cargo))])
    missing = [pid for pid in (a, b) if not book.get(pid, {}).get("买价")]
    if len(missing) == 1:
        return missing[0]
    return nearby if nearby in (a, b) else a


def candidate(shop, item, price, limit, estimate, bonus):
    gain = estimate * (100 + bonus) // 100 - price
    return {"商人": shop, "商品": item, "单价": price, "数量上限": limit,
            "金额上限": limit * price, "加成%": bonus, "参考差价": gain}


def purchase_basket(scene, offers, cash, capacity, estimates=None, *, before_second=False):
    """实地采购优先使用试买估价，未试买的商品按基准价估算收益。"""
    estimates = estimates or {}
    values = REFERENCE_PRICES[scene] | estimates
    valid = ((price, shop, item) for price, shop, item in offers
             if can_buy(scene, item, price, estimate=estimates.get(item)) and price <= cash)
    candidates = [
        candidate(shop, item, price, capacity, values[item], BONUS_PERCENT.get((item, SELL_TO[scene]), 0))
        for item, (price, shop) in lowest_offers(valid).items()
    ]
    if before_second:
        candidates = [row for row in candidates
                      if row["参考差价"] * 100 >= row["单价"] * PRE_REFRESH_MIN_RETURN]
    return best_basket(candidates, cash, capacity)


def best_basket(candidates, cash, capacity):
    """最大化整批预计利润，同利润优先多带货，再选成本低的方案。"""
    best = (0, 0, 0)
    quantities = ()

    def search(index, cost, count, profit, amounts):
        nonlocal best, quantities
        if index == len(candidates) or count == capacity:
            score = profit, count, -cost
            if score > best:
                best, quantities = score, amounts
            return
        row = candidates[index]
        price = row["单价"]
        limit = min(row["数量上限"], (cash-cost)//price, capacity-count) if row["参考差价"] > 0 else 0
        # 正收益的最后一种货可直接取最大可购数量。
        choices = (limit,) if index+1 == len(candidates) else range(limit, -1, -1)
        for n in choices:
            search(index+1, cost+price*n, count+n, profit+n*row["参考差价"], amounts+(n,))

    search(0, 0, 0, 0, ())
    return [Order(row["商人"], row["商品"], row["单价"], n)
            for row, n in zip(candidates, quantities) if n]


def compare_prices(first, second, left="长安货商", right="长安商人"):
    """逐项对比两家都有报价的商品，同价时不指定低价方。"""
    return {name: {left: first[name], right: second[name],
                   "低价方": "同价" if first[name] == second[name] else
                   (left if first[name] < second[name] else right)}
            for name in first if name in second and name not in EXCLUSIVE_GOODS}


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
