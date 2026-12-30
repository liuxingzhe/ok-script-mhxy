"""离线复盘攻略的历史估价和排除理由，沿用正式任务的配货算法。"""
from mhxy.config.goods import BONUS_PERCENT, CAPACITY, REFERENCE_PRICES, TRAVEL_SECONDS, can_buy
from mhxy.task.business.clock import phase
from mhxy.task.business.strategy import best_basket, candidate, lowest_offers


def _guide_offers(base, quotes, inventory, excluded):
    """旧攻略回放先排除异常价和缺货。历史同价记录按店名排序。"""
    shops = sorted(quotes.items())
    for item, benchmark in base.items():
        offers = [(prices[item], shop) for shop, prices in shops if item in prices]
        if not offers:
            continue
        if any(type(p) is not int or not 3*benchmark <= 4*p <= 6*benchmark for p, _ in offers):
            excluded[item] = "买价超出攻略波动范围，需重新核价"
            continue
        if inventory is not None:
            offers = [(p, shop) for p, shop in offers if inventory.get(shop, {}).get(item, 0) > 0]
            if not offers:
                excluded[item] = "无库存"
        for price, shop in offers:
            yield price, shop, item


def plan_buy(scene, destination, quotes, cash, *, timestamp, second_refresh=None,
             resale=None, carried=0, inventory=None, goal=None):
    """离线攻略回放。保留历史估价和排除说明，实际采购由 purchase_basket 决策。"""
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
    offers = _guide_offers(base, quotes, inventory, result["排除"])
    for item, (price, merchant) in lowest_offers(offers).items():
        benchmark = base[item]
        if not can_buy(scene, item, price):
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
        if not bonus and item not in ("夜明珠", "木料"):
            estimate = min(estimate, benchmark*18//10)
        result["候选"].append(candidate(merchant, item, price, count, estimate, bonus))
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
