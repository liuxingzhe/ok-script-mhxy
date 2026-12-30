"""跑商攻略中的基准价和特产加成。折扇、布帽沿用项目图标别名。"""

REFERENCE_PRICES = {
    "长安城": {"佛珠": 7000, "扇子": 3800, "武器": 4000, "棉布": 3500},
    "地府": {"首饰": 4300, "纸钱": 3000, "夜明珠": 8000, "珍珠": 5500},
    "傲来国": {"帽子": 3500, "酒": 4000, "蜡烛": 2000, "盐": 5500},
    "北俱芦洲": {"人参": 7500, "香油": 4000, "铃铛": 4300, "衣甲": 2700},
    "长寿村": {"面粉": 3000, "鹿茸": 7500, "符": 5300, "木料": 4400},
}

BONUS_PERCENT = {
    ("佛珠", "傲来国"): 10, ("武器", "长寿村"): 10, ("盐", "长寿村"): 20,
    ("香油", "地府"): 10, ("衣甲", "地府"): 20, ("木料", "长安城"): 20,
}

# 只列攻略给出耗时的方向，单位为秒。路线是否能走仍由 Navigator 判断。
TRAVEL_SECONDS = {
    ("长安城", "地府"): 80, ("地府", "长安城"): 80,
    ("地府", "北俱芦洲"): 180, ("长安城", "北俱芦洲"): 150,
    ("长安城", "长寿村"): 240, ("傲来国", "长寿村"): 90, ("长寿村", "长安城"): 90,
}

TICKET_GOAL = 150000  # 白虎任务要求的银票金额（两）
CAPACITY = 19
# 每十分钟内的分:秒。例如 "05:10" 对应 11:05:10、11:15:10 ……
SECOND_REFRESH = "01:23"
RUSH_SELL_PERCENT = 125  # 临近刷新时，达到商品基准价的这个百分比就优先卖出。

# 按 (地图, 商品) 填写最高买入单价。未单独设置时按基准价，地府空跑补货允许高于基准。
BUY_LIMITS: dict[tuple[str, str], int] = {("傲来国", "盐"): 6000}


def can_buy(scene: str, item: str, price: int, *, fallback=False) -> bool:
    if item not in REFERENCE_PRICES.get(scene, {}):
        return False
    base = REFERENCE_PRICES[scene][item]
    limit = BUY_LIMITS.get((scene, item), base*3//2 if fallback else base-1)
    return type(price) is int and type(limit) is int and 0 < price <= limit
