"""各地商品单价。参考表 https://gl.ali213.net/html/2025-1/1596113.html
区间采用下限。实际采购上限按本服行情单独设置。
"""

REFERENCE_PRICES = {
    "长安城": {"佛珠": 7000, "扇子": 3800, "武器": 4000, "棉布": 3500},
    "地府": {"首饰": 4300, "纸钱": 3000, "夜明珠": 8000, "珍珠": 5500},
    "傲来国": {"帽子": 3000, "酒": 3500, "蜡烛": 1800, "盐": 6500},
    "北俱芦洲": {"人参": 7500, "香油": 4000, "铃铛": 4000, "衣甲": 2200},
    "长寿村": {"面粉": 3000, "鹿茸": 7000, "符": 5000, "木料": 3800},
}

# 按 (地图, 商品) 填写最高买入单价。缺少上限时禁止自动采购。
BUY_LIMITS: dict[tuple[str, str], int] = {}


def can_buy(scene: str, item: str, price: int) -> bool:
    if item not in REFERENCE_PRICES.get(scene, {}):
        return False
    limit = BUY_LIMITS.get((scene, item))
    return type(price) is int and type(limit) is int and 0 < price <= limit
