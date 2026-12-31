"""报价有效期和刷新等待。统一使用本机时间。"""
from time import time

from mhxy.config.goods import SECOND_REFRESH, SHOP_TRAVEL_SECONDS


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


def order_valid(start):
    """给移动鼠标并按下确认键预留一秒。"""
    return quote_valid(start, time() + 1, SECOND_REFRESH)


def refresh_wait(now, *, switching=False):
    """预留换店路程和 15 秒操作时间，刷新后再等 2 秒。"""
    lead = 15 + (SHOP_TRAVEL_SECONDS if switching else 0)
    remaining = [until_refresh(now)]
    if SECOND_REFRESH:
        minute, second = map(int, SECOND_REFRESH.split(":"))
        remaining.append((minute * 60 + second - now) % 600)
    return max((delay + 2 for delay in remaining if 0 < delay <= lead), default=0)
