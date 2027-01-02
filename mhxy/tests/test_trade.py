from itertools import product
from pathlib import Path

import cv2
import numpy as np
import pytest

from mhxy.core.vision.detector import Vision
from mhxy.task.business.clock import market_cycle, phase
from mhxy.task.business.shop import cargo_slots, selected_price, shop_numbers
from mhxy.task.business.strategy import (
    best_basket, best_sale, buy_offers, preferred_seller, purchase_basket, trial_items,
)
from mhxy.tools.trade_replay import plan_buy
from ok.feature.Box import Box


@pytest.mark.parametrize("other,bids,expected", [
    ({"符": 4900, "面粉": 2500}, {}, "b"),
    ({"符": 4600, "面粉": 2400}, {}, "a"),
    ({"符": 4600, "面粉": 2500}, {}, None),
    ({"符": 4900, "面粉": 2400}, {}, None),
    ({"木料": 4100}, {}, None),
    ({"符": 4900}, {"盐": 7000}, None),
])
def test_shop_rank_uses_common_goods_and_respects_actual_bids(other, bids, expected):
    book = {"a": {"买价": {"符": 4600, "面粉": 2500}, "卖价": {"盐": 8000}},
            "b": {"买价": other, "卖价": bids}}
    assert preferred_seller("a", "b", book) == expected


def test_buy_low_shop_before_switching_to_high():
    offers = buy_offers("长寿村", {"高": {"符": 4300, "面粉": 2900}, "低": {"符": 4200, "面粉": 2800}})
    assert [pid for _, pid, _ in offers] == ["低", "低", "高", "高"]


def test_only_bonus_for_actual_destination_gets_priority():
    prices = {"佛珠": 6999, "扇子": 2900, "武器": 3500}
    assert [row[2] for row in buy_offers("长安城", {"店": prices})] == ["佛珠", "扇子", "武器"]
    prices["佛珠"] = 7000
    assert buy_offers("长安城", {"店": prices})[0][2] == "扇子"
    assert buy_offers("傲来国", {"店": {"盐": 5400}, "另一家": {"蜡烛": 1600}})[0][2] == "盐"


def test_empty_diyu_also_rejects_overpriced_goods():
    quotes = {"低": {"纸钱": 4900, "首饰": 6600}, "高": {"纸钱": 5000, "首饰": 6800}}
    assert not buy_offers("地府", quotes, cash=140000)
    assert not buy_offers("地府", quotes, cargo={"佛珠"})


@pytest.mark.parametrize("cash,remaining,price,winner", [
    (42000, 19, 6900, "面粉"),
    (140000, 19, 6750, "鹿茸"),
    (140000, 19, 6700, "鹿茸"),
    (140000, 19, 7499, "面粉"),
    (140000, 19, 7500, "面粉"),
    (100000, 19, 7876, "面粉"),
    (42000, 5, 6750, "鹿茸"),
])
def test_high_budget_uses_batch_saving(cash, remaining, price, winner):
    quotes = {"低": {"面粉": 2400, "鹿茸": price}, "高": {"面粉": 2600, "鹿茸": price + 10}}
    offers = buy_offers("长寿村", quotes, cash=cash, remaining=remaining)
    assert offers[0][1:] == ("低", winner)


def test_high_budget_enforces_base_for_salt_and_diyu():
    offers = buy_offers("傲来国", {"a": {"盐": 5501}, "b": {"酒": 3999}}, cash=120000)
    assert offers == [(3999, "b", "酒")]
    quotes = {"a": {"夜明珠": 11000, "纸钱": 2700}}
    assert buy_offers("地府", quotes, cash=140000)[0][2] == "纸钱"


def test_basket_prefers_higher_profit_over_full_load():
    offers = [(5400, "a", "盐"), (5300, "b", "盐"), (1800, "a", "蜡烛")]
    orders = purchase_basket("傲来国", offers, 41200, 19)
    assert {(o.merchant, o.item, o.quantity) for o in orders} == {("b", "盐", 7), ("a", "蜡烛", 2)}
    assert sum(o.total for o in orders) == 40700
    assert sum(o.quantity for o in purchase_basket("傲来国", offers, 41200, 3)) == 3


def test_salt_limit_includes_destination_bonus_without_changing_base():
    order, = purchase_basket("傲来国", [(5500, "店", "盐")], 42000, 19)
    assert order.quantity == 7
    assert not purchase_basket("傲来国", [(5501, "店", "盐")], 42000, 19)


def test_aolai_profit_beats_filling_all_slots():
    orders = purchase_basket("傲来国", [(2558, "店", "帽子"), (1683, "店", "蜡烛")], 42736, 19)
    assert {o.item: o.quantity for o in orders} == {"帽子": 16, "蜡烛": 1}


def test_basket_uses_profit_before_spend_and_rechecks_estimates():
    offers = [(3500, "a", "扇子"), (3700, "b", "武器"), (7000, "b", "佛珠")]
    order, = purchase_basket("长安城", offers, 7400, 2)
    assert (order.item, order.total) == ("扇子", 7000)
    order, = purchase_basket("长安城", offers, 7400, 2, {"武器": 4200})
    assert (order.item, order.total) == ("武器", 7400)


def test_before_second_refresh_compares_batch_profit_and_skips_thin_margin():
    offers = [(2700, "店", "面粉"), (6900, "店", "鹿茸")]
    order, = purchase_basket("长寿村", offers, 140000, 19, before_second=True)
    assert (order.item, order.quantity) == ("鹿茸", 19)
    thin = [(2950, "店", "面粉"), (7450, "店", "鹿茸")]
    assert not purchase_basket("长寿村", thin, 140000, 19, before_second=True)
    order, = purchase_basket("长安城", [(6950, "店", "佛珠")], 42000, 19, before_second=True)
    assert order.quantity == 6  # 去傲来有加成


def test_purchase_keeps_current_shop_on_tie_and_skips_unprofitable_trial():
    offers = [(5200, "乙", "盐"), (5200, "甲", "盐"), (3400, "甲", "酒")]
    order, = purchase_basket("傲来国", offers, 10400, 2)
    assert (order.merchant, order.item, order.quantity) == ("乙", "盐", 2)
    # 即使有目的地加成，试买估值不超过实价也不再追加。
    order, = purchase_basket("傲来国", offers, 10400, 2, {"盐": 5200})
    assert (order.item, order.quantity) == ("酒", 2)


def test_best_basket_matches_exhaustive_profit_and_quantity():
    prices = (9, 6, 4, 2)
    gains = (5, 4, 4, 1)
    limits = (1, 2, 2, 4)
    rows = [dict(商人="店", 商品=str(i), 单价=p, 数量上限=limits[i], 参考差价=gains[i])
            for i, p in enumerate(prices)]
    scores = [(sum(n*g for n, g in zip(q, gains)), sum(q), sum(n*p for n, p in zip(q, prices)))
              for q in product(*(range(limit+1) for limit in limits))]
    for cash, capacity in product(range(30), range(6)):
        orders = best_basket(rows, cash, capacity)
        assert all(0 < o.quantity <= limits[int(o.item)] for o in orders)
        actual = (sum(o.quantity*gains[int(o.item)] for o in orders), sum(o.quantity for o in orders),
                  sum(o.total for o in orders))
        assert (actual[0], actual[1], -actual[2]) == max(
            (gain, count, -cost) for gain, count, cost in scores if count <= capacity and cost <= cash)


def test_trial_requires_same_shop_time_and_cash_to_add_more():
    pair = [(3500, "a", "武器"), (3400, "a", "扇子")]
    assert trial_items("长安城", pair, 12000, 120, "01:23") == {"武器": 3500, "扇子": 3400}
    assert not trial_items("长安城", pair, 10000, 120, "01:23")
    assert not trial_items("长安城", pair, 12000, 60, "01:23")
    assert not trial_items("长安城", pair, 12000, 600, "01:23")
    assert not trial_items("长安城", pair, 12000, 120, None)
    assert not trial_items("长安城", [pair[0], (3400, "b", "扇子")], 12000, 120, "01:23")
    assert not trial_items("长安城", pair + [(3300, "b", "扇子")], 12000, 120, "01:23")
    assert trial_items("长安城", pair, 19*3400, 120, "01:23")


@pytest.mark.parametrize("scene,prices,trial", [
    ("长安城", {"武器": 3200, "棉布": 3200}, False),  # 同价，折扣差超过 11 个百分点
    ("地府", {"纸钱": 2400, "夜明珠": 6800}, True),  # 80% 和 85%，恰好在边界
    ("地府", {"纸钱": 2400, "夜明珠": 6801}, False),
    ("地府", {"纸钱": 2940, "夜明珠": 8000}, False),
    ("地府", {"纸钱": 3030, "夜明珠": 8160}, False),
])
def test_trial_compares_discounts_below_base(scene, prices, trial):
    offers = buy_offers(scene, {"a": prices})
    assert bool(trial_items(scene, offers, 42000, 120, "01:23")) is trial


def test_refresh():
    assert market_cycle(609) != market_cycle(610)
    assert phase(100, 80, None) == "时间未知"
    assert phase(100, 80, "05:10") == "二刷前"
    assert phase(230, 80, "05:10") == "跨二刷"
    assert phase(310, 80, "05:10") == "二刷后"
    assert phase(530, 80, "05:10") == "跨大刷"
    with pytest.raises(ValueError):
        phase(100, 80, "10:30")


@pytest.mark.parametrize("timestamp, refresh", [
    (100, None), (100, "05:10"), (230, "05:10"), (310, "05:10"), (530, "05:10"),
])
@pytest.mark.parametrize("price", [4000, 4480])
def test_reject_at_or_above_benchmark(timestamp, refresh, price):
    quotes = {"甲": {"武器": price}, "乙": {"武器": 4872}}
    plan = plan_buy("长安城", "地府", quotes, 42000, timestamp=timestamp,
                    second_refresh=refresh, resale={"甲": {"武器": 2600}})
    assert plan["排除"]["武器"] == "买价不低于基准"
    assert plan["采购建议"] == [] and plan["余票"] == 42000


@pytest.mark.parametrize("sell, eligible", [(None, False), (1900, False), (1901, True)])
def test_discount_still_requires_resale_after_refresh(sell, eligible):
    quotes = {"甲": {"武器": 3800}, "乙": {"武器": 4100}}
    plan = plan_buy("长安城", "地府", quotes, 42000, timestamp=320,
                    second_refresh="05:10", resale={"甲": {"武器": sell}})
    assert bool(plan["采购建议"]) is eligible


def test_guide_after_refresh():
    quotes = {"甲": {"珍珠": 4692, "纸钱": 2322}, "乙": {"夜明珠": 11446, "纸钱": 3000}}
    resale = {"甲": {"珍珠": 2405, "纸钱": 1233}, "乙": {"夜明珠": 4328}}
    plan = plan_buy("地府", "北俱芦洲", quotes, 42000, timestamp=320,
                    second_refresh="05:10", resale=resale)
    assert {row["商品"] for row in plan["候选"]} == {"珍珠", "纸钱"}
    assert "夜明珠" in plan["排除"]
    assert plan["合计件数"] == 18
    assert best_sale(resale, "纸钱", 14).total == 1233*14


def test_shared_capacity_and_stock():
    quotes = {"甲": {"佛珠": 6000}, "乙": {"佛珠": 6500, "棉布": 3000}}
    plan = plan_buy("长安城", "地府", quotes, 72000, timestamp=100,
                    inventory={"甲": {"佛珠": 5}, "乙": {"棉布": 90}})
    assert plan["合计件数"] == 19 and plan["余票"] == 0
    assert {o["商品"]: o["数量"] for o in plan["采购建议"]} == {"佛珠": 5, "棉布": 14}
    assert plan_buy("长安城", "地府", quotes, 72000, timestamp=100, carried=14)["合计件数"] == 5
    assert plan_buy("长安城", "地府", quotes, 2562, timestamp=100)["采购建议"] == []


def test_paper_trade_frames():
    root = Path(__file__).parent / "image/debug/paoshang_shots/地府跑北俱"
    vision = Vision()

    def shot(stamp, cash, price, x, count):
        data = (root / f"win1_20261212_{stamp}.png").read_bytes()
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), 1)
        boxes = [Box(cx-2, cy-2, 4, 4, name=str(label)) for cx, cy, label in
                 [(187, 50, "货商"), (165, 317, "单价"), (220, 402, cash), (492, 401, cash),
                  (x, 317, price), count]]
        return frame, boxes

    before, boxes = shot("183727_560", 42000, 2817, 216, (122, 79, 57))
    money, stock = shop_numbers(boxes, {"纸钱": 1})
    assert stock == {"纸钱": 57}
    cost = selected_price(before, boxes, 1)
    assert cost == 2817
    assert not cargo_slots(before, boxes, vision)
    boxes[3].name = "4200"
    assert shop_numbers(boxes, {}) is None
    after, boxes = shot("183733_692", 2562, 1479, 488, (394, 181, 14))
    cargo = cargo_slots(after, boxes, vision)
    assert cargo == {"纸钱": (11, 14)}
    from unittest.mock import patch
    with patch.object(vision, "goods_icon", wraps=vision.goods_icon) as match:
        assert cargo_slots(after, boxes, vision, target="纸钱") == {"纸钱": (11, None)}
        assert match.call_count == 1
    assert cargo_slots(after, boxes[:-1], vision) == {"纸钱": (11, None)}
    single = after.copy()
    single[172:193, 380:417] = 180
    with patch.object(vision, "goods_icon", side_effect=lambda bag, item: (75, 125) if item in ("纸钱", "铃铛") else None):
        assert cargo_slots(single, (), vision, origin=(0, 0)) == {"纸钱": (11, 1)}
    assert money - cost*14 == shop_numbers(boxes, {})[0]
    assert selected_price(after, boxes, 11, selling=True) == 1479
    assert selected_price(after, boxes, 16, selling=True) is None


@pytest.mark.parametrize("stamp,price", [("185155_460", 5762), ("185628_398", 6938)])
def test_six_digit_green_order_total(stamp, price):
    from mhxy.core.vision.window import shop_origin
    from mhxy.task.business.trade import order_quantity

    root = Path(__file__).parent / "image/debug/paoshang_shots/地府跑北俱"
    frame = cv2.imdecode(np.fromfile(root / f"win1_20261212_{stamp}.png", np.uint8), 1)
    origin = shop_origin(frame=frame)
    assert order_quantity(frame, origin, price, selling=True) == 19
    assert order_quantity(frame, origin, price+1, selling=True) is None


@pytest.mark.parametrize("mode", ["all", "error", "off"])
def test_shop_glyphs_and_timeout_snapshot(tmp_path, monkeypatch, mode):
    monkeypatch.setattr("mhxy.core.diagnostics.SAVE_INTERACTIONS", mode)
    import json
    from unittest.mock import Mock, patch
    from mhxy.core.recovery import InteractionTimeout
    from mhxy.core.interaction.npc import NpcInteraction
    from mhxy.core.vision.digits import amount, stock_count

    image = Path(__file__).parent / "image/debug/paoshang_shots/win1_20261221_202840_439.png"
    frame = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), 1)
    assert amount(frame[306:331, 195:306]) == 4217
    assert amount(frame[390:414, 195:307]) == 42000
    assert [stock_count(frame[69:90, x:x+37]) for x in (58, 109, 160, 211)] == [180, 180, 180, None]
    task = Mock()
    task.executor.method.decision_frame = frame
    task.wait_until.return_value = None
    task.npc_vision.reader.return_value = Mock(txts=("货商",), scores=(.99,), boxes=[[(187, 52)]])
    with patch("mhxy.core.diagnostics.ROOT", tmp_path), pytest.raises(InteractionTimeout):
        NpcInteraction._wait(task, lambda: False, "单价超时")
    path, = (tmp_path / "mhxy/logs/screenshots").glob("*_超时/timeout.json")
    assert path.with_suffix(".png").exists() == (mode != "off")
    data = json.loads(path.read_text(encoding="utf8"))
    assert data["原因"] == "单价超时"
    assert data["字模"]["银票"] == [42000, 42000]
    assert data["字模"]["单价"][0] == 4217
    assert data["字模"]["数量"][0] == 1
    assert data["字模"]["总额"][0] == 4217
