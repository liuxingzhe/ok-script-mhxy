from pathlib import Path

import cv2
import numpy as np
import pytest

from mhxy.core.trade import best_sale, buy_offers, market_cycle, phase, plan_buy, preferred_seller
from mhxy.core.vision import Vision
from mhxy.task.paoshang import cargo_slots, selected_price, shop_numbers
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
    assert money - cost*14 == shop_numbers(boxes, {})[0]
    assert selected_price(after, boxes, 11, selling=True) == 1479
    assert selected_price(after, boxes, 16, selling=True) is None


@pytest.mark.parametrize("mode", ["all", "error", "off"])
def test_shop_glyphs_and_timeout_snapshot(tmp_path, monkeypatch, mode):
    monkeypatch.setattr("mhxy.core.diagnostics.SAVE_INTERACTIONS", mode)
    import json
    from unittest.mock import Mock, patch
    from mhxy.core.npc import InteractionTimeout, NpcInteraction
    from mhxy.core.shop_digits import amount, stock_count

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
