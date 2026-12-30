from ok.feature.Box import Box

from mhxy.core.interaction.click import SHOP, box_bounds, shop_box
from mhxy.core.navigation.map_aim import within_map_target
from mhxy.core.interaction.click import npc_box
from mhxy.core.navigation.world import WORLD


def test_map_radius_per_axis(monkeypatch):
    point = WORLD.points["changan.goods_merchant"]
    monkeypatch.setitem(point, "map_click_radius", [0, 2])
    radius = WORLD.map_radius("长安城", (396, 172))
    assert within_map_target((396, 174), (396, 172), radius)
    assert not within_map_target((397, 172), (396, 172), radius)
    assert WORLD.map_radius("changan", (299, 114)) == [3, 3]


def test_npc_override_also_limits_retry():
    point = dict(WORLD.points["changan.goods_merchant"], npc_click_ratio=[.1, .2, .2, .3])
    for retry in (False, True):
        box = npc_box(Box(100, 150, 40, 80), point, retry)
        assert box_bounds(box) == (104, 166, 107, 173)


def test_shop_uses_window_origin_and_ratio(monkeypatch):
    monkeypatch.setitem(SHOP, "ratio", [.25, .25, .75, .75])
    monkeypatch.setitem(SHOP, "sell_confirm", [10, 20, 40, 20])
    assert box_bounds(shop_box(5, 7, "sell_confirm", "确定")) == (25, 32, 44, 41)
