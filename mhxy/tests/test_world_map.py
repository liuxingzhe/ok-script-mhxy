from mhxy.core.navigation.navigator import plan_route
from mhxy.core.navigation.world import WORLD


def test_pending_entrances_and_aliases():
    assert WORLD.scene("北俱")["id"] == "beiju"
    assert WORLD.scene("无名城")["id"] == "vault"
    assert WORLD.scene("金库")["name"] == "无名城"
    assert plan_route("帮派", "无名城")[0][1]["option_text"] == "金库"
    assert [edge["from"] for _, edge in plan_route("无名城", "长安城", carrying_ticket=True)] == [
        "vault.automaton", "guild.changan_entrance"
    ]
    assert [edge["from"] for _, edge in plan_route("帮派", "金库")] == ["guild.driver"]
    assert all(edge["status"] != "pending" for key in WORLD.maps for edge in WORLD.outgoing(key, False))


def test_trading_filter(monkeypatch):
    edge = plan_route("北俱", "长安城")[0][1]
    monkeypatch.setitem(edge, "trading_allowed", False)
    assert edge in list(WORLD.outgoing("beiju", False))
    assert edge not in list(WORLD.outgoing("beiju", True))


def test_no_flight_even_before_ticket(monkeypatch):
    import pytest
    from mhxy.task.paoshang import Task

    edge = plan_route("长安城", "无名城")[0][1]
    monkeypatch.setitem(edge, "action", "use_flight_item")
    monkeypatch.setitem(edge, "trading_allowed", True)
    with pytest.raises(RuntimeError, match="无可用路线"):
        Task.__new__(Task).goto("vault", start="长安城")


def test_named_ids_cover_world_map():
    from mhxy.config.ids import 人物, 地图, 传送点
    from mhxy.core.navigation.world import WORLD

    def ids(group):
        return {value for name, value in vars(group).items() if not name.startswith("_")}

    assert ids(地图) == set(WORLD.maps)
    assert ids(人物) | ids(传送点) == set(WORLD.points)
    assert WORLD.market_pair(地图.傲来国) == (人物.傲来商人, 人物.傲来货商)
    assert WORLD.points[人物.白虎堂总管]["name"] == "白虎堂总管"


def test_portals_named_by_destination():
    for source, edges in WORLD.links.items():
        for edge in edges:
            if WORLD.points[edge["from"]]["type"] == "portal":
                assert edge["from"] == f'{source}.{edge["to_map"]}_entrance'


def test_lunhuisi_transfer_requires_correct_dialog():
    from types import SimpleNamespace
    from mhxy.core.interaction.dialog import transfer_option
    from mhxy.core.navigation.navigator import Navigator

    (destination, edge), = plan_route("轮回司", "长安城", carrying_ticket=True, allowed=Navigator.routes)
    assert destination == "长安城" and edge["from"] == "lunhuisi.bai_wuchang"
    boxes = [SimpleNamespace(name=text, center=lambda y=y: (145, y))
             for text, y in [("白无常", 217), ("我送你回长安吧。", 250), ("好啊.", 277)]]
    task = SimpleNamespace(ocr=lambda **kwargs: boxes)
    assert transfer_option(task, edge) is boxes[-1]
    boxes[-1].name = "不用了"
    assert transfer_option(task, edge) is None
    boxes[-1].name = "好啊"
    boxes[0].name = "黑无常"
    assert transfer_option(task, edge) is None


def test_trading_transfers_use_npcs():
    from mhxy.core.navigation.navigator import Navigator

    for start, end, npc in [
        ("长安城", "大唐国境", "changan.station"),
        ("大唐国境", "长安城", "guojing.station"),
        ("金库", "帮派", "vault.automaton"),
    ]:
        (_, edge), = plan_route(start, end, carrying_ticket=True, allowed=Navigator.routes)
        assert edge["action"] == "talk_transfer" and edge["from"] == npc


def test_guojing_station_dialog():
    from types import SimpleNamespace
    from mhxy.core.interaction.dialog import transfer_option
    from mhxy.core.navigation.navigator import Navigator

    (_, edge), = plan_route("guojing", "changan", carrying_ticket=True, allowed=Navigator.routes)
    # tests/image/debug/paoshang_shots/win1_20261221_203239_165.png
    boxes = [SimpleNamespace(name=text, center=lambda y=y: (145, y)) for text, y in [
        ("驿站老板", 217), ("我可以送你去长安城，你要不要去呢？", 252),
        ("是的，我要去", 279), ("我还要逛逛", 300)]]
    task = SimpleNamespace(ocr=lambda **kwargs: boxes)
    assert transfer_option(task, edge) is boxes[2]
    boxes[1].name = "我可以送你去酆都，你要不要去呢？"
    assert transfer_option(task, edge) is None
