"""交易目的地选择，实际寻路交给 Navigator。"""
from mhxy.config.goods import AOLAI_REFRESH_LEAD, REFERENCE_PRICES, SELL_TO, can_buy
from mhxy.config.ids import 地图
from mhxy.core.navigation.world import WORLD
from mhxy.task.business import clock
from mhxy.task.business.records import folder_for, price_book


RETURN_MARKETS = {"傲来国", "长寿村"}  # 返程采购涉及的地图名


def after_beiju(now, book):
    """快大刷或已换轮时回傲来核价，只有本轮已知报价都偏高才转长寿。"""
    if clock.until_refresh(now) <= AOLAI_REFRESH_LEAD:
        return "傲来国"
    prices = [book[p]["买价"] for p in WORLD.market_pair(地图.傲来国) if p in book]
    if prices and not any(can_buy("傲来国", k, v) for shelf in prices for k, v in shelf.items()):
        return "长寿村"
    return "傲来国"


def purchase_route(scene):
    """空仓时按当前区域采购，长安无合适商品再去地府。"""
    if scene == "北俱芦洲":
        now = clock.time()
        scene = after_beiju(now, price_book(folder_for("prices"), now, clock.SECOND_REFRESH))
    elif scene == "花果山":
        scene = "傲来国"
    elif scene == "长寿郊外":
        scene = "长寿村"
    if scene in RETURN_MARKETS:
        return [(WORLD.scene(scene)["id"], SELL_TO[scene])]
    if scene in ("大唐国境", "地府"):
        return [(地图.地府, SELL_TO["地府"])]
    return [(地图.长安城, SELL_TO["长安城"]), (地图.地府, SELL_TO["地府"])]


def sale_market(cargo):
    """根据持货品种决定下一处卖货地图，返回地图 ID。"""
    for source, destination in SELL_TO.items():
        if cargo.keys() & REFERENCE_PRICES[source].keys():
            return WORLD.scene(destination)["id"]
    return 地图.北俱芦洲
