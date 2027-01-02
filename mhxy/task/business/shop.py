"""商人身份、交易窗口与行囊识别。"""
import re
from dataclasses import dataclass, field

import numpy as np

from mhxy.config.goods import CAPACITY, REFERENCE_PRICES
from mhxy.core.checks import stable, text_at
from mhxy.core.diagnostics import InteractionTrace, save_timeout
from mhxy.core.interaction.click import CLOSE, DIALOG, dialog_roi, shop_box
from mhxy.core.interaction.window import close_areas, close_box, close_window
from mhxy.core.navigation.world import WORLD, is_merchant
from mhxy.core.recovery import InteractionTimeout
from mhxy.core.vision.digits import amount, stock_count, unmarked_slot
from mhxy.core.vision.window import shop_origin
from mhxy.task.business import clock
from mhxy.task.business.records import folder_for, latest_trade, record_price, save_trade, shelf_prices


MERCHANTS = {p["name"]: pid for pid, p in WORLD.points.items() if is_merchant(p)}  # 对话标题到商人 ID 的反查表
MERCHANT_TITLE = re.compile("^(?:" + "|".join(map(re.escape, MERCHANTS)) + ")$")


def merchant_option(boxes, pid=None, button=None):
    """只接受唯一商人标题和对应的交易选项，恢复时也按配置核对身份。"""
    title = text_at(boxes, MERCHANT_TITLE, DIALOG["title"])
    if not title or (pid is not None and MERCHANTS[title.name] != pid):
        return None
    option = WORLD.interactions[MERCHANTS[title.name]]["option"]
    return text_at([button] if button else boxes, f"^{re.escape(option)}$", DIALOG["trade"])


def shop_numbers(boxes, stock, frame=None, vision=None, *, origin=None):
    """读取交易窗银票和可辨认的库存数量，漏读的数量不填零。"""
    origin = origin or shop_origin(boxes)
    if origin is None:
        return None
    dx, dy = origin

    def number(x, y, width, height):
        box = text_at(boxes, r"^[0-9]{1,7}$", (dx+x, dy+y, dx+x+width, dy+y+height))
        if frame is None:
            return int(box.name) if box else None
        crop = frame[dy+y:dy+y+height, dx+x:dx+x+width]
        value = stock_count(crop) if width == 37 else amount(crop)
        if value is not None:
            return value if not box or value == int(box.name) else None
        if box:
            return int(box.name)
        result = vision.reader(crop, use_det=False, use_cls=False)
        if (result.txts and len(result.txts) == 1 and result.scores[0] >= .95
                and re.fullmatch(r"[0-9]{1,7}", result.txts[0])):
            return int(result.txts[0])

    cash = number(195, 390, 112, 24)
    if cash is None or cash != number(465, 390, 113, 24):
        return None
    counts = {item: number(58+51*slot, 69, 37, 21) for item, slot in stock.items()}
    return cash, {item: n for item, n in counts.items() if n is not None and n <= 180}


def cargo_slots(frame, boxes, vision, *, target=None, origin=None):
    """开窗时看全包，提交前只核对目标商品所在格。"""
    dx, dy = origin or shop_origin(boxes)
    bag = frame[dy+69:dy+274, dx+327:dx+583]
    cargo = {}
    items = (target,) if target else (item for goods in REFERENCE_PRICES.values() for item in goods)
    for item in items:
        point = vision.goods_icon(bag, item)
        if not point:
            continue
        col, row = point[0]//51, point[1]//51
        quantity = None
        if not target or item == "铃铛":
            # 没有现成文字时读角标字模，读不清仍保留货物和格子。
            x, y = dx+329+51*col, dy+70+51*row
            count = text_at(boxes, r"^[1-9][0-9]?$", (x, y, x+28, y+20))
            corner = frame[y:y+21, x:x+37]
            n = int(count.name) if count else stock_count(corner)
            if n and n <= CAPACITY:
                quantity = n
            elif item == "铃铛":  # 普通铃铛同图标，需确认有数量角标。
                continue
            elif n is None and unmarked_slot(corner):
                quantity = 1
        cargo[item] = (row*5+col, quantity)
    return cargo


def holdings(cargo):
    """从行囊中去掉格子编号，保留商品名和可能未知的数量。"""
    return {item: quantity for item, (_, quantity) in cargo.items()}


def price_covered(frame, dx, dy):
    """根据单价栏底色判断物品提示是否遮住数字。"""
    # 商品说明会使单价栏的浅色底变暗。
    return (frame[dy+312:dy+324, dx+202:dx+295] > 130).mean() < .6


def selected_price(frame, boxes, slot, *, selling=False, origin=None):
    """核对唯一金色选中框和目标格，再读取对应买入或卖出单价。"""
    origin = origin or shop_origin(boxes)
    if origin is None:
        return None
    dx, dy = origin
    selected = []
    if selling:
        dx += 271
    for index in range(20 if selling else 4):
        x = dx + 58 + 51 * (index % 5)
        y = dy + 68 + 51 * (index // 5)
        border = frame[y:y+7, x+5:x+46]
        if selling:
            # 上一格的下边框也在搜索范围内，须同时确认左边框。
            side = frame[y+9:y+48, x-4:x+6]
            if ((side[:, :, 2] > 240) & (side[:, :, 1] > 155)).sum(axis=0).max() < 32:
                continue
        # 选中框为金色，光标悬停的白框不算选中。
        gold = (border[:, :, 2] > 230) & (border[:, :, 1] > 155) & (border[:, :, 0] < 190)
        if gold.sum(axis=1).max() >= 35:
            selected.append(index)
    if selected != [slot]:
        return None
    value = text_at(boxes, r"^[1-9][0-9]{0,5}$", (dx+195, dy+306, dx+306, dy+331))
    price = amount(frame[dy+306:dy+331, dx+195:dx+306])
    if price is not None:
        return price if 0 < price < 1000000 and (not value or price == int(value.name)) else None
    return int(value.name) if value else None


@dataclass
class ShopSnapshot:
    """一次开窗的识别结果。跨刷新或换店后，旧货格不能用于提交。"""
    merchant: str | None
    opened_at: float | None
    cash: int
    cargo: dict
    slots: dict
    buy: dict = field(default_factory=dict)
    sell: dict = field(default_factory=dict)


class Shop:
    def __init__(self, task):
        self.task = task

    def check_notice(self, boxes):
        """检查商人资格异常提示，命中后保存现场并停止交易。"""
        task = self.task
        notice = text_at(boxes, r"没有业务往来|不再是商人|商人(?:资格|身份).{0,6}取消|不是本帮商人",
                         DIALOG["notice"])
        if notice:
            reason = f"商人拒绝交易「{notice.name}」，可能因长时间未交易失去商人资格，已停止跑商"
            if isinstance(getattr(task, "ticket_id", None), str):
                save_trade(folder_for("trades"), clock.time(), task.ticket_id, "资格异常",
                           地图=task.current_map(), 原因=reason)
            save_timeout(task.frame, reason, task.npc_vision)
            raise RuntimeError(reason)

    def stock(self, *, origin=None, target=None):
        """返回商品到货架格号的映射。指定 target 时只复核该商品。"""
        task = self.task
        origin = origin or shop_origin(frame=task.frame)
        if origin is None:
            boxes = task.ocr(**dialog_roi("notice"))
            self.check_notice(boxes)
            # 对话提示可能先于超时消失，在同一交互记录里保留第一张提示图。
            capture = getattr(task.executor, "method", None)
            hardware = getattr(getattr(capture, "bot", None), "hardware", None)
            trace = getattr(hardware, "trace", None)
            if (boxes and isinstance(trace, InteractionTrace) and "notice" not in trace.frames
                    and not task._dialog(trace.data["名称"])):
                trace.snapshot("notice", capture)
            return None
        dx, dy = origin
        shelf = task.frame[dy+69:dy+124, dx+57:dx+263]
        if target:
            point = task.npc_vision.goods_icon(shelf, target)
            return {target: point[0] // 51} if point else None
        items = {}
        for name in REFERENCE_PRICES.get(task.current_map(), {}):
            point = task.npc_vision.goods_icon(shelf, name)
            if point:
                items[name] = point[0] // 51
        # 公告会横穿商品栏。未识别的格子必须确实为空，不能把遮挡当作缺货。
        occupied = {i for i in range(4) if
                    task.frame[dy+74:dy+81, dx+63+51*i:dx+96+51*i].std() > 25}
        if len(items) != len(occupied) or set(items.values()) != occupied:
            return None
        return items if items else None

    def open(self, pid, *, passing=False):
        """与指定商人对话，等交易窗货架稳定后返回格号。"""
        task = self.task
        option = WORLD.interactions[pid]["option"]

        def trade():
            button = task._dialog(option)
            boxes = task.ocr(**dialog_roi("title" if button else "merchant"))
            self.check_notice(boxes)
            return merchant_option(boxes, pid, button)

        confirm = stable(self.stock)
        if not passing:
            return task.talk(pid, option, find=trade, confirm=confirm)

        # 超时只限定本轮等候上限。开店后只读货架，不能再点击原菜单位置。
        timeout = WORLD.interactions[pid]["timeout"]
        name = WORLD.points[pid]["name"]

        def ready():
            if task.npc_vision.captcha(task.frame):
                raise RuntimeError("过境采价遇到验证，已停止点击")
            if not task.in_map(WORLD.point_scene[pid]["id"]):
                return None
            if shop_origin(frame=task.frame) is not None:
                return "货架"
            windows = task.npc_vision.detect(task.frame, windows_only=True)
            if not windows:
                return "场景"
            if len(windows) == 1 and windows[0]["name"] == "对话窗口":
                # 只有商人标题和选项都正确才重选，其他提示等它消失。
                return trade()

        state = task._wait(ready, f"{name}提示仍在，未确认交易选项", timeout=timeout)
        if state == "货架":
            return task._wait(confirm, f"{name}货架未稳定", timeout=timeout)
        if state == "场景":
            return task.talk(pid, option, find=trade, confirm=confirm, timeout=timeout)
        return task.select(state, option, confirm, f"{name}交易窗未打开", timeout=timeout)

    def close(self):
        """通过交易窗关闭区域退出，等待返回游戏场景。"""
        task = self.task
        origin = shop_origin(frame=task.frame)
        if origin is None:
            origin = task._wait(lambda: shop_origin(frame=task.frame), "无法确认货商窗口位置", timeout=1)
        areas = close_areas(close_box(CLOSE["shop_title"], origin),
                            close_box(CLOSE["shop_cross"], origin),
                            close_box(CLOSE["shop_footer"], origin),
                            *(close_box(rect, origin) for rect in CLOSE["shop_dark"]))

        def attempt(box, key, retry):
            if retry:
                task.next_frame()
                if shop_origin(frame=task.frame) != origin:
                    raise RuntimeError("关窗期间货商窗口已变化")
            # 硬件移动后统一复核窗口锚点，无需先悬停再移动一次。
            task._click_once(box, "关闭货商", key=key)

        close_window(areas, attempt, task.executor.method)
        task._wait(stable(lambda: shop_origin(frame=task.frame) is None and task.current_map() in REFERENCE_PRICES),
                   "货商窗口未关闭")

    def state(self, pid, *, record=True):
        """余额、商品和格子连续一致即可。数量只做记录，不影响成交。"""
        task = self.task
        previous = None

        def read():
            nonlocal previous
            origin = shop_origin(frame=task.frame)
            values = shop_numbers((), {}, task.frame, task.npc_vision, origin=origin)
            if not values:
                previous = None
                return None
            cash = values[0]
            cargo = cargo_slots(task.frame, (), task.npc_vision, origin=origin)
            last, previous = previous, (cash, cargo)
            if not last or last[0] != cash or last[1].keys() != cargo.keys():
                return None
            confirmed = {}
            for item, (slot, quantity) in cargo.items():
                old_slot, old_quantity = last[1][item]
                if old_slot != slot:
                    return None
                confirmed[item] = (slot, quantity if quantity == old_quantity else None)
            return cash, confirmed

        name = WORLD.points[pid]["name"] if pid else "交易窗口"
        result = task._wait(read, f"{name}银票或行囊未确认", timeout=12 if pid else 3)
        cash, cargo = result
        if record and isinstance(getattr(task, "ticket_id", None), str):
            folder = folder_for("trades")
            prior = latest_trade(folder)
            if prior.get("票号") == task.ticket_id and prior.get("银票") == cash:
                missing = (prior.get("持货") or {}).keys() - cargo.keys()
                if missing:
                    raise InteractionTimeout(f"银票未变，行囊漏读疑似商品：{'、'.join(sorted(missing))}，保留原记录")
            scene = WORLD.point_scene[pid]["name"] if pid else task.current_map()
            save_trade(folder, clock.time(), task.ticket_id, "行囊核对",
                       地图=scene, 商人ID=pid, 银票=cash, 持货=holdings(cargo))
        return result

    def quote(self, item, slot, *, selling=False, origin=None):
        """读取指定格的稳定单价，提示遮住价格时移开光标。"""
        task = self.task
        origin = origin or shop_origin(frame=task.frame)
        if origin is None:
            raise InteractionTimeout("无法确认货商窗口位置")
        dx, dy = origin
        grid = "sell_grid" if selling else "buy_grid"
        cell = shop_box(dx, dy, grid, item, slot)
        # 刚采完的商品仍处于选中状态时只复读单价，不再点一次。
        if not isinstance(task.frame, np.ndarray) or not selected_price(
                task.frame, (), slot, selling=selling, origin=origin):
            task._click_once(cell, item)
        obscured = misses = 0

        def quote():
            nonlocal obscured, misses
            # 先核对选中框并匹配单价数字。连续漏读时只读对应单价栏。
            price = selected_price(task.frame, (), slot, selling=selling, origin=origin)
            if not price:
                misses += 1
                if misses >= 3:
                    x = dx + 195 + (271 if selling else 0)
                    boxes = task.ocr(x=x/640, y=(dy+306)/480, to_x=(x+111)/640, to_y=(dy+331)/480)
                    price = selected_price(task.frame, boxes, slot, selling=selling, origin=origin)
            if obscured >= 2:
                return price
            if price or not price_covered(task.frame, dx + (271 if selling else 0), dy):
                obscured = 0
                return price
            obscured += 1
            if obscured == 2:
                # 货架下行为空，行囊则移至格子下沿外的文字带。
                capture = task.executor.method
                left, top = capture.origin
                capture.bot.hardware.move_verified(left+cell.x+cell.width//2, top+dy+(289 if selling else 145), tolerance=3)

        label = "行囊卖价" if selling else "单价"
        return task._wait(stable(quote), f"{item}{label}未确认", timeout=10 if selling else 12)

    def quotes(self, stock, pid=None, *, since=None, fresh=False):
        """默认复用本轮单价，过境采价指定 fresh 时逐格实读。"""
        task = self.task
        origin = shop_origin(frame=task.frame)
        if origin is None:
            raise InteractionTimeout("无法确认货商窗口位置")
        started = clock.time() if since is None else since
        known = shelf_prices(folder_for("prices"), pid, started) if pid and not fresh else {}
        prices = {}
        for item, slot in sorted(stock.items(), key=lambda pair: (pair[0] == "盐", pair[1])):
            if item in known:
                prices[item] = known[item]
                continue
            price = self.quote(item, slot, origin=origin)
            # 超出攻略正常波动范围时，先移开提示框，在当前店重新读数字。
            base = next(goods[item] for goods in REFERENCE_PRICES.values() if item in goods)
            if price * 4 < base * 3:
                capture = task.executor.method
                left, top = capture.origin
                capture.bot.hardware.move_verified(left+origin[0]+84+51*slot, top+origin[1]+145, tolerance=3)
                price = task._wait(stable(lambda: selected_price(task.frame, (), slot, origin=origin)),
                                   f"{item}低价未确认", timeout=3)
            record_price(task.ticket_id, pid, item, price, since=started)
            prices[item] = price
        return prices
