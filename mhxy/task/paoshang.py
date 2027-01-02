"""HDMI 跑商主流程。"""
from uuid import uuid4

import numpy as np

from mhxy.config.goods import AOLAI_REFRESH_LEAD, SELL_TO, TICKET_GOAL, can_buy
from mhxy.config.ids import 传送点, 地图
from mhxy.core.checks import stable
from mhxy.core.diagnostics import Incident, monitor_run
from mhxy.core.interaction.window import open_tracker
from mhxy.core.navigation.navigator import Navigator
from mhxy.core.navigation.tab_map import locate_tab
from mhxy.core.navigation.walker import Walker
from mhxy.core.navigation.world import WORLD
from mhxy.core.recovery import NavigationBlocked
from mhxy.core.vision.window import shop_origin
from mhxy.task.business import clock
from mhxy.task.business.market import Market
from mhxy.task.business.records import (
    cycle_prices, folder_for, latest_trade, period, price_book, resume_trade, save_trade,
)
from mhxy.task.business.route import purchase_route, sale_market
from mhxy.task.business.shop import Shop, holdings
from mhxy.task.business.ticket import Ticket, VAULT, ensure_ticket
from mhxy.task.business.trade import Trade
from mhxy.tools.visual_map.observer import observe_gps
from ok.task.task import BaseTask


def _replan(task, folder, error):
    """确认画面无遮挡且票号未变，才从已记录的进度继续。"""
    incident = Incident("重新规划")
    incident.failure(error)
    task.next_frame()
    if task.npc_vision.captcha(task.frame):
        raise error
    panel = locate_tab(task.frame)
    if panel:
        task.walker.close_map(panel)
        task.next_frame()
    if task.npc_vision.detect(task.frame, windows_only=True):
        raise error
    saved = resume_trade(folder, clock.time())
    if saved.get("票号") != task.ticket_id:
        raise error
    incident.finish("重新规划")
    return saved


class Task(Navigator, BaseTask):
    dialog_ocr = VAULT.values()
    carrying_ticket = True  # 全程使用禁飞路线，包括领票前。

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.ticket = Ticket(self)
        self.shop = Shop(self)
        self.trade = Trade(self)
        self.market = Market(self)
        self.name = "跑商"
        self.description = "通过 HDMI 识别游戏画面，领票、比价、买卖和过图。"

    @property
    def frame(self):
        """获取当前任务帧，供本轮识别和监控复用。"""
        frame = super().frame
        if frame is None:
            error = RuntimeError("HDMI 取帧超时，请检查采集信号，并确保画面中只有一个完整的游戏窗口")
            incident = Incident("HDMI 取帧")
            incident.failure(error)
            frame = self.executor.next_frame(time_out=2)
            if not isinstance(frame, np.ndarray):
                from mhxy.core.device.hdmi import HdmiCapture
                capture = getattr(self.executor, "method", None)
                if isinstance(capture, HdmiCapture):
                    raise RuntimeError(f"HDMI 取帧超时，{capture.timeout_reason()}")
                raise error
            incident.finish("重试成功")
        return frame

    def ocr(self, *args, **kwargs):
        """带区域参数时按指定范围识别，同一帧的默认全图结果可复用。"""
        # 仅复用同一决策帧的全图结果，带区域或过滤条件的调用独立识别。
        if args or kwargs or getattr(self, "npc_vision", None) is None:
            return super().ocr(*args, **kwargs)
        frame = self.frame
        frame_id = self.executor.method.frame_id
        cached = getattr(self, "_frame_ocr", None)
        if cached is None or cached[0] is not frame or cached[1] != frame_id:
            self._frame_ocr = frame, frame_id, super().ocr(frame=frame)
        return self._frame_ocr[2]

    def bind_hdmi(self, capture, interaction):
        """让寻路与 NPC 识别共用当前 HDMI 设备。"""
        self.walker = Walker(capture, interaction)
        self.npc_vision = capture.bot.vision
        self.gps_capture = capture

    @monitor_run
    @observe_gps
    def run(self):
        """恢复当前票，按银票和持货选择交票、卖货或采购。"""
        state = self._resume()
        self._resume_window(state)
        state = ensure_ticket(self, state)
        folder = folder_for("trades")
        replanned = False
        first_visit = True
        while True:
            self.next_frame()
            scene = self.require_map()
            cargo = state.get("持货") or {}
            if (state.get("银票") or 0) >= TICKET_GOAL:
                return self.ticket.submit()
            try:
                # 重启后可能已手动卖货。先在当地核对，避免按旧持货跨图。
                verify_local = (first_visit and bool(cargo) and scene in SELL_TO
                                and sale_market(cargo) != WORLD.scene(scene)["id"])
                if verify_local:
                    if self.market.run(WORLD.scene(scene)["id"], SELL_TO[scene]) is not None:
                        self.log_info(f"{scene}首店确认空仓，本轮没有合适商品")
                        return
                elif cargo:
                    self._sell_goods(scene, cargo)
                elif not self._buy_goods(scene):
                    self.log_info(f"{scene}本轮没有合适商品，停止采购")
                    return
            except NavigationBlocked as error:
                # 只有到达目标前的寻路失败可回到决策点。已提交的买卖、过图和交票不重放。
                if replanned:
                    raise
                state = _replan(self, folder, error)
                replanned = True
                continue

            updated = latest_trade(folder)
            if updated.get("票号") != self.ticket_id:
                raise RuntimeError("未确认本票交易结果，停止重复提交")
            if (not (verify_local and updated.get("操作") == "前往卖货")
                    and (updated.get("持货") or {}).keys() == cargo.keys()
                    and updated.get("银票") == state.get("银票")):
                raise RuntimeError("交易后行囊和银票均未变化，停止重复交易")
            state, replanned, first_visit = updated, False, False

    def diagnostic_state(self):
        saved = latest_trade(folder_for("trades"))
        if saved.get("票号") != self.ticket_id:
            return {}
        return {k: saved[k] for k in ("地图", "当前节点", "下一站", "持货", "银票") if k in saved}

    def _resume(self):
        """恢复票号及本地交易进度，供启动时核对。"""
        if self.npc_vision is None:
            raise RuntimeError("跑商需要绑定 HDMI，请从 HDMI 页或后台启动")
        now = clock.time()
        state = resume_trade(folder_for("trades"), now)
        cycle_prices(folder_for("prices"), period(now))
        self.ticket_id = state.get("票号") or uuid4().hex  # 同一票的成交和过图记录共用此编号
        return state

    def _open_tracker(self):
        open_tracker(self)

    def _resume_window(self, state):
        """重启时先处理上次留下的单个窗口，绝不重放交易或对话选项。"""
        self.next_frame()
        windows = self.npc_vision.detect(self.frame, windows_only=True)
        if not windows:
            return
        if len(windows) != 1 or self.npc_vision.captcha(self.frame):
            raise RuntimeError("续跑时有遮挡或验证窗口，未发送操作")
        name = windows[0]["name"]
        if name == "地图窗口" and (panel := locate_tab(self.frame)):
            self.walker.close_map(panel)
        elif name == "交易窗口" and shop_origin(frame=self.frame) is not None:
            cash, cargo = self.shop.state(None)
            state.update(银票=cash, 持货=holdings(cargo))
            self.shop.close()
        elif name == "对话窗口" and (skip := self._dialog("路过啦")):
            self.select(skip, "路过啦", stable(lambda: not self.npc_vision.detect(self.frame, windows_only=True)),
                        "商人对话未关闭")
        else:
            raise RuntimeError(f"续跑时无法安全关闭{name}，未发送操作")

    def _sell_goods(self, scene, cargo):
        """先记录持货和下一站，再前往卖货市场核对回收价。"""
        market = sale_market(cargo)
        target = WORLD.scene(market)["name"]
        self.log_info(f"{scene} 持货 {cargo}，前往{target}核对并卖出")
        save_trade(folder_for("trades"), clock.time(), self.ticket_id, "前往卖货",
                   地图=scene, 持货=cargo, 下一站=target)
        if scene != target:
            self.goto(market, start=scene)
        self.market.run(market, None)

    def _buy_goods(self, scene):
        """依次尝试采购路线，所有市场都无合适商品时返回 False。"""
        for market, destination in purchase_route(scene):
            if scene == "北俱芦洲":
                self.log_info(f"北俱已售清，距大刷 {clock.until_refresh(clock.time()):.0f} 秒，去{WORLD.scene(market)['name']}采购")
                self.goto(market, start=scene)
                now = clock.time()
                delay = clock.until_refresh(now)
                if market == 地图.傲来国 and delay <= AOLAI_REFRESH_LEAD:
                    book = price_book(folder_for("prices"), now, clock.SECOND_REFRESH)
                    if not any(can_buy("傲来国", "盐", book[p]["买价"].get("盐"))
                               for p in WORLD.market_pair(market) if p in book):
                        self.log_info(f"已回傲来，本轮没有已确认的低价盐，等 {delay+2:.1f} 秒看新价")
                        self.sleep(delay + 2)
            if self.market.run(market, destination) is None:
                return True
        return False

    def reset_to_start(self):
        """不盲目关窗或走位；起点由用户准备，再由画面验证。"""
        pass

    def verify_start_state(self):
        """检查任务追踪或当前地图能否提供启动依据。"""
        return self.ticket.visible() or self.current_map() is not None

    def _transfer(self, edge, destination):
        """执行一段过图，成功后记录目的地和出发点 ID。"""
        if edge["from"] == 传送点.花果山入口:
            self.market.sample_aolai()
        Navigator._transfer(self, edge, destination)
        if isinstance(getattr(self, "ticket_id", None), str):
            save_trade(folder_for("trades"), clock.time(), self.ticket_id, "过图",
                       地图=destination, 入口=edge["from"])
