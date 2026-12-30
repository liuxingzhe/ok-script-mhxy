"""每天按本地日期追加记录。价格只写本次观测，读取时合并同轮数据。"""
import json
from copy import deepcopy
from datetime import datetime
from functools import lru_cache

from mhxy.config.goods import CAPACITY
from mhxy.config.mhxy_config import ROOT
from mhxy.core.navigation.world import WORLD
from mhxy.task.business import clock
from mhxy.task.business.clock import market_cycle, phase, quote_valid


def folder_for(kind, root=None):
    return (root or ROOT) / "mhxy/data" / kind


def migrate_records(root, kind):
    """只在程序启动时迁移旧记录，遇到同名文件保留原件。"""
    folder = folder_for(kind, root)
    old = root / "mhxy/logs" / kind
    if old.is_dir() and not old.is_symlink():
        for path in old.iterdir():
            if path.is_symlink() or not path.is_file():
                continue
            if path.match("????-??-??.jsonl"):
                target = folder / "history" / path.name
            elif path.name == "latest.json":
                target = folder / path.name
            else:
                continue
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                path.rename(target)
        if not any(old.iterdir()):
            old.rmdir()
    return folder


def local_time(timestamp):
    """把时间戳转成本地时间字符串，精确到秒。"""
    return datetime.fromtimestamp(timestamp).isoformat(" ", timespec="seconds")


def append_record(folder, timestamp, **data):
    """向当天 JSONL 流水追加一行，同步已加载的历史索引。"""
    stamp = local_time(timestamp)
    folder = folder / "history"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stamp[:10]}.jsonl"
    row = {"记录时间": stamp, **data}
    cache = _history(path) if "大刷" in data else None
    if cache is not None and "version" in cache and cache["version"] != _version(path):
        cache.clear()
    with path.open("a", encoding="utf8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    if cache:
        cache["cycles"].setdefault(row["大刷"], []).append(deepcopy(row))
        cache["version"] = _version(path)


@lru_cache(maxsize=8)
def _snapshot(path):
    """按文件路径隔离最新状态缓存。"""
    return {}


def _version(path):
    """用文件标识、大小和修改时间判断磁盘数据是否变化。"""
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def _read_snapshot(path):
    """文件替换或外部编辑后重载。调用方修改返回值不会污染缓存。"""
    cache = _snapshot(path)
    try:
        version = _version(path)
        if version is None:
            cache.clear()
            return {}
        if cache.get("version") != version:
            data = json.loads(path.read_text(encoding="utf8"))
            if not isinstance(data, dict):
                return {}
            cache.update(version=version, data=data)
        return deepcopy(cache["data"])
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        cache.clear()
        return {}


def latest_trade(folder):
    """单账号进度。首次升级或快照损坏时，只取最近一条完整流水。"""
    state = _read_snapshot(folder / "latest.json")
    if "记录时间" in state:
        return state
    for path in sorted((folder / "history").glob("????-??-??.jsonl"), reverse=True):
        for line in reversed(path.read_text(encoding="utf8").splitlines()):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get("操作") == "买入" and "持货" not in row and row.get("商品"):
                row["持货"] = {row["商品"]: None}
            return row
    return {}


def resume_trade(folder, now):
    """恢复可续跑的交易状态，过期余额和资格不作为当前实测值。"""
    state = latest_trade(folder)
    if not state:
        return {}
    if state.get("操作") == "已交票":
        return {}
    try:
        stamp = datetime.fromisoformat(state.get("核实时间") or state.get("记录时间"))
    except (ValueError, TypeError):
        return {}
    # 画面没有票号，过图不能无限延长旧票的有效期。
    age = (datetime.fromtimestamp(now) - stamp).total_seconds()
    if age < 0:
        return {}
    if age <= 3600:
        return state
    # 久停后只保留持货线索，不用过时的金额交票。任务是否还在由追踪栏确认。
    if not state.get("持货"):
        return {}
    return {**state, "银票": None, "商人资格": "未核实", "资格确认时间": None}


def save_trade(folder, now, ticket, action, **fields):
    """历史每次追加，最新进度原子替换。金额以交易窗实读为准。"""
    stamp = local_time(now)
    old = resume_trade(folder, now) if action in ("过图", "前往卖货") else latest_trade(folder)
    if action == "领票" or old.get("票号") != ticket:
        old = {}
    state = {k: old.get(k) for k in ("银票", "持货", "商人资格", "资格确认时间", "核实时间",
                                      "下一站", "最近成交")}
    state.update(票号=ticket, 操作=action, 当前节点=action, **fields)
    if not state["商人资格"]:
        state["商人资格"] = "未核实"
    if action in ("领票", "核对", "行囊核对", "买入", "卖出"):
        state["核实时间"] = stamp
    if action in ("领票", "买入", "卖出"):
        state.update(商人资格="已确认", 资格确认时间=stamp)
    if action == "资格异常":
        state.update(商人资格="需核实", 资格确认时间=stamp)
    if action == "领票":
        state["持货"] = {}
    elif action == "已交票":
        state.update(持货={}, 银票=None)
    if action in ("买入", "卖出"):
        amount = abs(fields["银票"] - fields["成交前银票"])
        price, item = fields["单价"], fields["商品"]
        qty, rem = divmod(amount, price)
        qty = qty if not rem and 0 < qty <= CAPACITY else None
        cargo = dict(old.get("持货") or {})
        if action == "买入":
            previous = cargo.get(item, 0)
            cargo[item] = previous+qty if previous is not None and qty else None
        elif fields.get("持货") is not None:
            cargo = fields["持货"]
        elif qty and cargo.get(item) and qty <= cargo[item]:
            cargo[item] -= qty
            if not cargo[item]:
                del cargo[item]
        else:
            cargo[item] = None
        state.update(持货=cargo, 成交金额=amount, 数量=qty)
        state["最近成交"] = {k: state[k] for k in ("操作", "商人ID", "商品", "单价", "数量", "成交金额")}
        state["最近成交"]["时间"] = stamp
    if action == "过图":
        state["当前节点"] = "前往卖货" if state["持货"] else "前往采购"
    if action == "买入":
        state["当前节点"] = "前往卖货"
    if not state["持货"]:
        state["下一站"] = None
    if action == "卖出" and not state["持货"]:
        state["当前节点"] = "已售清"
    write_latest(folder, {"记录时间": stamp, **state})
    append_record(folder, now, **state)


def write_latest(folder, data):
    """用临时文件替换最新快照，并更新进程内缓存。"""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "latest.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(target)
    _snapshot(target).update(version=_version(target), data=deepcopy(data))


def _update_item(shop, item, side, observation):
    """将一次观测合入商品记录，回收价按二刷阶段区分。"""
    row = shop["商品"].setdefault(item, {})
    if side == "买价":
        if "单价" not in row:
            shop["待补采"] = True
        row["单价"] = observation["单价"]
        return
    stage = observation.get("阶段") or "时间未知"
    row.setdefault("回收价", {})[stage] = {
        "价格": observation["单价"], "二刷设置": observation.get("二刷设置"),
    }


def cycle_prices(folder, cycle):
    """兼容按商人 ID 或按大刷时间存储的旧快照。"""
    latest = _read_snapshot(folder / "latest.json")
    maps = latest.get(cycle, {})
    for pid, shop in latest.items():
        if "地图" in shop and "商人" in shop:
            maps.setdefault(shop["地图"], {})[shop["商人"]] = dict(shop, 商人ID=pid)
    for shops in maps.values():
        for name, shop in list(shops.items()):
            if "商品" in shop:
                if "库存" in shop or any("单价时间" in data for data in shop["商品"].values()):
                    # 旧版没有货架的零散报价只能补采，不能直接用于整店比价。
                    converted = {"商人ID": shop["商人ID"], "商品": {}}
                    for item, data in shop["商品"].items():
                        if data.get("单价") is not None:
                            _update_item(converted, item, "买价", data)
                        for stage, quote in data.get("回收价", {}).items():
                            if quote:
                                _update_item(converted, item, "卖价", dict(quote, 阶段=stage, 单价=quote["价格"]))
                    if shop.get("货架"):
                        converted.pop("待补采", None)
                    shops[name] = converted
                continue
            converted = {"商人ID": shop["商人ID"], "商品": {}}
            for side in ("买价", "卖价"):
                for item, row in shop.get(side, {}).items():
                    if row.get("大刷", cycle) == cycle:
                        _update_item(converted, item, side, row)
            if converted["商品"]:
                shops[name] = converted
            else:
                del shops[name]
    return {scene: shops for scene, shops in maps.items() if shops}


def shelf_prices(folder, pid, now):
    """取指定商人当前大刷内的货架价，允许只读到部分商品。"""
    for shops in cycle_prices(folder, period(now)).values():
        for shop in shops.values():
            if shop["商人ID"] == pid:
                return _buy_prices(shop)
    return {}


def _buy_prices(shop):
    """从商品明细提取有买入单价的条目。"""
    return {item: row["单价"] for item, row in shop["商品"].items() if "单价" in row}


def record_price(ticket, pid, item, price, selling=False, *, since=None):
    """记录实读单价。since 为采价开始时间，跨刷新时丢弃旧窗口报价。"""
    if isinstance(ticket, str) and pid:
        now = clock.time()
        if since is not None and not quote_valid(since, now, clock.SECOND_REFRESH):
            return  # 旧窗口的数字不能写进新一轮行情。
        save_price(folder_for("prices"), now, ticket, pid,
                   WORLD.point_scene[pid]["name"], WORLD.points[pid]["name"],
                   item, price, selling, clock.SECOND_REFRESH)


def record_quotes(ticket, now, pid, buy, sell, previous=None):
    """保存本店本轮完整报价，只追加相对上次变化的行情。"""
    previous = previous or {}
    save_shop(folder_for("prices"), now, 票号=ticket, 大刷=period(now), 二刷设置=clock.SECOND_REFRESH,
              阶段=phase(now, 0, clock.SECOND_REFRESH), 地图=WORLD.point_scene[pid]["name"],
              商人ID=pid, 商人=WORLD.points[pid]["name"],
              买价={} if previous.get("买价") == buy else buy,
              卖价={k: v for k, v in sell.items() if k not in previous.get("卖价", {})})


def save_price(folder, now, ticket, pid, scene, name, item, price, selling, refresh):
    """最新行情按大刷、地图、商人分组。历史逐笔追加。"""
    cycle = period(now)
    side = "卖价" if selling else "买价"
    observation = dict(单价=int(price), 阶段=phase(now, 0, refresh), 二刷设置=refresh)
    append_record(folder, now, 来源="实读", 票号=ticket, 大刷=cycle, 商人ID=pid, 地图=scene,
                  商人=name, 商品=item, 方向=side, **observation)
    maps = cycle_prices(folder, cycle)
    shop = maps.setdefault(scene, {}).setdefault(name, {"商人ID": pid, "商品": {}})
    _update_item(shop, item, side, observation)
    write_latest(folder, {cycle: maps})


def save_shop(folder, now, **row):
    """整店采价完成后才参与比价。"""
    row.pop("库存", None)
    append_record(folder, now, 来源="整店", **row)
    maps = cycle_prices(folder, row["大刷"])
    shop = maps.setdefault(row["地图"], {}).setdefault(
        row["商人"], {"商人ID": row["商人ID"], "商品": {}})
    if row["买价"]:
        for item in shop["商品"].keys() - row["买价"].keys():
            data = shop["商品"][item]
            data.pop("单价", None)
            if not data:
                del shop["商品"][item]
    for side in ("买价", "卖价"):
        for item, price in row[side].items():
            _update_item(shop, item, side, dict(单价=price, 阶段=row["阶段"], 二刷设置=row["二刷设置"]))
    if row["买价"]:
        shop.pop("待补采", None)
    write_latest(folder, {row["大刷"]: maps})


def period(timestamp):
    """返回当前大刷开始的本地时间，作为行情分组键。"""
    return local_time(market_cycle(timestamp)*600 + 10)


@lru_cache(maxsize=2)
def _history(path):
    """为每个日流水文件分配独立缓存。"""
    return {}


def _daily_prices(path):
    """按大刷索引当天流水，保留跨午夜所需的两天。"""
    cache = _history(path)
    version = _version(path)
    if cache and cache["version"] == version:
        return cache["cycles"]
    cycles = {}
    if version is not None:
        with path.open(encoding="utf8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict) and row.get("大刷"):
                    cycles.setdefault(row["大刷"], []).append(row)
    cache.update(version=version, cycles=cycles)
    return cycles


def price_book(folder, start, refresh, *, selling=False):
    """默认只取完整买价，True 只取有效卖价，None 同时取两侧供选店。"""
    def usable(buy, sell):
        return (buy or sell) if selling is None else (sell if selling else buy)

    cycle = period(start)
    stage = phase(start, 0, refresh)
    book = {}
    maps = cycle_prices(folder, cycle)
    if maps:
        for shops in maps.values():
            for shop in shops.values():
                items = shop["商品"]
                buy = {} if shop.get("待补采") else _buy_prices(shop)
                sell = {}
                for item, data in items.items():
                    quote = data.get("回收价", {}).get(stage)
                    if refresh and quote and quote["二刷设置"] == refresh:
                        sell[item] = quote["价格"]
                if usable(buy, sell):
                    book[shop["商人ID"]] = dict(买价=buy, 卖价=sell)
        return book
    # 旧版本只有流水时兜底。午夜前一轮延续到次日 00:00:10。
    for day in dict.fromkeys((cycle[:10], local_time(start)[:10])):
        path = folder / "history" / f"{day}.jsonl"
        for row in _daily_prices(path).get(cycle, ()):
            valid = refresh and row["二刷设置"] == refresh and row["阶段"] == stage
            entry = book.setdefault(row["商人ID"], {"卖价": {}, "买价": {}})
            if row.get("来源") == "实读":
                if valid and row["方向"] == "卖价":
                    entry["卖价"][row["商品"]] = row["单价"]
                elif row["方向"] == "买价" and row["商品"] in entry["买价"]:
                    entry["买价"][row["商品"]] = row["单价"]
                continue
            if row["买价"]:
                entry["买价"] = row["买价"].copy()
            if valid:
                entry["卖价"].update(row["卖价"])
    return {pid: entry for pid, entry in book.items() if usable(entry["买价"], entry["卖价"])}
