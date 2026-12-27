"""每天按本地日期追加记录。价格只写本次观测，读取时合并同轮数据。"""
import json
from datetime import datetime

from mhxy.config.goods import CAPACITY
from mhxy.core.trade import market_cycle, phase


def local_time(timestamp):
    return datetime.fromtimestamp(timestamp).isoformat(" ", timespec="seconds")


def append_record(folder, timestamp, **data):
    stamp = local_time(timestamp)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{stamp[:10]}.jsonl").open("a", encoding="utf8") as stream:
        stream.write(json.dumps({"记录时间": stamp, **data}, ensure_ascii=False) + "\n")


def latest_trade(folder):
    """单账号进度。首次升级或快照损坏时，只取最近一条完整流水。"""
    path = folder / "latest.json"
    if path.is_file():
        try:
            state = json.loads(path.read_text(encoding="utf8"))
            if isinstance(state, dict) and "记录时间" in state:
                return state
        except json.JSONDecodeError:
            pass
    for path in sorted(folder.glob("????-??-??.jsonl"), reverse=True):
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
    state = latest_trade(folder)
    if not state:
        return {}
    if state.get("待确认交易"):
        return state
    try:
        stamp = datetime.fromisoformat(state.get("核实时间") or state["记录时间"])
    except (ValueError, TypeError):
        return {}
    # 画面没有票号，过图不能无限延长旧票的有效期。
    age = (datetime.fromtimestamp(now) - stamp).total_seconds()
    return state if 0 <= age <= 3600 else {}


def save_trade(folder, now, ticket, action, **fields):
    """历史每次追加，最新进度原子替换。金额以交易窗实读为准。"""
    stamp = local_time(now)
    old = latest_trade(folder)
    if action == "领票" or old.get("票号") != ticket:
        old = {}
    state = {k: old.get(k) for k in ("银票", "持货", "商人资格", "资格确认时间", "核实时间",
                                      "下一站", "最近成交", "待确认交易")}
    state.update(票号=ticket, 操作=action, 当前节点=action, **fields)
    if not state["商人资格"]:
        state["商人资格"] = "未核实"
    if action in ("领票", "核对", "行囊核对", "买入", "卖出"):
        state.update(核实时间=stamp, 待确认交易=None)
    if action in ("领票", "买入", "卖出"):
        state.update(商人资格="已确认", 资格确认时间=stamp)
    if action == "资格异常":
        state.update(商人资格="需核实", 资格确认时间=stamp)
    if action == "领票":
        state["持货"] = {}
    if action in ("准备买入", "准备卖出"):
        state["待确认交易"] = dict(fields, 方向=action[2:], 时间=stamp)
    if action in ("买入", "卖出"):
        amount = abs(fields["银票"] - fields["成交前银票"])
        price, item = fields["单价"], fields["商品"]
        qty, rem = divmod(amount, price)
        qty = qty if not rem and 0 < qty <= CAPACITY else None
        cargo = dict(state["持货"] or {})
        if action == "买入":
            previous = cargo.get(item, 0)
            cargo[item] = previous+qty if previous is not None and qty else None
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
    folder.mkdir(parents=True, exist_ok=True)
    write_latest(folder, {"记录时间": stamp, **state})
    append_record(folder, now, **state)


def write_latest(folder, data):
    target = folder / "latest.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(target)


def latest_prices(folder):
    path = folder / "latest.json"
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf8"))
        except json.JSONDecodeError:
            pass
    return {}


def shelf_prices(folder, pid, now):
    cycle = period(now)
    prices = latest_prices(folder).get(pid, {}).get("买价", {})
    return {item: row["单价"] for item, row in prices.items() if row["大刷"] == cycle}


def save_price(folder, now, ticket, pid, scene, name, item, price, selling, refresh):
    """单品实读独立于整店比价缓存。买卖方向以玩家为准。"""
    side = "卖价" if selling else "买价"
    observation = dict(单价=int(price), 记录时间=local_time(now), 大刷=period(now),
                       阶段=phase(now, 0, refresh), 二刷设置=refresh)
    append_record(folder, now, 来源="实读", 票号=ticket, 商人ID=pid, 地图=scene,
                  商人=name, 商品=item, 方向=side, **observation)
    latest = latest_prices(folder)
    shop = latest.setdefault(pid, dict(地图=scene, 商人=name, 买价={}, 卖价={}))
    shop[side][item] = observation
    write_latest(folder, latest)


def period(timestamp):
    return local_time(market_cycle(timestamp)*600 + 10)


def price_book(folder, start, refresh, *, selling=False):
    cycle = period(start)
    stage = phase(start, 0, refresh)
    book = {}
    # 午夜前一轮延续到次日 00:00:10。
    for day in dict.fromkeys((cycle[:10], local_time(start)[:10])):
        path = folder / f"{day}.jsonl"
        if not path.exists():
            continue
        with path.open(encoding="utf8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row["大刷"] != cycle:
                    continue
                if selling and (not refresh or row["二刷设置"] != refresh or row["阶段"] != stage):
                    continue
                entry = book.setdefault(row["商人ID"], {"卖价": {}, "买价": {}, "库存": {}})
                if row.get("来源") == "实读":
                    if selling and row["方向"] == "卖价":
                        entry["卖价"][row["商品"]] = row["单价"]
                        entry["记录时间"] = row["记录时间"]
                    elif row["方向"] == "买价" and row["商品"] in entry["买价"]:
                        entry["买价"][row["商品"]] = row["单价"]
                    continue
                entry["库存"] = row["库存"]
                entry["记录时间"] = row["记录时间"]
                if row["买价"]:
                    entry["买价"] = row["买价"]
                if refresh and row["二刷设置"] == refresh and row["阶段"] == stage:
                    entry["卖价"].update(row["卖价"])
    return {pid: entry for pid, entry in book.items() if entry["卖价" if selling else "买价"]}
