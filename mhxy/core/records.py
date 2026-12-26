"""每天按本地日期追加记录。价格只写本次观测，读取时合并同轮数据。"""
import json
from datetime import datetime

from mhxy.core.trade import market_cycle, phase


def local_time(timestamp):
    return datetime.fromtimestamp(timestamp).isoformat(" ", timespec="seconds")


def append_record(folder, timestamp, **data):
    stamp = local_time(timestamp)
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / f"{stamp[:10]}.jsonl").open("a", encoding="utf8") as stream:
        stream.write(json.dumps({"记录时间": stamp, **data}, ensure_ascii=False) + "\n")


def period(timestamp):
    return local_time(market_cycle(timestamp)*600 + 10)


def price_book(folder, start, refresh):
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
                row = json.loads(line)
                if row["大刷"] != cycle:
                    continue
                entry = book.setdefault(row["商人ID"], {"卖价": {}})
                entry["库存"] = row["库存"]
                entry["记录时间"] = row["记录时间"]
                if row["买价"]:
                    entry["买价"] = row["买价"]
                if refresh and row["二刷设置"] == refresh and row["阶段"] == stage:
                    entry["卖价"].update(row["卖价"])
    return {pid: entry for pid, entry in book.items() if "买价" in entry or entry["卖价"] and pid.startswith("beiju.")}
