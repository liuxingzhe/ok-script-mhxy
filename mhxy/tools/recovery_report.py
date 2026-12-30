"""直接运行，按首次失败的环节汇总。只读日志，不启动 HDMI 或执行游戏操作。"""
import json
from collections import Counter, defaultdict
from pathlib import Path


def summarize(folder):
    """按异常记录汇总故障和恢复情况。"""
    events = {}
    for path in sorted(folder.glob("????-??-??.jsonl")):
        with path.open(encoding="utf8") as rows:
            for row in rows:
                try:
                    event = json.loads(row)
                    key, status = event["编号"], event["结果"]
                except (ValueError, KeyError, TypeError):
                    continue  # 进程突然退出可能留下半行
                if status == "首次失败":
                    events[key] = event
                elif key in events:
                    events[key]["结果"] = status
    groups = defaultdict(Counter)
    for event in events.values():
        label = event["操作"], event["异常"]
        counts = groups[label]
        counts["总数"] += 1
        status = event["结果"]
        if status in ("复核成功", "重试成功"):
            counts["恢复"] += 1
        elif status == "任务停止":
            counts["停止"] += 1
        else:
            counts["其他"] += 1
    return groups


if __name__ == "__main__":
    folder = Path(__file__).resolve().parents[1] / "logs/recovery"
    groups = summarize(folder)
    print("总数  恢复  停止  其他  环节 / 首次异常")
    for (action, error), n in sorted(groups.items(), key=lambda pair: -pair[1]["总数"]):
        print(f"{n['总数']:4} {n['恢复']:5} {n['停止']:5} {n['其他']:5}  {action} / {error}")
    print("其他含改道、局部失败或未记录结束的事件。日志目录", folder)

    # 旧版没有事件编号，只能独立统计尝试次数，不能与上面的事件数相加。
    attempts = Counter()
    for path in (folder.parent / "interactions").glob("*失败/info.json"):
        try:
            data = json.loads(path.read_text("utf8"))
            attempts[data["名称"], data["目标"], data["异常"]] += 1
        except (OSError, ValueError, TypeError, KeyError):
            continue
    if attempts:
        print(f"交互失败现场共 {attempts.total()} 次（含旧记录和重复尝试），前 10 项")
        for (name, target, error), count in attempts.most_common(10):
            print(f"{count:4}  {name} ({target}) / {error}")
