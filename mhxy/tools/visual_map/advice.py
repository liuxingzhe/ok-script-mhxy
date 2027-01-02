"""只读导航判断。所有距离均为原始场景像素，阈值只用于回放观察。"""
from collections import deque
from math import dist

NEAR_PX = 120
STILL_PX = 12
STUCK_SECONDS = 3


class Advice:
    def __init__(self):
        self.history = deque(maxlen=20)
        self.key = None
        self.walk = self.visibility = None

    def event(self, at, pid, action, visible):
        if visible is not None:
            self.visibility = at, pid, visible
        if action == "提交寻路":
            self.walk = at, pid
            self.history.clear()
        elif action in ("点击目标", "对话成功", "对话失败", "过图成功", "过图失败"):
            self.walk = None
            self.history.clear()

    def assess(self, now, scene, part, pid, pos, goal, origin):
        key = scene, part, pid
        if key != self.key or pos is None or (self.history and now-self.history[-1][0] > 1.5):
            self.history.clear()
        self.key = key
        result = dict(到达附近=None, 移动=None, 疑似卡住=None, 目标可见=None,
                      预计屏幕位置=None, 建议="等待定位")
        if pos is None or goal is None or not pid or not pid.startswith(scene+'.'):
            return result
        if self.visibility and self.visibility[1] == pid and 0 <= now-self.visibility[0] <= 1:
            result['目标可见'] = self.visibility[2]
        x,y = (round(float(a-b)) for a,b in zip(goal,origin))
        inside = 0 <= x < 640 and 0 <= y < 480
        if inside:
            result['预计屏幕位置'] = [x,y]
        near = dist(pos,goal) <= NEAR_PX
        self.history.append((now,tuple(pos),near))
        if len(self.history)<2:
            return result
        moving = dist(pos,self.history[-2][1]) > STILL_PX
        arrived = near and self.history[-2][2]
        walking = self.walk and self.walk[1]==pid and 0 <= now-self.walk[0] <= 30
        stuck = False
        if walking and not near:
            for t,p,_ in reversed(self.history):
                if t < self.walk[0] or dist(pos,p)>STILL_PX:
                    break
                if now-t >= STUCK_SECONDS:
                    stuck = True
                    break
        if stuck:
            suggestion = "复核路线"
        elif near and moving:
            suggestion = "等待停稳"
        elif arrived and inside and result['目标可见'] is False:
            suggestion = "复核遮挡"
        elif arrived:
            suggestion = "核对目标"
        elif near:
            suggestion = "等待停稳"
        elif moving or walking:
            suggestion = "继续观察移动"
        else:
            suggestion = "核对寻路目标"
        result.update(移动=moving, 到达附近=arrived, 疑似卡住=stuck, 建议=suggestion)
        return result


def summarize(path):
    """按目标汇总动作和观察值，连续疑似卡住只记一次。"""
    from collections import Counter, defaultdict
    from datetime import datetime
    import json

    stats = defaultdict(Counter)
    previous = {}
    for line in path.read_text('utf-8-sig').splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        target = row.get("目标")
        if not target:
            continue
        count = stats[target]
        last = previous.get(target)
        if last and not 0 <= (datetime.fromisoformat(row["时间"]) -
                              datetime.fromisoformat(last["时间"])).total_seconds() <= 1.5:
            last = None
        if row["类型"] == "动作":
            action = row["实际操作"]
            count[action] += 1
            if action == "打开地图" and last and last["到达附近"] and not last["移动"]:
                count["近处停稳后开图"] += 1
            previous.pop(target,None)
            continue
        count["采样"] += 1
        if row.get("疑似卡住") and not (last and last.get("疑似卡住")):
            count["疑似卡住次数"] += 1
        if row.get("建议") == "复核遮挡":
            count["遮挡待复核帧"] += 1
        previous[target] = row
    return stats


if __name__ == "__main__":
    from pathlib import Path
    for file in sorted((Path(__file__).resolve().parents[2]/"logs/gps").glob("*.jsonl")):
        print(file.name)
        for target, counts in summarize(file).items():
            print(target, dict(counts))
