"""离线复核单一目标，录像没有输入事件，不能推断真实点击和卡住次数。"""
import csv
import cv2
cv2.setNumThreads(3)
from collections import Counter
from advice import Advice
from atlas import read, window_hits
from arena import Arena
from dual import DualGPS, NEW, FRAMES, json


def replay(target):
    gps = DualGPS()
    advice = Advice()
    arena = Arena()
    counts = Counter()
    nearby = 0
    previous = None
    path = NEW / f'{target}.advice.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['帧','目标','距离像素','到达附近','移动','推算位置','建议'])
        for scene,key in json.loads((NEW/'frames.json').read_text()):
            if not target.startswith(scene+'.'):
                continue
            clip,num = key.rsplit('_',1)
            if previous != (clip,int(num)-12):
                advice = Advice()
            previous = clip,int(num)
            f = read(FRAMES/(key+'.png'))
            part = origin = goal = pos = distance = None
            if not arena.matches(f) and not window_hits(f):
                _,hit,foot,distance = gps.draw(f,scene,target)
                if hit and foot is not None:
                    part,origin,_ = hit
                    pos = origin+foot
                    goal = gps.points.get(target,{}).get(str(part))
            r = advice.assess(int(num)/24,scene,part,target,pos,goal,origin)
            writer.writerow([key,target,distance,r['到达附近'],r['移动'],r['预计屏幕位置'],r['建议']])
            counts[r['建议']] += 1
            nearby += int(bool(r['到达附近']))
    print(target, sum(counts.values()), nearby, dict(counts))


if __name__ == '__main__':
    replay('diyu.merchant')
    replay('aolai.huaguo_entrance')
    replay('beiju.didun_gui')
