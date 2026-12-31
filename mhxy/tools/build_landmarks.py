"""从不同站位的成功交互中保留相对 NPC 位置稳定的背景特征。"""
import json

import cv2
import numpy as np

from mhxy.core.navigation.world import WORLD
from mhxy.core.vision.landmarks import FILE, features


def samples(pid):
    logs = FILE.parents[1] / "logs/interactions"
    for path in sorted(logs.glob(f"*交互_{pid}_成功/before.png")):
        info = json.loads(path.with_name("info.json").read_text("utf8"))
        if not (box := info.get("检测框xywh")):
            continue
        x, y, w, h = box
        pts, desc = features(cv2.imdecode(np.fromfile(path, np.uint8), 1))
        if desc is not None:
            yield pts - (x+w//2, y+h//2), desc


def build(frames):
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    result = []
    for i, (pts, desc) in enumerate(frames):
        keep = set()
        for other, ref in frames[:i]:
            for m in matcher.match(desc, ref):
                p = pts[m.queryIdx]
                if m.distance <= 40 and max(abs(p)) > 65 and max(abs(p-other[m.trainIdx])) <= 15:
                    keep.add(m.queryIdx)
        indices = sorted(keep)
        for idx in indices[::max(1, len(indices)//100)]:
            result.append(np.r_[pts[idx], desc[idx]])
    return np.asarray(result, dtype=np.int16)


if __name__ == "__main__":
    cv2.setNumThreads(4)
    refs = {}
    for pid, point in WORLD.points.items():
        if point["type"] == "npc":
            data = build(list(samples(pid)))
            print(pid, len(data))
            if len(data) >= 12:
                refs[pid] = data
    np.savez_compressed(FILE, **refs)
