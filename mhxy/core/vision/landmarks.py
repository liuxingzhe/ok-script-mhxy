"""固定 NPC 周边地形只用于选择寻路目标，不生成点击坐标。"""
from functools import cache

import cv2
import numpy as np

from mhxy.config.device import ASSETS


FILE = ASSETS / "landmarks.npz"


def features(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # 排除顶栏、任务栏、工具栏及角色周围高频遮挡。
    mask = np.zeros_like(gray)
    mask[88:420, 32:475] = 255
    mask[330:, :275] = 0
    mask[165:300, 265:375] = 0
    points, descriptors = cv2.ORB_create(1500, nlevels=1).detectAndCompute(gray, mask)
    return np.int16([p.pt for p in points]), descriptors


@cache
def _references():
    if not FILE.exists():
        return {}
    with np.load(FILE) as data:
        return dict(data)


def nearby_landmark(frame, candidates):
    if not isinstance(frame, np.ndarray) or frame.shape[:2] != (480, 640):
        return None
    refs = _references()
    if not any(pid in refs for pid in candidates):
        return None
    points, desc = features(frame)
    if desc is None:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    found = []
    for pid in candidates:
        if pid not in refs:
            continue
        ref = refs[pid]
        hits = [(m.queryIdx, m.trainIdx) for m in matcher.match(desc, ref[:, 2:].astype(np.uint8))
                if m.distance <= 36]
        if len(hits) < 10:
            continue
        src, dst = np.asarray(hits).T
        # 多处背景反推的 NPC 位置应一致，排除摊位、玩家和重复纹理。
        centers = points[src] - ref[dst, :2]
        x, y = np.median(centers, axis=0)
        aligned = points[src[np.max(np.abs(centers - (x, y)), axis=1) <= 18]]
        if (10 < x < 630 and 20 < y < 455 and len(aligned) >= 10
                and np.ptp(aligned, axis=0).min() >= 75):
            found.append(pid)
    return found[0] if len(found) == 1 else None
