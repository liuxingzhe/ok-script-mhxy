"""从成功交互的背景特征估算 NPC 位置，地形模型独立复核。"""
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
    match = _match(frame, candidates)
    return match[0] if match else None


def terrain_npc_center(frame, pid, vision):
    """地形框被裁切或标注偏心时，不能直接点地形中心。"""
    if pid not in _references() or vision.detect(frame, windows_only=True):
        return None
    hits = vision.detect_terrain(frame)
    if not isinstance(hits, list) or len(hits) != 1 or hits[0]["name"] != pid or hits[0]["confidence"] < .85:
        return None
    match = _match(frame, (pid,), precise=True)
    if not match:
        return None
    _, x, y = match
    l, t, r, b = hits[0]["xyxy"]
    cx, cy = (l+r)//2, (t+b)//2
    if abs(x-cx) <= 10 and abs(y-cy) <= 14 and 60 <= x <= 470 and 100 <= y <= 395:
        return (x+cx)//2, (y+cy)//2


def _match(frame, candidates, *, precise=False):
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
        aligned = points[src[np.max(np.abs(centers - (x, y)), axis=1) <= (6 if precise else 18)]]
        if (10 < x < 630 and 20 < y < 455 and len(aligned) >= (20 if precise else 10)
                and np.ptp(aligned, axis=0).min() >= 75):
            found.append((pid, round(x), round(y)))
    return found[0] if len(found) == 1 else None
