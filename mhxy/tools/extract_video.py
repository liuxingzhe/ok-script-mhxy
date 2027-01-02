"""直接运行，提取本地 640×480 跑商录像中的候选画面，不自动写入正式标注。"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT.parent))

from mhxy.core.vision.detector import Vision
from mhxy.core.vision.scene import terrain_frame
from mhxy.core.vision.window import window_hits

SOURCE = ROOT / "video"  # 也可改为 video/raw 下的某次录制目录
START = {"1.mp4": 135}  # 本批排除登录、扫码片段，换录像时改为 {}
SAMPLE_FPS = 3
WEIGHTS = {"npc": "npc", "terrain": "terrain"}
PANELS = {"交易窗口": "shop", "地图窗口": "map", "对话窗口": "dialog"}


def samples(path, start):
    """使用 MP4 自身的帧率和帧号，转码后不依赖原采集 CSV。"""
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or (cap.get(3), cap.get(4)) != (640, 480):
            raise ValueError(f"需要可解码的 640×480 游戏录像：{path}")
        first = round(start * fps)
        step = max(1, round(fps / SAMPLE_FPS))
        if first:
            if not cap.set(cv2.CAP_PROP_POS_FRAMES, first) or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != first:
                raise ValueError(f"无法跳过开头片段 {path}")
        index = first
        while cap.grab():
            if (index - first) % step == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ValueError(f"解码失败：{path} 第 {index} 帧")
                yield index, round(index / fps, 3), frame
            index += 1
    finally:
        cap.release()


def extract(paths, output, starts):
    """窗口出现前保留交互现场，过图前后保留入口和落脚点。"""
    vision = Vision()
    seen = defaultdict(list)
    rows = []

    def save(item, category):
        path, index, sec, frame, scene, panel = item
        small = cv2.resize(frame, (64, 48), interpolation=cv2.INTER_AREA)
        group = seen[category, scene]
        if any(cv2.norm(small, old, cv2.NORM_L1) / small.size < 6 for old in group):
            return
        group.append(small)
        dest = output / category / f"{path.stem}_{index:06}.png"
        dest.parent.mkdir(exist_ok=True)
        dest.write_bytes(cv2.imencode(".png", frame)[1].tobytes())
        rows.append([path.name, index, sec, scene, panel, str(dest.relative_to(output).as_posix())])

    for path in paths:
        scene = None
        previous = None
        last = -10
        for index, sec, frame in samples(path, starts.get(path.name, 0)):
            current = vision.read_scene(frame)
            panels = window_hits(frame)
            panel = panels[0]["name"] if panels else ""
            if current and current != scene:
                if previous and not previous[-1]:
                    save(previous, "scene")
                scene, last = current, -10
            if not scene:
                continue
            item = path, index, sec, frame, scene, panel
            changed = not previous or previous[-1] != panel
            if panel and changed and previous and not previous[-1]:
                save(previous, "scene")
            if panel in PANELS and (changed or sec - last >= (1 if panel == "交易窗口" else 2)):
                save(item, PANELS[panel])
                last = sec
            elif not panel and current and (changed or sec - last >= 3):
                save(item, "scene")
                last = sec
            previous = item
    with (output / "timeline.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["录像", "视频帧", "秒", "最近地图", "窗口", "候选图"])
        writer.writerows(rows)
    return len(rows)


def prelabel(output):
    """两种框分开保存为待复核的预测，不把漏检画面作为负样本。"""
    from ultralytics import YOLO

    with (output / "timeline.csv").open(encoding="utf-8-sig", newline="") as f:
        paths = [output / row[-1] for row in csv.reader(f) if row[-1].startswith("scene/")]
    for kind, run in WEIGHTS.items():
        weights = ROOT / "train/runs" / run / "weights/best.pt"
        if not weights.is_file():
            print("跳过缺失权重", weights)
            continue
        model = YOLO(str(weights))
        names = (ROOT / "train/annotation" / kind / "classes.txt").read_text("utf-8-sig").splitlines()
        if set(model.names.values()) != set(names):
            raise ValueError(f"权重和标注类别不符：{weights}")
        labels = {}
        for i in range(0, len(paths), 8):
            batch = paths[i:i+8]
            frames = [cv2.imdecode(np.frombuffer(p.read_bytes(), np.uint8), 1) for p in batch]
            if kind == "terrain":
                frames = [terrain_frame(frame) for frame in frames]
            results = model.predict(frames, imgsz=640, conf=.25, verbose=False)
            for p, result in zip(batch, results):
                labels[p.name] = [dict(label=result.names[int(cls)], score=round(score, 3),
                                       xyxy=list(map(round, box)))
                                  for *box, score, cls in result.boxes.data.tolist()]
        (output / f"{kind}.json").write_text(json.dumps(labels, ensure_ascii=False, indent=2), "utf8")


if __name__ == "__main__":
    videos = sorted(SOURCE.glob("*.mp4"))
    if not videos:
        raise FileNotFoundError(f"没有 MP4：{SOURCE}")
    folder = SOURCE / "extracted"
    folder.mkdir(exist_ok=True)
    count = extract(videos, folder, START)
    print("本次提取", count, folder, flush=True)
    prelabel(folder)

