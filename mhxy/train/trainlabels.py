#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@File       : trainlabels.py
@Author     : liuxingzhe
@Date       : 2026/12/16
@Time       : 15:16
@Description: ${ DESCRIPTION }
"""
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "annotation/npc"
TARGET = ROOT / "dataset/npc"
TERRAIN = ROOT / "dataset/terrain"

VAL_RATIO = 0.2
SEED = 42

IMAGE_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".webp", ".bmp"
}

if not __package__:
    sys.path.insert(0, str(ROOT.parents[1]))

from mhxy.config.npc_labels import NPC_IDS, NPC_NAMES
from mhxy.core.vision.scene import terrain_frame


def is_template_label(label):
    return label == "光标" or label.endswith("窗口")


def split_samples(samples):
    """先覆盖尽可能多的类别，再补足验证集。每个类别至少保留一张训练图。"""
    # 连拍只放训练集，避免相似画面同时参与训练和验证。
    thumbs = []
    for path, _ in samples:
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        thumbs.append(cv2.resize(image, (32, 24), interpolation=cv2.INTER_AREA).ravel())
    features = np.asarray(thumbs, dtype=np.float32)
    distances, _ = cv2.batchDistance(features, features, cv2.CV_32F, normType=cv2.NORM_L1, K=2)
    similar = {sample[0] for sample, pair in zip(samples, distances) if pair[1] < 3 * features.shape[1]}
    pool = list(samples)
    random.Random(SEED).shuffle(pool)
    remaining = Counter(label for _, boxes in pool for label in {box[0] for box in boxes})
    limit = max(1, int(len(pool) * VAL_RATIO))
    covered, val = set(), []
    for require_new in (True, False):
        train = []
        for sample in pool:
            labels = {box[0] for box in sample[1]}
            if (sample[0] in similar or len(val) >= limit or (require_new and labels <= covered)
                    or any(remaining[label] <= 1 for label in labels)):
                train.append(sample)
                continue
            val.append(sample)
            covered.update(labels)
            remaining.subtract(labels)
        pool = train
    if not train or not val:
        raise RuntimeError("无法划分训练集和验证集，请补充样本")
    return train, val


def normalized_box(shape, width, height, path):
    """两套标注共用矩形校验、边界裁剪和 YOLO 坐标转换。"""
    points = shape["points"]
    if shape["shape_type"] != "rectangle" or len(points) not in (2, 4):
        raise ValueError(f"无效矩形: {path}")
    xs, ys = zip(*points)
    left, right = max(0, min(xs)), min(width, max(xs))
    top, bottom = max(0, min(ys)), min(height, max(ys))
    if right <= left or bottom <= top:
        raise ValueError(f"无效标注框: {path}")
    return ((left + right) / (2 * width), (top + bottom) / (2 * height),
            (right - left) / width, (bottom - top) / height)


def write_dataset(target, classes, train, val):
    """只重建两个生成目录，原始标注保留在 annotation。"""
    if target.resolve() not in {ROOT / "dataset/npc", ROOT / "dataset/terrain"} or target.resolve() != target:
        raise ValueError(target)
    class_ids = {label: i for i, label in enumerate(classes)}
    precision = 9 if target == TERRAIN else 6
    if target.exists():
        print(f"清理旧数据集: {target}")
        shutil.rmtree(target)

    # ========================================
    # 5. 生成图片和 YOLO 标签
    # ========================================

    for split, items in (
        ("train", train),
        ("val", val)
    ):
        image_dir = target / "images" / split
        label_dir = target / "labels" / split

        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for image, boxes in items:

            # 保留原文件名，便于从训练结果找回标注。
            name = image.stem

            dest = image_dir / f"{name}{image.suffix.lower()}"
            if target == TERRAIN:
                frame = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                if frame is None or frame.shape != (480, 640, 3):
                    raise ValueError(f"地形图片缺失或尺寸错误: {image}")
                ok, png = cv2.imencode(".png", terrain_frame(frame))
                if not ok:
                    raise OSError(f"无法生成地形图片: {dest}")
                dest.write_bytes(png.tobytes())
            else:
                shutil.copy2(image, dest)

            # 生成 YOLO 标签
            lines = [
                f"{class_ids[label]} "
                f"{cx:.{precision}f} "
                f"{cy:.{precision}f} "
                f"{bw:.{precision}f} "
                f"{bh:.{precision}f}"
                for label, cx, cy, bw, bh in boxes
            ]

            (label_dir / f"{name}.txt").write_text(
                "\n".join(lines),
                encoding="utf-8"
            )

        print(f"{split} 数据集生成完成: {len(items)} 张")

    # ========================================
    # 6. 生成 data.yaml
    # ========================================

    config = {
        "path": target.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "nc": len(classes),
        "names": classes
    }

    (target / "data.yaml").write_text(
        yaml.safe_dump(
            config,
            allow_unicode=True,
            sort_keys=False
        ),
        encoding="utf-8"
    )

    # 生成类别文件
    (target / "classes.txt").write_text(
        "\n".join(classes),
        encoding="utf-8"
    )


def build_terrain():
    """保留原来的日期分组，避免相邻帧进入不同分区。"""
    source = ROOT / "annotation/terrain"
    classes = (source / "classes.txt").read_text("utf-8-sig").splitlines()
    parts = {"train": [], "val": []}
    # val_ 前缀保留独立验证批次，新增普通图片默认进入训练集。
    for path in sorted(source.glob("*.json")):
        split = "val" if path.name.startswith("val_") else "train"
        data = json.loads(path.read_text("utf-8-sig"))
        if data.get("flags", {}).get("skip_terrain_training"):
            continue
        image = path.with_suffix(".png")
        if not image.is_file():
            raise FileNotFoundError(image)
        boxes = []
        for shape in data["shapes"]:
            label = shape["label"]
            if label not in classes:
                raise ValueError(f"未知地形 {label}: {path}")
            boxes.append((label, *normalized_box(shape, data["imageWidth"], data["imageHeight"], path)))
        parts[split].append((image, boxes))
    for split, samples in parts.items():
        if not samples:
            raise ValueError(f"缺少地形标注: {split}")
    write_dataset(TERRAIN, classes, **parts)


def main(*, npc_only=False):
    samples = []
    reviewed = []
    class_counts = Counter()

    if not SOURCE.is_dir():
        raise FileNotFoundError(f"标注目录不存在: {SOURCE}")

    # ========================================
    # 1. 读取 NPC 目录的 JSON 标注
    # ========================================

    json_files = sorted(SOURCE.glob("*.json")) + sorted((SOURCE / "reviewed").glob("*.json"))

    print(f"JSON 文件数量: {len(json_files)}")

    for path in json_files:
        data = json.loads(
            path.read_text(encoding="utf-8-sig")
        )

        if data.get("flags", {}).get("skip_npc_training"):
            continue

        image = path.parent / Path(data["imagePath"]).name

        if not image.is_file():
            raise FileNotFoundError(f"标注缺少对应图片: {image}")

        if image.suffix.lower() not in IMAGE_SUFFIXES:
            continue

        width = data["imageWidth"]
        height = data["imageHeight"]

        if width <= 0 or height <= 0:
            raise ValueError(f"图片尺寸错误: {path}")

        boxes = []

        for shape in data.get("shapes", []):

            if shape["shape_type"] != "rectangle":
                raise ValueError(f"存在非矩形标注: {path}")

            label = shape["label"].strip()
            label = NPC_IDS.get(label, label)

            if is_template_label(label):  # 模板识别，保留同图的 NPC 和传送点。
                continue

            if label not in NPC_NAMES:
                raise ValueError(f"未配置的 NPC 类别 {label}，文件 {path}")
            boxes.append((label, *normalized_box(shape, width, height, path)))
            class_counts[label] += 1

        # 空标注图片也保留，作为负样本
        (samples if path.parent == SOURCE else reviewed).append((image, boxes))

    if not samples or not class_counts:
        raise RuntimeError("没有找到有效训练数据")

    # ========================================
    # 2. 生成类别映射
    # ========================================

    classes = list(NPC_NAMES)


    print(f"有效图片数量: {len(samples) + len(reviewed)}，其中复核新增: {len(reviewed)}")
    print(f"标注总数: {sum(class_counts.values())}")
    print(f"类别数量: {len(classes)}")

    # ========================================
    # 3. 划分训练集和验证集
    # ========================================

    train, val = split_samples(samples)
    # 原验证集保持固定。交互现场必须先复核并标注，才由 reviewed 加入训练。
    if reviewed:
        from hashlib import sha256
        seen = {sha256(p.read_bytes()).digest() for p, _ in samples}
        stems = {p.stem for p, _ in samples}
        for image, boxes in reviewed:
            digest = sha256(image.read_bytes()).digest()
            if digest in seen or image.stem in stems:
                raise ValueError(f"复核图片重复或重名: {image}")
            seen.add(digest)
            stems.add(image.stem)
            train.append((image, boxes))

    # ========================================
    # 4. 清理旧数据集
    # ========================================

    write_dataset(TARGET, classes, train, val)

    train_counts = Counter(
        box[0]
        for _, boxes in train
        for box in boxes
    )

    val_counts = Counter(
        box[0]
        for _, boxes in val
        for box in boxes
    )

    negative_count = sum(
        not boxes for _, boxes in samples + reviewed
    )

    print("\n========== 数据集生成完成 ==========")

    print(f"图片总数: {len(train) + len(val)}")
    print(f"训练图片: {len(train)}")
    print(f"验证图片: {len(val)}")
    print(f"负样本数: {negative_count}")
    print(f"标注总数: {sum(class_counts.values())}")
    print(f"类别数量: {len(classes)}")

    print("\n========== 类别统计 ==========")

    for index, label in enumerate(classes):

        print(
            f"{index:2d} "
            f"{NPC_NAMES[label]:<10} "
            f"总数: {class_counts[label]:4d} "
            f"训练: {train_counts[label]:4d} "
            f"验证: {val_counts[label]:4d}"
        )

        if val_counts[label] == 0:
            print(f"   警告: {label} 缺少验证样本")

    print(f"\n数据集目录: {TARGET}")
    print(f"配置文件: {TARGET / 'data.yaml'}")
    if npc_only:
        return
    build_terrain()
    print(f"地形数据集目录: {TERRAIN}")


if __name__ == "__main__":
    main()
