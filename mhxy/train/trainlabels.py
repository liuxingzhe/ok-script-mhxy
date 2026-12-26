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
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent

SOURCE = ROOT / "annotation"
TARGET = ROOT / "dataset-v3"

VAL_RATIO = 0.2
SEED = 42

IMAGE_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".webp", ".bmp"
}

# 兼容旧标注类别
LABEL_MAP = {
    "帮派车夫": "商人",
}


def is_template_label(label):
    return label == "光标" or label.endswith("窗口")


def main():
    samples = []
    class_counts = Counter()

    if not SOURCE.is_dir():
        raise FileNotFoundError(f"标注目录不存在: {SOURCE}")

    # ========================================
    # 1. 读取所有批次的 JSON 标注
    # ========================================

    json_files = sorted(SOURCE.rglob("*.json"))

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
            label = LABEL_MAP.get(label, label)

            if is_template_label(label):  # 模板识别，保留同图的 NPC 和传送点。
                continue

            points = shape["points"]

            # 兼容两个顶点和四个顶点
            if len(points) not in (2, 4):
                raise ValueError(
                    f"矩形顶点数量异常: {path}, {points}"
                )

            x1 = min(p[0] for p in points)
            y1 = min(p[1] for p in points)
            x2 = max(p[0] for p in points)
            y2 = max(p[1] for p in points)

            # 限制坐标在图片范围内
            x1 = max(0, min(x1, width))
            x2 = max(0, min(x2, width))
            y1 = max(0, min(y1, height))
            y2 = max(0, min(y2, height))

            if x2 <= x1 or y2 <= y1:
                raise ValueError(
                    f"无效标注框: {path}, {points}"
                )

            # 转换为 YOLO 归一化坐标
            cx = (x1 + x2) / 2 / width
            cy = (y1 + y2) / 2 / height
            bw = (x2 - x1) / width
            bh = (y2 - y1) / height

            boxes.append((label, cx, cy, bw, bh))
            class_counts[label] += 1

        # 空标注图片也保留，作为负样本
        samples.append((image, boxes))

    if not samples or not class_counts:
        raise RuntimeError("没有找到有效训练数据")

    # ========================================
    # 2. 生成类别映射
    # ========================================

    classes = sorted(class_counts)

    class_ids = {
        name: index
        for index, name in enumerate(classes)
    }

    print(f"有效图片数量: {len(samples)}")
    print(f"标注总数: {sum(class_counts.values())}")
    print(f"类别数量: {len(classes)}")

    # ========================================
    # 3. 划分训练集和验证集
    # ========================================

    random.Random(SEED).shuffle(samples)

    remaining = Counter(
        label
        for _, boxes in samples
        for label in {box[0] for box in boxes}
    )

    train = []
    val = []

    val_count = max(1, int(len(samples) * VAL_RATIO))

    # 优先让每个有足够样本的类别进入验证集
    val_classes = set()

    for sample in samples:
        image, boxes = sample
        labels = {box[0] for box in boxes}

        if (
            len(val) < val_count
            and labels - val_classes
            and all(remaining[label] > 1 for label in labels)
        ):
            val.append(sample)
            val_classes.update(labels)

            for label in labels:
                remaining[label] -= 1
        else:
            train.append(sample)

    # 补足剩余验证集数量
    rest = []

    for sample in train:
        image, boxes = sample
        labels = {box[0] for box in boxes}

        if (
            len(val) < val_count
            and all(remaining[label] > 1 for label in labels)
        ):
            val.append(sample)

            for label in labels:
                remaining[label] -= 1
        else:
            rest.append(sample)

    train = rest

    if not train or not val:
        raise RuntimeError("无法划分训练集和验证集，请补充样本")

    # ========================================
    # 4. 清理旧数据集
    # ========================================

    if TARGET.exists():
        print(f"清理旧数据集: {TARGET}")
        shutil.rmtree(TARGET)

    # ========================================
    # 5. 生成图片和 YOLO 标签
    # ========================================

    for split, items in (
        ("train", train),
        ("val", val)
    ):
        image_dir = TARGET / "images" / split
        label_dir = TARGET / "labels" / split

        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for index, (image, boxes) in enumerate(items):

            # 批次名 + 序号，防止文件重名
            name = f"{image.parent.name}_{index:05d}"

            # 复制原始图片
            shutil.copy2(
                image,
                image_dir / f"{name}{image.suffix.lower()}"
            )

            # 生成 YOLO 标签
            lines = [
                f"{class_ids[label]} "
                f"{cx:.6f} "
                f"{cy:.6f} "
                f"{bw:.6f} "
                f"{bh:.6f}"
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
        "path": TARGET.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "nc": len(classes),
        "names": classes
    }

    (TARGET / "data.yaml").write_text(
        yaml.safe_dump(
            config,
            allow_unicode=True,
            sort_keys=False
        ),
        encoding="utf-8"
    )

    # 生成类别文件
    (TARGET / "classes.txt").write_text(
        "\n".join(classes),
        encoding="utf-8"
    )

    # ========================================
    # 7. 统计训练集和验证集
    # ========================================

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
        not boxes for _, boxes in samples
    )

    print("\n========== 数据集生成完成 ==========")

    print(f"图片总数: {len(samples)}")
    print(f"训练图片: {len(train)}")
    print(f"验证图片: {len(val)}")
    print(f"负样本数: {negative_count}")
    print(f"标注总数: {sum(class_counts.values())}")
    print(f"类别数量: {len(classes)}")

    print("\n========== 类别统计 ==========")

    for index, label in enumerate(classes):

        print(
            f"{index:2d} "
            f"{label:<10} "
            f"总数: {class_counts[label]:4d} "
            f"训练: {train_counts[label]:4d} "
            f"验证: {val_counts[label]:4d}"
        )

        if val_counts[label] == 0:
            print(f"   警告: {label} 缺少验证样本")

    print(f"\n数据集目录: {TARGET}")
    print(f"配置文件: {TARGET / 'data.yaml'}")
    print("全部处理完成")


if __name__ == "__main__":
    main()