#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@File       : auto_label.py
@Author     : liuxingzhe
@Date       : 2026/12/17
@Time       : 09:06
@Description: ${ DESCRIPTION }
"""

import json
from pathlib import Path

import torch
from ultralytics import YOLO

if __package__:
    from .trainlabels import NPC_IDS, NPC_NAMES
else:
    from trainlabels import NPC_IDS, NPC_NAMES

ROOT = Path(__file__).resolve().parent

# 第一轮训练好的模型
MODEL_PATH = ROOT.parent / "assets/models/best.pt"

# 本次需要自动标注的图片目录
IMAGE_DIR = ROOT / "annotation/npc"

CONFIDENCE = 0.25
DEVICE = 0 if torch.cuda.is_available() else "cpu"


def main():
    model = YOLO(str(MODEL_PATH))

    images = sorted(
        p for p in IMAGE_DIR.iterdir()
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
    )

    total = len(images)

    for index, path in enumerate(images, 1):
        json_path = path.with_suffix(".json")

        # 保护已有标注，不覆盖
        if json_path.exists():
            print(f"[{index}/{total}] 跳过已有标注: {path.name}")
            continue

        result = model.predict(
            source=str(path),
            conf=CONFIDENCE,
            imgsz=640,
            device=DEVICE,
            verbose=False
        )[0]

        shapes = []

        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            label = result.names[int(box.cls.item())].strip()
            label = NPC_IDS.get(label, label)
            if label not in NPC_NAMES:
                raise ValueError(f"未配置的 NPC 类别: {label}")

            shapes.append({
                "label": label,
                "score": float(box.conf.item()),
                "points": [
                    [x1, y1],
                    [x2, y2]
                ],
                "group_id": None,
                "description": NPC_NAMES[label],
                "difficult": False,
                "shape_type": "rectangle",
                "flags": {},
                "attributes": {}
            })

        height, width = result.orig_shape

        data = {
            "version": "2.5.0",
            "flags": {},
            "shapes": shapes,
            "imagePath": path.name,
            "imageData": None,
            "imageHeight": height,
            "imageWidth": width
        }

        json_path.write_text(
            json.dumps(data, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        print(f"[{index}/{total}] {path.name} 识别目标: {len(shapes)}")

    print("自动标注完成，请使用 X-AnyLabeling 人工检查")


if __name__ == "__main__":
    main()
