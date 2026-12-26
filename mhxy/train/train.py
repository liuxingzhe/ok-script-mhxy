#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
@File       : train.py
@Author     : liuxingzhe
@Date       : 2026/12/16
@Time       : 15:24
@Description: ${ DESCRIPTION }
"""


from pathlib import Path

import torch
from ultralytics import YOLO

if __package__:
    from . import trainlabels
else:
    import trainlabels

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":

    trainlabels.main()
    device = 0 if torch.cuda.is_available() else "cpu"

    print(f"训练设备: {device}")

    model = YOLO(str(ROOT / "yolo26n.pt"))

    model.train(
        data=str(trainlabels.TARGET / "data.yaml"),

        epochs=150,
        imgsz=640,
        batch=16,
        device=device,
        workers=0,
        patience=30,

        # 游戏截图数据增强
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
        mixup=0.0,
        degrees=0.0,
        scale=0.2,
        translate=0.05,
        hsv_h=0.0,
        hsv_s=0.2,
        hsv_v=0.2,

        # 保存训练结果
        project=str(ROOT / "runs"),
        name="mhxy_yolo26n_v3",
        plots=True
    )

    print(f"训练完成: {model.trainer.best}")
