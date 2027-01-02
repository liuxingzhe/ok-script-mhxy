"""直接运行一次，依次训练 NPC 定位和地形识别，保留每次的独立权重。"""
import argparse
import gc
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO

if __package__:
    from . import trainlabels
else:
    import trainlabels

ROOT = Path(__file__).resolve().parent
BATCH = 16  # 显存不足改为 8


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--incremental", action="store_true", help="从正式 NPC 权重微调，不重训地形")
    incremental = parser.parse_args().incremental
    if not torch.cuda.is_available():
        raise RuntimeError("当前环境未检测到 CUDA，请选择 GPU 版 PyTorch 解释器")
    print("训练设备", torch.cuda.get_device_name(0))
    trainlabels.main(npc_only=incremental)
    jobs = (
        ("npc", trainlabels.TARGET / "data.yaml", 150, 30, 0.2),
        ("terrain", trainlabels.TERRAIN / "data.yaml", 100, 20, 0.1),
    )
    weights = ROOT / "yolo26n.pt"
    options = {}
    if incremental:
        jobs = (("npc_incremental", trainlabels.TARGET / "data.yaml", 10, 5, 0.12),)
        weights = ROOT.parent / "assets/models/best.pt"
        options = dict(freeze=10, optimizer="AdamW", lr0=.00025, lrf=.1, warmup_epochs=1)
    for name, data, epochs, patience, scale in jobs:
        model = YOLO(str(weights))
        model.train(
            data=str(data), project=str(ROOT / "runs"), name=name, exist_ok=False,
            epochs=epochs, patience=patience, device=0, imgsz=640, batch=BATCH,
            workers=0, fliplr=0, flipud=0, degrees=0, mosaic=0, mixup=0,
            scale=scale, translate=0.05, hsv_h=0, hsv_s=0.2, hsv_v=0.2, plots=True,
            **options,
        )
        best = Path(model.trainer.best)
        if name == "terrain":
            best = shutil.copy2(best, best.with_name("terrain.pt"))
        print(name, "训练完成", best)
        del model
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
