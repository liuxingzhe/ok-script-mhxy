"""直接运行一次，依次训练 NPC 定位和地形识别，保留每次的独立权重。"""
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
    if not torch.cuda.is_available():
        raise RuntimeError("当前环境未检测到 CUDA，请选择 GPU 版 PyTorch 解释器")
    print("训练设备", torch.cuda.get_device_name(0))
    terrain = ROOT / "dataset-terrain" / "data.yaml"
    if not terrain.is_file():
        raise FileNotFoundError(terrain)
    trainlabels.main()
    for name, data, epochs, patience, scale in (
        ("npc", trainlabels.TARGET / "data.yaml", 150, 30, 0.2),
        ("terrain", terrain, 100, 20, 0.1),
    ):
        # 两个任务均从基础权重开始，不继承上一轮的类别。
        model = YOLO(str(ROOT / "yolo26n.pt"))
        model.train(
            data=str(data), project=str(ROOT / "runs"), name=name, exist_ok=False,
            epochs=epochs, patience=patience, device=0, imgsz=640, batch=BATCH,
            workers=0, fliplr=0, flipud=0, degrees=0, mosaic=0, mixup=0,
            scale=scale, translate=0.05, hsv_h=0, hsv_s=0.2, hsv_v=0.2, plots=True,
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
