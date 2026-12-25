"""离线查看 NPC 检测：Esc 退出，其他键切换截图，不启动硬件。"""

import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core import bot


IMAGE_DIR = ROOT / "train/annotation/npc-v1"
IMAGE_DIR = ROOT / "scripts/image/debug/paoshang_shots/地府跑北俱"
CONFIDENCE = 0.5


def main():
    font = ImageFont.truetype("msyh.ttc", 16)

    paths = sorted(IMAGE_DIR.glob("*.png"))

    print(f"测试图片数量: {len(paths)}")
    print(f"置信度阈值: {CONFIDENCE}")

    try:
        for index, path in enumerate(paths, 1):

            frame = cv2.imdecode(
                np.fromfile(path, np.uint8),
                cv2.IMREAD_COLOR
            )

            if frame is None:
                print(f"图片读取失败: {path}")
                continue

            start = perf_counter()

            detections = bot.vision.detect(
                frame,
                confidence=CONFIDENCE
            )

            ms = (perf_counter() - start) * 1000

            image = Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )

            draw = ImageDraw.Draw(image)

            draw.text(
                (5, 5),
                f"{index}/{len(paths)}  {ms:.1f} ms",
                font=font,
                fill="yellow",
                stroke_width=1,
                stroke_fill="black"
            )

            print(
                f"\n[{index}/{len(paths)}] "
                f"{path.name} | {ms:.1f} ms | "
                f"检测数量: {len(detections)}"
            )

            for obj in detections:

                box = obj["xyxy"]
                name = obj["name"]
                confidence = obj["confidence"]

                draw.rectangle(
                    box,
                    outline="lime",
                    width=2
                )

                draw.text(
                    (box[0], max(0, box[1] - 21)),
                    f"{name} {confidence:.2f}",
                    font=font,
                    fill="yellow",
                    stroke_width=1,
                    stroke_fill="black"
                )

                print(
                    f"  {name}: {confidence:.3f} "
                    f"坐标: {box}"
                )

            cv2.imshow(
                "Offline YOLO",
                cv2.cvtColor(
                    np.asarray(image),
                    cv2.COLOR_RGB2BGR
                )
            )

            if cv2.waitKey(0) == 27:
                break

    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()