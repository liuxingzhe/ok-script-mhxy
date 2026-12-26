"""识别超时只保存游戏窗口，诊断失败不覆盖原始错误。"""
import json
import logging
from datetime import datetime

import cv2
import numpy as np

from mhxy.config.mhxy_config import ROOT
from mhxy.core.shop_digits import amount, stock_count


def save_timeout(frame, reason, vision):
    if not isinstance(frame, np.ndarray):
        return
    path = ROOT / "mhxy/logs/timeouts" / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.with_suffix(".png").write_bytes(cv2.imencode(".png", frame)[1].tobytes())
        data = {"原因": reason}
        try:
            result = vision.reader(frame, use_det=True, use_cls=False, use_rec=True)
            rows = []
            boxes = getattr(result, "boxes", None)
            for i, (text, score) in enumerate(zip(result.txts or (), result.scores or ())):
                rows.append({"文字": text, "置信度": round(float(score), 4)})
                if boxes is None or i >= len(boxes):
                    continue
                x, y = map(int, np.mean(boxes[i], axis=0))
                rows[-1]["中心"] = [x, y]
                if text == "货商" and 130 <= x < 250 and 25 <= y < 100:
                    dx, dy = x-187, y-52
                    data["字模"] = {
                        "银票": [amount(frame[dy+390:dy+414, dx+i:dx+i+112]) for i in (195, 465)],
                        "单价": [amount(frame[dy+306:dy+331, dx+i:dx+i+111]) for i in (195, 466)],
                        "库存": [stock_count(frame[dy+69:dy+90, dx+i:dx+i+37]) for i in (58, 109, 160, 211)]}
            data["现场OCR"] = rows
        except Exception as error:
            data["识别异常"] = str(error)
        path.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
        logging.warning("识别超时现场已保存 %s", path)
    except Exception:
        logging.exception("超时留图失败")
