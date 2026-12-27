"""记录交互和超时现场，关闭截图时保留文字诊断。"""
import json
import logging
from contextlib import contextmanager
from datetime import datetime
from time import monotonic

import cv2
import numpy as np

from mhxy.config.device import WINDOW
from mhxy.config.mhxy_config import ROOT, SAVE_INTERACTIONS
from mhxy.core.shop_digits import amount, stock_count


def _screenshot_folder(label, directory="screenshots"):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = ROOT / "mhxy/logs" / directory / f"{stamp}_{label}"
    folder.mkdir(parents=True)
    return folder


def save_timeout(frame, reason, vision):
    if not isinstance(frame, np.ndarray):
        return
    try:
        path = _screenshot_folder("超时") / "timeout"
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
        if SAVE_INTERACTIONS != "off":
            path.with_suffix(".png").write_bytes(cv2.imencode(".png", frame)[1].tobytes())
        logging.warning("识别超时现场已保存 %s", path.parent)
    except Exception:
        logging.exception("超时诊断失败")


class InteractionTrace:
    """只引用本次交互的游戏窗口帧，按配置在结束时写盘。"""

    def __init__(self, pid, name, attempt, box):
        self.start = monotonic()
        self.frames = {}
        self.clicked = False
        self.data = {"目标": pid, "名称": name, "尝试": attempt + 1,
                     "点击状态": "未发送", "帧": {}}
        if box is not None:
            self.target(box)

    def target(self, box, capture=None):
        if capture is not None and capture.decision_frame is not self.frames.get("before"):
            self.snapshot("before", capture)
        self.data.update(检测框xywh=[box.x, box.y, box.width, box.height], 置信度=box.confidence)

    def snapshot(self, stage, capture):
        frame = capture.decision_frame
        if not isinstance(frame, np.ndarray) or frame.shape[:2] != WINDOW[::-1]:
            return
        number, origin = capture.frame_id, capture.origin
        self.frames[stage] = frame
        self.data["帧"][stage] = {"帧号": number, "窗口原点": origin,
                               "记录时间ms": round((monotonic()-self.start)*1000)}

    def save(self, capture, error):
        if capture.decision_frame is not self.frames.get("before"):
            self.snapshot("result", capture)
        status = "成功" if error is None else "失败"
        self.data.update(结果=status, 耗时ms=round((monotonic()-self.start)*1000))
        if error is not None:
            self.data.update(原因=str(error), 异常=type(error).__name__)
        folder = _screenshot_folder(f"交互_{self.data['目标']}_{status}", "interactions")
        for stage, frame in self.frames.items():
            (folder / f"{stage}.png").write_bytes(cv2.imencode(".png", frame)[1].tobytes())
            try:
                self.data["帧"][stage]["人物位置"] = capture.bot.vision.read_location(frame)
            except Exception:
                logging.exception("现场地名读取失败")
        result = self.frames.get("result")
        if result is not None and self.clicked:
            try:
                hits = capture.bot.vision.detect(result, windows_only=True)
                self.data["结果帧检测到对话窗口"] = any(h["name"] == "对话窗口" for h in hits)
            except Exception:
                logging.exception("现场窗口检测失败")
        (folder / "info.json").write_text(json.dumps(self.data, ensure_ascii=False, indent=2,
                                                      default=lambda n: n.item() if isinstance(n, np.generic) else str(n)), encoding="utf8")
        logging.info("交互现场已保存 %s", folder)


@contextmanager
def trace_interaction(capture, pid, name, attempt=0, box=None):
    if SAVE_INTERACTIONS == "off" or not isinstance(getattr(capture, "decision_frame", None), np.ndarray):
        yield
        return
    mouse = capture.bot.hardware
    trace = InteractionTrace(pid, name, attempt, box)
    trace.snapshot("before", capture)
    mouse.trace = trace
    failure = None
    try:
        yield trace
    except Exception as error:
        failure = error
        raise
    finally:
        mouse.trace = None
        if failure is not None or SAVE_INTERACTIONS == "all":
            try:
                trace.save(capture, failure)
            except Exception:
                logging.exception("交互留图失败")
