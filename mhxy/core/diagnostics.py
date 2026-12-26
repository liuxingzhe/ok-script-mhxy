"""识别超时只保存游戏窗口，诊断失败不覆盖原始错误。"""
import json
import logging
import traceback
from contextlib import contextmanager
from datetime import datetime
from time import monotonic

import cv2
import numpy as np

from mhxy.config.device import WINDOW
from mhxy.config.mhxy_config import ROOT, SAVE_INTERACTIONS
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


class InteractionTrace:
    """只引用本次交互的游戏窗口帧，按配置在结束时写盘。"""

    def __init__(self, pid, name, attempt, box):
        self.start = monotonic()
        self.frames = {}
        self.clicked = False
        self.data = {"目标": pid, "名称": name, "尝试": attempt + 1,
                     "检测框xywh": [box.x, box.y, box.width, box.height],
                     "置信度": box.confidence, "点击状态": "未发送", "帧": {}}

    def record(self, stage, frame, number, origin):
        if stage in self.frames or not isinstance(frame, np.ndarray) or frame.shape[:2] != WINDOW[::-1]:
            return
        self.frames[stage] = frame
        self.data["帧"][stage] = {"帧号": number, "窗口原点": origin,
                               "记录时间ms": round((monotonic()-self.start)*1000)}

    def save(self, capture, error):
        if self.clicked and "after" in self.frames:
            self.record("result", capture.decision_frame, capture.frame_id, capture.origin)
        status = "成功" if error is None else "失败"
        self.data.update(结果=status, 耗时ms=round((monotonic()-self.start)*1000))
        if error is not None:
            self.data.update(原因=str(error), 异常=type(error).__name__)
        folder = ROOT / "mhxy/logs/interactions" / (
            datetime.now().strftime("%Y%m%d_%H%M%S_%f") + "_" + self.data["目标"] + "_" + status)
        folder.mkdir(parents=True)
        for stage, frame in self.frames.items():
            (folder / f"{stage}.png").write_bytes(cv2.imencode(".png", frame)[1].tobytes())
            try:
                self.data["帧"][stage]["人物位置"] = capture.bot.vision.read_location(frame)
            except Exception:
                logging.exception("现场地名读取失败")
        result = self.frames.get("result")
        if result is not None and self.clicked:
            try:
                hits = capture.bot.vision.detect(result)
                self.data["结果帧检测到对话窗口"] = any(h["name"] == "对话窗口" for h in hits)
            except Exception:
                logging.exception("现场窗口检测失败")
        (folder / "info.json").write_text(json.dumps(self.data, ensure_ascii=False, indent=2,
                                                      default=lambda n: n.item() if isinstance(n, np.generic) else str(n)), encoding="utf8")
        logging.info("NPC 交互现场已保存 %s", folder)


@contextmanager
def trace_interaction(capture, pid, name, attempt, box):
    if SAVE_INTERACTIONS == "off" or not isinstance(getattr(capture, "decision_frame", None), np.ndarray):
        yield
        return
    mouse = capture.bot.hardware
    trace = InteractionTrace(pid, name, attempt, box)
    trace.record("before", capture.decision_frame, capture.frame_id, capture.origin)
    mouse.trace = trace
    failure = None
    try:
        yield
    except Exception as error:
        failure = error
        raise
    finally:
        mouse.trace = None
        if failure is not None or SAVE_INTERACTIONS == "all":
            try:
                trace.save(capture, failure)
            except Exception:
                logging.exception("NPC 交互留图失败")


def save_failure(decision, preview):
    """保留异常堆栈和已有的游戏画面，不再取帧或调用模型。"""
    try:
        folder = ROOT / "mhxy/logs/errors" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        folder.mkdir(parents=True)
        (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        for name, frame in (("decision", decision), ("preview", preview)):
            if isinstance(frame, np.ndarray) and frame.shape[:2] == WINDOW[::-1]:
                (folder / f"{name}.png").write_bytes(cv2.imencode(".png", frame)[1].tobytes())
        logging.error("任务异常现场已保存 %s", folder)
    except Exception:
        logging.exception("任务异常留图失败")
