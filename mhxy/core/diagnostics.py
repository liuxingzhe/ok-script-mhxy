"""记录交互和超时现场，关闭截图时保留文字诊断。"""
import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime
from functools import wraps
from hashlib import sha256
from pathlib import Path
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np

from mhxy.config.device import WINDOW
from mhxy.config.mhxy_config import ROOT, SAVE_INTERACTIONS
from mhxy.core.navigation.world import WORLD
from mhxy.core.vision.digits import amount, stock_count
from mhxy.core.vision.window import shop_origin


def _screenshot_folder(label, directory="screenshots"):
    """用时间和事件名称创建本次采集目录。"""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = ROOT / "mhxy/logs" / directory / f"{stamp}_{label}"
    folder.mkdir(parents=True)
    return folder


def save_timeout(frame, reason, vision):
    """保留超时画面及原因，采集失败时保留原异常。"""
    if not isinstance(frame, np.ndarray):
        return
    try:
        path = _screenshot_folder("超时") / "timeout"
        if SAVE_INTERACTIONS != "off":
            path.with_suffix(".png").write_bytes(cv2.imencode(".png", frame)[1].tobytes())
        data = {"原因": reason}
        try:
            origin = shop_origin(frame=frame)
            if origin is not None:
                dx, dy = origin
                data["字模"] = {
                    "银票": [amount(frame[dy+390:dy+414, dx+i:dx+i+112]) for i in (195, 465)],
                    "单价": [amount(frame[dy+306:dy+331, dx+i:dx+i+111]) for i in (195, 466)],
                    "数量": [amount(frame[dy+334:dy+358, dx+i:dx+i+40]) for i in (195, 466)],
                    "总额": [amount(frame[dy+362:dy+386, dx+i:dx+i+55]) for i in (195, 466)],
                    "库存": [stock_count(frame[dy+69:dy+90, dx+i:dx+i+37]) for i in (58, 109, 160, 211)]}
            result = vision.reader(frame, use_det=True, use_cls=False, use_rec=True)
            rows = []
            boxes = getattr(result, "boxes", None)
            for i, (text, score) in enumerate(zip(result.txts or (), result.scores or ())):
                rows.append({"文字": text, "置信度": round(float(score), 4)})
                if boxes is None or i >= len(boxes):
                    continue
                x, y = map(int, np.mean(boxes[i], axis=0))
                rows[-1]["中心"] = [x, y]
            data["现场OCR"] = rows
        except Exception as error:
            data["识别异常"] = str(error)
        path.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")
        logging.warning("识别超时现场已保存 %s", path.parent)
        return path.parent
    except Exception:
        logging.exception("超时诊断失败")


def save_npc_review(pid, frame, reason, vision, *, source=None):
    """按原图去重。待复核图片不生成训练框，不把疑似漏检当成负样本。"""
    if (SAVE_INTERACTIONS == "off" or pid not in WORLD.points or
            not isinstance(frame, np.ndarray) or frame.shape != (*WINDOW[::-1], 3)):
        return
    try:
        version = getattr(vision, "npc_version", None)
        if not isinstance(version, str):
            return  # 本次没有加载 NPC 模型
        label = WORLD.points[pid]["yolo_class"]
        folder = ROOT / "mhxy/logs/npc_review" / label
        folder.mkdir(parents=True, exist_ok=True)
        image = folder / f"{pid}_{sha256(frame.tobytes()).hexdigest()[:20]}.png"
        if image.exists():
            return
        if source is not None:
            try:
                image.hardlink_to(source)
            except OSError:
                image.write_bytes(source.read_bytes())
        else:
            image.write_bytes(cv2.imencode(".png", frame, [cv2.IMWRITE_PNG_COMPRESSION, 1])[1].tobytes())
        row = dict(时间=datetime.now().isoformat(" ", timespec="seconds"), 地点=pid, 类别=label,
                   图片=image.name, 模型=version, 原因=reason, 交互=source.parent.name if source else None)
        with (folder / "index.jsonl").open("a", encoding="utf8") as out:
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
    except Exception:
        logging.exception("保存 NPC 待复核样本失败")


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
        """记录目标框的游戏画面坐标和识别置信度。"""
        if capture is not None and capture.decision_frame is not self.frames.get("before"):
            self.snapshot("before", capture)
        self.data.update(检测框xywh=[box.x, box.y, box.width, box.height], 置信度=box.confidence)

    def snapshot(self, stage, capture):
        """记录指定交互阶段的画面和相对耗时。"""
        frame = capture.decision_frame
        if not isinstance(frame, np.ndarray) or frame.shape[:2] != WINDOW[::-1]:
            return
        number, origin = capture.frame_id, capture.origin
        self.frames[stage] = frame
        self.data["帧"][stage] = {"帧号": number, "窗口原点": origin,
                               "记录时间ms": round((monotonic()-self.start)*1000)}

    def save(self, capture, error):
        """按截图策略写入交互结果及现场信息。"""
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
        if error is not None:
            error.evidence = folder
            save_npc_review(self.data["目标"], self.frames.get("before"), str(error),
                            capture.bot.vision, source=folder / "before.png")
        logging.info("交互现场已保存 %s", folder)


@contextmanager
def trace_interaction(capture, pid, name, attempt=0, box=None):
    """将同一次 NPC 或传送交互的多个阶段归入同一记录。"""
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


# 仅在正式任务所在的线程记录，不从日志回调取新帧或操作游戏。
_running = ContextVar("mhxy_task", default=None)


def navigation_event(action, pid=None, *, visible=None):
    """只向当前任务的 GPS 观察队列投递，不读画面、不执行输入。"""
    task = _running.get()
    queue = getattr(task, "gps_events", None)
    if queue is not None:
        target = pid or getattr(task, "navigation_target", None)
        queue.append((monotonic(), datetime.now(), target, action, visible))


def monitor_run(run):
    """关联当前任务上下文，供异常采集获取运行现场。"""
    @wraps(run)
    def monitored(task, *args, **kwargs):
        token = _running.set(task if getattr(task, "npc_vision", None) is not None else None)
        try:
            return run(task, *args, **kwargs)
        except Exception as error:
            incident = Incident("任务")
            incident.failure(error)
            incident.finish("任务停止", error)
            raise
        finally:
            _running.reset(token)
    return monitored


class Incident:
    """第一次出错就追加现场，后续只追加文字。即使中途退出也能查到首错。"""

    def __init__(self, label):
        self.label = label
        self.count = 0
        self.uid = None
        self.path = None

    def _write(self, status, **fields):
        """按事件编号追加异常或恢复结果，供后续统计。"""
        now = datetime.now()
        row = dict(时间=now.isoformat(" ", timespec="milliseconds"), 编号=self.uid,
                   操作=self.label, 结果=status, 失败次数=self.count, **fields)
        with self.path.open("a", encoding="utf8") as out:
            out.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    def failure(self, error):
        """在恢复动作前保留异常原因和现场。"""
        task = _running.get()
        if task is None:
            return
        try:
            capture = getattr(getattr(task, "executor", None), "method", None)
            if capture is None or not isinstance(getattr(capture, "frame_id", None), (int, type(None))):
                return
            self.count += 1
            if not self.uid:
                self.start = monotonic()
                self.uid = getattr(error, "incident_id", None) or uuid4().hex
                self.path = ROOT / "mhxy/logs/recovery" / f"{datetime.now():%Y-%m-%d}.jsonl"
                self.path.parent.mkdir(parents=True, exist_ok=True)
            if getattr(error, "incident_id", None):
                return
            error.incident_id = self.uid
            frame = getattr(error, "failure_frame", None)
            if frame is None:
                frame = getattr(capture, "decision_frame", None)
            folder = getattr(error, "evidence", None)
            save = (not folder and self.count == 1 and SAVE_INTERACTIONS != "off"
                    and isinstance(frame, np.ndarray) and frame.shape[:2] == WINDOW[::-1])
            if save:
                folder = _screenshot_folder("首错")
            location = error.__traceback__
            while location and location.tb_next:
                location = location.tb_next
            code = location.tb_frame.f_code if location else None
            ticket = getattr(task, "ticket_id", None)
            state = {}
            describe = getattr(task, "diagnostic_state", None)
            if isinstance(ticket, str) and callable(describe):
                try:
                    state = describe()
                except Exception:
                    logging.exception("读取异常前进度失败")
            self._write("首次失败" if self.count == 1 else "再次失败",
                        异常=type(error).__name__, 原因=str(error),
                        位置=f"{Path(code.co_filename).name}:{location.tb_lineno} {code.co_name}" if code else None,
                        票号=ticket, 最近进度=state, 帧号=getattr(error, "failure_frame_id", getattr(capture, "frame_id", None)),
                        现场=folder.relative_to(ROOT / "mhxy/logs").as_posix() if folder else None)
            if save:
                (folder / "first.png").write_bytes(cv2.imencode(".png", frame)[1].tobytes())
        except Exception:
            logging.exception("记录异常现场失败")

    def finish(self, status, error=None):
        """记录恢复结果，关联到先前的异常事件。"""
        if self.path:
            try:
                self._write(status, 耗时ms=round((monotonic()-self.start)*1000),
                            最后原因=str(error) if error else None)
            except Exception:
                logging.exception("记录恢复结果失败")
