"""局部恢复。只包围可重复的操作或只读核对，禁止包围交易、领票和传送提交。"""
import logging
from time import monotonic

from mhxy.core.diagnostics import Incident

log = logging.getLogger(__name__)


class TargetChanged(RuntimeError):
    """按下前发现目标变化，可以换新帧重新定位，尚未发送点击。"""


class CursorLost(TargetChanged):
    """仅在发送按键之前抛出。"""


class NavigationBlocked(RuntimeError):
    """尚未与目标互动，允许从当前地图重新规划一次。"""


class InteractionTimeout(RuntimeError):
    pass


def recover(label, action, *, errors=InteractionTimeout, attempts=2, verify=None, prepare=None):
    """action 接收从零开始的次数，失败回调接收次数和异常。
    verify 返回非 None 即成功，最后一次失败也复核。prepare 返回 False 则停止。
    """
    if attempts < 1:
        raise ValueError("至少需要一次尝试")
    incident = Incident(label)
    try:
        for index in range(attempts):
            try:
                result = action(index)
            except errors as error:
                incident.failure(error)
                if verify is not None:
                    confirmed = verify(index, error)
                    if confirmed is not None:
                        incident.finish("复核成功")
                        return confirmed
                if index + 1 == attempts or (prepare and prepare(index, error) is False):
                    raise
                log.info("%s 第 %s 次失败，局部恢复：%s", label, index + 1, error)
            else:
                incident.finish("重试成功")
                return result
    except Exception as error:
        if incident.uid and not getattr(error, "incident_id", None):
            incident.failure(error)
        incident.finish("局部未恢复", error)
        raise


def confirm_window(origin, read, stop):
    """只重取画面。漏检或一像素抖动时最多读三帧，必须重新匹配原窗口。"""
    deadline = monotonic() + .25
    for attempt in range(3):
        if stop.is_set() or (attempt and monotonic() >= deadline):
            break
        actual, result = read()
        if actual == origin and result is not None and not stop.is_set():
            return result
        if actual is not None and max(abs(a-b) for a, b in zip(origin, actual)) > 1:
            break
    raise RuntimeError("无法确认原窗口位置，已取消输入")
