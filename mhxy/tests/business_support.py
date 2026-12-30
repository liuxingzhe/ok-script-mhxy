"""只隔离任务的外设和未参与本次测试的业务操作。"""
from unittest.mock import Mock

from mhxy.task.business.shop import ShopSnapshot


def mock_task(**kwargs):
    task = Mock(**kwargs)
    for service in (task.shop, task.trade, task.market, task.ticket):
        service.task = task
    return task


def shop_visits(rows):
    """按现场顺序返回快照，保持实际访问的店和本轮时间。"""
    items = iter(rows)

    def read(pid, cached, *, since, **kwargs):
        return ShopSnapshot(pid, since, **next(items))

    return read
