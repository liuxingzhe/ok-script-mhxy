"""九点闭环实测，只移动。记录首次落点和修正后的误差。"""
import json

from mhxy.config.mhxy_config import ROOT


def check_grid(capture):
    """逐点检查校准网格，返回各位置的测量记录。"""
    if capture.get_frame() is None or capture.origin is None:
        raise RuntimeError("未定位游戏窗口")
    mouse = capture.bot.hardware
    mouse.origin = capture.origin
    left, top = capture.origin
    path = ROOT / "logs" / "cursor-grid.json"
    path.parent.mkdir(exist_ok=True)
    rows = []
    for y in (60, 240, 420):
        for x in (60, 320, 580):
            tip, _ = mouse.move_verified(left+x, top+y)
            row = dict(target=[x, y], actual=[tip[0]-left, tip[1]-top],
                       errors=mouse.errors.copy())
            rows.append(row)
            print(row, flush=True)
            path.write_text(json.dumps(dict(origin=capture.origin, points=rows), indent=2), encoding="utf8")
    return rows
