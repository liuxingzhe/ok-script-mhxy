"""640×480 交易窗口位图字库。每字节一行，最高位在左，按 0 到 9 排列。"""
import cv2
import numpy as np


def _font(rows, width):
    """将压缩字模展开为指定宽度的二值像素。"""
    raw = np.frombuffer(bytes.fromhex(rows), np.uint8).reshape(10, -1, 1)
    return np.unpackbits(raw, axis=2)[:, :, :width]


# 历史交易截图的红色通道，黑、蓝、绿色金额均为暗字。
_AMOUNT = _font("""
78c88c8c8c8c8cc878 307030303030303030 78cc8c0c183060c0fc 78cc8c38380c84cc78 1818386848d8fc1808
f88080f8cc0c8cc870 78cc80f8cc8c8cc878 fc1818302020202020 78ccccf8f88c8ccc78 78c88c8cdc7c8cc878
""", 7)

# 库存白字带一圈黑边。只比较笔画与描边，忽略图标底色。
_STOCK = _font("""
18244242424242422418 0818080808080808083e 3844440404081020447c 38444404180404444438 04040c1424447c04040e
7c404078040404444438 1824404062424242221c 7c440808081010101010 3c4242423c244242423c 38444242463a02022418
""", 8)
_STOCK = np.pad(_STOCK, ((0, 0), (1, 1), (0, 0)))
_MASK = np.stack([cv2.dilate(d, np.ones((3, 3), np.uint8)) for d in _STOCK])


def amount(crop):
    """识别交易窗内裁出的金额数字，无法可靠匹配时返回 None。"""
    red = crop[3:-3, 4:-4, 2]
    # 六位绿色总额的细笔画较浅，保留字形差距校验，避免把 8 读成 3。
    ink = red < np.median(red)*.60
    y, x = np.where(ink)
    if not len(x) or y.max()-y.min() != 8 or x.min() > 8:
        return None
    n = (x.max()-x.min()+1)//7 + 1
    if not 1 <= n <= 7:
        return None
    # 1 的左边留有两列空白。
    for left in (x.min(), x.min()-1, x.min()-2):
        if left < 0 or left+7*n > ink.shape[1] or x.max() >= left+7*n:
            continue
        cells = ink[y.min():y.min()+9, left:left+7*n].reshape(9, n, 7).transpose(1, 0, 2)
        errors = (cells[:, None] != _AMOUNT).sum(axis=(2, 3))
        best, second = np.partition(errors, 1, axis=1)[:, :2].T
        if (best <= 6).all() and (second-best >= 2).all():
            return int("".join(map(str, errors.argmin(axis=1))))


def unmarked_slot(crop):
    """数量首位是带黑边的白字。残缺数字仍按未知处理。"""
    if crop.shape[:2] != (21, 37):
        return False
    corner = crop[:16, :15]
    dark = cv2.erode(corner.max(axis=2), np.ones((3, 3), np.uint8)) < 90
    return np.count_nonzero((corner.min(axis=2) > 145) & dark) < 6


def stock_count(crop):
    """读取货架数量，超出库存上限的读数作未知处理。"""
    white = (crop.min(axis=2) > 145).astype(np.uint8)
    if white.shape != (21, 37):
        return None
    cells = np.lib.stride_tricks.sliding_window_view(white, (12, 8))
    # 相邻位共用基线，字距固定为 8。
    errors = ((cells[:, 2:26, None] ^ _STOCK) & _MASK).sum(axis=(-2, -1))
    y, x, _ = np.unravel_index(errors[:, :8].argmin(), errors[:, :8].shape)
    scores = [errors[y, max(0, i-1):i+2].min(axis=0) for i in (x, x+8, x+16)]
    digits = []
    for row in scores:
        best, second = np.partition(row, 1)[:2]
        if best > 8:
            if best < 14:
                return None
            break
        if second-best < 3:
            return None
        digits.append(str(row.argmin()))
    if digits:
        count = int("".join(digits))
        return count if count <= 180 else None



