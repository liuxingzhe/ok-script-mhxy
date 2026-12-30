from functools import lru_cache

import cv2
import numpy as np

from mhxy.config.device import ASSETS


@lru_cache(maxsize=128)
def template(name):
    path = ASSETS / "templates" / name
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"模板无法读取 {path}")
    return image


def template_group(folder):
    return {p.stem: template(f"{folder}/{p.name}")
            for p in sorted((ASSETS / "templates" / folder).glob("*.png"))}
