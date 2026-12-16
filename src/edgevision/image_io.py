"""Image loading/saving and annotation drawing (Pillow + NumPy)."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageDraw

from .detections import Detection

BOX_COLORS = [(0, 229, 255), (255, 45, 149), (255, 209, 102), (52, 211, 153)]


def load_image(path: Union[str, Path]) -> np.ndarray:
    """Load an image file as an ``H x W x 3`` uint8 RGB array."""
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB")).copy()


def save_image(array: np.ndarray, path: Union[str, Path]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(path)


def annotate_image(array: np.ndarray, detections: Iterable[Detection]) -> np.ndarray:
    """Return a copy of ``array`` with detection boxes and labels drawn."""
    img = Image.fromarray(np.asarray(array, dtype=np.uint8).copy())
    draw = ImageDraw.Draw(img)
    for i, det in enumerate(detections):
        color = BOX_COLORS[i % len(BOX_COLORS)]
        draw.rectangle([det.x_min, det.y_min, det.x_max, det.y_max],
                       outline=color, width=3)
        label = "%s %.2f" % (det.label, det.confidence)
        ty = max(0, det.y_min - 14)
        draw.rectangle([det.x_min, ty, det.x_min + 8 * len(label) + 6, ty + 13],
                       fill=color)
        draw.text((det.x_min + 3, ty + 2), label, fill=(5, 5, 12))
    return np.asarray(img).copy()
