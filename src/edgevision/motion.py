"""Classical motion detection: frame differencing + components.

This backend needs no trained weights.  It compares a frame against a
reference (previous frame, or a supplied background image), thresholds
the absolute difference, groups changed pixels into connected
components, and reports each sufficiently large component as a
``moving-object`` detection.  It detects *change*, not semantic
classes: labels are therefore deliberately generic, and confidence is
a transparent score derived from component size/fill/intensity rather
than a learned probability.
"""
from __future__ import annotations

from typing import List, Optional

import numpy as np

from .detections import Detection


def _gray(array: np.ndarray) -> np.ndarray:
    arr = np.asarray(array)
    if arr.ndim == 3:
        return arr[..., :3].mean(axis=2)
    return arr.astype(np.float64)


def _components(mask: np.ndarray):
    """Yield (pixels) for each 4-connected component (iterative flood)."""
    h, w = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    ys, xs = np.nonzero(mask)
    points = set(zip(xs.tolist(), ys.tolist()))
    for start in points:
        if visited[start[1], start[0]]:
            continue
        stack = [start]
        visited[start[1], start[0]] = True
        pixels = []
        while stack:
            x, y = stack.pop()
            pixels.append((x, y))
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if (nx, ny) in points and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((nx, ny))
        yield pixels


class MotionDetector:
    """Stateful frame-difference detector for image pairs / video."""

    def __init__(self, threshold: float = 25.0, min_area: int = 100):
        if threshold < 0:
            raise ValueError("threshold must be non-negative")
        if min_area < 1:
            raise ValueError("min_area must be at least 1")
        self.threshold = float(threshold)
        self.min_area = int(min_area)
        self._previous: Optional[np.ndarray] = None

    def detect(self, image: np.ndarray, reference: Optional[np.ndarray] = None) -> List[Detection]:
        current = _gray(image)
        if reference is not None:
            ref = _gray(reference)
        elif self._previous is not None:
            ref = self._previous
        else:
            self._previous = current.copy()
            return []
        if ref.shape != current.shape:
            raise ValueError("reference/image shape mismatch: %r vs %r" % (ref.shape, current.shape))
        diff = np.abs(current - ref)
        mask = diff > self.threshold
        detections: List[Detection] = []
        for pixels in _components(mask):
            if len(pixels) < self.min_area:
                continue
            xs = [p[0] for p in pixels]
            ys = [p[1] for p in pixels]
            x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
            box_area = (x1 - x0 + 1) * (y1 - y0 + 1)
            fill = len(pixels) / box_area if box_area else 0.0
            mean_diff = float(diff[ys, xs].mean()) if pixels else 0.0
            confidence = min(0.99, 0.30 + 0.40 * fill + 0.30 * (mean_diff / 255.0))
            detections.append(Detection(
                label="moving-object",
                confidence=round(confidence, 4),
                x_min=int(x0), y_min=int(y0), x_max=int(x1), y_max=int(y1),
                source="motion",
            ))
        detections.sort(key=lambda d: (d.y_min, d.x_min))
        self._previous = current.copy()
        return detections
