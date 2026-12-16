"""Detection result type shared by all backends."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Detection:
    label: str
    confidence: float
    x_min: int
    y_min: int
    x_max: int
    y_max: int
    source: str = "motion"

    def __post_init__(self):
        if not (0.0 <= self.confidence <= 1.0):
            raise ValueError("confidence must be in [0, 1]")
        if self.x_max < self.x_min or self.y_max < self.y_min:
            raise ValueError("box max must be >= min")

    @property
    def width(self) -> int:
        return self.x_max - self.x_min + 1

    @property
    def height(self) -> int:
        return self.y_max - self.y_min + 1

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self):
        return ((self.x_min + self.x_max) / 2.0, (self.y_min + self.y_max) / 2.0)

    def iou(self, other: "Detection") -> float:
        x0 = max(self.x_min, other.x_min)
        y0 = max(self.y_min, other.y_min)
        x1 = min(self.x_max, other.x_max)
        y1 = min(self.y_max, other.y_max)
        if x1 < x0 or y1 < y0:
            return 0.0
        inter = (x1 - x0 + 1) * (y1 - y0 + 1)
        union = self.area + other.area - inter
        return inter / union if union else 0.0

    def to_dict(self) -> dict:
        return {
            "label": self.label,
            "confidence": round(float(self.confidence), 4),
            "box": {"x_min": int(self.x_min), "y_min": int(self.y_min),
                    "x_max": int(self.x_max), "y_max": int(self.y_max)},
            "width": self.width,
            "height": self.height,
            "source": self.source,
        }
