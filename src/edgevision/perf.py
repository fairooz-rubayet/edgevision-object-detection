"""Latency measurement helpers (mean/median/p95/fps)."""
from __future__ import annotations

import statistics
import time
from typing import Callable, List, TypeVar

T = TypeVar("T")


def _percentile(sorted_values: List[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    rank = max(0, min(len(sorted_values) - 1, int(round(pct / 100.0 * (len(sorted_values) - 1)))))
    return sorted_values[rank]


class TimingRecorder:
    def __init__(self):
        self._durations: List[float] = []

    def add(self, seconds: float) -> None:
        if seconds < 0:
            raise ValueError("duration cannot be negative")
        self._durations.append(float(seconds))

    def __len__(self) -> int:
        return len(self._durations)

    def stats(self) -> dict:
        if not self._durations:
            return {"count": 0, "mean_s": 0.0, "median_s": 0.0,
                    "p95_s": 0.0, "max_s": 0.0, "avg_fps": 0.0}
        ordered = sorted(self._durations)
        mean = statistics.fmean(ordered)
        return {
            "count": len(ordered),
            "mean_s": round(mean, 6),
            "median_s": round(statistics.median(ordered), 6),
            "p95_s": round(_percentile(ordered, 95), 6),
            "max_s": round(ordered[-1], 6),
            "avg_fps": round(1.0 / mean, 2) if mean > 0 else 0.0,
        }


def time_call(fn: Callable[[], T]):
    """Run ``fn`` once, returning ``(result, elapsed_seconds)``."""
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start
