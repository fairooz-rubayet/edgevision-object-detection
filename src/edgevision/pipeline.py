"""Detection pipeline: backend dispatch, timing, report assembly."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from .detections import Detection
from .image_io import load_image
from .motion import MotionDetector
from .onnx_backend import OnnxDetector


@dataclass
class DetectionReport:
    backend: str
    image_size: dict
    detections: List[Detection] = field(default_factory=list)
    elapsed_s: float = 0.0

    @property
    def detection_count(self) -> int:
        return len(self.detections)

    @property
    def fps(self) -> float:
        return 1.0 / self.elapsed_s if self.elapsed_s > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "backend": self.backend,
            "image_size": self.image_size,
            "detection_count": len(self.detections),
            "elapsed_s": round(self.elapsed_s, 6),
            "fps": round(self.fps, 2),
            "detections": [d.to_dict() for d in self.detections],
        }


def _size(array: np.ndarray) -> dict:
    return {"width": int(array.shape[1]), "height": int(array.shape[0])}


def detect_array(image: np.ndarray, reference: Optional[np.ndarray] = None,
                 backend: str = "motion", model_path: Optional[Union[str, Path]] = None,
                 conf_threshold: float = 0.25, iou_threshold: float = 0.45,
                 motion_detector: Optional[MotionDetector] = None) -> DetectionReport:
    start = time.perf_counter()
    if backend == "motion":
        detector = motion_detector or MotionDetector()
        if reference is None and motion_detector is None:
            raise ValueError(
                "motion backend needs a reference image (or a stateful detector "
                "that has already seen a frame)")
        detections = detector.detect(image, reference)
    elif backend == "onnx":
        if model_path is None:
            raise ValueError("onnx backend needs model_path (see README model setup)")
        detector = OnnxDetector(model_path, conf_threshold=conf_threshold,
                                iou_threshold=iou_threshold)
        detections = detector.detect(image)
    else:
        raise ValueError("unknown backend %r (want 'motion' or 'onnx')" % backend)
    return DetectionReport(backend=backend, image_size=_size(np.asarray(image)),
                           detections=detections,
                           elapsed_s=time.perf_counter() - start)


def detect_image(image_path: Union[str, Path],
                 reference_path: Optional[Union[str, Path]] = None,
                 backend: str = "motion",
                 model_path: Optional[Union[str, Path]] = None,
                 **kwargs) -> DetectionReport:
    image = load_image(image_path)
    reference = load_image(reference_path) if reference_path else None
    return detect_array(image, reference=reference, backend=backend,
                        model_path=model_path, **kwargs)
