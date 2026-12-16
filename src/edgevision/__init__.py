"""edgevision: local object detection, CPU-first.

Two backends share one pipeline/report format:

* ``motion`` - classical frame-difference detection (no weights).
* ``onnx``   - YOLO via ONNX Runtime (optional ``[vision]`` extra,
  weights supplied by the user; see README setup).

Quick start::

    from edgevision import MotionDetector

    detector = MotionDetector()
    detector.detect(first_frame)          # stores the reference frame
    boxes = detector.detect(next_frame)   # moving-object boxes
"""
from .detections import Detection
from .image_io import annotate_image, load_image, save_image
from .motion import MotionDetector
from .onnx_backend import OnnxDetector, decode_yolov8, preprocess_image
from .perf import TimingRecorder, time_call
from .pipeline import DetectionReport, detect_array, detect_image

__version__ = "0.1.0"

__all__ = [
    "Detection",
    "DetectionReport",
    "MotionDetector",
    "OnnxDetector",
    "decode_yolov8",
    "preprocess_image",
    "load_image",
    "save_image",
    "annotate_image",
    "detect_array",
    "detect_image",
    "TimingRecorder",
    "time_call",
    "__version__",
]
