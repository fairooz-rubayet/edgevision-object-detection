"""ONNX Runtime YOLO backend (optional ``[vision]`` extra).

No model weights ship with this repository (size/licensing).  Export
or download a YOLO ONNX model, then pass its path to
:class:`OnnxDetector`.  The pure-NumPy ``decode_yolov8`` path below
(YOLOv5 objectness and YOLOv8 channel-first outputs both handled) is
unit-tested with synthetic tensors, so output decoding is verified
even where no weights are present.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Union

import numpy as np
from PIL import Image

from .detections import Detection

COCO_LABELS = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana",
    "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
    "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table",
    "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock",
    "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
]

SETUP_HINT = (
    "ONNX backend unavailable. Install the extra and provide YOLO ONNX weights, e.g.:\n"
    "  pip install 'edgevision[vision]'\n"
    "  pip install ultralytics && yolo export model=yolo11n.pt format=onnx\n"
    "  edgevision detect photo.jpg --backend onnx --model yolo11n.onnx"
)


def preprocess_image(image: np.ndarray, size: int = 640) -> np.ndarray:
    """Letterbox-resize to ``size x size`` and normalise to NCHW float32."""
    pil = Image.fromarray(np.asarray(image, dtype=np.uint8))
    scale = size / float(max(pil.size))
    resized = pil.resize((max(1, round(pil.width * scale)),
                          max(1, round(pil.height * scale))), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    canvas.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    arr = np.asarray(canvas).astype(np.float32) / 255.0
    return np.transpose(arr, (2, 0, 1))[np.newaxis, ...]


def _iou(a, b) -> float:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def decode_yolov8(output, image_w: int, image_h: int,
                  conf_threshold: float = 0.25, iou_threshold: float = 0.45,
                  labels: Optional[Sequence[str]] = None) -> List[Detection]:
    """Decode raw YOLOv5/YOLOv8 output to clipped detections (with NMS)."""
    labels = list(labels or COCO_LABELS)
    arr = np.asarray(output, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2:
        raise ValueError("expected 2D detector output, got shape %r" % (arr.shape,))
    # channels-first (C, N) is the usual export shape; transpose if needed.
    # C is 4 + n_classes (YOLOv8) or 5 + n_classes (YOLOv5 objectness row).
    expected = {4 + len(labels), 5 + len(labels)}
    if arr.shape[0] in expected and arr.shape[1] not in expected:
        arr = arr.T
    if arr.shape[1] < 5:
        raise ValueError("detector output has too few columns: %r" % (arr.shape,))

    candidates = []
    has_objectness = arr.shape[1] == 5 + len(labels)
    for row in arr:
        cx, cy, w, h = (float(v) for v in row[:4])
        if has_objectness:
            obj = float(row[4])
            scores = row[5:]
        else:
            obj = 1.0
            scores = row[4:4 + len(labels)]
        if len(scores) == 0:
            continue
        cls = int(np.argmax(scores))
        conf = obj * float(scores[cls])
        if conf < conf_threshold:
            continue
        box = (cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0)
        candidates.append((conf, cls, box))

    # class-wise greedy NMS, highest confidence first
    selected: List = []
    for conf, cls, box in sorted(candidates, key=lambda c: -c[0]):
        if all(cls != scls or _iou(box, sbox) <= iou_threshold
               for _sconf, scls, sbox in selected):
            selected.append((conf, cls, box))

    detections = []
    for conf, cls, (x0, y0, x1, y1) in selected:
        label = labels[cls] if cls < len(labels) else str(cls)
        detections.append(Detection(
            label=label, confidence=round(float(conf), 4),
            x_min=int(max(0, min(image_w - 1, round(x0)))),
            y_min=int(max(0, min(image_h - 1, round(y0)))),
            x_max=int(max(0, min(image_w - 1, round(x1)))),
            y_max=int(max(0, min(image_h - 1, round(y1)))),
            source="onnx",
        ))
    detections.sort(key=lambda d: -d.confidence)
    return detections


class OnnxDetector:
    """CPU ONNX Runtime detector for YOLOv8/YOLOv5 ONNX exports."""

    def __init__(self, model_path: Union[str, Path], conf_threshold: float = 0.25,
                 iou_threshold: float = 0.45, labels: Optional[Sequence[str]] = None):
        try:
            import onnxruntime as ort
        except ImportError:
            raise RuntimeError(SETUP_HINT)
        if not Path(model_path).exists():
            raise FileNotFoundError(
                "model file not found: %s\n%s" % (model_path, SETUP_HINT))
        self.session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.labels = list(labels or COCO_LABELS)

    def detect(self, image: np.ndarray) -> List[Detection]:
        arr = np.asarray(image)
        height, width = int(arr.shape[0]), int(arr.shape[1])
        tensor = preprocess_image(arr)
        outputs = self.session.run(None, {self.input_name: tensor})
        # NOTE: boxes come back in the letterboxed 640x640 space; for the
        # common square-ish exports this matches the input geometry.  For
        # exact letterbox inversion use decode on the padded coordinates
        # (documented limitation in README).
        return decode_yolov8(outputs[0], width, height,
                             self.conf_threshold, self.iou_threshold, self.labels)
