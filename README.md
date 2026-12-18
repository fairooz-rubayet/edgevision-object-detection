# EdgeVision

[![CI](https://github.com/fairooz-rubayet/edgevision-object-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/fairooz-rubayet/edgevision-object-detection/actions/workflows/ci.yml)
[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**EdgeVision: local object detection on CPU.** Two interchangeable backends
share one pipeline and report format: a classical **motion detector** that
works instantly with no model weights, and an **ONNX/YOLO backend** for
pretrained semantic detection when you supply weights. Annotated images,
JSON reports, live webcam mode (optional OpenCV), and latency statistics
included.

## Quick start

```bash
git clone https://github.com/fairooz-rubayet/edgevision-object-detection.git
cd edgevision-object-detection
pip install -e ".[test]"        # core: numpy + Pillow + pytest

edgevision demo                          # synthetic moving-car scene, end-to-end
edgevision benchmark --runs 5            # motion-backend latency (mean/median/p95/fps)
edgevision detect frame.png --reference background.png --out annotated.png --json report.json
```

Optional extras:

```bash
pip install -e ".[vision]"   # OpenCV (webcam) + ONNX Runtime (YOLO backend)
```

## How it works

```mermaid
flowchart LR
    IMG[Image / webcam frame] --> PRE[preprocess<br/>resize + letterbox]
    PRE -->|motion| MOT[Frame differencing<br/>connected components]
    PRE -->|onnx| ONN[ONNX Runtime<br/>CPUExecutionProvider]
    ONN --> DEC[decode_yolov8<br/>confidence filter + NMS]
    MOT --> REP[Detection list]
    DEC --> REP
    REP --> ANN[Annotated image]
    REP --> JSON[JSON report]
    REP --> PERF[TimingRecorder<br/>mean / median / p95 / fps]
```

1. **Motion backend** (`motion.py`) — absolute frame difference against a
   reference frame, thresholding, 4-connected components labelled by flood
   fill, small components filtered by `min_area`. Labels are honestly
   generic (`moving-object`); confidence is a transparent score from fill
   ratio and mean difference intensity, not a learned probability.
2. **ONNX backend** (`onnx_backend.py`) — letterbox preprocessing to
   640×640 NCHW, ONNX Runtime CPU inference, then pure-NumPy YOLO decoding:
   both YOLOv8 (84-channel) and YOLOv5 (85-channel with objectness) layouts,
   class-wise non-maximum suppression, COCO labels.
3. **Pipeline** (`pipeline.py`) — backend dispatch with per-call timing;
   every report carries backend name, image size, elapsed time/FPS and
   per-detection boxes.
4. **Live mode** — OpenCV `VideoCapture` feeds a stateful motion detector
   (or the ONNX backend) frame by frame; only with the `[vision]` extra.

### Model setup (ONNX backend)

No weights are bundled (size/licensing). Export a small YOLO model to ONNX:

```bash
pip install ultralytics
yolo export model=yolo11n.pt format=onnx     # produces yolo11n.onnx (CPU-friendly)
pip install -e ".[vision]"
edgevision detect photo.jpg --backend onnx --model yolo11n.onnx --out annotated.png --json report.json
```

Without the extra or the file, the backend fails loudly with these setup
instructions instead of pretending to run.

## Demo output

```text
$ edgevision demo
image: 320x240  backend: motion  elapsed: 0.0381s (26.3 fps)
detections: 2
  moving-object conf=0.67 box=(40,154)-(112,188)
  moving-object conf=0.67 box=(150,154)-(222,188)
moved-car region detected: True
demo OK

$ edgevision benchmark --runs 5
runs=5 mean=0.028631s median=0.028105s p95=0.031104s avg_fps=34.9
```

The demo scene is synthetic (drawn skyline/road/car): frame 2 moves the car,
so the detector correctly reports **two** changed regions — where the car
was and where it now is. Timings are from the development machine and vary;
use `benchmark` on your own hardware for representative numbers.

## Package layout

```text
src/edgevision/
├── detections.py    # Detection dataclass (box, confidence, IoU)
├── image_io.py      # Pillow load/save + annotation drawing
├── motion.py        # frame-difference motion detector (no weights)
├── onnx_backend.py  # preprocess + YOLO decode/NMS + OnnxDetector
├── sample_scene.py  # deterministic synthetic demo scene
├── pipeline.py      # backend dispatch, timing, DetectionReport
├── perf.py          # TimingRecorder (mean/median/p95/fps)
└── cli.py           # edgevision demo|detect|benchmark|live
```

## Testing

```bash
pip install -e ".[test]"
pytest
```

**28 tests** cover: motion detection (appear/disappear/no-change/stateful
frames, noise rejection, shape validation), YOLO decoding against
synthetic tensors (both orientations, NMS, confidence filtering, clipping),
letterbox preprocessing shapes, missing-model/missing-runtime errors,
image I/O round-trips and annotation, pipeline dispatch errors, timing
statistics, and the full CLI (demo artifacts, still-image detection,
benchmark, graceful live-capture failure without OpenCV). CI additionally
runs a `vision` job installing the OpenCV/ONNX extras on Ubuntu.

## Limitations and future work

- The motion backend detects **change**, not semantic classes; a moved
  object yields both its old and new regions. It is a legitimate classical
  CV tool, not a substitute for learned detection.
- ONNX decoding expects YOLOv5/v8-style outputs; boxes are decoded in
  letterbox coordinates (exact for square-ish inputs, approximate
  otherwise — proper letterbox inversion is future work).
- No object tracking, segmentation, pose, or re-identification.
- Live mode needs a camera and manual frame-rate control; no display
  window is opened in `live` (headless-friendly by design).
- CPU inference only (by design for edge deployment); GPU execution
  providers can be added where available.
- No model is trained or fine-tuned here, by design.

## License

[MIT](LICENSE)
