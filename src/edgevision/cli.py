"""Command-line interface: ``edgevision``.

Usage:
    edgevision demo [--out DIR]
    edgevision detect IMAGE [--reference REF] [--backend motion|onnx]
                            [--model PATH] [--out annotated.png] [--json report.json]
    edgevision benchmark [--runs 5]
    edgevision live [--camera 0] [--max-frames 30] [--backend motion|onnx] [--model PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from .image_io import annotate_image, load_image, save_image
from .motion import MotionDetector
from .perf import TimingRecorder
from .pipeline import detect_array, detect_image
from .sample_scene import make_frame_pair


def _write_report(report, json_path=None) -> None:
    if json_path:
        Path(json_path).parent.mkdir(parents=True, exist_ok=True)
        Path(json_path).write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")


def _cmd_demo(args) -> int:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    frame1, frame2, expected = make_frame_pair()
    save_image(frame1, out_dir / "frame1.png")
    save_image(frame2, out_dir / "frame2.png")

    report = detect_array(frame2, reference=frame1, backend="motion")
    annotated = annotate_image(frame2, report.detections)
    save_image(annotated, out_dir / "annotated.png")
    _write_report(report, out_dir / "detections.json")

    print("edgevision demo (synthetic scene, motion backend)")
    print("-" * 64)
    print("image: %dx%d  backend: %s  elapsed: %.4fs (%.1f fps)"
          % (report.image_size["width"], report.image_size["height"],
             report.backend, report.elapsed_s, report.fps))
    print("detections: %d" % len(report.detections))
    for det in report.detections:
        print("  %s conf=%.2f box=(%d,%d)-(%d,%d)"
              % (det.label, det.confidence, det.x_min, det.y_min, det.x_max, det.y_max))
    hit = any(not (d.x_max < expected[0] or d.x_min > expected[2]
                   or d.y_max < expected[1] or d.y_min > expected[3])
              for d in report.detections)
    assert hit, "moved car region was not detected"
    print("moved-car region detected: %s" % hit)
    print("wrote %s" % out_dir)
    print("demo OK")
    return 0


def _cmd_detect(args) -> int:
    try:
        report = detect_image(
            args.image,
            reference_path=args.reference,
            backend=args.backend,
            model_path=args.model,
            conf_threshold=args.conf,
            iou_threshold=args.iou,
        )
    except FileNotFoundError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 3
    except RuntimeError as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 3
    except (ValueError, OSError) as exc:
        print("error: %s" % exc, file=sys.stderr)
        return 2

    print("backend=%s image=%dx%d detections=%d elapsed=%.4fs (%.1f fps)"
          % (report.backend, report.image_size["width"], report.image_size["height"],
             len(report.detections), report.elapsed_s, report.fps))
    for det in report.detections:
        print("  %s conf=%.2f box=(%d,%d)-(%d,%d)"
              % (det.label, det.confidence, det.x_min, det.y_min, det.x_max, det.y_max))
    if args.out:
        annotated = annotate_image(load_image(args.image), report.detections)
        save_image(annotated, args.out)
        print("annotated image: %s" % args.out)
    if args.json:
        _write_report(report, args.json)
        print("json report: %s" % args.json)
    return 0


def _cmd_benchmark(args) -> int:
    frame1, frame2, _expected = make_frame_pair()
    recorder = TimingRecorder()
    detector = MotionDetector()
    detector.detect(frame1)  # warm the reference state
    for _ in range(args.runs):
        detector._previous = None
        detector.detect(frame1)
        report = detect_array(frame2, reference=frame1, backend="motion",
                              motion_detector=detector)
        recorder.add(report.elapsed_s)
    stats = recorder.stats()
    print("edgevision benchmark (motion backend, synthetic 320x240 pair)")
    print("-" * 64)
    print("runs=%d mean=%.6fs median=%.6fs p95=%.6fs avg_fps=%.1f"
          % (stats["count"], stats["mean_s"], stats["median_s"],
             stats["p95_s"], stats["avg_fps"]))
    return 0


def _cmd_live(args) -> int:
    try:
        import cv2
    except ImportError:
        print("error: live capture requires OpenCV (pip install 'edgevision[vision]')",
              file=sys.stderr)
        print("then rerun; offline still-image detection needs no camera.", file=sys.stderr)
        return 3
    detector = MotionDetector()
    onnx_detector = None
    if args.backend == "onnx":
        from .onnx_backend import OnnxDetector
        try:
            onnx_detector = OnnxDetector(args.model)
        except (RuntimeError, FileNotFoundError) as exc:
            print("error: %s" % exc, file=sys.stderr)
            return 3
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print("error: cannot open camera %r" % (args.camera,), file=sys.stderr)
        return 2
    frames = 0
    detections_total = 0
    try:
        while frames < args.max_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            if args.backend == "onnx":
                dets = onnx_detector.detect(frame)
            else:
                dets = detector.detect(frame)
            detections_total += len(dets)
            frames += 1
    finally:
        cap.release()
    print("live: %d frames processed, %d total detections (backend=%s)"
          % (frames, detections_total, args.backend))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="edgevision", description="Local object detection (CPU)")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("demo", help="synthetic moving-object scene end-to-end")
    p_demo.add_argument("--out", default="edgevision-demo")

    p_det = sub.add_parser("detect", help="detect objects in a still image")
    p_det.add_argument("image")
    p_det.add_argument("--reference", default=None,
                       help="background/previous frame for the motion backend")
    p_det.add_argument("--backend", choices=["motion", "onnx"], default="motion")
    p_det.add_argument("--model", default=None, help="ONNX model path (onnx backend)")
    p_det.add_argument("--conf", type=float, default=0.25)
    p_det.add_argument("--iou", type=float, default=0.45)
    p_det.add_argument("--out", default=None, help="annotated image output path")
    p_det.add_argument("--json", default=None, help="JSON report output path")

    p_bench = sub.add_parser("benchmark", help="time the motion backend on the synthetic scene")
    p_bench.add_argument("--runs", type=int, default=5)

    p_live = sub.add_parser("live", help="webcam detection via OpenCV (optional extra)")
    p_live.add_argument("--camera", type=int, default=0)
    p_live.add_argument("--max-frames", type=int, default=30)
    p_live.add_argument("--backend", choices=["motion", "onnx"], default="motion")
    p_live.add_argument("--model", default=None)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "demo":
        return _cmd_demo(args)
    if args.command == "detect":
        return _cmd_detect(args)
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    return _cmd_live(args)


if __name__ == "__main__":
    sys.exit(main())
