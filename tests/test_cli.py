"""Tests for the edgevision CLI."""
import importlib.util
import json

import pytest

from edgevision.cli import main
from edgevision.image_io import save_image
from edgevision.sample_scene import make_frame_pair


class TestCli:
    def test_demo(self, tmp_path, capsys):
        out = tmp_path / "demo-out"
        assert main(["demo", "--out", str(out)]) == 0
        text = capsys.readouterr().out
        assert "demo OK" in text
        assert (out / "annotated.png").exists()
        report = json.loads((out / "detections.json").read_text(encoding="utf-8"))
        assert report["detection_count"] >= 1
        assert report["backend"] == "motion"

    def test_detect_motion_pair(self, tmp_path, capsys):
        frame1, frame2, _exp = make_frame_pair()
        p1, p2 = tmp_path / "f1.png", tmp_path / "f2.png"
        save_image(frame1, p1)
        save_image(frame2, p2)
        annotated = tmp_path / "ann.png"
        report_path = tmp_path / "r.json"
        assert main(["detect", str(p2), "--reference", str(p1),
                     "--out", str(annotated), "--json", str(report_path)]) == 0
        assert annotated.exists()
        report = json.loads(report_path.read_text(encoding="utf-8"))
        assert report["detection_count"] >= 1

    def test_detect_motion_without_reference_fails(self, tmp_path, capsys):
        frame1, _f2, _exp = make_frame_pair()
        p1 = tmp_path / "f1.png"
        save_image(frame1, p1)
        assert main(["detect", str(p1)]) == 2

    def test_detect_missing_file(self, tmp_path, capsys):
        assert main(["detect", str(tmp_path / "nope.png")]) == 3

    def test_benchmark(self, capsys):
        assert main(["benchmark", "--runs", "2"]) == 0
        out = capsys.readouterr().out
        assert "p95=" in out and "avg_fps=" in out

    def test_live_without_cv2(self, capsys):
        if importlib.util.find_spec("cv2") is not None:
            pytest.skip("opencv present: live path depends on a real camera")
        assert main(["live", "--max-frames", "1"]) == 3
