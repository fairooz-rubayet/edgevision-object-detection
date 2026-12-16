"""Tests for image I/O, pipeline dispatch, and timing helpers."""
import numpy as np
import pytest

from edgevision import (
    Detection,
    MotionDetector,
    TimingRecorder,
    annotate_image,
    detect_array,
    load_image,
    save_image,
    time_call,
)
from edgevision.sample_scene import make_frame_pair


class TestImageIO:
    def test_roundtrip_png(self, tmp_path):
        frame1, _f2, _exp = make_frame_pair()
        path = tmp_path / "img.png"
        save_image(frame1, path)
        loaded = load_image(path)
        assert loaded.shape == frame1.shape
        assert np.array_equal(loaded, frame1)

    def test_annotate_draws_box(self):
        frame1, frame2, _exp = make_frame_pair()
        det = Detection("moving-object", 0.9, 150, 154, 222, 196)
        annotated = annotate_image(frame2, [det])
        assert annotated.shape == frame2.shape
        # top edge row of the box should differ from the original
        assert not np.array_equal(annotated[154, 150:223], frame2[154, 150:223])


class TestTiming:
    def test_recorder_stats(self):
        rec = TimingRecorder()
        for v in (0.01, 0.02, 0.03, 0.04, 0.05):
            rec.add(v)
        s = rec.stats()
        assert s["count"] == 5
        assert s["mean_s"] == pytest.approx(0.03)
        assert s["median_s"] == pytest.approx(0.03)
        assert s["p95_s"] == pytest.approx(0.05)
        assert s["avg_fps"] == pytest.approx(33.33, abs=0.1)

    def test_time_call(self):
        result, elapsed = time_call(lambda: 42)
        assert result == 42
        assert elapsed >= 0.0


class TestPipeline:
    def test_detect_array_motion(self):
        frame1, frame2, _exp = make_frame_pair()
        report = detect_array(frame2, reference=frame1, backend="motion")
        assert report.backend == "motion"
        assert report.image_size == {"width": 320, "height": 240}
        assert report.detection_count >= 1
        assert report.elapsed_s >= 0.0
        d = report.to_dict()
        assert d["detections"][0]["source"] == "motion"
        assert d["detections"][0]["box"]["x_min"] >= 0

    def test_motion_needs_reference(self):
        frame1, _f2, _exp = make_frame_pair()
        with pytest.raises(ValueError):
            detect_array(frame1, backend="motion")

    def test_unknown_backend(self):
        frame1, _f2, _exp = make_frame_pair()
        with pytest.raises(ValueError):
            detect_array(frame1, backend="telepathy")

    def test_onnx_needs_model_path(self):
        frame1, _f2, _exp = make_frame_pair()
        with pytest.raises(ValueError):
            detect_array(frame1, backend="onnx")
