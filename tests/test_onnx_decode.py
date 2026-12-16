"""Tests for YOLO output decoding (synthetic tensors, no weights)."""
import numpy as np
import pytest

from edgevision import OnnxDetector, decode_yolov8, preprocess_image


def synthetic_output():
    """(1, 84, 4): person .9, duplicate person .8, car .7, weak .1."""
    out = np.zeros((1, 84, 4), dtype=np.float32)
    # candidate 0: person at centre (100,100), 50x80
    out[0, 0, 0], out[0, 1, 0], out[0, 2, 0], out[0, 3, 0] = 100, 100, 50, 80
    out[0, 4 + 0, 0] = 0.9
    # candidate 1: near-duplicate person, should be NMS-suppressed
    out[0, 0, 1], out[0, 1, 1], out[0, 2, 1], out[0, 3, 1] = 102, 101, 50, 80
    out[0, 4 + 0, 1] = 0.8
    # candidate 2: car (class 2) at (250,150), 90x40
    out[0, 0, 2], out[0, 1, 2], out[0, 2, 2], out[0, 3, 2] = 250, 150, 90, 40
    out[0, 4 + 2, 2] = 0.7
    # candidate 3: weak detection below threshold
    out[0, 0, 3], out[0, 1, 3], out[0, 2, 3], out[0, 3, 3] = 300, 50, 20, 20
    out[0, 4 + 5, 3] = 0.1
    return out


class TestDecode:
    def test_channels_first_with_nms(self):
        dets = decode_yolov8(synthetic_output(), 320, 240,
                             conf_threshold=0.25, iou_threshold=0.45)
        assert [d.label for d in dets] == ["person", "car"]
        person = dets[0]
        assert (person.x_min, person.y_min, person.x_max, person.y_max) == (75, 60, 125, 140)
        assert person.confidence == pytest.approx(0.9)
        assert dets[1].confidence == pytest.approx(0.7)

    def test_transposed_output(self):
        out = synthetic_output()[0].T  # (4, 84)
        dets = decode_yolov8(out, 320, 240)
        assert [d.label for d in dets] == ["person", "car"]

    def test_confidence_threshold_filters(self):
        dets = decode_yolov8(synthetic_output(), 320, 240, conf_threshold=0.85)
        assert len(dets) == 1 and dets[0].label == "person"

    def test_boxes_clipped_to_image(self):
        out = np.zeros((84, 1), dtype=np.float32)
        out[0, 0], out[1, 0], out[2, 0], out[3, 0] = 5, 5, 100, 100
        out[4, 0] = 0.9
        dets = decode_yolov8(out, 64, 48)
        assert dets[0].x_min == 0 and dets[0].y_min == 0
        assert dets[0].x_max == 55 - 1 + 55 - 54  # clipped right edge = 63? (see below)
        assert dets[0].x_max <= 63 and dets[0].y_max <= 47

    def test_bad_shape_raises(self):
        with pytest.raises(ValueError):
            decode_yolov8(np.zeros((2, 2, 2, 2)), 100, 100)


class TestPreprocess:
    def test_shape_and_range(self):
        img = np.zeros((100, 200, 3), dtype=np.uint8)
        tensor = preprocess_image(img, size=64)
        assert tensor.shape == (1, 3, 64, 64)
        assert tensor.dtype == np.float32
        assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0


class TestBackendUnavailable:
    def test_missing_model_or_runtime(self, tmp_path):
        with pytest.raises((FileNotFoundError, RuntimeError)) as exc:
            OnnxDetector(tmp_path / "no-such-model.onnx")
        msg = str(exc.value)
        assert "model" in msg.lower() or "onnx" in msg.lower()
