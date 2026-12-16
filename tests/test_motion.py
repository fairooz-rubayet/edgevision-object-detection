"""Tests for the classical motion detector."""
import numpy as np
import pytest

from edgevision import MotionDetector


def frame_with_rect(rect=None, shape=(60, 80, 3)):
    img = np.zeros(shape, dtype=np.uint8)
    img[:, :] = (30, 30, 60)
    if rect is not None:
        x0, y0, x1, y1 = rect
        img[y0:y1, x0:x1] = (220, 40, 60)
    return img


class TestMotionDetector:
    def test_object_appears(self):
        det = MotionDetector(threshold=25, min_area=50)
        bg = frame_with_rect()
        fg = frame_with_rect((20, 15, 44, 39))
        boxes = det.detect(fg, reference=bg)
        assert len(boxes) == 1
        b = boxes[0]
        assert b.label == "moving-object"
        assert (b.x_min, b.y_min, b.x_max, b.y_max) == (20, 15, 43, 38)
        assert 0.0 < b.confidence <= 1.0

    def test_object_disappears(self):
        det = MotionDetector(threshold=25, min_area=50)
        fg = frame_with_rect((20, 15, 44, 39))
        bg = frame_with_rect()
        boxes = det.detect(bg, reference=fg)
        assert len(boxes) == 1
        assert boxes[0].x_min == 20

    def test_no_change_no_detections(self):
        det = MotionDetector()
        img = frame_with_rect((10, 10, 30, 30))
        assert det.detect(img, reference=img.copy()) == []

    def test_stateful_previous_frame(self):
        det = MotionDetector(threshold=25, min_area=50)
        bg = frame_with_rect()
        fg = frame_with_rect((30, 20, 54, 44))
        assert det.detect(bg) == []          # first frame stored
        boxes = det.detect(fg)               # compared with previous
        assert len(boxes) == 1

    def test_small_noise_ignored(self):
        det = MotionDetector(threshold=25, min_area=50)
        bg = frame_with_rect()
        noisy = bg.copy()
        noisy[10, 10] = (255, 255, 255)
        noisy[40, 60] = (255, 255, 255)
        assert det.detect(noisy, reference=bg) == []

    def test_shape_mismatch_raises(self):
        det = MotionDetector()
        with pytest.raises(ValueError):
            det.detect(frame_with_rect(shape=(10, 10, 3)),
                       reference=frame_with_rect(shape=(20, 20, 3)))

    def test_invalid_params(self):
        with pytest.raises(ValueError):
            MotionDetector(min_area=0)
        with pytest.raises(ValueError):
            MotionDetector(threshold=-1)
