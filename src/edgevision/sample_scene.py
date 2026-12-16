"""Deterministic synthetic street scene for demos/tests.

Draws a skyline, road and a simple car with Pillow.  Frame 2 shifts
the car, which is exactly what the motion backend should find.
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def _car(draw: ImageDraw.ImageDraw, x: int, y: int) -> None:
    # body + cabin + wheels, simple side profile
    draw.rounded_rectangle([x, y + 18, x + 72, y + 38], radius=6, fill=(220, 38, 60))
    draw.rounded_rectangle([x + 16, y + 4, x + 50, y + 22], radius=6, fill=(160, 24, 44))
    for wx in (x + 16, x + 54):
        draw.ellipse([wx, y + 32, wx + 14, y + 46], fill=(10, 10, 18))


def make_scene(car_x: int = 40, car_y: int = 150, width: int = 320, height: int = 240) -> np.ndarray:
    img = Image.new("RGB", (width, height), (24, 18, 48))
    draw = ImageDraw.Draw(img)
    for yy in range(height):
        t = yy / height
        color = (int(24 + 30 * t), int(18 + 8 * t), int(48 + 34 * (1 - t)))
        draw.line([(0, yy), (width, yy)], fill=color)
    draw.ellipse([width - 70, 14, width - 22, 62], fill=(255, 176, 84))  # low sun
    buildings = [(0, 60, 44, 150), (50, 92, 96, 150), (104, 74, 150, 150),
                 (168, 104, 216, 150), (228, 66, 272, 150), (280, 96, 320, 150)]
    for x0, y0, x1, y1 in buildings:
        draw.rectangle([x0, y0, x1, y1], fill=(34, 24, 64))
        for wx in range(x0 + 6, x1 - 6, 12):
            for wy in range(y0 + 8, y1 - 8, 14):
                if (wx // 12 + wy // 14) % 3 == 0:
                    draw.rectangle([wx, wy, wx + 5, wy + 7], fill=(255, 209, 102))
    draw.rectangle([0, 150, width, height], fill=(18, 16, 30))  # road
    for lx in range(8, width, 28):
        draw.rectangle([lx, 190, lx + 14, 194], fill=(240, 240, 210))
    _car(draw, car_x, car_y)
    return np.asarray(img).copy()


def make_frame_pair():
    """(background_frame, moved_frame, expected_new_car_box)."""
    frame1 = make_scene(car_x=40, car_y=150)
    frame2 = make_scene(car_x=150, car_y=150)
    expected = (150, 150, 150 + 72, 150 + 46)
    return frame1, frame2, expected
