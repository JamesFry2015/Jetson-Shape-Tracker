#!/usr/bin/env python3
"""Buat gambar target untuk ditampilkan full-screen di layar HP.

Tujuan: HP menjadi "kartu target" di depan kamera stereo. Latar diberi tekstur
grayscale (tanpa warna) agar SGBM tetap mendapat piksel valid di cincin sekitar
target; tanpa tekstur, depth stereo pada layar datar bisa gagal.

Output default: PNG portrait 1080x1920 di folder phone_targets/.
  phone_red_circle.png    - lingkaran merah  (bentuk: circle)
  phone_green_square.png  - kotak hijau      (bentuk: square)
  phone_blue_triangle.png - segitiga biru    (bentuk: triangle)

Tampilkan satu gambar penuh (full-screen) di HP, kecerahan maksimum, tanpa
mode malam/adaptive brightness. Ukuran fisik target di layar mengikuti lebar
layar HP, jadi mode monocular (--mono) TIDAK cocok untuk gambar ini; gunakan
mode stereo.

Contoh:
  python3 tools/make_phone_targets.py --output phone_targets
"""

from __future__ import print_function

import argparse
import os

import cv2
import numpy as np


WIDTH = 1080
HEIGHT = 1920

# (nama, bentuk, warna BGR) - warna dicek masuk rentang HSV di config.py.
TARGETS = (
    ("phone_red_circle", "circle", (0, 0, 225)),
    ("phone_green_square", "square", (68, 176, 0)),
    ("phone_blue_triangle", "triangle", (224, 96, 0)),
)


def make_texture_background(rng):
    """Latar abu-abu bertekstur (tanpa komponen warna) untuk SGBM."""
    coarse = rng.normal(0.0, 1.0, (HEIGHT // 16, WIDTH // 16))
    coarse = cv2.resize(coarse, (WIDTH, HEIGHT), interpolation=cv2.INTER_CUBIC)
    fine = rng.normal(0.0, 1.0, (HEIGHT, WIDTH))
    gray = 150.0 + 28.0 * coarse + 14.0 * fine
    gray = np.clip(gray, 95, 205).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def draw_target(image, shape, color):
    cx, cy = WIDTH // 2, int(HEIGHT * 0.45)
    if shape == "circle":
        radius = int(WIDTH * 0.23)
        cv2.circle(image, (cx, cy), radius, color, -1, lineType=cv2.LINE_AA)
    elif shape == "square":
        half = int(WIDTH * 0.22)
        cv2.rectangle(
            image, (cx - half, cy - half), (cx + half, cy + half),
            color, -1, lineType=cv2.LINE_AA,
        )
    elif shape == "triangle":
        side = int(WIDTH * 0.50)
        height = int(round(side * (3.0 ** 0.5) / 2.0))
        pts = np.array([
            [cx, cy - int(round(height * 2.0 / 3.0))],
            [cx - side // 2, cy + int(round(height / 3.0))],
            [cx + side // 2, cy + int(round(height / 3.0))],
        ], dtype=np.int32)
        cv2.fillPoly(image, [pts], color, lineType=cv2.LINE_AA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="phone_targets")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    for index, (name, shape, color) in enumerate(TARGETS):
        rng = np.random.RandomState(args.seed + index)
        image = make_texture_background(rng)
        draw_target(image, shape, color)
        path = os.path.join(args.output, name + ".png")
        cv2.imwrite(path, image)
        print("OK:", path)
    print("Buka gambar di HP full-screen, kecerahan maksimum, A4 tidak relevan.")


if __name__ == "__main__":
    main()
