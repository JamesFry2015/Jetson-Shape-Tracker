#!/usr/bin/env python3
"""Buat dataset stereo sintetis untuk demo tanpa hardware.

Kalibrasi yang dihasilkan memakai distorsi nol dan peta rektifikasi identitas,
jadi HANYA untuk menguji alur software dan GUI, bukan pengganti kalibrasi
kamera sebenarnya.

Contoh:
  python3 tools/make_synthetic_demo.py --output /tmp/stereo_demo
  python3 tracking_app.py --calib /tmp/stereo_demo/calib.npz \
      --replay /tmp/stereo_demo --loop --servo mock --pointer mock
"""

from __future__ import print_function

import argparse
import os

import cv2
import numpy as np


def build_calibration(width, height, fx, baseline):
    cx = width / 2.0
    cy = height / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fx, cy], [0.0, 0.0, 1.0]])
    D = np.zeros((1, 5), dtype=np.float64)
    R = np.eye(3)
    T = np.array([[-baseline], [0.0], [0.0]])
    R1, R2, P1, P2, Q, roi1, roi2 = cv2.stereoRectify(
        K, D, K, D, (width, height), R, T,
        flags=cv2.CALIB_ZERO_DISPARITY, alpha=0.0,
        newImageSize=(width, height),
    )
    xs, ys = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )
    return {
        "K1": K, "D1": D, "K2": K.copy(), "D2": D.copy(),
        "R": R, "T": T, "R1": R1, "R2": R2, "P1": P1, "P2": P2, "Q": Q,
        "mapLx": xs, "mapLy": ys,
        "mapRx": xs.copy(), "mapRy": ys.copy(),
        "image_size": np.array([width, height]), "baseline": baseline,
        "stereo_rms": 0.0,
    }


def make_texture(width, height, seed):
    rng = np.random.RandomState(seed)
    texture = rng.randint(0, 256, (height, width)).astype(np.uint8)
    return cv2.GaussianBlur(texture, (3, 3), 0.6)


def draw_shape(image, shape, center_u, center_v, size_px, color):
    if shape == "circle":
        cv2.circle(
            image, (int(round(center_u)), int(round(center_v))),
            int(round(size_px / 2.0)), color, -1,
        )
    elif shape == "square":
        half = size_px / 2.0
        cv2.rectangle(
            image,
            (int(round(center_u - half)), int(round(center_v - half))),
            (int(round(center_u + half)), int(round(center_v + half))),
            color, -1,
        )
    elif shape == "triangle":
        height = size_px * 0.866
        points = np.array([
            [center_u, center_v - height / 2.0],
            [center_u - size_px / 2.0, center_v + height / 2.0],
            [center_u + size_px / 2.0, center_v + height / 2.0],
        ], dtype=np.int32)
        cv2.fillPoly(image, [points], color)


def render_scene(width, height, fx, baseline, depth_m, targets, seed):
    texture = make_texture(width, height, seed)
    left = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
    disparity = fx * baseline / depth_m
    matrix = np.array([[1.0, 0.0, -disparity], [0.0, 1.0, 0.0]],
                      dtype=np.float64)
    right = cv2.warpAffine(
        left, matrix, (width, height),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT,
    )

    for target in targets:
        u = target["u"]
        v = target["v"]
        size_px = fx * target["size_m"] / depth_m
        draw_shape(left, target["shape"], u, v, size_px, target["color"])
        draw_shape(right, target["shape"], u - disparity, v, size_px,
                   target["color"])
    return left, right


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="/tmp/stereo_demo")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fx", type=float, default=1248.0)
    parser.add_argument("--baseline", type=float, default=0.0603)
    args = parser.parse_args()

    if os.path.isdir(args.output):
        for name in os.listdir(args.output):
            if name.endswith(".png") or name.endswith(".npz"):
                os.remove(os.path.join(args.output, name))
    else:
        os.makedirs(args.output)

    calibration = build_calibration(
        args.width, args.height, args.fx, args.baseline
    )
    np.savez(os.path.join(args.output, "calib.npz"), **calibration)

    red = {"shape": "circle", "size_m": 0.100, "color": (0, 0, 255)}
    green = {"shape": "square", "size_m": 0.100, "color": (0, 220, 0)}
    blue = {"shape": "triangle", "size_m": 0.120, "color": (255, 0, 0)}

    scenes = [
        (1.00, [dict(red, u=640, v=360)]),
        (0.60, [dict(green, u=420, v=330)]),
        (1.50, [dict(blue, u=880, v=390)]),
        (1.00, [
            dict(red, u=380, v=300),
            dict(green, u=640, v=360),
            dict(blue, u=900, v=420),
        ]),
    ]

    for index, (depth_m, targets) in enumerate(scenes):
        left, right = render_scene(
            args.width, args.height, args.fx, args.baseline,
            depth_m, targets, seed=10 + index,
        )
        cv2.imwrite(
            os.path.join(args.output, "left_{:02d}.png".format(index)), left
        )
        cv2.imwrite(
            os.path.join(args.output, "right_{:02d}.png".format(index)), right
        )
        print("scene {:02d}: Z={:.2f} m, target={}".format(
            index, depth_m,
            ", ".join(target["shape"] for target in targets),
        ))

    print("\nSelesai. Jalankan:")
    print("  python3 tracking_app.py --calib {}/calib.npz \\".format(
        args.output))
    print("      --replay {} --loop --servo mock --pointer mock".format(
        args.output))


if __name__ == "__main__":
    main()
