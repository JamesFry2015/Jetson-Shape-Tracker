#!/usr/bin/env python3
"""Uji akses simultan dua kamera IMX219 (sensor-id 0 dan 1)."""

from __future__ import print_function

import argparse
import os
import sys
import time

import cv2
import numpy as np

from camera_utils import (
    CameraError,
    DEFAULT_FLIP_METHOD,
    FPS,
    HEIGHT,
    WIDTH,
    open_stereo,
)


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def describe_frame(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    b, g, r = [float(frame[:, :, i].mean()) for i in range(3)]
    return {
        "shape": frame.shape,
        "mean_bgr": (b, g, r),
        "gray_mean": float(gray.mean()),
        "gray_std": float(gray.std()),
        "min": int(frame.min()),
        "max": int(frame.max()),
    }


def measure_fps(left, right, frames=100):
    left_times = []
    right_times = []
    left_frame = None
    right_frame = None

    for _ in range(frames):
        left_frame = left.read_frame()
        left_times.append(time.monotonic())
        right_frame = right.read_frame()
        right_times.append(time.monotonic())

    left_fps = (frames - 1) / (left_times[-1] - left_times[0])
    right_fps = (frames - 1) / (right_times[-1] - right_times[0])
    return left_fps, right_fps, left_frame, right_frame


def print_stats(label, stats, path):
    h, w = stats["shape"][:2]
    b, g, r = stats["mean_bgr"]
    print("[OK] {}".format(label))
    print("     Resolusi       : {}x{} (BGR, uint8)".format(w, h))
    print("     Rata-rata BGR  : {:.1f}, {:.1f}, {:.1f}".format(b, g, r))
    print("     Gray mean/std  : {:.1f} / {:.1f}".format(
        stats["gray_mean"], stats["gray_std"]
    ))
    print("     Range piksel   : {} .. {}".format(stats["min"], stats["max"]))
    print("     Snapshot       : {}".format(path))

    if stats["gray_mean"] < 3.0 or stats["gray_std"] < 1.0:
        print("     [WARN] Frame sangat gelap/flat. Cek lens cap, cahaya, "
              "atau orientasi kabel CSI.")


def main():
    parser = argparse.ArgumentParser(
        description="Verifikasi kedua kamera IMX219 pada Jetson Nano."
    )
    parser.add_argument("--width", type=int, default=WIDTH)
    parser.add_argument("--height", type=int, default=HEIGHT)
    parser.add_argument("--fps", type=int, default=FPS)
    parser.add_argument(
        "--flip-method",
        type=int,
        choices=list(range(8)),
        default=DEFAULT_FLIP_METHOD,
        help=(
            "Rotasi/mirror nvvidconv (default %(default)s karena modul kamera "
            "terpasang 180 derajat; 0=tanpa flip)."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=BASE_DIR,
        help="Folder penyimpanan snapshot uji (default: folder skrip).",
    )
    args = parser.parse_args()

    if args.width <= 0 or args.height <= 0 or args.fps <= 0:
        print("[ERROR] width, height, dan fps harus > 0.", file=sys.stderr)
        return 2

    output_dir = os.path.abspath(args.output_dir)
    try:
        os.makedirs(output_dir)
    except OSError:
        if not os.path.isdir(output_dir):
            print("[ERROR] Tidak bisa membuat folder: {}".format(output_dir),
                  file=sys.stderr)
            return 2

    print("=" * 64)
    print("UJI DUAL CSI CAMERA - JETSON NANO")
    print("=" * 64)
    print("Konfigurasi : sensor-id=0 -> LEFT, sensor-id=1 -> RIGHT")
    print("Pipeline    : NV12 {}x{} @ {} fps -> BGRx -> BGR".format(
        args.width, args.height, args.fps
    ))
    print("Flip method : {}".format(args.flip_method))

    for index in (0, 1):
        path = "/sys/class/video4linux/video{}/name".format(index)
        try:
            with open(path, "r") as handle:
                print("video{}      : {}".format(index, handle.read().strip()))
        except IOError:
            print("video{}      : (tidak ada info sysfs)".format(index))

    print("-" * 64)

    left = None
    right = None
    try:
        print("Membuka kedua kamera secara bersamaan...")
        left, right = open_stereo(
            width=args.width,
            height=args.height,
            fps=args.fps,
            warmup_frames=10,
            flip_method=args.flip_method,
        )

        # Ukur laju frame aktual sekaligus ambil pasangan untuk snapshot.
        left_fps, right_fps, left_frame, right_frame = measure_fps(
            left, right, frames=100
        )

        if left_frame.shape != right_frame.shape:
            print("[ERROR] Ukuran frame kiri dan kanan berbeda: {} vs {}"
                  .format(left_frame.shape, right_frame.shape), file=sys.stderr)
            return 1

        left_path = os.path.join(output_dir, "camera_test_left.png")
        right_path = os.path.join(output_dir, "camera_test_right.png")

        if not cv2.imwrite(left_path, left_frame):
            raise RuntimeError("gagal menulis {}".format(left_path))
        if not cv2.imwrite(right_path, right_frame):
            raise RuntimeError("gagal menulis {}".format(right_path))

        left_stats = describe_frame(left_frame)
        right_stats = describe_frame(right_frame)
        print_stats("Kamera kiri  (sensor-id=0)", left_stats, left_path)
        print_stats("Kamera kanan (sensor-id=1)", right_stats, right_path)
        print("FPS terukur (100 frame): {:.1f} kiri / {:.1f} kanan".format(
            left_fps, right_fps
        ))
        if not (25.0 <= left_fps <= 35.0 and 25.0 <= right_fps <= 35.0):
            print("[WARN] FPS di luar rentang 25-35. Target pipeline 30 fps; "
                  "cek beban CPU/thermal throttling.")

        difference = float(
            cv2.absdiff(left_frame, right_frame).astype(np.float32).mean()
        )
        print("Rata-rata |kiri-kanan| : {:.2f}".format(difference))
        if difference < 0.01:
            print("[WARN] Kedua frame hampir identik. Pastikan ini bukan "
                  "stream kamera yang sama.")
        else:
            print("[OK] Kedua stream berbeda dan keduanya menghasilkan frame.")

        print("-" * 64)
        print("[SUKSES] sensor-id=0 dan sensor-id=1 dapat dibuka bersamaan.")
        print("Catatan: bila posisi fisik kiri/kanan tertukar, tukar kabel CSI "
              "atau sesuaikan pemetaan sensor sebelum mengambil dataset.")
        return 0

    except CameraError as exc:
        print("[ERROR] {}".format(exc), file=sys.stderr)
        return 1
    except (RuntimeError, cv2.error) as exc:
        print("[ERROR] {}".format(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] Dibatalkan oleh pengguna.", file=sys.stderr)
        return 130
    finally:
        if left is not None:
            left.release()
        if right is not None:
            right.release()


if __name__ == "__main__":
    sys.exit(main())
