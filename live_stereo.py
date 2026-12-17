#!/usr/bin/env python3
"""Live preview stereo dua kamera IMX219 dengan penyimpanan pasangan.

Jendela menampilkan kamera kiri dan kanan secara berdampingan. Tekan:
  s      simpan pasangan resolusi penuh berikutnya
  q/ESC  keluar

Pasangan disimpan sebagai pairs/left_XX.png dan pairs/right_XX.png. Nomor
berikutnya dipilih otomatis agar tidak menimpa dataset yang sudah ada.
"""

from __future__ import print_function

import argparse
import glob
import os
import re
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
from capture_plan import suggestion


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WINDOW_NAME = "Stereo Live - Jetson Nano"
FOOTER_HEIGHT = 62
SAVE_DEBOUNCE_SECONDS = 0.6


def write_png_atomic(path, image):
    directory = os.path.dirname(path)
    temporary = os.path.join(
        directory, "." + os.path.basename(path) + ".tmp.png"
    )
    try:
        ok = cv2.imwrite(
            temporary, image, [cv2.IMWRITE_PNG_COMPRESSION, 3]
        )
        if not ok:
            raise IOError("cv2.imwrite mengembalikan False")
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            try:
                os.remove(temporary)
            except OSError:
                pass
        raise


def find_next_index(output_dir):
    indices = []
    pattern = re.compile(r"^(?:left|right)_(\d+)\.png$", re.IGNORECASE)
    for path in glob.glob(os.path.join(output_dir, "*.png")):
        match = pattern.match(os.path.basename(path))
        if match:
            indices.append(int(match.group(1)))
    return max(indices) + 1 if indices else 0


def save_pair(output_dir, index, left_image, right_image):
    left_name = "left_{:02d}.png".format(index)
    right_name = "right_{:02d}.png".format(index)
    left_path = os.path.join(output_dir, left_name)
    right_path = os.path.join(output_dir, right_name)

    write_png_atomic(left_path, left_image)
    try:
        write_png_atomic(right_path, right_image)
    except Exception:
        try:
            os.remove(left_path)
        except OSError:
            pass
        raise

    return left_path, right_path


def draw_panel_label(image, text, color):
    cv2.rectangle(image, (0, 0), (image.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(
        image,
        text,
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        color,
        1,
        cv2.LINE_AA,
    )


def draw_center_marker(image):
    height, width = image.shape[:2]
    cx = width // 2
    cy = height // 2
    half = 12
    cv2.rectangle(
        image,
        (cx - half, cy - half),
        (cx + half, cy + half),
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.line(image, (cx - 4, cy), (cx + 4, cy), (0, 255, 0), 1)
    cv2.line(image, (cx, cy - 4), (cx, cy + 4), (0, 255, 0), 1)


def compose_view(left_image, right_image, window_width, fps_value,
                 next_index, status_text, status_color):
    left_height, left_width = left_image.shape[:2]
    right_height, right_width = right_image.shape[:2]
    if (left_width, left_height) != (right_width, right_height):
        raise RuntimeError(
            "Ukuran frame kiri {}x{} != kanan {}x{}".format(
                left_width, left_height, right_width, right_height
            )
        )

    left_panel_width = int(window_width) // 2
    right_panel_width = int(window_width) - left_panel_width
    panel_height = int(
        round(left_panel_width * left_height / float(left_width))
    )

    left_view = cv2.resize(
        left_image, (left_panel_width, panel_height),
        interpolation=cv2.INTER_LINEAR,
    )
    right_view = cv2.resize(
        right_image, (right_panel_width, panel_height),
        interpolation=cv2.INTER_LINEAR,
    )

    draw_panel_label(
        left_view, "LEFT  sensor-id=0", (0, 255, 0)
    )
    draw_panel_label(
        right_view, "RIGHT sensor-id=1", (0, 255, 255)
    )
    draw_center_marker(left_view)
    draw_center_marker(right_view)

    canvas = np.zeros(
        (panel_height + FOOTER_HEIGHT, window_width, 3),
        dtype=np.uint8,
    )
    canvas[:panel_height, :left_panel_width] = left_view
    canvas[:panel_height, left_panel_width:] = right_view
    cv2.line(
        canvas,
        (left_panel_width, 0),
        (left_panel_width, panel_height),
        (255, 255, 255),
        1,
    )

    footer_y = panel_height
    footer_top = panel_height + 1
    cv2.rectangle(
        canvas,
        (0, footer_top),
        (canvas.shape[1], canvas.shape[0]),
        (25, 25, 25),
        -1,
    )
    cv2.putText(
        canvas,
        "s: simpan pair  |  q/ESC: keluar  |  berikutnya: left_{:02d}.png"
        .format(next_index),
        (10, footer_y + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (230, 230, 230),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Preview FPS: {:.1f}".format(fps_value)
        if fps_value is not None else "Preview FPS: --",
        (canvas.shape[1] - 160, footer_y + 17),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "pose {:02d}: {}".format(next_index, suggestion(next_index)),
        (10, footer_y + 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        (120, 220, 255),
        1,
        cv2.LINE_AA,
    )

    if status_text:
        cv2.putText(
            canvas,
            status_text,
            (10, footer_y + 53),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            status_color,
            1,
            cv2.LINE_AA,
        )

    return canvas


def main():
    parser = argparse.ArgumentParser(
        description="Live preview stereo dua kamera IMX219."
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(BASE_DIR, "pairs"),
        help="Folder penyimpanan pasangan (default: %(default)s).",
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
        "--window-width",
        type=int,
        default=1280,
        help=(
            "Lebar jendela live dalam piksel (default: %(default)s; "
            "1600 untuk tampilan lebih besar namun sedikit lebih berat)."
        ),
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Keluar otomatis setelah N detik; 0 = tanpa batas.",
    )
    args = parser.parse_args()

    if args.width <= 0 or args.height <= 0 or args.fps <= 0:
        print("[ERROR] width, height, dan fps harus > 0.", file=sys.stderr)
        return 2
    if args.window_width < 640:
        print("[ERROR] --window-width minimal 640.", file=sys.stderr)
        return 2
    if args.duration < 0.0:
        print("[ERROR] --duration tidak boleh negatif.", file=sys.stderr)
        return 2

    output_dir = os.path.abspath(args.output_dir)
    try:
        os.makedirs(output_dir)
    except OSError:
        if not os.path.isdir(output_dir):
            print("[ERROR] Tidak bisa membuat folder: {}".format(output_dir),
                  file=sys.stderr)
            return 2

    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        print("[ERROR] DISPLAY tidak tersedia. Mode live memerlukan desktop "
              "grafis; gunakan capture_pairs.py untuk mode terminal.",
              file=sys.stderr)
        return 2

    next_index = find_next_index(output_dir)
    print("=" * 64)
    print("STEREO LIVE PREVIEW")
    print("=" * 64)
    print("Output      : {}".format(output_dir))
    print("Kamera      : sensor-id=0 (kiri), sensor-id=1 (kanan)")
    print("Resolusi    : {}x{} @ {} fps".format(
        args.width, args.height, args.fps
    ))
    print("Flip method : {}".format(args.flip_method))
    print("Jendela     : {} px".format(args.window_width))
    print("Indeks pair : {:02d}".format(next_index))
    print("Pose {:02d}    : {}".format(next_index, suggestion(next_index)))
    print("Kontrol     : s = simpan pair, q/ESC = keluar")
    print("Catatan     : klik jendela live dulu agar fokus keyboard aktif")
    print("-" * 64)

    left = None
    right = None
    saved_count = 0
    last_saved_paths = None

    try:
        try:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_AUTOSIZE)
        except cv2.error as exc:
            print("[ERROR] Tidak bisa membuat jendela OpenCV: {}".format(exc),
                  file=sys.stderr)
            return 2

        left, right = open_stereo(
            width=args.width,
            height=args.height,
            fps=args.fps,
            warmup_frames=10,
            flip_method=args.flip_method,
        )

        start_time = time.monotonic()
        fps_window_start = start_time
        fps_frame_count = 0
        fps_value = None
        last_save_time = 0.0
        status_text = ""
        status_color = (230, 230, 230)
        status_until = 0.0

        while True:
            now = time.monotonic()
            if args.duration > 0.0 and (now - start_time) >= args.duration:
                print("[INFO] Batas durasi tercapai; keluar.")
                break

            left_image = left.read_frame()
            right_image = right.read_frame()

            fps_frame_count += 1
            if (now - fps_window_start) >= 0.5:
                fps_value = fps_frame_count / (now - fps_window_start)
                fps_frame_count = 0
                fps_window_start = now

            if status_text and now >= status_until:
                status_text = ""

            canvas = compose_view(
                left_image,
                right_image,
                args.window_width,
                fps_value,
                next_index,
                status_text,
                status_color,
            )

            try:
                cv2.imshow(WINDOW_NAME, canvas)
            except cv2.error as exc:
                print("[ERROR] cv2.imshow gagal: {}".format(exc),
                      file=sys.stderr)
                return 1

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break

            if key in (ord("s"), ord("S")):
                if (time.monotonic() - last_save_time) < SAVE_DEBOUNCE_SECONDS:
                    continue
                last_save_time = time.monotonic()
                try:
                    left_path, right_path = save_pair(
                        output_dir, next_index, left_image, right_image
                    )
                    saved_count += 1
                    last_saved_paths = (left_path, right_path)
                    status_text = "TERSIMPAN: {} + {}".format(
                        os.path.basename(left_path),
                        os.path.basename(right_path),
                    )
                    status_color = (0, 255, 0)
                    status_until = time.monotonic() + 2.0
                    print("[OK] Tersimpan: {}, {}".format(
                        left_path, right_path
                    ))
                    next_index += 1
                except Exception as exc:
                    status_text = "GAGAL SIMPAN: {}".format(exc)
                    status_color = (0, 0, 255)
                    status_until = time.monotonic() + 3.0
                    print("[ERROR] Gagal menyimpan pair: {}".format(exc),
                          file=sys.stderr)

        return 0

    except CameraError as exc:
        print("[ERROR] {}".format(exc), file=sys.stderr)
        return 1
    except (RuntimeError, IOError, OSError, cv2.error) as exc:
        print("[ERROR] {}".format(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] Dibatalkan dengan Ctrl+C.")
        return 130
    finally:
        if left is not None:
            left.release()
        if right is not None:
            right.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        print("-" * 64)
        print("Pasangan baru disimpan: {}".format(saved_count))
        if last_saved_paths is not None:
            print("Terakhir: {}, {}".format(*last_saved_paths))
        if saved_count > 0:
            print("Langkah berikutnya:")
            print("  python3 calibrate_stereo.py")


if __name__ == "__main__":
    sys.exit(main())
