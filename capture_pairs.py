#!/usr/bin/env python3
"""Ambil pasangan gambar stereo dari dua kamera IMX219.

Skrip ini hanya menggunakan terminal (tidak memanggil cv2.imshow). Setiap kali
Enter ditekan, satu frame dari sensor-id=0 dan satu frame dari sensor-id=1
disimpan sebagai pairs/left_XX.png dan pairs/right_XX.png.
"""

from __future__ import print_function

import argparse
import glob
import os
import sys

import cv2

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
DEFAULT_COUNT = 25


def _write_png_atomic(path, image):
    """Tulis PNG lewat file sementara agar tidak meninggalkan file setengah jadi."""
    directory = os.path.dirname(path)
    basename = os.path.basename(path)
    temporary = os.path.join(directory, "." + basename + ".tmp.png")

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


def _existing_dataset(output_dir, count):
    existing = []
    for index in range(count):
        left = os.path.join(output_dir, "left_{:02d}.png".format(index))
        right = os.path.join(output_dir, "right_{:02d}.png".format(index))
        if os.path.exists(left) or os.path.exists(right):
            existing.append(os.path.basename(left))
    return existing


def main():
    parser = argparse.ArgumentParser(
        description="Ambil 25 pasangan gambar stereo dari kamera CSI Jetson."
    )
    parser.add_argument(
        "--output-dir",
        default=os.path.join(BASE_DIR, "pairs"),
        help="Folder output (default: %(default)s).",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_COUNT,
        help="Jumlah pasangan yang diambil (default: %(default)s).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Izinkan menimpa file left_XX.png/right_XX.png yang sudah ada.",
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
    args = parser.parse_args()

    if args.count <= 0:
        print("[ERROR] --count harus > 0.", file=sys.stderr)
        return 2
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

    existing = _existing_dataset(output_dir, args.count)
    if existing and not args.overwrite:
        print("[ERROR] Dataset lama ditemukan di {}:".format(output_dir),
              file=sys.stderr)
        for name in existing[:5]:
            print("        {}".format(name), file=sys.stderr)
        if len(existing) > 5:
            print("        ... dan {} file lain".format(len(existing) - 5),
                  file=sys.stderr)
        print("Gunakan --overwrite untuk menimpa, atau kosongkan folder pairs.",
              file=sys.stderr)
        return 1

    print("=" * 64)
    print("PENGAMBILAN DATASET STEREO - {} PASANGAN".format(args.count))
    print("=" * 64)
    print("Output      : {}".format(output_dir))
    print("Kiri        : sensor-id=0")
    print("Kanan       : sensor-id=1")
    print("Resolusi    : {}x{} @ {} fps".format(
        args.width, args.height, args.fps
    ))
    print("Flip method : {}".format(args.flip_method))
    print("")
    print("Tips:")
    print("  - Gunakan pencahayaan merata dan hindari bayangan keras.")
    print("  - Pastikan SELURUH papan checkerboard terlihat di kedua kamera.")
    print("  - Ubah posisi/jarak/sudut papan setiap kali mengambil pasangan.")
    print("  - Pertahankan posisi kedua kamera selama seluruh sesi.")
    print("  - Papan HARUS pernah mencapai tepi/sudut gambar; jangan selalu")
    print("    di tengah. Variasikan jarak sekitar 0,3-1,5 m.")
    print("")
    print("Tekan Enter untuk mengambil pasangan; ketik q lalu Enter untuk keluar.")
    print("-" * 64)

    left = None
    right = None
    captured = 0

    try:
        left, right = open_stereo(
            width=args.width,
            height=args.height,
            fps=args.fps,
            warmup_frames=10,
            flip_method=args.flip_method,
        )
        print("[OK] Kedua kamera siap.\n")

        for index in range(args.count):
            prompt = "[{:02d}/{}] {} | Enter = ambil, q = keluar > ".format(
                index + 1, args.count, suggestion(index)
            )
            try:
                answer = input(prompt)
            except EOFError:
                print("\n[INFO] Input terminal berakhir; pengambilan dihentikan.")
                break

            if answer.strip().lower() in ("q", "quit", "exit"):
                print("[INFO] Pengambilan dihentikan oleh pengguna.")
                break

            # Buang satu frame dari masing-masing kamera agar frame yang
            # disimpan relatif baru setelah pengguna menekan Enter.
            left.read_frame()
            right.read_frame()
            left_image = left.read_frame()
            right_image = right.read_frame()

            if left_image.shape != right_image.shape:
                raise RuntimeError(
                    "Ukuran frame kiri {} berbeda dari kanan {}"
                    .format(left_image.shape, right_image.shape)
                )

            left_name = "left_{:02d}.png".format(index)
            right_name = "right_{:02d}.png".format(index)
            left_path = os.path.join(output_dir, left_name)
            right_path = os.path.join(output_dir, right_name)

            _write_png_atomic(left_path, left_image)
            try:
                _write_png_atomic(right_path, right_image)
            except Exception:
                try:
                    os.remove(left_path)
                except OSError:
                    pass
                raise

            captured += 1
            print("     [OK] pairs/{}, pairs/{}".format(left_name, right_name))

    except CameraError as exc:
        print("\n[ERROR] {}".format(exc), file=sys.stderr)
        return 1
    except (RuntimeError, IOError, OSError, cv2.error) as exc:
        print("\n[ERROR] {}".format(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] Dibatalkan dengan Ctrl+C.")
        return 130
    finally:
        if left is not None:
            left.release()
        if right is not None:
            right.release()

    print("-" * 64)
    print("Selesai: {} dari {} pasangan tersimpan.".format(
        captured, args.count
    ))
    if captured == args.count:
        print("Langkah berikutnya:")
        print("  cd {}".format(BASE_DIR))
        print("  python3 calibrate_stereo.py")
    elif captured == 0:
        print("[WARN] Belum ada pasangan yang tersimpan.", file=sys.stderr)
        return 1
    else:
        print("[WARN] Dataset belum lengkap ({} pasangan).".format(captured),
              file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
