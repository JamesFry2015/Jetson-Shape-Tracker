#!/usr/bin/env python3
"""Kalibrasi stereo dual IMX219 dan pembuatan peta rektifikasi.

Konfigurasi papan:
  - 8 x 10 kotak pada kertas A4
  - 7 x 9 inner corners
  - ukuran kotak 20 mm (0,020 m)
"""

from __future__ import print_function

import argparse
import glob
import os
import re
import sys

import cv2
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PATTERN = (7, 9)
SQUARE_SIZE = 0.020
MIN_VIEWS_DEFAULT = 8


def natural_sort_key(path):
    name = os.path.basename(path).lower()
    return [int(part) if part.isdigit() else part
            for part in re.split(r"(\d+)", name)]


def make_object_points(pattern, square_size):
    columns, rows = pattern
    points = np.zeros((columns * rows, 3), dtype=np.float32)
    points[:, :2] = np.mgrid[0:columns, 0:rows].T.reshape(-1, 2)
    points *= float(square_size)
    return points


def detect_chessboard(gray, pattern, refine_criteria):
    flags = (
        cv2.CALIB_CB_ADAPTIVE_THRESH
        | cv2.CALIB_CB_NORMALIZE_IMAGE
        | cv2.CALIB_CB_FILTER_QUADS
    )
    found, corners = cv2.findChessboardCorners(gray, pattern, flags=flags)
    if not found:
        return None

    corners = cv2.cornerSubPix(
        gray, corners, (11, 11), (-1, -1), refine_criteria
    )
    if corners is None or len(corners) != pattern[0] * pattern[1]:
        return None
    return corners.astype(np.float32)


def align_right_ordering(corners_left, corners_right):
    """Samakan orientasi urutan corner kanan terhadap kiri.

    Untuk papan yang tampak simetris, findChessboardCorners kadang memulai
    urutan dari sudut 180 derajat berbeda pada kamera kanan. Hal itu membuat
    pasangan corner tidak berkorespondensi dan merusak stereoCalibrate.
    Pilih urutan yang paling cocok secara vertikal (epipolar mendatar).
    """
    left = corners_left.reshape(-1, 2)
    right = corners_right.reshape(-1, 2)
    straight_cost = float(np.mean(np.abs(left[:, 1] - right[:, 1])))
    reversed_corners = np.ascontiguousarray(
        right[::-1], dtype=np.float32
    )
    reversed_cost = float(
        np.mean(np.abs(left[:, 1] - reversed_corners[:, 1]))
    )

    if reversed_cost < straight_cost:
        return reversed_corners, True
    return right, False


def discover_pairs(pairs_dir):
    left_paths = sorted(
        glob.glob(os.path.join(pairs_dir, "left_*.png")),
        key=natural_sort_key,
    )
    pairs = []
    missing = []

    for left_path in left_paths:
        left_name = os.path.basename(left_path)
        suffix = left_name[len("left_"):]
        right_path = os.path.join(pairs_dir, "right_" + suffix)
        if os.path.isfile(right_path):
            pairs.append((left_path, right_path))
        else:
            missing.append(right_path)

    return pairs, missing


def load_views(pairs, pattern, refine_criteria):
    objp = make_object_points(pattern, SQUARE_SIZE)
    object_points = []
    image_points_left = []
    image_points_right = []
    coverage = []
    rejected = []
    image_size = None

    total = len(pairs)
    for index, (left_path, right_path) in enumerate(pairs, 1):
        label = "{:02d}/{:02d} {}".format(
            index, total, os.path.basename(left_path)
        )
        left_gray = cv2.imread(left_path, cv2.IMREAD_GRAYSCALE)
        right_gray = cv2.imread(right_path, cv2.IMREAD_GRAYSCALE)

        if left_gray is None or right_gray is None:
            message = "gambar tidak bisa dibaca"
            print("[{}] ... GAGAL ({})".format(label, message))
            rejected.append((label, message))
            continue

        if left_gray.shape != right_gray.shape:
            message = "ukuran kiri {} != kanan {}".format(
                left_gray.shape[::-1], right_gray.shape[::-1]
            )
            print("[{}] ... GAGAL ({})".format(label, message))
            rejected.append((label, message))
            continue

        current_size = (left_gray.shape[1], left_gray.shape[0])
        if image_size is None:
            image_size = current_size
        elif current_size != image_size:
            message = "resolusi {} != dataset {}".format(
                current_size, image_size
            )
            print("[{}] ... GAGAL ({})".format(label, message))
            rejected.append((label, message))
            continue

        try:
            corners_left = detect_chessboard(
                left_gray, pattern, refine_criteria
            )
            corners_right = detect_chessboard(
                right_gray, pattern, refine_criteria
            )
        except cv2.error as exc:
            message = "cornerSubPix gagal: {}".format(exc)
            print("[{}] ... GAGAL ({})".format(label, message))
            rejected.append((label, message))
            continue

        if corners_left is None and corners_right is None:
            message = "pola tidak ditemukan di kedua kamera"
        elif corners_left is None:
            message = "pola tidak ditemukan di kamera kiri"
        elif corners_right is None:
            message = "pola tidak ditemukan di kamera kanan"
        else:
            message = None

        if message is not None:
            print("[{}] ... GAGAL ({})".format(label, message))
            rejected.append((label, message))
            continue

        corners_right, order_reversed = align_right_ordering(
            corners_left, corners_right
        )

        corners_left_2d = corners_left.reshape(-1, 2)
        object_points.append(objp.copy())
        image_points_left.append(
            corners_left_2d.astype(np.float32)
        )
        image_points_right.append(
            corners_right.reshape(-1, 2).astype(np.float32)
        )
        coverage.append((
            float(corners_left_2d[:, 0].min()),
            float(corners_left_2d[:, 1].min()),
            float(corners_left_2d[:, 0].max()),
            float(corners_left_2d[:, 1].max()),
        ))
        if order_reversed:
            print("[{}] ... OK (urutan corner kanan diselaraskan 180 deg)"
                  .format(label))
        else:
            print("[{}] ... OK".format(label))

    return (
        object_points,
        image_points_left,
        image_points_right,
        image_size,
        coverage,
        rejected,
    )


def analyze_coverage(coverage, image_size):
    """Periksa sebaran papan pada seluruh bidang gambar.

    Distorsi lensa hanya bisa diestimasi dengan baik jika papan pernah muncul
    di tepi/sudut gambar dan pada beberapa jarak berbeda. Papan yang selalu di
    tengah membuat koefisien distorsi tidak terkendali (overfit), sehingga
    rektifikasi bisa rusak meskipun RMS terlihat kecil.
    """
    width, height = image_size
    x_min = min(item[0] for item in coverage)
    y_min = min(item[1] for item in coverage)
    x_max = max(item[2] for item in coverage)
    y_max = max(item[3] for item in coverage)

    span_x = (x_max - x_min) / float(width)
    span_y = (y_max - y_min) / float(height)

    scales = [
        ((item[2] - item[0]) * (item[3] - item[1])) ** 0.5
        for item in coverage
    ]
    mean_scale = sum(scales) / float(len(scales))
    variance = sum((value - mean_scale) ** 2 for value in scales)
    scale_cv = (variance / len(scales)) ** 0.5 / mean_scale

    warnings = []
    if x_min > 0.10 * width:
        warnings.append(
            "papan tidak pernah mencapai tepi kiri (x minimum {:.0f} px)"
            .format(x_min)
        )
    if (width - x_max) > 0.10 * width:
        warnings.append(
            "papan tidak pernah mencapai tepi kanan (x maksimum {:.0f} px)"
            .format(x_max)
        )
    if y_min > 0.10 * height:
        warnings.append(
            "papan tidak pernah mencapai tepi atas (y minimum {:.0f} px)"
            .format(y_min)
        )
    if (height - y_max) > 0.10 * height:
        warnings.append(
            "papan tidak pernah mencapai tepi bawah (y maksimum {:.0f} px)"
            .format(y_max)
        )
    if span_x < 0.60:
        warnings.append(
            "jelajah horizontal papan hanya {:.0f}% lebar gambar"
            .format(span_x * 100.0)
        )
    if span_y < 0.60:
        warnings.append(
            "jelajah vertikal papan hanya {:.0f}% tinggi gambar"
            .format(span_y * 100.0)
        )
    if scale_cv < 0.15:
        warnings.append(
            "ukuran papan hampir konstan (variasi {:.0f}%); jarak papan saat "
            "pengambilan terlalu seragam".format(scale_cv * 100.0)
        )

    report = {
        "x_min": x_min,
        "x_max": x_max,
        "y_min": y_min,
        "y_max": y_max,
        "span_x": span_x,
        "span_y": span_y,
        "scale_cv": scale_cv,
        "warnings": warnings,
    }
    return report


def validate_calibration(K1, D1, K2, D2, P1, P2, roi1, roi2, image_size):
    """Deteksi kalibrasi yang secara matematis valid tetapi tidak layak pakai."""
    errors = []
    warnings = []

    fx1 = float(P1[0, 0])
    fx2 = float(P2[0, 0])
    if fx1 <= 0.0 or fx2 <= 0.0:
        errors.append(
            "focal length hasil rektifikasi tidak valid "
            "(P1 fx={:.1f}, P2 fx={:.1f})".format(fx1, fx2)
        )

    width, height = image_size
    image_area = float(width * height)
    for name, roi in (("kiri", roi1), ("kanan", roi2)):
        roi_width = int(roi[2])
        roi_height = int(roi[3])
        if roi_width <= 0 or roi_height <= 0:
            errors.append(
                "ROI rektifikasi {} kosong; tidak ada area gambar yang valid"
                .format(name)
            )
            continue
        ratio = (roi_width * roi_height) / image_area
        if ratio < 0.10:
            errors.append(
                "ROI rektifikasi {} hanya {:.1f}% dari luas gambar"
                .format(name, ratio * 100.0)
            )
        elif ratio < 0.30:
            warnings.append(
                "ROI rektifikasi {} hanya {:.1f}% dari luas gambar"
                .format(name, ratio * 100.0)
            )

    coefficients = []
    for name, dist in (("kiri", D1), ("kanan", D2)):
        flat = np.asarray(dist, dtype=np.float64).ravel()
        if flat.size >= 5:
            k1, k2, p1, p2, k3 = flat[:5]
        elif flat.size == 4:
            k1, k2, p1, p2 = flat[:4]
            k3 = 0.0
        else:
            k1 = k2 = p1 = p2 = k3 = 0.0
        coefficients.append((name, k1, k2, p1, p2, k3))

    for name, k1, k2, p1, p2, k3 in coefficients:
        if max(abs(k1), abs(k2)) > 2.0 or abs(k3) > 5.0:
            errors.append(
                "koefisien distorsi {} ekstrem "
                "(k1={:.2f}, k2={:.2f}, k3={:.2f})".format(
                    name, k1, k2, k3
                )
            )
        elif max(abs(k1), abs(k2)) > 1.0 or abs(k3) > 2.0:
            warnings.append(
                "koefisien distorsi {} besar "
                "(k1={:.2f}, k2={:.2f}, k3={:.2f})".format(
                    name, k1, k2, k3
                )
            )
        if max(abs(p1), abs(p2)) > 0.2:
            errors.append(
                "distorsi tangensial {} tidak wajar (p1={:.3f}, p2={:.3f})"
                .format(name, p1, p2)
            )

    return errors, warnings


def calibrate_single(object_points, image_points, image_size, criteria):
    rms, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points,
        image_points,
        image_size,
        None,
        None,
        criteria=criteria,
    )
    return rms, camera_matrix, dist_coeffs, rvecs, tvecs


def save_calibration(path, values):
    output_dir = os.path.dirname(path)
    temporary = os.path.join(
        output_dir,
        "." + os.path.basename(path) + ".tmp.npz",
    )
    try:
        np.savez(temporary, **values)
        os.replace(temporary, path)
    except Exception:
        if os.path.exists(temporary):
            try:
                os.remove(temporary)
            except OSError:
                pass
        raise


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Kalibrasi individu + stereo dari pasangan gambar "
            "checkerboard 7x9 (kotak 20 mm)."
        )
    )
    parser.add_argument(
        "--pairs-dir",
        default=os.path.join(BASE_DIR, "pairs"),
        help="Folder berisi left_XX.png dan right_XX.png (default: %(default)s).",
    )
    parser.add_argument(
        "--output",
        default=os.path.join(BASE_DIR, "stereo_calibration.npz"),
        help="File NPZ hasil kalibrasi (default: %(default)s).",
    )
    parser.add_argument(
        "--min-views",
        type=int,
        default=MIN_VIEWS_DEFAULT,
        help="Jumlah minimum pasangan valid (default: %(default)s).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Tetap simpan hasil walau pemeriksaan kualitas menemukan masalah "
            "serius (rektifikasi tidak valid)."
        ),
    )
    args = parser.parse_args()

    if args.min_views < 3:
        print("[ERROR] --min-views minimal 3.", file=sys.stderr)
        return 2

    pairs_dir = os.path.abspath(args.pairs_dir)
    output_path = os.path.abspath(args.output)
    if not os.path.isdir(pairs_dir):
        print("[ERROR] Folder pairs tidak ditemukan: {}".format(pairs_dir),
              file=sys.stderr)
        return 1

    output_dir = os.path.dirname(output_path)
    try:
        os.makedirs(output_dir)
    except OSError:
        if not os.path.isdir(output_dir):
            print("[ERROR] Tidak bisa membuat folder output: {}".format(
                output_dir
            ), file=sys.stderr)
            return 2

    pairs, missing = discover_pairs(pairs_dir)
    if missing:
        print("[WARN] Pasangan kanan tidak ditemukan untuk {} file:".format(
            len(missing)
        ), file=sys.stderr)
        for path in missing[:5]:
            print("       {}".format(os.path.basename(path)), file=sys.stderr)
        if len(missing) > 5:
            print("       ... dan {} file lain".format(len(missing) - 5),
                  file=sys.stderr)

    if not pairs:
        print("[ERROR] Tidak ada pasangan left_*.png + right_*.png di {}"
              .format(pairs_dir), file=sys.stderr)
        return 1

    print("=" * 64)
    print("KALIBRASI STEREO - CHECKERBOARD")
    print("=" * 64)
    print("Folder data      : {}".format(pairs_dir))
    print("Pola inner corner: {} kolom x {} baris".format(*PATTERN))
    print("Ukuran kotak     : {:.3f} m".format(SQUARE_SIZE))
    print("Jumlah pasangan  : {}".format(len(pairs)))
    print("-" * 64)

    refine_criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        30,
        0.001,
    )

    try:
        (
            object_points,
            image_points_left,
            image_points_right,
            image_size,
            coverage,
            rejected,
        ) = load_views(pairs, PATTERN, refine_criteria)
    except cv2.error as exc:
        print("[ERROR] OpenCV gagal saat membaca gambar: {}".format(exc),
              file=sys.stderr)
        return 1

    print("-" * 64)
    print("Pasangan valid   : {}".format(len(object_points)))
    print("Pasangan ditolak : {}".format(len(rejected)))

    coverage_report = analyze_coverage(coverage, image_size)
    print("Sebaran papan    : x {:.0f}..{:.0f}, y {:.0f}..{:.0f} "
          "(jelajah {:.0f}% x {:.0f}%)".format(
              coverage_report["x_min"], coverage_report["x_max"],
              coverage_report["y_min"], coverage_report["y_max"],
              coverage_report["span_x"] * 100.0,
              coverage_report["span_y"] * 100.0,
          ))
    print("Variasi jarak    : {:.0f}% (semakin besar semakin baik)".format(
        coverage_report["scale_cv"] * 100.0
    ))
    if coverage_report["warnings"]:
        print("[WARN] Sebaran dataset kurang baik:")
        for warning in coverage_report["warnings"]:
            print("       - {}".format(warning))
        print("       Kalibrasi tetap dicoba, tetapi distorsi lensa bisa "
              "tidak akurat.")

    if len(object_points) < args.min_views:
        print("[ERROR] Hanya {} pasangan valid; minimum {} diperlukan."
              .format(len(object_points), args.min_views), file=sys.stderr)
        print("Perbaiki pencahayaan/posisi papan, lalu ulangi pengambilan.",
              file=sys.stderr)
        return 1

    print("\nMenjalankan kalibrasi kamera kiri...")
    try:
        left_rms, K1, D1, _, _ = calibrate_single(
            object_points,
            image_points_left,
            image_size,
            refine_criteria,
        )
        print("Menjalankan kalibrasi kamera kanan...")
        right_rms, K2, D2, _, _ = calibrate_single(
            object_points,
            image_points_right,
            image_size,
            refine_criteria,
        )
    except cv2.error as exc:
        print("[ERROR] cv2.calibrateCamera gagal: {}".format(exc),
              file=sys.stderr)
        return 1

    print("Menjalankan kalibrasi stereo (CALIB_FIX_INTRINSIC)...")
    stereo_criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-6,
    )
    try:
        (
            stereo_rms,
            K1,
            D1,
            K2,
            D2,
            R,
            T,
            E,
            F,
        ) = cv2.stereoCalibrate(
            object_points,
            image_points_left,
            image_points_right,
            K1,
            D1,
            K2,
            D2,
            image_size,
            flags=cv2.CALIB_FIX_INTRINSIC,
            criteria=stereo_criteria,
        )
    except cv2.error as exc:
        print("[ERROR] cv2.stereoCalibrate gagal: {}".format(exc),
              file=sys.stderr)
        return 1

    baseline = float(np.linalg.norm(T))

    print("Membuat rektifikasi dan peta undistort (alpha=0)...")
    try:
        (
            R1,
            R2,
            P1,
            P2,
            Q,
            roi1,
            roi2,
        ) = cv2.stereoRectify(
            K1,
            D1,
            K2,
            D2,
            image_size,
            R,
            T,
            flags=cv2.CALIB_ZERO_DISPARITY,
            alpha=0.0,
            newImageSize=image_size,
        )
        mapLx, mapLy = cv2.initUndistortRectifyMap(
            K1, D1, R1, P1, image_size, cv2.CV_32FC1
        )
        mapRx, mapRy = cv2.initUndistortRectifyMap(
            K2, D2, R2, P2, image_size, cv2.CV_32FC1
        )
    except cv2.error as exc:
        print("[ERROR] Rektifikasi/peta undistort gagal: {}".format(exc),
              file=sys.stderr)
        return 1

    errors, warnings = validate_calibration(
        K1, D1, K2, D2, P1, P2, roi1, roi2, image_size
    )
    if warnings:
        print("[WARN] Kualitas kalibrasi:")
        for warning in warnings:
            print("       - {}".format(warning))
    if errors:
        print("[ERROR] Kalibrasi tidak layak dipakai:")
        for error in errors:
            print("       - {}".format(error))
        print("       Penyebab paling umum: papan checkerboard selalu berada "
              "di tengah dan pada jarak yang sama.")
        print("       Ambil ulang dataset dengan papan mencapai tepi/sudut "
              "gambar dan jarak bervariasi (0,3-1,5 m).")
        if not args.force:
            print("       Hasil TIDAK disimpan. Gunakan --force untuk tetap "
                  "menyimpan.")
            return 1
        print("[WARN] --force aktif: hasil tetap disimpan meski tidak valid.")

    values = {
        "K1": K1,
        "D1": D1,
        "K2": K2,
        "D2": D2,
        "R": R,
        "T": T,
        "R1": R1,
        "R2": R2,
        "P1": P1,
        "P2": P2,
        "Q": Q,
        "mapLx": mapLx,
        "mapLy": mapLy,
        "mapRx": mapRx,
        "mapRy": mapRy,
        "E": E,
        "F": F,
        "roi1": np.asarray(roi1, dtype=np.int32),
        "roi2": np.asarray(roi2, dtype=np.int32),
        "image_size": np.asarray(image_size, dtype=np.int32),
        "pattern": np.asarray(PATTERN, dtype=np.int32),
        "square_size": np.float64(SQUARE_SIZE),
        "left_rms": np.float64(left_rms),
        "right_rms": np.float64(right_rms),
        "stereo_rms": np.float64(stereo_rms),
        "baseline": np.float64(baseline),
        "num_views": np.int32(len(object_points)),
    }

    try:
        save_calibration(output_path, values)
    except Exception as exc:
        print("[ERROR] Gagal menyimpan {}: {}".format(output_path, exc),
              file=sys.stderr)
        return 1

    if rejected:
        print("\nPasangan yang dilewati:")
        for label, reason in rejected:
            print("  - {}: {}".format(label, reason))

    print("\n" + "=" * 64)
    print("HASIL KALIBRASI")
    print("=" * 64)
    print("Left RMS             : {:.6f} px".format(left_rms))
    print("Right RMS            : {:.6f} px".format(right_rms))
    print("Stereo RMS           : {:.6f} px".format(stereo_rms))
    print("Estimated Baseline   : {:.6f} m ({:.2f} mm)".format(
        baseline, baseline * 1000.0
    ))
    print("Resolusi             : {}x{}".format(*image_size))
    print("Jumlah view          : {}".format(len(object_points)))
    print("File kalibrasi       : {}".format(output_path))
    print("=" * 64)

    if left_rms > 1.0 or right_rms > 1.0 or stereo_rms > 1.0:
        print("[WARN] RMS > 1 px. Periksa blur, pantulan, pencahayaan, "
              "atau pasangan gambar yang tidak konsisten.")

    print("\nLangkah berikutnya:")
    print("  python3 measure_depth.py --left pairs/left_00.png "
          "--right pairs/right_00.png")

    return 0


if __name__ == "__main__":
    sys.exit(main())
