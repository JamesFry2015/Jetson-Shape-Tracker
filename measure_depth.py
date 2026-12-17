#!/usr/bin/env python3
"""Ukur jarak objek pada ROI dari sepasang gambar stereo.

Input : stereo_calibration.npz + pasangan gambar kiri/kanan.
Output: rectified_left.png, rectified_right.png, disparity.png.
"""

from __future__ import print_function

import argparse
import os
import sys

import cv2
import numpy as np


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROI_SIZE_DEFAULT = 30
MAX_DISTANCE_M = 10.0
NUM_DISPARITIES_DEFAULT = 128
REQUIRED_KEYS = (
    "K1", "D1", "K2", "D2", "R", "T", "R1", "R2",
    "P1", "P2", "Q", "mapLx", "mapLy", "mapRx", "mapRy",
)


def load_calibration(path):
    if not os.path.isfile(path):
        raise IOError("file kalibrasi tidak ditemukan: {}".format(path))

    data = np.load(path)
    try:
        missing = [key for key in REQUIRED_KEYS if key not in data.files]
        if missing:
            raise KeyError(
                "kunci berikut tidak ada di {}: {}".format(
                    path, ", ".join(missing)
                )
            )
        values = {key: data[key] for key in REQUIRED_KEYS}
        if "image_size" in data.files:
            values["image_size"] = tuple(int(v) for v in data["image_size"][:2])
        if "baseline" in data.files:
            values["baseline"] = float(data["baseline"])
        if "stereo_rms" in data.files:
            values["stereo_rms"] = float(data["stereo_rms"])
    finally:
        data.close()
    return values


def read_image(path, label):
    if not os.path.isfile(path):
        raise IOError("gambar {} tidak ditemukan: {}".format(label, path))
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    if image is None:
        raise IOError("gambar {} tidak bisa dibaca: {}".format(label, path))
    return image


def create_disparity(left_gray, right_gray, num_disparities):
    # Parameter sesuai spesifikasi praktikum; numDisparities dapat dinaikkan
    # untuk objek yang lebih dekat.
    stereo = cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=5,
        P1=8 * 5 * 5,
        P2=32 * 5 * 5,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=100,
        speckleRange=2,
    )
    raw = stereo.compute(left_gray, right_gray)
    return raw.astype(np.float32) / 16.0


def save_disparity_visualization(path, disparity):
    valid = np.isfinite(disparity) & (disparity > 0)
    visualization = np.zeros_like(disparity, dtype=np.float32)

    if np.any(valid):
        maximum = float(disparity[valid].max())
        if maximum > 0.0:
            visualization[valid] = disparity[valid] * (255.0 / maximum)
        visualization = np.clip(visualization, 0.0, 255.0)

    color = cv2.applyColorMap(
        visualization.astype(np.uint8), cv2.COLORMAP_JET
    )
    if not cv2.imwrite(path, color):
        raise IOError("gagal menulis {}".format(path))


def write_image(path, image):
    if not cv2.imwrite(path, image):
        raise IOError("gagal menulis {}".format(path))


def compute_roi_bounds(width, height, roi_size, roi_x, roi_y):
    if roi_size < 2:
        raise ValueError("--roi-size minimal 2 piksel")

    center_x = width // 2 if roi_x < 0 else roi_x
    center_y = height // 2 if roi_y < 0 else roi_y
    if not (0 <= center_x < width and 0 <= center_y < height):
        raise ValueError(
            "pusat ROI ({}, {}) di luar gambar {}x{}".format(
                center_x, center_y, width, height
            )
        )

    half = roi_size // 2
    x0 = max(0, center_x - half)
    y0 = max(0, center_y - half)
    x1 = min(width, x0 + roi_size)
    y1 = min(height, y0 + roi_size)
    x0 = max(0, x1 - roi_size)
    y0 = max(0, y1 - roi_size)

    if (x1 - x0) < 2 or (y1 - y0) < 2:
        raise ValueError("gambar terlalu kecil untuk ROI {}x{} piksel".format(
            roi_size, roi_size
        ))
    return x0, y0, x1, y1


def annotate_roi(image, bounds, label):
    x0, y0, x1, y1 = bounds
    annotated = image.copy()
    cv2.rectangle(annotated, (x0, y0), (x1, y1), (0, 255, 0), 2)
    text_y = y0 - 8 if y0 > 20 else y1 + 18
    cv2.putText(
        annotated,
        label,
        (x0, text_y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 255, 0),
        1,
        cv2.LINE_AA,
    )
    return annotated


def print_empty_roi_diagnostics(roi_disparity, roi_distances, disparity,
                                num_disparities, min_distance):
    positive = roi_disparity[roi_disparity > 0]
    print("\n[DIAGNOSA] ROI tidak menghasilkan jarak valid.")
    print("  Piksel dengan disparity > 0 : {}/{}".format(
        int(positive.size), int(roi_disparity.size)
    ))
    if positive.size:
        print("  Disparity ROI               : min {:.2f}, median {:.2f}, "
              "max {:.2f} px".format(
                  float(positive.min()),
                  float(np.median(positive)),
                  float(positive.max()),
              ))
        positive_distances = roi_distances[roi_disparity > 0]
        finite = positive_distances[np.isfinite(positive_distances)]
        if finite.size:
            print("  Jarak dari piksel tersebut  : median {:.2f} m".format(
                float(np.median(finite))
            ))

    global_max = float(disparity.max()) if disparity.size else 0.0
    clipped = global_max >= (num_disparities - 1)
    print("  Disparity maksimum gambar   : {:.2f} px (batas {} px)".format(
        global_max, num_disparities - 1
    ))
    print("  Jarak minimum yang terukur  : {:.2f} m".format(min_distance))

    if clipped:
        print("  [SEBAB] Disparity menyentuh batas pencarian. Objek lebih "
              "dekat dari jarak minimum.")
        print("          Solusi: naikkan --num-disparities (mis. 256) atau "
              "jauhkan objek.")
    elif positive.size == 0:
        print("  [SEBAB] ROI tidak bertekstur / SGBM tidak menemukan "
              "korespondensi.")
        print("          Solusi: arahkan ROI ke objek bertekstur, perbaiki "
              "pencahayaan, atau pilih ROI lain dengan --roi-x/--roi-y.")
    else:
        print("  [SEBAB] Disparity ada tetapi jarak hasilnya di luar filter "
              "0-10 m.")
        print("          Solusi: periksa kualitas kalibrasi/rektifikasi dan "
              "posisi ROI.")


def main():
    parser = argparse.ArgumentParser(
        description="Hitung disparity dan jarak median pada ROI gambar."
    )
    parser.add_argument(
        "--calib",
        default=os.path.join(BASE_DIR, "stereo_calibration.npz"),
        help="File kalibrasi NPZ (default: %(default)s).",
    )
    parser.add_argument(
        "--left",
        default=os.path.join(BASE_DIR, "pairs", "left_00.png"),
        help="Gambar kamera kiri (default: %(default)s).",
    )
    parser.add_argument(
        "--right",
        default=os.path.join(BASE_DIR, "pairs", "right_00.png"),
        help="Gambar kamera kanan (default: %(default)s).",
    )
    parser.add_argument(
        "--output-dir",
        default=BASE_DIR,
        help="Folder hasil visualisasi (default: %(default)s).",
    )
    parser.add_argument(
        "--roi-size",
        type=int,
        default=ROI_SIZE_DEFAULT,
        help="Sisi ROI dalam piksel (default: %(default)s).",
    )
    parser.add_argument(
        "--roi-x",
        type=int,
        default=-1,
        help="Pusat ROI horizontal; -1 = tengah gambar (default: %(default)s).",
    )
    parser.add_argument(
        "--roi-y",
        type=int,
        default=-1,
        help="Pusat ROI vertikal; -1 = tengah gambar (default: %(default)s).",
    )
    parser.add_argument(
        "--num-disparities",
        type=int,
        default=NUM_DISPARITIES_DEFAULT,
        help=(
            "Rentang pencarian disparity, kelipatan 16 (default: %(default)s). "
            "Gunakan 256-320 untuk objek pada 30-60 cm."
        ),
    )
    parser.add_argument(
        "--allow-clipped",
        action="store_true",
        help=(
            "Tetap tampilkan hasil walau disparity menyentuh batas pencarian. "
            "Hasil seperti ini biasanya tidak dapat dipercaya."
        ),
    )
    args = parser.parse_args()

    if args.num_disparities <= 0 or args.num_disparities % 16 != 0:
        print("[ERROR] --num-disparities harus kelipatan 16 dan > 0.",
              file=sys.stderr)
        return 2

    calib_path = os.path.abspath(args.calib)
    left_path = os.path.abspath(args.left)
    right_path = os.path.abspath(args.right)
    output_dir = os.path.abspath(args.output_dir)

    try:
        os.makedirs(output_dir)
    except OSError:
        if not os.path.isdir(output_dir):
            print("[ERROR] Tidak bisa membuat folder: {}".format(output_dir),
                  file=sys.stderr)
            return 2

    try:
        values = load_calibration(calib_path)
        left_image = read_image(left_path, "kiri")
        right_image = read_image(right_path, "kanan")

        if left_image.shape[:2] != right_image.shape[:2]:
            raise ValueError(
                "ukuran gambar kiri {} != kanan {}".format(
                    left_image.shape[:2], right_image.shape[:2]
                )
            )

        height, width = left_image.shape[:2]
        if "image_size" in values and (width, height) != values["image_size"]:
            raise ValueError(
                "resolusi gambar {}x{} != resolusi kalibrasi {}x{}. "
                "Gunakan gambar asli tanpa resize.".format(
                    width, height, values["image_size"][0],
                    values["image_size"][1]
                )
            )

        map_shape = values["mapLx"].shape[:2]
        if (height, width) != map_shape:
            raise ValueError(
                "resolusi gambar {}x{} != ukuran peta kalibrasi {}x{}"
                .format(width, height, map_shape[1], map_shape[0])
            )

        focal = float(values["P1"][0, 0])
        if focal <= 0.0:
            raise ValueError(
                "focal length pada P1 tidak valid ({:.1f}). Kalibrasi rusak; "
                "ambil ulang dataset dan kalibrasi.".format(focal)
            )
        baseline = values.get("baseline")
        if baseline is None:
            baseline = float(np.linalg.norm(values["T"]))
        min_distance = focal * baseline / float(args.num_disparities - 1)

        print("=" * 64)
        print("PENGUKURAN JARAK STEREO")
        print("=" * 64)
        print("Kalibrasi        : {}".format(calib_path))
        print("Gambar kiri      : {}".format(left_path))
        print("Gambar kanan     : {}".format(right_path))
        print("Baseline         : {:.6f} m".format(baseline))
        if "stereo_rms" in values:
            print("Stereo RMS       : {:.6f} px".format(values["stereo_rms"]))
        print("Resolusi         : {}x{}".format(width, height))
        print("Num disparities  : {}".format(args.num_disparities))
        print("Jarak min teoretis: {:.2f} m (batas disparity)".format(
            min_distance
        ))
        if args.num_disparities <= 128:
            print(
                "[WARN] Dengan numDisparities={} objek yang sebenarnya lebih "
                "dekat dari {:.2f} m dapat menghasilkan jarak PALSU "
                "(wraparound), bukan hanya gagal.".format(
                    args.num_disparities, min_distance
                )
            )

        print("\nMerektifikasi gambar...")
        rectified_left = cv2.remap(
            left_image,
            values["mapLx"],
            values["mapLy"],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        rectified_right = cv2.remap(
            right_image,
            values["mapRx"],
            values["mapRy"],
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )

        rectified_left_gray = cv2.cvtColor(
            rectified_left, cv2.COLOR_BGR2GRAY
        )
        rectified_right_gray = cv2.cvtColor(
            rectified_right, cv2.COLOR_BGR2GRAY
        )

        print("Menghitung disparity dengan StereoSGBM...")
        disparity = create_disparity(
            rectified_left_gray,
            rectified_right_gray,
            args.num_disparities,
        )

        disparity_limit = float(args.num_disparities - 1)
        valid_pixels = int(np.count_nonzero(disparity > 0))
        limit_hits = int(np.count_nonzero(disparity >= disparity_limit - 0.01))
        limit_ratio = limit_hits / float(max(1, valid_pixels))
        print("Disparity maksimum: {:.2f} px (batas {:.0f} px)".format(
            float(disparity.max()) if disparity.size else 0.0,
            disparity_limit,
        ))
        if limit_hits:
            print("[WARN] {}/{} piksel valid ({:.2f}%) menyentuh batas "
                  "disparity.".format(
                      limit_hits, valid_pixels, limit_ratio * 100.0
                  ))
            print("       Naikkan --num-disparities (mis. 320) atau jauhkan "
                  "objek.")

        print("Menghitung 3D point cloud...")
        points_3d = cv2.reprojectImageTo3D(disparity, values["Q"])

        bounds = compute_roi_bounds(
            width, height, args.roi_size, args.roi_x, args.roi_y
        )
        x0, y0, x1, y1 = bounds

        rectified_left_path = os.path.join(
            output_dir, "rectified_left.png"
        )
        rectified_right_path = os.path.join(
            output_dir, "rectified_right.png"
        )
        disparity_path = os.path.join(output_dir, "disparity.png")

        write_image(
            rectified_left_path,
            annotate_roi(
                rectified_left,
                bounds,
                "ROI {}x{}".format(x1 - x0, y1 - y0),
            ),
        )
        write_image(rectified_right_path, rectified_right)
        save_disparity_visualization(disparity_path, disparity)

        roi_disparity = disparity[y0:y1, x0:x1]
        roi_points = points_3d[y0:y1, x0:x1]
        distances = np.linalg.norm(roi_points, axis=2)

        valid = (
            np.isfinite(distances)
            & np.isfinite(roi_disparity)
            & np.isfinite(roi_points[:, :, 2])
            & (roi_disparity > 0.0)
            & (distances > 0.0)
            & (distances <= MAX_DISTANCE_M)
            & (roi_points[:, :, 2] > 0.0)
        )

        valid_count = int(np.count_nonzero(valid))
        total_count = int(valid.size)
        print("\nROI              : x={}..{}, y={}..{} ({}x{})".format(
            x0, x1, y0, y1, x1 - x0, y1 - y0
        ))
        print("Piksel valid     : {}/{}".format(valid_count, total_count))

        print("\nVisualisasi:")
        print("  {}".format(rectified_left_path))
        print("  {}".format(rectified_right_path))
        print("  {}".format(disparity_path))

        if limit_ratio > 0.02 and not args.allow_clipped:
            print("\n[ERROR] {:.1f}% piksel valid menyentuh batas disparity. "
                  "Hasil tidak dapat dipercaya karena dapat terjadi "
                  "wraparound.".format(limit_ratio * 100.0))
            print("        Ulangi dengan --num-disparities 320 (atau lebih), "
                  "atau jauhkan objek.")
            return 1

        if valid_count == 0:
            print_empty_roi_diagnostics(
                roi_disparity,
                distances,
                disparity,
                args.num_disparities,
                min_distance,
            )
            return 1

        roi_distances = distances[valid]
        roi_disparities = roi_disparity[valid]
        roi_depth = roi_points[:, :, 2][valid]
        roi_median_disparity = float(np.median(roi_disparities))

        if roi_median_disparity >= 0.85 * disparity_limit:
            print("\n[ERROR] Median disparity ROI {:.1f} px mendekati batas "
                  "pencarian {:.0f} px.".format(
                      roi_median_disparity, disparity_limit
                  ))
            print("        Objek terlalu dekat untuk --num-disparities {}; "
                  "hasil tidak dapat dipercaya.".format(
                      args.num_disparities
                  ))
            print("        Ulangi dengan --num-disparities 320.")
            if not args.allow_clipped:
                return 1

        median_distance = float(np.median(roi_distances))
        print("\n" + "=" * 64)
        print("HASIL PENGUKURAN")
        print("=" * 64)
        print("Median disparity : {:.3f} px".format(roi_median_disparity))
        print("Median distance  : {:.3f} m".format(median_distance))
        print("Median depth (Z) : {:.3f} m".format(
            float(np.median(roi_depth))
        ))
        print("Rata-rata jarak  : {:.3f} m".format(
            float(np.mean(roi_distances))
        ))
        print("Min / max jarak  : {:.3f} / {:.3f} m".format(
            float(np.min(roi_distances)), float(np.max(roi_distances))
        ))
        print("=" * 64)

        if valid_count < 10:
            print("[WARN] Hanya {} piksel valid di ROI; hasil kurang stabil."
                  .format(valid_count))

        return 0

    except (IOError, OSError, KeyError, ValueError) as exc:
        print("[ERROR] {}".format(exc), file=sys.stderr)
        return 1
    except cv2.error as exc:
        print("[ERROR] OpenCV: {}".format(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] Dibatalkan dengan Ctrl+C.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
