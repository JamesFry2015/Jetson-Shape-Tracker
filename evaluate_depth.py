#!/usr/bin/env python3
"""Evaluasi akurasi depth stereo terhadap jarak meteran.

Manifest CSV minimal memiliki kolom:
  left,right,truth_m
Opsional:
  roi_x,roi_y,roi_size

Contoh:
  python3 evaluate_depth.py --manifest tests/depth_manifest.csv
"""

from __future__ import print_function

import argparse
import csv
import os
import sys

import cv2

import config
from depth_engine import DepthEngine


def _resolve(path, base_dir):
    if os.path.isabs(path):
        return path
    candidate = os.path.join(base_dir, path)
    if os.path.exists(candidate):
        return candidate
    return os.path.abspath(path)


def _to_float(value, default=None):
    if value is None or str(value).strip() == "":
        return default
    return float(value)


def main():
    parser = argparse.ArgumentParser(
        description="Hitung error depth stereo dari manifest CSV."
    )
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--calib", default=config.CALIB_PATH)
    parser.add_argument("--scale", type=float, default=config.DEPTH_SCALE)
    parser.add_argument("--num-disparities", type=int,
                        default=config.DEPTH_NUM_DISPARITIES)
    parser.add_argument("--output", default=None,
                        help="CSV hasil (default: <manifest>_result.csv).")
    args = parser.parse_args()

    manifest_path = os.path.abspath(args.manifest)
    if not os.path.isfile(manifest_path):
        print("[ERROR] Manifest tidak ditemukan: {}".format(manifest_path),
              file=sys.stderr)
        return 2
    base_dir = os.path.dirname(manifest_path)

    engine = DepthEngine(
        args.calib, scale=args.scale,
        num_disparities=args.num_disparities
    )

    rows = []
    with open(manifest_path, "r") as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader, 2):
            left_path = _resolve(row["left"], base_dir)
            right_path = _resolve(row["right"], base_dir)
            truth = _to_float(row.get("truth_m"))
            if truth is None:
                print("[WARN] baris {} tanpa truth_m, dilewati".format(index))
                continue

            left = cv2.imread(left_path, cv2.IMREAD_COLOR)
            right = cv2.imread(right_path, cv2.IMREAD_COLOR)
            if left is None or right is None:
                print("[WARN] baris {}: gambar tidak terbaca".format(index))
                rows.append({
                    "left": left_path, "right": right_path,
                    "truth_m": truth, "Z_m": None, "error_m": None,
                    "error_pct": None, "valid_ratio": None,
                })
                continue

            engine.compute(left, right)
            roi_x = _to_float(row.get("roi_x"), engine.width / 2.0)
            roi_y = _to_float(row.get("roi_y"), engine.height / 2.0)
            roi_size = _to_float(row.get("roi_size"), 30.0)
            result = engine.depth_at_roi(roi_x, roi_y, roi_size)

            if result is None:
                print("[WARN] baris {}: depth tidak valid".format(index))
                rows.append({
                    "left": left_path, "right": right_path,
                    "truth_m": truth, "Z_m": None, "error_m": None,
                    "error_pct": None, "valid_ratio": None,
                })
                continue

            error = abs(result["Z"] - truth)
            error_pct = 100.0 * error / truth if truth > 0 else None
            rows.append({
                "left": left_path,
                "right": right_path,
                "truth_m": truth,
                "Z_m": result["Z"],
                "error_m": error,
                "error_pct": error_pct,
                "valid_ratio": result["valid_ratio"],
            })
            print(
                "{:<28} truth={:.3f} Z={:.3f} err={:.3f} m ({:.1f}%) "
                "valid={:.0f}%".format(
                    os.path.basename(left_path), truth, result["Z"],
                    error, error_pct, result["valid_ratio"] * 100.0,
                )
            )

    valid = [row for row in rows if row["Z_m"] is not None]
    print("\n" + "=" * 64)
    print("RINGKASAN DEPTH")
    print("=" * 64)
    if not valid:
        print("Tidak ada pengukuran valid.")
        return 1

    errors = [row["error_m"] for row in valid]
    pct = [row["error_pct"] for row in valid if row["error_pct"] is not None]
    print("Jumlah pengukuran : {}".format(len(valid)))
    print("MAE               : {:.4f} m".format(
        sum(errors) / len(errors)
    ))
    print("MAPE              : {:.2f}%".format(sum(pct) / len(pct)))
    print("Error maksimum    : {:.4f} m".format(max(errors)))

    groups = {}
    for row in valid:
        key = round(row["truth_m"], 3)
        groups.setdefault(key, []).append(row["error_m"])
    print("\nPer jarak aktual:")
    for truth in sorted(groups):
        values = groups[truth]
        print("  {:.3f} m : n={} MAE={:.4f} m".format(
            truth, len(values), sum(values) / len(values)
        ))

    output_path = args.output or (
        os.path.splitext(manifest_path)[0] + "_result.csv"
    )
    with open(output_path, "w") as handle:
        fields = (
            "left", "right", "truth_m", "Z_m", "error_m",
            "error_pct", "valid_ratio",
        )
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print("\nHasil disimpan: {}".format(os.path.abspath(output_path)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
