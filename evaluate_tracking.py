#!/usr/bin/env python3
"""Evaluasi log tracking: success rate, pointing error, respons, depth.

Contoh:
  python3 evaluate_tracking.py logs/track_*.csv --radius-cm 5
"""

from __future__ import print_function

import argparse
import csv
import os
import sys


def _float(value):
    if value is None or str(value).strip() == "":
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _int(value):
    number = _float(value)
    return int(number) if number is not None else None


def load_rows(path):
    rows = []
    with open(path, "r") as handle:
        for row in csv.DictReader(handle):
            rows.append(row)
    return rows


def group_trials(rows):
    groups = {}
    for row in rows:
        trial = _int(row.get("trial"))
        if trial is None:
            trial = 0
        groups.setdefault(trial, []).append(row)
    return groups


def last_value(rows, field):
    result = None
    for row in rows:
        value = _float(row.get(field))
        if value is not None:
            result = value
    return result


def first_value(rows, field):
    for row in rows:
        value = _float(row.get(field))
        if value is not None:
            return value
    return None


def last_inside(rows):
    result = None
    for row in rows:
        value = _int(row.get("inside_target"))
        if value is not None:
            result = value
    return result


def mean(values):
    return sum(values) / float(len(values)) if values else None


def median(values):
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def main():
    parser = argparse.ArgumentParser(
        description="Evaluasi log CSV dari tracking_app.py."
    )
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--radius-cm", type=float, default=5.0,
                        help="Radius area target untuk success rate (cm).")
    parser.add_argument("--output", default=None,
                        help="Simpan tabel per-trial ke CSV.")
    args = parser.parse_args()

    per_trial = []
    all_truth = []
    stereo_errors = []
    mono_errors = []
    stereo_pairs = []
    mono_pairs = []

    for path in args.logs:
        if not os.path.isfile(path):
            print("[WARN] tidak ditemukan: {}".format(path))
            continue
        rows = load_rows(path)
        if not rows:
            continue
        print("\n" + "=" * 72)
        print("LOG: {}".format(os.path.abspath(path)))
        print("=" * 72)

        point_errors = []
        responses = []
        successes = 0
        trials_with_point = 0

        for trial, trial_rows in sorted(group_trials(rows).items()):
            target = ""
            truth = None
            for row in trial_rows:
                if row.get("target"):
                    target = row["target"]
                if truth is None:
                    truth = _float(row.get("truth_m"))

            error = last_value(trial_rows, "pointing_error_cm")
            inside = last_inside(trial_rows)
            response = first_value(trial_rows, "response_s")

            success = None
            if inside is not None:
                success = bool(inside)
            elif error is not None:
                success = error <= args.radius_cm

            if success is not None:
                trials_with_point += 1
                successes += int(success)
                if error is not None:
                    point_errors.append(error)
                if response is not None:
                    responses.append(response)

            z_stereo = last_value(trial_rows, "stereo_Z")
            z_mono = last_value(trial_rows, "mono_Z")
            if z_stereo is None:
                z_stereo = last_value(trial_rows, "Z")

            depth_error = None
            if truth is not None and z_stereo is not None:
                depth_error = z_stereo - truth
                stereo_pairs.append((truth, z_stereo))

            print(
                "trial {:>3}  target={:<14} truth={:<6} stereo_Z={:<7} "
                "mono_Z={:<7} point_err={:<7} inside={:<3} resp={}".format(
                    trial, target or "-",
                    "{:.3f}".format(truth) if truth is not None else "-",
                    "{:.3f}".format(z_stereo) if z_stereo is not None else "-",
                    "{:.3f}".format(z_mono) if z_mono is not None else "-",
                    "{:.2f}".format(error) if error is not None else "-",
                    str(inside) if inside is not None else "-",
                    "{:.2f}".format(response) if response is not None else "-",
                )
            )

            per_trial.append({
                "log": os.path.basename(path),
                "trial": trial,
                "target": target,
                "truth_m": truth,
                "stereo_Z": z_stereo,
                "mono_Z": z_mono,
                "depth_error_m": depth_error,
                "pointing_error_cm": error,
                "inside_target": inside,
                "success": success,
                "response_s": response,
            })

        print("-" * 72)
        if trials_with_point:
            print("Success rate     : {}/{} ({:.1f}%)".format(
                successes, trials_with_point,
                100.0 * successes / trials_with_point
            ))
            print("Pointing error   : mean {:.2f} cm, median {:.2f} cm".format(
                mean(point_errors) if point_errors else float("nan"),
                median(point_errors) if point_errors else float("nan"),
            ))
            print("Response time    : mean {:.2f} s".format(
                mean(responses) if responses else float("nan")
            ))
        else:
            print("Data pointing    : tidak tersedia "
                  "(titik laser tidak terdeteksi / belum ada trial)")

    if not per_trial:
        print("Tidak ada data.")
        return 1

    print("\n" + "=" * 72)
    print("RINGKASAN GABUNGAN")
    print("=" * 72)

    depth_rows = [row for row in per_trial if row["depth_error_m"] is not None]
    if depth_rows:
        abs_errors = [abs(row["depth_error_m"]) for row in depth_rows]
        print("Depth stereo     : n={} MAE={:.4f} m".format(
            len(abs_errors), mean(abs_errors)
        ))

    stereo_pairs = [(t, z) for t, z in stereo_pairs]
    valid_stereo = [abs(z - t) for t, z in stereo_pairs]
    valid_mono = [
        abs(z - t) for t, z in
        [(row["truth_m"], row["mono_Z"]) for row in per_trial
         if row["truth_m"] is not None and row["mono_Z"] is not None]
    ]
    if valid_stereo:
        print("Stereo vs truth  : MAE {:.4f} m (n={})".format(
            mean(valid_stereo), len(valid_stereo)
        ))
    if valid_mono:
        print("Monocular vs truth: MAE {:.4f} m (n={})".format(
            mean(valid_mono), len(valid_mono)
        ))

    if args.output:
        fields = (
            "log", "trial", "target", "truth_m", "stereo_Z", "mono_Z",
            "depth_error_m", "pointing_error_cm", "inside_target",
            "success", "response_s",
        )
        with open(args.output, "w") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row in per_trial:
                writer.writerow(row)
        print("\nTabel per-trial disimpan: {}".format(
            os.path.abspath(args.output)
        ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
