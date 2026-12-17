#!/usr/bin/env python3
"""Aplikasi utama: stereo -> deteksi target -> 3D -> pan/tilt -> pointer.

Mode tanpa hardware:
  python3 tracking_app.py --replay data_rekam --servo mock --pointer mock

Mode kamera langsung (setelah servo terpasang):
  python3 tracking_app.py --servo pca9685 --pointer gpio
"""

from __future__ import print_function

import argparse
import csv
import datetime
import glob
import math
import os
import sys
import time

import cv2
import numpy as np

import config
from camera_utils import CameraError, open_stereo
from depth_engine import DepthEngine
from geometry import (
    AimController,
    camera_angles,
    point_inside_target,
    pointing_error_cm,
    spot_correction_deg,
)
from laser_controller import create_pointer_controller
from laser_spot import detect_laser_spot
from servo_controller import create_servo_controller
from target_detector import (
    TargetDetector,
    estimate_distance_monocular,
    next_target,
    select_target,
)


STATE_SEARCH = "SEARCH"
STATE_SAFE = "SAFE"
STATE_AIM = "AIM"
STATE_POINT = "POINT"

STATE_COLORS = {
    STATE_SEARCH: (160, 160, 160),
    STATE_SAFE: (0, 0, 255),
    STATE_AIM: (0, 220, 255),
    STATE_POINT: (0, 255, 0),
}


def load_replay_pairs(directory):
    pattern = os.path.join(os.path.abspath(directory), "left*.png")
    left_paths = sorted(glob.glob(pattern))
    pairs = []
    for left_path in left_paths:
        right_path = os.path.basename(left_path).replace("left", "right", 1)
        right_path = os.path.join(os.path.dirname(left_path), right_path)
        if os.path.isfile(right_path):
            pairs.append((left_path, right_path))
    return pairs


class CsvLogger(object):
    FIELDS = (
        "timestamp", "elapsed_s", "frame", "trial", "state", "mode",
        "target", "u", "v", "X", "Y", "Z", "distance_m",
        "stereo_Z", "mono_Z", "disparity_px", "valid_ratio",
        "depth_source", "pan_deg", "tilt_deg", "pan_servo", "tilt_servo",
        "laser", "spot_u", "spot_v", "pointing_error_cm",
        "inside_target", "response_s", "truth_m", "fps",
    )

    def __init__(self, path):
        self.handle = open(path, "w")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.FIELDS)
        self.writer.writeheader()

    def write(self, row):
        self.writer.writerow(row)
        self.handle.flush()

    def close(self):
        try:
            self.handle.close()
        except Exception:
            pass


def _fmt(value, spec="{:.3f}", empty="--"):
    if value is None:
        return empty
    return spec.format(value)


def compose_view(frame, targets, selected_label, loc, aim_cmd, state,
                 laser_on, fps, mode, disparity_vis, spot, spot_error_cm,
                 inside_target, response_s, truth_m, trial, message=None):
    output = TargetDetector.draw(
        frame, targets,
        depth_by_label=({loc["label"]: loc["Z"]} if loc else None),
        selected_label=selected_label,
    )

    if spot is not None:
        cv2.circle(output, (int(spot["u"]), int(spot["v"])), 9,
                   (0, 255, 255), 2)

    panel_lines = [
        ("STATE    : {}".format(state), STATE_COLORS.get(state, (255, 255, 255))),
        ("Target   : {}".format(
            loc["display"] if loc else (selected_label or "-")), (230, 230, 230)),
        ("XYZ (m)  : X={} Y={} Z={}".format(
            _fmt(loc["X"] if loc else None),
            _fmt(loc["Y"] if loc else None),
            _fmt(loc["Z"] if loc else None),
        ), (230, 230, 230)),
        ("Distance : {} m   Truth: {}".format(
            _fmt(loc["distance"] if loc else None),
            _fmt(truth_m, "{:.3f}", "-"),
        ), (230, 230, 230)),
        ("Pan/Tilt : {} / {} deg".format(
            _fmt(aim_cmd["pan"] if aim_cmd else None, "{:+.1f}"),
            _fmt(aim_cmd["tilt"] if aim_cmd else None, "{:+.1f}"),
        ), (230, 230, 230)),
        ("Servo    : {} / {} deg".format(
            _fmt(aim_cmd["pan_servo"] if aim_cmd else None, "{:.1f}"),
            _fmt(aim_cmd["tilt_servo"] if aim_cmd else None, "{:.1f}"),
        ), (230, 230, 230)),
        ("Depth    : {} px  valid {}  ({})".format(
            _fmt(loc["disparity"] if loc else None, "{:.1f}"),
            _fmt(loc["valid_ratio"] * 100.0 if loc else None, "{:.0f}%"),
            loc["source"] if loc else "-",
        ), (230, 230, 230)),
        ("Mode     : {}   Laser: {}".format(
            mode.upper(), "ON" if laser_on else "OFF"
        ), (230, 230, 230)),
        ("FPS      : {:.2f}   Trial: {}   Response: {}".format(
            fps, trial, _fmt(response_s, "{:.2f} s", "-")
        ), (230, 230, 230)),
    ]

    if spot_error_cm is not None:
        panel_lines.append((
            "Spot err : {:.2f} cm  inside={}".format(
                spot_error_cm, "YES" if inside_target else "NO"
            ),
            (0, 255, 255) if inside_target else (0, 120, 255),
        ))

    panel_height = 12 + 22 * len(panel_lines)
    overlay = output.copy()
    cv2.rectangle(overlay, (8, 8), (592, 8 + panel_height), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, output, 0.45, 0, output)

    for index, (text, color) in enumerate(panel_lines):
        cv2.putText(output, text, (16, 32 + 22 * index),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    if disparity_vis is not None:
        inset = cv2.resize(disparity_vis, (320, 180),
                           interpolation=cv2.INTER_NEAREST)
        x0 = output.shape[1] - 330
        output[10:190, x0:x0 + 320] = inset
        cv2.rectangle(output, (x0, 10), (x0 + 320, 190), (255, 255, 255), 1)
        cv2.putText(output, "disparity", (x0 + 6, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1,
                    cv2.LINE_AA)

    help_text = (
        "q keluar | t ganti target | m mono/stereo | c center | "
        "s screenshot | r trial"
    )
    cv2.rectangle(output, (0, output.shape[0] - 28),
                  (output.shape[1], output.shape[0]), (0, 0, 0), -1)
    cv2.putText(output, help_text, (10, output.shape[0] - 9),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (210, 210, 210), 1,
                cv2.LINE_AA)

    if state in (STATE_SAFE, STATE_SEARCH):
        text = (
            "TARGET HILANG / DEPTH INVALID - SERVO HOLD, POINTER OFF"
            if state == STATE_SAFE
            else "MENCARI TARGET - SERVO HOLD, POINTER OFF"
        )
        width = 640
        x0 = (output.shape[1] - width) // 2
        cv2.rectangle(output, (x0, 220), (x0 + width, 266), (0, 0, 180), -1)
        cv2.putText(output, text, (x0 + 14, 250),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2,
                    cv2.LINE_AA)

    if message:
        cv2.putText(output, message, (16, output.shape[0] - 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 1,
                    cv2.LINE_AA)
    return output


def build_mono_location(target, depth_z, engine):
    u, v = target["centroid"]
    x = (u - engine.cx) * depth_z / engine.fx
    y = (v - engine.cy) * depth_z / engine.fy
    return {
        "label": target["label"],
        "display": target["display"],
        "u": u,
        "v": v,
        "X": x,
        "Y": y,
        "Z": depth_z,
        "distance": math.sqrt(x * x + y * y + depth_z * depth_z),
    }


def response_time(acquire_time, point_time):
    if acquire_time is None or point_time is None:
        return None
    return max(0.0, point_time - acquire_time)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Stereo pan-tilt target tracker."
    )
    parser.add_argument("--calib", default=config.CALIB_PATH)
    parser.add_argument("--replay", default=None,
                        help="Folder berisi left*.png dan right*.png.")
    parser.add_argument("--loop", action="store_true",
                        help="Ulangi replay terus-menerus.")
    parser.add_argument("--servo", default=config.SERVO_BACKEND,
                        choices=("mock", "arduino", "pca9685", "gpio"))
    parser.add_argument("--pointer", default=config.POINTER_BACKEND,
                        choices=("mock", "arduino", "gpio"))
    camera_group = parser.add_mutually_exclusive_group()
    camera_group.add_argument(
        "--camera-on-platform", dest="camera_on_platform",
        action="store_true", default=None,
        help="Kamera ikut berputar bersama platform servo (setelah dirakit).",
    )
    camera_group.add_argument(
        "--camera-fixed", dest="camera_on_platform",
        action="store_false", default=None,
        help="Kamera diam tidak ikut servo (default saat rig belum dirakit).",
    )
    parser.add_argument("--scale", type=float, default=config.DEPTH_SCALE)
    parser.add_argument("--num-disparities", type=int,
                        default=config.DEPTH_NUM_DISPARITIES)
    parser.add_argument("--mono", action="store_true",
                        help="Mulai dalam mode monocular.")
    parser.add_argument("--truth", type=float, default=None,
                        help="Jarak aktual target (meter) untuk logging.")
    parser.add_argument("--duration", type=float, default=None,
                        help="Durasi maksimum (detik).")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-gui", action="store_true")
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--log-dir", default=config.LOG_DIR)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    replay_pairs = None
    if args.replay:
        replay_pairs = load_replay_pairs(args.replay)
        if not replay_pairs:
            print("[ERROR] Tidak ada pasangan left*/right* di {}".format(
                args.replay), file=sys.stderr)
            return 2

    logger = None
    if not args.no_log:
        try:
            os.makedirs(args.log_dir)
        except OSError:
            if not os.path.isdir(args.log_dir):
                print("[ERROR] Tidak bisa membuat folder log {}".format(
                    args.log_dir), file=sys.stderr)
                return 2
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(args.log_dir, "track_{}.csv".format(stamp))
        logger = CsvLogger(log_path)
        print("[INFO] Log: {}".format(log_path))

    engine = DepthEngine(
        args.calib, scale=args.scale,
        num_disparities=args.num_disparities
    )
    detector = TargetDetector()
    servo = create_servo_controller(args.servo, verbose=args.verbose)
    pointer = create_pointer_controller(args.pointer, verbose=args.verbose)
    aim = AimController(servo, camera_on_platform=args.camera_on_platform)
    print("[INFO] Kamera: {}".format(
        "ikut platform servo (incremental)"
        if aim.camera_on_platform
        else "diam / fixed camera (sudut absolut, tanpa windup)"
    ))

    left_camera = right_camera = None
    if replay_pairs is None:
        try:
            left_camera, right_camera = open_stereo()
        except CameraError as exc:
            print("[ERROR] {}".format(exc), file=sys.stderr)
            servo.close()
            pointer.close()
            if logger:
                logger.close()
            return 1

    window = config.UI_WINDOW_NAME
    if not args.no_gui:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    state = STATE_SEARCH
    mode = "mono" if args.mono else "stereo"
    selected_label = None
    last_centroid = None
    trial = 0
    lost_frames = 0
    laser_on = False
    acquire_time = None
    point_time = None
    search_since = None
    last_time = time.monotonic()
    last_control_time = time.monotonic()
    started = time.time()
    frame_index = 0
    replay_index = 0
    fps = 0.0
    last_message = None
    message_until = 0.0
    summary_states = {}

    def set_laser(enabled):
        nonlocal laser_on
        enabled = bool(enabled)
        if enabled == laser_on:
            return
        if enabled:
            pointer.on()
        else:
            pointer.off()
        laser_on = enabled

    def show_message(text, seconds=2.0):
        nonlocal last_message, message_until
        last_message = text
        message_until = time.monotonic() + seconds
        print("[INFO] {}".format(text))

    try:
        while True:
            now = time.monotonic()
            dt = now - last_time
            last_time = now
            if dt > 0.001:
                instant = 1.0 / dt
                fps = instant if fps <= 0.0 else 0.9 * fps + 0.1 * instant

            if replay_pairs is not None:
                if replay_index >= len(replay_pairs) and not args.loop:
                    break
                left_path, right_path = replay_pairs[
                    replay_index % len(replay_pairs)
                ]
                replay_index += 1
                left_frame = cv2.imread(left_path, cv2.IMREAD_COLOR)
                right_frame = cv2.imread(right_path, cv2.IMREAD_COLOR)
                if left_frame is None or right_frame is None:
                    print("[ERROR] Gagal membaca {}".format(left_path),
                          file=sys.stderr)
                    break
            else:
                left_frame = left_camera.read_frame()
                right_frame = right_camera.read_frame()

            # Rektifikasi ringan tiap frame; SGBM hanya di ROI target
            # sehingga feed kamera tetap responsif.
            engine.rectify(left_frame, right_frame)
            targets = detector.detect(engine.rectified_left)
            target = select_target(targets, selected_label, last_centroid)
            if target is not None:
                selected_label = target["label"]
                last_centroid = target["centroid"]

            loc_stereo = (
                engine.locate_roi(target) if target is not None else None
            )
            loc_mono = None
            if target is not None:
                mono_z = estimate_distance_monocular(target, engine.fx)
                if mono_z is not None:
                    loc_mono = build_mono_location(target, mono_z, engine)

            loc = loc_stereo if mode == "stereo" else loc_mono
            if target is None:
                loc = None

            aim_cmd = aim.hold()
            spot = None
            spot_error = None
            inside = None

            if loc is None:
                lost_frames += 1
                if lost_frames > config.TARGET_LOST_FRAMES:
                    state = STATE_SEARCH
                else:
                    state = STATE_SAFE
                set_laser(False)
                acquire_time = None
                point_time = None
                if state == STATE_SEARCH:
                    if search_since is None:
                        search_since = now
                    elif now - search_since >= config.SAFE_RETURN_TO_CENTER_S:
                        # Kembali pelan ke tengah setelah lama tidak ada target
                        # supaya servo tidak parkir di batas.
                        control_now = time.monotonic()
                        control_dt = control_now - last_control_time
                        last_control_time = control_now
                        aim_cmd = aim.center(control_dt)
                    else:
                        last_control_time = now
                else:
                    search_since = None
                    last_control_time = now
            else:
                lost_frames = 0
                search_since = None
                angles = camera_angles(loc["X"], loc["Y"], loc["Z"])
                if angles is None:
                    state = STATE_SAFE
                    set_laser(False)
                else:
                    pan_meas, tilt_meas = angles
                    if acquire_time is None:
                        acquire_time = now
                        point_time = None

                    # target_* selalu sudut platform ABSOLUT.
                    # - kamera di platform: target = current + sudut kamera
                    # - kamera diam: target = sudut kamera (tidak menumpuk!)
                    if aim.camera_on_platform:
                        target_pan = aim.current_pan + pan_meas
                        target_tilt = aim.current_tilt + tilt_meas
                    else:
                        target_pan, target_tilt = pan_meas, tilt_meas
                    residual_pan = target_pan - aim.current_pan
                    residual_tilt = target_tilt - aim.current_tilt
                    error = max(abs(residual_pan), abs(residual_tilt))

                    # Laser hanya ON saat state POINT (target sudah di dalam
                    # toleransi & servo hampir selesai mengejar). Selama AIM
                    # laser OFF agar tidak menyapu keluar target/batas.
                    if error > config.AIM_TOLERANCE_DEG:
                        state = STATE_AIM
                        set_laser(False)
                    else:
                        state = STATE_POINT
                        set_laser(True)
                        if point_time is None:
                            point_time = now

                    if state == STATE_POINT and laser_on \
                            and target is not None:
                        x, y, width, height = target["bbox"]
                        pad_x = max(20, int(0.5 * width))
                        pad_y = max(20, int(0.5 * height))
                        search = (
                            max(0, x - pad_x),
                            max(0, y - pad_y),
                            min(engine.width, x + width + pad_x)
                            - max(0, x - pad_x),
                            min(engine.height, y + height + pad_y)
                            - max(0, y - pad_y),
                        )
                        spot = detect_laser_spot(
                            engine.rectified_left, search
                        )
                        if spot is not None:
                            corr_pan, corr_tilt = spot_correction_deg(
                                spot["u"], spot["v"],
                                target["centroid"][0], target["centroid"][1],
                                engine.fx, engine.fy,
                            )
                            target_pan += 0.6 * corr_pan
                            target_tilt += 0.6 * corr_tilt
                            residual_pan = target_pan - aim.current_pan
                            residual_tilt = target_tilt - aim.current_tilt
                            error = max(abs(residual_pan),
                                        abs(residual_tilt))
                            spot_error = pointing_error_cm(
                                target["centroid"][0], target["centroid"][1],
                                spot["u"], spot["v"], loc["Z"],
                                engine.fx, engine.fy,
                            )
                            inside = point_inside_target(
                                spot["u"], spot["v"], target
                            )
                            if error > config.AIM_TOLERANCE_DEG:
                                state = STATE_AIM
                                set_laser(False)
                                point_time = None

                    control_now = time.monotonic()
                    control_dt = control_now - last_control_time
                    last_control_time = control_now
                    if aim.camera_on_platform:
                        aim_delta_pan = target_pan - aim.current_pan
                        aim_delta_tilt = target_tilt - aim.current_tilt
                    else:
                        aim_delta_pan, aim_delta_tilt = (
                            target_pan, target_tilt
                        )
                    aim_cmd = aim.aim(
                        aim_delta_pan, aim_delta_tilt, control_dt
                    )

            summary_states[state] = summary_states.get(state, 0) + 1

            if logger is not None:
                logger.write({
                    "timestamp": datetime.datetime.now().isoformat(),
                    "elapsed_s": "{:.3f}".format(time.time() - started),
                    "frame": frame_index,
                    "trial": trial,
                    "state": state,
                    "mode": mode,
                    "target": selected_label or "",
                    "u": _fmt(loc["u"] if loc else None),
                    "v": _fmt(loc["v"] if loc else None),
                    "X": _fmt(loc["X"] if loc else None, "{:.4f}"),
                    "Y": _fmt(loc["Y"] if loc else None, "{:.4f}"),
                    "Z": _fmt(loc["Z"] if loc else None, "{:.4f}"),
                    "distance_m": _fmt(loc["distance"] if loc else None,
                                       "{:.4f}"),
                    "stereo_Z": _fmt(loc_stereo["Z"] if loc_stereo else None,
                                     "{:.4f}"),
                    "mono_Z": _fmt(loc_mono["Z"] if loc_mono else None,
                                   "{:.4f}"),
                    "disparity_px": _fmt(
                        loc["disparity"] if loc and "disparity" in loc
                        else None, "{:.2f}"
                    ),
                    "valid_ratio": _fmt(
                        loc["valid_ratio"] if loc and "valid_ratio" in loc
                        else None, "{:.3f}"
                    ),
                    "depth_source": (
                        loc["source"] if loc and "source" in loc else ""
                    ),
                    "pan_deg": _fmt(aim_cmd["pan"], "{:.3f}"),
                    "tilt_deg": _fmt(aim_cmd["tilt"], "{:.3f}"),
                    "pan_servo": _fmt(aim_cmd["pan_servo"], "{:.2f}"),
                    "tilt_servo": _fmt(aim_cmd["tilt_servo"], "{:.2f}"),
                    "laser": int(laser_on),
                    "spot_u": _fmt(spot["u"] if spot else None, "{:.1f}"),
                    "spot_v": _fmt(spot["v"] if spot else None, "{:.1f}"),
                    "pointing_error_cm": _fmt(spot_error, "{:.2f}"),
                    "inside_target": (
                        int(bool(inside)) if inside is not None else ""
                    ),
                    "response_s": _fmt(
                        response_time(acquire_time, point_time),
                        "{:.3f}"
                    ),
                    "truth_m": _fmt(args.truth, "{:.3f}", ""),
                    "fps": "{:.2f}".format(fps),
                })

            if not args.no_gui:
                dv = engine.disparity_visualization()
                view = compose_view(
                    engine.rectified_left, targets, selected_label, loc,
                    aim_cmd, state, laser_on, fps, mode, dv, spot,
                    spot_error, inside,
                    response_time(acquire_time, point_time),
                    args.truth, trial,
                    last_message if now < message_until else None,
                )
                cv2.imshow(window, view)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 255
                if frame_index % 10 == 0:
                    print(
                        "frame={} state={} target={} Z={} pan={:.1f} "
                        "tilt={:.1f} laser={}".format(
                            frame_index, state, selected_label or "-",
                            _fmt(loc["Z"] if loc else None),
                            aim_cmd["pan"], aim_cmd["tilt"],
                            int(laser_on),
                        )
                    )

            if key == ord("q") or key == 27:
                break
            if key == ord("t") and targets:
                target = next_target(targets, selected_label)
                if target is not None:
                    selected_label = target["label"]
                    last_centroid = None
                    show_message("Target: {}".format(target["display"]))
            elif key == ord("m"):
                mode = "mono" if mode == "stereo" else "stereo"
                show_message("Mode: {}".format(mode.upper()))
            elif key == ord("c"):
                aim.center(1.0)
                show_message("Servo center")
            elif key == ord("s"):
                if not args.no_gui:
                    path = os.path.join(
                        config.BASE_DIR,
                        "track_screenshot_{:04d}.png".format(frame_index),
                    )
                    cv2.imwrite(path, view)
                    show_message("Screenshot: {}".format(path))
            elif key == ord("r"):
                trial += 1
                show_message("Trial {} dimulai".format(trial))

            frame_index += 1
            if args.max_frames is not None and frame_index >= args.max_frames:
                break
            if args.duration is not None and (time.time() - started) >= \
                    args.duration:
                break

    except (CameraError, ValueError, RuntimeError) as exc:
        print("[ERROR] {}".format(exc), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[INFO] Dibatalkan.")
    finally:
        try:
            set_laser(False)
            pointer.off()
        except Exception:
            pass
        aim.close()
        pointer.close()
        if left_camera is not None:
            left_camera.release()
        if right_camera is not None:
            right_camera.release()
        if not args.no_gui:
            cv2.destroyAllWindows()
        if logger is not None:
            logger.close()

    print("=" * 64)
    print("RINGKASAN")
    print("=" * 64)
    print("Frame diproses : {}".format(frame_index))
    print("State          : {}".format(
        ", ".join("{}={}".format(k, v) for k, v in sorted(
            summary_states.items()
        ))
    ))
    print("Trial          : {}".format(trial))
    print("Servo akhir    : pan={:.1f} tilt={:.1f}".format(
        servo.pan if hasattr(servo, "pan") else aim.current_pan,
        servo.tilt if hasattr(servo, "tilt") else aim.current_tilt,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
