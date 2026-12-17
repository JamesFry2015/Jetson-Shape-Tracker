#!/usr/bin/env python3
"""Uji inti tanpa hardware: geometri, aim controller, dan deteksi target."""

from __future__ import print_function

import math
import os
import sys

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import config  # noqa: E402
import geometry  # noqa: E402
from servo_controller import MockServoController  # noqa: E402
from target_detector import TargetDetector, select_target  # noqa: E402


def almost_equal(a, b, tolerance=1e-6):
    return abs(a - b) <= tolerance


def test_angles():
    pan, tilt = geometry.camera_angles(0.0, 0.0, 1.0)
    assert almost_equal(pan, 0.0) and almost_equal(tilt, 0.0)

    pan, tilt = geometry.camera_angles(0.1, 0.0, 1.0)
    assert almost_equal(pan, math.degrees(math.atan2(0.1, 1.0)))

    pan, tilt = geometry.camera_angles(0.0, -0.1, 1.0)
    assert almost_equal(tilt, math.degrees(math.atan2(0.1, 1.0)))

    pan, tilt = geometry.camera_angles(
        0.0, 0.0, 1.0, pointer_offset=(0.1, 0.0, 0.0)
    )
    assert pan < 0.0
    print("OK  sudut kamera dan offset pointer")


def test_aim_controller():
    servo = MockServoController()
    aim = geometry.AimController(servo, max_speed=1000.0)

    # Servo fisik di tengah 90/90, tetapi sinar laser terpasang miring
    # (offset kalibrasi), jadi sudut platform awal = offset.
    assert almost_equal(aim.current_pan,
                        config.POINTER_PAN_OFFSET_DEG)
    assert almost_equal(aim.current_tilt,
                        config.POINTER_TILT_OFFSET_DEG)
    command = aim.hold()
    assert almost_equal(command["pan_servo"], config.PAN_CENTER_DEG)
    assert almost_equal(command["tilt_servo"], config.TILT_CENTER_DEG)

    command = aim.aim(5.0, 0.0, 1.0)
    assert almost_equal(command["pan"], 5.0)
    exp_pan_servo, _ = aim.platform_to_servo(5.0, 0.0)
    assert almost_equal(command["pan_servo"], exp_pan_servo)

    # Arahkan ke sumbu kamera (0,0): servo harus keluar dari 90 karena offset.
    pan_servo0, tilt_servo0 = aim.platform_to_servo(0.0, 0.0)
    assert pan_servo0 > config.PAN_CENTER_DEG
    assert tilt_servo0 > config.TILT_CENTER_DEG

    servo2 = MockServoController()
    aim2 = geometry.AimController(servo2)
    command = aim2.aim(30.0, 0.0, 0.1)
    expected = aim2.current_pan  # nilainya sebelum update
    # target 30 ada di atas current (offset ~22): step dibatasi slew rate
    expected_step = config.SERVO_MAX_SPEED_DEG_S * 0.1
    assert command["pan"] <= config.POINTER_PAN_OFFSET_DEG + expected_step + 1e-6
    assert command["limited"]

    servo3 = MockServoController()
    aim3 = geometry.AimController(servo3)
    command = aim3.aim(500.0, 0.0, 10.0)
    assert command["pan"] <= aim3.pan_max + 1e-6

    # Kamera diam: target absolut berulang tidak boleh terakumulasi (windup).
    servo4 = MockServoController()
    aim4 = geometry.AimController(
        servo4, camera_on_platform=False, max_speed=100.0
    )
    command = aim4.aim(10.0, 0.0, 1.0)
    assert almost_equal(command["pan"], 10.0)
    command = aim4.aim(10.0, 0.0, 1.0)
    assert almost_equal(command["pan"], 10.0)

    # Kamera di platform: sudut relatif memang menumpuk ke posisi baru.
    servo5 = MockServoController()
    aim5 = geometry.AimController(
        servo5, camera_on_platform=True, max_speed=100.0
    )
    first = aim5.aim(10.0, 0.0, 1.0)
    command = aim5.aim(10.0, 0.0, 1.0)
    assert almost_equal(command["pan"] - first["pan"], 10.0)
    print("OK  AimController limit, slew rate, kalibrasi offset, fixed mode")


def test_detector():
    image = np.full((720, 1280, 3), 128, dtype=np.uint8)
    cv2.circle(image, (380, 260), 55, (0, 0, 255), -1)
    cv2.rectangle(image, (720, 190), (840, 310), (0, 220, 0), -1)
    triangle = np.array([[620, 620], [700, 620], [660, 530]], np.int32)
    cv2.fillPoly(image, [triangle], (255, 0, 0))

    detector = TargetDetector()
    targets = detector.detect(image)
    labels = sorted(target["label"] for target in targets)
    assert labels == ["blue_triangle", "green_square", "red_circle"], labels

    for target in targets:
        u, v = target["centroid"]
        assert geometry.point_inside_target(u, v, target)
    print("OK  deteksi lingkaran/kotak/segitiga")


def test_detector_rejects_clutter():
    image = np.full((720, 1280, 3), 110, dtype=np.uint8)
    # Persegi panjang biru dan segitiga biru gepeng: bukan target.
    cv2.rectangle(image, (100, 300), (300, 450), (224, 96, 0), -1)
    wide = np.array([[450, 450], [950, 470], [700, 330]], np.int32)
    cv2.fillPoly(image, [wide], (224, 96, 0))
    # Elips biru dan poligon acak juga harus ditolak.
    cv2.ellipse(image, (640, 360), (160, 60), 10, 0, 360,
                (224, 96, 0), -1)
    blob = np.array(
        [[520, 300], [700, 280], [780, 380], [730, 460], [560, 440],
         [500, 380]], np.int32
    )
    cv2.fillPoly(image, [blob], (224, 96, 0))
    targets = TargetDetector().detect(image)
    assert targets == [], [t["label"] for t in targets]

    # Dua kandidat label sama: pilih yang terdekat dari posisi sebelumnya.
    candidates = [
        {"label": "blue_triangle", "centroid": (100.0, 100.0), "area": 900.0},
        {"label": "blue_triangle", "centroid": (600.0, 350.0), "area": 500.0},
    ]
    chosen = select_target(candidates, "blue_triangle", (620.0, 360.0))
    assert chosen["centroid"] == (600.0, 350.0)
    print("OK  tolak clutter warna & pilih kandidat terdekat")


def test_pointing_error():
    error = geometry.pointing_error_cm(
        640, 360, 640, 360, 1.0, 1000.0, 1000.0
    )
    assert almost_equal(error, 0.0)

    error = geometry.pointing_error_cm(
        640, 360, 650, 360, 1.0, 1000.0, 1000.0
    )
    assert almost_equal(error, 1.0)
    print("OK  pointing error dalam cm")


def main():
    test_angles()
    test_aim_controller()
    test_detector()
    test_detector_rejects_clutter()
    test_pointing_error()
    print("\nSEMUA UJI INTI LULUS")


if __name__ == "__main__":
    main()
