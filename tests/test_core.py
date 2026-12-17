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
from target_detector import TargetDetector  # noqa: E402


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
    aim = geometry.AimController(servo)

    command = aim.aim(0.0, 0.0, 0.1)
    assert almost_equal(command["pan_servo"], config.PAN_CENTER_DEG)

    command = aim.aim(5.0, 0.0, 1.0)
    assert almost_equal(command["pan"], 5.0)
    assert almost_equal(command["pan_servo"],
                        config.PAN_CENTER_DEG + config.PAN_SIGN * 5.0)

    servo2 = MockServoController()
    aim2 = geometry.AimController(servo2)
    command = aim2.aim(30.0, 0.0, 0.1)
    expected = config.SERVO_MAX_SPEED_DEG_S * 0.1
    assert almost_equal(command["pan"], expected, 1e-3)
    assert command["limited"]

    servo3 = MockServoController()
    aim3 = geometry.AimController(servo3)
    command = aim3.aim(500.0, 0.0, 10.0)
    assert command["pan"] <= aim3.pan_max + 1e-6
    print("OK  AimController limit dan slew rate")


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
    test_pointing_error()
    print("\nSEMUA UJI INTI LULUS")


if __name__ == "__main__":
    main()
