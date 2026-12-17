#!/usr/bin/env python3
"""Konfigurasi terpusat sistem stereo pan-tilt.

Semua nilai yang perlu disesuaikan saat hardware dirakit ada di sini:
kalibrasi, target, servo, offset pointer, dan parameter tracking.
"""

import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CALIB_PATH = os.path.join(BASE_DIR, "stereo_calibration.npz")
LOG_DIR = os.path.join(BASE_DIR, "logs")

# ---------------------------------------------------------------------------
# Depth / disparity
# ---------------------------------------------------------------------------
# Disparity dihitung pada setengah resolusi agar cukup cepat di Jetson Nano.
# numDisparities=160 pada half-res setara 320 pada full-res, cukup untuk 30 cm.
DEPTH_SCALE = 0.5
DEPTH_NUM_DISPARITIES = 160
DEPTH_BLOCK_SIZE = 5
DEPTH_MIN_DISPARITY_MARGIN = 2.0
DEPTH_MIN_RANGE_M = 0.20
DEPTH_MAX_RANGE_M = 5.00
DEPTH_MIN_INTERIOR_RATIO = 0.25
DEPTH_MIN_RING_RATIO = 0.20
DEPTH_MIN_PIXELS = 30
DEPTH_MAX_MAD_RATIO = 0.05

# ---------------------------------------------------------------------------
# Target: warna + bentuk
# ---------------------------------------------------------------------------
# physical_size_m dipakai oleh mode monocular (known-size depth).
# Ukur target yang benar-benar dicetak lalu sesuaikan nilainya.
TARGETS = (
    {
        "label": "red_circle",
        "display": "Lingkaran Merah",
        "color": "merah",
        "shape": "circle",
        "hsv_ranges": (
            ((0, 110, 60), (10, 255, 255)),
            ((170, 110, 60), (180, 255, 255)),
        ),
        "physical_size_m": 0.100,  # diameter
        "size_kind": "diameter",
    },
    {
        "label": "green_square",
        "display": "Kotak Hijau",
        "color": "hijau",
        "shape": "square",
        "hsv_ranges": (
            ((40, 90, 50), (85, 255, 255)),
        ),
        "physical_size_m": 0.100,  # sisi
        "size_kind": "side",
    },
    {
        "label": "blue_triangle",
        "display": "Segitiga Biru",
        "color": "biru",
        "shape": "triangle",
        "hsv_ranges": (
            ((90, 110, 50), (130, 255, 255)),
        ),
        "physical_size_m": 0.120,  # sisi
        "size_kind": "side",
    },
)

MIN_CONTOUR_AREA = 300
MAX_CONTOUR_AREA_RATIO = 0.25
TARGET_MORPH_KERNEL = 5
# Deteksi warna/bentuk dilakukan pada setengah resolusi agar GUI responsif;
# bbox/kontur dikembalikan ke koordinat resolusi penuh.
DETECT_SCALE = 0.5

# ---------------------------------------------------------------------------
# Servo pan-tilt
# ---------------------------------------------------------------------------
# backend: "mock" (tanpa hardware), "arduino" (USB serial ke Uno),
#          "pca9685" (I2C), "gpio" (PWM Jetson).
SERVO_BACKEND = "mock"
SERVO_I2C_BUS = 1
SERVO_I2C_ADDRESS = 0x40
PAN_CHANNEL = 0
TILT_CHANNEL = 1
PAN_GPIO_PIN = 32
TILT_GPIO_PIN = 33

# Sudut servo dalam derajat (0-180). Kalibrasi center dan batas setelah rig
# dirakit. PAN_SIGN/TILT_SIGN membalik arah jika mekanisme bergerak terbalik.
PAN_CENTER_DEG = 90.0
TILT_CENTER_DEG = 90.0
# Hasil kalibrasi laser 17-12-2026 (D5=pan, D3=tilt):
# - menaikkan sudut servo pan menurunkan arah sinar (ke kiri), demikian juga tilt
# - laser terpasang miring: saat servo 90/90 sinar mengarah ~+22 derajat ke
#   kanan dan ~+22 derajat ke atas (keluar frame). Offset + gain ini memetakan
#   sudut platform (derajat arah sinar relatif sumbu kamera) ke sudut servo.
PAN_SIGN = -1.0
TILT_SIGN = -1.0
PAN_GAIN = 1.087
TILT_GAIN = 1.136
POINTER_PAN_OFFSET_DEG = 22.2
POINTER_TILT_OFFSET_DEG = 21.5
PAN_MIN_DEG = 20.0
PAN_MAX_DEG = 160.0
TILT_MIN_DEG = 20.0
TILT_MAX_DEG = 160.0
SERVO_MIN_PULSE_US = 500
SERVO_MAX_PULSE_US = 2500
# Pelan agar mekanisme/bracket tidak tersentak lepas (sebelumnya 120).
SERVO_MAX_SPEED_DEG_S = 15.0
SERVO_SETTLE_TIME_S = 0.35

# ---------------------------------------------------------------------------
# Arduino Uno (backend servo/pointer "arduino" / "serial")
# ---------------------------------------------------------------------------
# Firmware: arduino/pan_tilt_laser/pan_tilt_laser.ino
# Pin Uno: laser D9, servo pan (horizontal) D5, servo tilt (vertikal) D3.
ARDUINO_PORT = "/dev/ttyUSB0"  # atau "auto" untuk deteksi otomatis
ARDUINO_BAUD = 115200
ARDUINO_READY_TIMEOUT_S = 4.0

# ---------------------------------------------------------------------------
# Pointer / laser
# ---------------------------------------------------------------------------
# Offset pointer terhadap kamera kiri, dalam frame kamera:
# X ke kanan, Y ke bawah, Z ke depan (meter).
POINTER_OFFSET_M = (0.0, 0.0, 0.0)
# False = kamera diam (belum dirakit di platform servo): sudut servo dihitung
# absolut dari sudut kamera sehingga tidak terjadi windup ke batas 20/160.
# True = kamera ikut berputar bersama pan-tilt (mode incremental closed-loop);
# aktifkan lewat --camera-on-platform setelah mekanisme dirakit.
CAMERA_ON_PLATFORM = False

POINTER_BACKEND = "mock"  # "mock", "arduino", atau "gpio"
POINTER_GPIO_PIN = 12
POINTER_ACTIVE_HIGH = True

# Laser spot untuk closed-loop pointing.
LASER_SPOT_ENABLED = True
LASER_SPOT_MIN_VALUE = 230
LASER_SPOT_MAX_SATURATION = 120
LASER_SPOT_MIN_AREA = 3
LASER_SPOT_MAX_AREA = 900

# ---------------------------------------------------------------------------
# Tracking / state machine
# ---------------------------------------------------------------------------
TARGET_LOST_FRAMES = 8
AIM_TOLERANCE_DEG = 0.6
POINT_TOLERANCE_DEG = 0.8
SAFE_RETURN_TO_CENTER_S = 5.0
DEPTH_INTERVAL_FRAMES = 1
UI_WINDOW_NAME = "Stereo Pan-Tilt Tracker"
