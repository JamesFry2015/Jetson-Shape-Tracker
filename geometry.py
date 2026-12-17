#!/usr/bin/env python3
"""Geometri pan-tilt dan transformasi kamera ke pointer.

Frame kamera: X ke kanan, Y ke bawah, Z ke depan.
Sudut platform: pan positif ke kanan, tilt positif ke atas.
"""

from __future__ import print_function

import math

import config


def camera_angles(point_x, point_y, point_z, pointer_offset=None):
    """Sudut pan/tilt yang diperlukan agar pointer menunjuk target.

    pointer_offset adalah posisi pointer relatif kamera kiri (X kanan,
    Y bawah, Z depan). Mengembalikan (pan_deg, tilt_deg) atau None jika
    target berada di belakang bidang kamera.
    """
    if pointer_offset is None:
        pointer_offset = config.POINTER_OFFSET_M

    offset_x, offset_y, offset_z = pointer_offset
    vx = float(point_x) - float(offset_x)
    vy = float(point_y) - float(offset_y)
    vz = float(point_z) - float(offset_z)

    if vz <= 0.05:
        return None

    pan = math.degrees(math.atan2(vx, vz))
    tilt = math.degrees(math.atan2(-vy, math.sqrt(vx * vx + vz * vz)))
    return pan, tilt


def pixel_to_angles(u, v, depth_z, fx, fy, cx, cy):
    """Ubah piksel terrektifikasi menjadi sudut kamera (tanpa offset)."""
    if depth_z <= 0.0:
        return None
    x = (float(u) - cx) * depth_z / fx
    y = (float(v) - cy) * depth_z / fy
    return camera_angles(x, y, depth_z, pointer_offset=(0.0, 0.0, 0.0))


def spot_correction_deg(spot_u, spot_v, target_u, target_v, fx, fy):
    """Koreksi sudut dari selisih titik laser terhadap pusat target.

    Dipakai untuk closed-loop: jika titik laser di kanan target, pan harus
    dikurangi; jika titik laser di bawah target, tilt harus ditambah.
    """
    du = float(spot_u) - float(target_u)
    dv = float(spot_v) - float(target_v)
    pan_correction = -math.degrees(math.atan2(du, fx))
    tilt_correction = math.degrees(math.atan2(dv, fy))
    return pan_correction, tilt_correction


def pointing_error_cm(target_u, target_v, spot_u, spot_v, depth_z, fx, fy):
    """Jarak titik laser ke pusat target pada bidang di kedalaman Z (cm)."""
    if depth_z <= 0.0:
        return None
    dx = (float(spot_u) - float(target_u)) * depth_z / fx
    dy = (float(spot_v) - float(target_v)) * depth_z / fy
    return math.sqrt(dx * dx + dy * dy) * 100.0


def point_inside_target(u, v, target):
    """True jika piksel (u,v) berada di dalam mask target."""
    x, y, width, height = target["bbox"]
    local_x = int(round(u)) - x
    local_y = int(round(v)) - y
    if not (0 <= local_x < width and 0 <= local_y < height):
        return False
    return target["mask"][local_y, local_x] > 0


class AimController(object):
    """Mengubah sudut target menjadi perintah servo dengan limit dan slew."""

    def __init__(self, servo, camera_on_platform=None, max_speed=None):
        self.servo = servo
        self.camera_on_platform = (
            config.CAMERA_ON_PLATFORM if camera_on_platform is None
            else bool(camera_on_platform)
        )
        self.max_speed = float(
            config.SERVO_MAX_SPEED_DEG_S if max_speed is None else max_speed
        )

        if abs(config.PAN_SIGN * config.PAN_GAIN) < 1e-6:
            raise ValueError("PAN_SIGN/PAN_GAIN tidak boleh nol")
        if abs(config.TILT_SIGN * config.TILT_GAIN) < 1e-6:
            raise ValueError("TILT_SIGN/TILT_GAIN tidak boleh nol")

        self.current_pan, self.current_tilt = self.servo_to_platform(
            config.PAN_CENTER_DEG, config.TILT_CENTER_DEG
        )

        pan_k = config.PAN_SIGN * config.PAN_GAIN
        tilt_k = config.TILT_SIGN * config.TILT_GAIN
        pan_a = (config.POINTER_PAN_OFFSET_DEG
                 + (config.PAN_MIN_DEG - config.PAN_CENTER_DEG) / pan_k)
        pan_b = (config.POINTER_PAN_OFFSET_DEG
                 + (config.PAN_MAX_DEG - config.PAN_CENTER_DEG) / pan_k)
        tilt_a = (config.POINTER_TILT_OFFSET_DEG
                  + (config.TILT_MIN_DEG - config.TILT_CENTER_DEG) / tilt_k)
        tilt_b = (config.POINTER_TILT_OFFSET_DEG
                  + (config.TILT_MAX_DEG - config.TILT_CENTER_DEG) / tilt_k)
        self.pan_min = min(pan_a, pan_b)
        self.pan_max = max(pan_a, pan_b)
        self.tilt_min = min(tilt_a, tilt_b)
        self.tilt_max = max(tilt_a, tilt_b)

        self.servo.set_angles(
            config.PAN_CENTER_DEG, config.TILT_CENTER_DEG
        )

    def platform_to_servo(self, pan, tilt):
        return (
            config.PAN_CENTER_DEG + config.PAN_SIGN * config.PAN_GAIN
            * (float(pan) - config.POINTER_PAN_OFFSET_DEG),
            config.TILT_CENTER_DEG + config.TILT_SIGN * config.TILT_GAIN
            * (float(tilt) - config.POINTER_TILT_OFFSET_DEG),
        )

    def servo_to_platform(self, pan_servo, tilt_servo):
        return (
            config.POINTER_PAN_OFFSET_DEG
            + (float(pan_servo) - config.PAN_CENTER_DEG)
            / (config.PAN_SIGN * config.PAN_GAIN),
            config.POINTER_TILT_OFFSET_DEG
            + (float(tilt_servo) - config.TILT_CENTER_DEG)
            / (config.TILT_SIGN * config.TILT_GAIN),
        )

    def _apply_target(self, target_pan, target_tilt, dt):
        old_pan = self.current_pan
        old_tilt = self.current_tilt
        limited = False
        if target_pan < self.pan_min:
            target_pan = self.pan_min
            limited = True
        elif target_pan > self.pan_max:
            target_pan = self.pan_max
            limited = True
        if target_tilt < self.tilt_min:
            target_tilt = self.tilt_min
            limited = True
        elif target_tilt > self.tilt_max:
            target_tilt = self.tilt_max
            limited = True

        dt = max(0.001, min(float(dt), 0.5))
        max_step = self.max_speed * dt
        delta_pan = target_pan - self.current_pan
        delta_tilt = target_tilt - self.current_tilt
        if abs(delta_pan) > max_step:
            target_pan = self.current_pan + math.copysign(max_step, delta_pan)
            limited = True
        if abs(delta_tilt) > max_step:
            target_tilt = (
                self.current_tilt + math.copysign(max_step, delta_tilt)
            )
            limited = True

        pan_servo, tilt_servo = self.platform_to_servo(
            target_pan, target_tilt
        )
        pan_servo = max(config.PAN_MIN_DEG,
                        min(config.PAN_MAX_DEG, pan_servo))
        tilt_servo = max(config.TILT_MIN_DEG,
                         min(config.TILT_MAX_DEG, tilt_servo))

        self.servo.set_angles(pan_servo, tilt_servo)
        self.current_pan, self.current_tilt = self.servo_to_platform(
            pan_servo, tilt_servo
        )

        moved = (
            abs(self.current_pan - old_pan) > 0.01
            or abs(self.current_tilt - old_tilt) > 0.01
        )
        return {
            "pan": self.current_pan,
            "tilt": self.current_tilt,
            "pan_servo": pan_servo,
            "tilt_servo": tilt_servo,
            "moved": moved,
            "limited": limited,
        }

    def aim(self, delta_pan, delta_tilt, dt):
        """Arahkan ke target. delta adalah sudut relatif kamera saat ini."""
        if self.camera_on_platform:
            target_pan = self.current_pan + float(delta_pan)
            target_tilt = self.current_tilt + float(delta_tilt)
        else:
            target_pan = float(delta_pan)
            target_tilt = float(delta_tilt)
        return self._apply_target(target_pan, target_tilt, dt)

    def center(self, dt):
        return self._apply_target(0.0, 0.0, dt)

    def hold(self):
        return {
            "pan": self.current_pan,
            "tilt": self.current_tilt,
            "pan_servo": self.platform_to_servo(
                self.current_pan, self.current_tilt
            )[0],
            "tilt_servo": self.platform_to_servo(
                self.current_pan, self.current_tilt
            )[1],
            "moved": False,
            "limited": False,
        }

    def close(self):
        try:
            self.servo.disable()
        except Exception:
            pass
