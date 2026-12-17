#!/usr/bin/env python3
"""Backend servo pan-tilt: mock, PCA9685 (I2C), dan PWM GPIO Jetson.

Semua backend memakai sudut servo 0-180 derajat. Pemetaan sudut platform
ke sudut servo dilakukan oleh geometry.AimController.
"""

from __future__ import print_function

import time

import config


class ServoError(RuntimeError):
    pass


class BaseServoController(object):
    def set_angles(self, pan_deg, tilt_deg):
        raise NotImplementedError

    def disable(self):
        pass

    def close(self):
        self.disable()


class MockServoController(BaseServoController):
    def __init__(self, verbose=False):
        self.pan = config.PAN_CENTER_DEG
        self.tilt = config.TILT_CENTER_DEG
        self.enabled = True
        self.verbose = bool(verbose)
        self.history = []

    def set_angles(self, pan_deg, tilt_deg):
        self.pan = float(pan_deg)
        self.tilt = float(tilt_deg)
        self.enabled = True
        self.history.append((self.pan, self.tilt))
        if len(self.history) > 2000:
            self.history = self.history[-1000:]
        if self.verbose:
            print("[MOCK SERVO] pan={:.1f} tilt={:.1f}".format(
                self.pan, self.tilt
            ))

    def disable(self):
        self.enabled = False
        if self.verbose:
            print("[MOCK SERVO] disabled")

    def current_angles(self):
        return self.pan, self.tilt


class PCA9685ServoController(BaseServoController):
    MODE1 = 0x00
    MODE2 = 0x01
    PRESCALE = 0xFE
    LED0_ON_L = 0x06

    def __init__(self, bus=None, address=None, frequency=50.0):
        self.bus_number = int(config.SERVO_I2C_BUS if bus is None else bus)
        self.address = int(
            config.SERVO_I2C_ADDRESS if address is None else address
        )
        self.frequency = float(frequency)

        try:
            import smbus
        except ImportError:
            try:
                from smbus2 import SMBus as _SMBus
                self.bus = _SMBus(self.bus_number)
            except ImportError:
                raise ServoError(
                    "PCA9685 membutuhkan library I2C. Pasang dengan:\n"
                    "  sudo apt install python3-smbus\n"
                    "atau: pip3 install smbus2"
                )
        else:
            self.bus = smbus.SMBus(self.bus_number)

        self._initialize()
        self.enabled = True

    def _write(self, register, value):
        self.bus.write_byte_data(self.address, register, value & 0xFF)

    def _read(self, register):
        return self.bus.read_byte_data(self.address, register)

    def _initialize(self):
        self._write(self.MODE1, 0x00)
        time.sleep(0.005)
        prescale = int(round(25000000.0 / (4096.0 * self.frequency))) - 1
        old_mode = self._read(self.MODE1)
        self._write(self.MODE1, (old_mode & 0x7F) | 0x10)
        self._write(self.PRESCALE, prescale)
        self._write(self.MODE1, old_mode)
        time.sleep(0.005)
        self._write(self.MODE1, old_mode | 0x80)
        self.set_angles(config.PAN_CENTER_DEG, config.TILT_CENTER_DEG)

    def _set_pwm(self, channel, on_tick, off_tick):
        base = self.LED0_ON_L + 4 * int(channel)
        self._write(base, on_tick & 0xFF)
        self._write(base + 1, (on_tick >> 8) & 0x0F)
        self._write(base + 2, off_tick & 0xFF)
        self._write(base + 3, (off_tick >> 8) & 0x0F)

    def _angle_to_ticks(self, angle):
        angle = max(0.0, min(180.0, float(angle)))
        pulse_us = config.SERVO_MIN_PULSE_US + (
            angle / 180.0
        ) * (config.SERVO_MAX_PULSE_US - config.SERVO_MIN_PULSE_US)
        period_us = 1000000.0 / self.frequency
        ticks = int(round(pulse_us / period_us * 4096.0))
        return max(0, min(4095, ticks))

    def set_angles(self, pan_deg, tilt_deg):
        self._set_pwm(config.PAN_CHANNEL, 0, self._angle_to_ticks(pan_deg))
        self._set_pwm(config.TILT_CHANNEL, 0, self._angle_to_ticks(tilt_deg))
        self.enabled = True

    def disable(self):
        self._set_pwm(config.PAN_CHANNEL, 0, 0)
        self._set_pwm(config.TILT_CHANNEL, 0, 0)
        self.enabled = False

    def close(self):
        self.disable()
        try:
            self.bus.close()
        except Exception:
            pass


class GPIOServoController(BaseServoController):
    def __init__(self, pan_pin=None, tilt_pin=None, frequency=50.0):
        self.pan_pin = int(
            config.PAN_GPIO_PIN if pan_pin is None else pan_pin
        )
        self.tilt_pin = int(
            config.TILT_GPIO_PIN if tilt_pin is None else tilt_pin
        )
        self.frequency = float(frequency)

        try:
            import Jetson.GPIO as GPIO
        except ImportError:
            raise ServoError(
                "Jetson.GPIO tidak tersedia. Pasang dengan:\n"
                "  sudo apt install python3-jetson-gpio"
            )
        self.GPIO = GPIO
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BOARD)
        GPIO.setup(self.pan_pin, GPIO.OUT)
        GPIO.setup(self.tilt_pin, GPIO.OUT)
        self.pan_pwm = GPIO.PWM(self.pan_pin, self.frequency)
        self.tilt_pwm = GPIO.PWM(self.tilt_pin, self.frequency)
        self.pan_pwm.start(0.0)
        self.tilt_pwm.start(0.0)
        self.enabled = True
        self.set_angles(config.PAN_CENTER_DEG, config.TILT_CENTER_DEG)

    def _duty(self, angle):
        angle = max(0.0, min(180.0, float(angle)))
        pulse_us = config.SERVO_MIN_PULSE_US + (
            angle / 180.0
        ) * (config.SERVO_MAX_PULSE_US - config.SERVO_MIN_PULSE_US)
        period_us = 1000000.0 / self.frequency
        return pulse_us / period_us * 100.0

    def set_angles(self, pan_deg, tilt_deg):
        self.pan_pwm.ChangeDutyCycle(self._duty(pan_deg))
        self.tilt_pwm.ChangeDutyCycle(self._duty(tilt_deg))
        self.enabled = True

    def disable(self):
        try:
            self.pan_pwm.ChangeDutyCycle(0.0)
            self.tilt_pwm.ChangeDutyCycle(0.0)
            self.pan_pwm.stop()
            self.tilt_pwm.stop()
        finally:
            self.GPIO.cleanup((self.pan_pin, self.tilt_pin))
            self.enabled = False


class ArduinoSerialServoController(BaseServoController):
    """Servo pan-tilt melalui Arduino Uno (USB serial, firmware .ino)."""

    def __init__(self, verbose=False):
        from arduino_link import ArduinoLinkError, get_arduino_link
        self.verbose = bool(verbose)
        try:
            self.link = get_arduino_link(
                port=config.ARDUINO_PORT, verbose=self.verbose
            )
        except ArduinoLinkError as exc:
            raise ServoError(str(exc))
        self.pan = float(config.PAN_CENTER_DEG)
        self.tilt = float(config.TILT_CENTER_DEG)
        self.enabled = True

    def set_angles(self, pan_deg, tilt_deg):
        from arduino_link import ArduinoLinkError
        self.pan = max(0.0, min(180.0, float(pan_deg)))
        self.tilt = max(0.0, min(180.0, float(tilt_deg)))
        try:
            self.link.set_servos(self.pan, self.tilt)
        except ArduinoLinkError as exc:
            raise ServoError(str(exc))
        self.enabled = True
        if self.verbose:
            print("[ARDUINO SERVO] pan={:.1f} tilt={:.1f}".format(
                self.pan, self.tilt
            ))

    def disable(self):
        # Tahan posisi servo, matikan laser. Firmware tetap menggerakkan
        # servo ke sudut terakhir yang diperintahkan.
        try:
            self.link.set_laser(False)
        except Exception:
            pass
        self.enabled = False
        if self.verbose:
            print("[ARDUINO SERVO] hold (laser OFF)")

    def close(self):
        self.disable()


def create_servo_controller(backend=None, verbose=False):
    name = (backend or config.SERVO_BACKEND).lower()
    if name == "mock":
        return MockServoController(verbose=verbose)
    if name in ("arduino", "serial"):
        return ArduinoSerialServoController(verbose=verbose)
    if name == "pca9685":
        return PCA9685ServoController()
    if name == "gpio":
        return GPIOServoController()
    raise ServoError("backend servo tidak dikenal: {}".format(name))
