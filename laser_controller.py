#!/usr/bin/env python3
"""Kontrol pointer laser/LED dengan kondisi aman (default mati)."""

from __future__ import print_function

import config


class PointerError(RuntimeError):
    pass


class MockPointerController(object):
    def __init__(self, verbose=False):
        self.is_on = False
        self.verbose = bool(verbose)

    def on(self):
        self.is_on = True
        if self.verbose:
            print("[MOCK POINTER] ON")

    def off(self):
        self.is_on = False
        if self.verbose:
            print("[MOCK POINTER] OFF")

    def close(self):
        self.off()


class GPIOPointerController(object):
    def __init__(self, pin=None, active_high=None):
        self.pin = int(
            config.POINTER_GPIO_PIN if pin is None else pin
        )
        self.active_high = (
            config.POINTER_ACTIVE_HIGH if active_high is None
            else bool(active_high)
        )
        try:
            import Jetson.GPIO as GPIO
        except ImportError:
            raise PointerError(
                "Jetson.GPIO tidak tersedia. Pasang dengan:\n"
                "  sudo apt install python3-jetson-gpio"
            )
        self.GPIO = GPIO
        GPIO.setwarnings(False)
        GPIO.setmode(GPIO.BOARD)
        GPIO.setup(self.pin, GPIO.OUT, initial=self._inactive_level())
        self.is_on = False

    def _active_level(self):
        return self.GPIO.HIGH if self.active_high else self.GPIO.LOW

    def _inactive_level(self):
        return self.GPIO.LOW if self.active_high else self.GPIO.HIGH

    def on(self):
        self.GPIO.output(self.pin, self._active_level())
        self.is_on = True

    def off(self):
        self.GPIO.output(self.pin, self._inactive_level())
        self.is_on = False

    def close(self):
        self.off()
        self.GPIO.cleanup(self.pin)


class ArduinoSerialPointerController(object):
    """Laser pada pin D9 Arduino Uno lewat jalur serial bersama."""

    def __init__(self, verbose=False):
        from arduino_link import ArduinoLinkError, get_arduino_link
        self.verbose = bool(verbose)
        try:
            self.link = get_arduino_link(
                port=config.ARDUINO_PORT, verbose=self.verbose
            )
        except ArduinoLinkError as exc:
            raise PointerError(str(exc))
        self.is_on = False

    def on(self):
        from arduino_link import ArduinoLinkError
        try:
            self.link.set_laser(True)
        except ArduinoLinkError as exc:
            raise PointerError(str(exc))
        self.is_on = True
        if self.verbose:
            print("[ARDUINO POINTER] ON (D9)")

    def off(self):
        from arduino_link import ArduinoLinkError
        try:
            self.link.set_laser(False)
        except ArduinoLinkError as exc:
            raise PointerError(str(exc))
        self.is_on = False
        if self.verbose:
            print("[ARDUINO POINTER] OFF (D9)")

    def close(self):
        self.off()


def create_pointer_controller(backend=None, verbose=False):
    name = (backend or config.POINTER_BACKEND).lower()
    if name == "mock":
        return MockPointerController(verbose=verbose)
    if name in ("arduino", "serial"):
        return ArduinoSerialPointerController(verbose=verbose)
    if name == "gpio":
        return GPIOPointerController()
    raise PointerError("backend pointer tidak dikenal: {}".format(name))
