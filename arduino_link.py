#!/usr/bin/env python3
"""Jalur serial bersama ke Arduino Uno (pan-tilt + laser).

Hanya memakai modul standar (os + termios), jadi tidak butuh pyserial.
Satu port dipakai bersama oleh controller servo dan pointer.

Protokol firmware ``pan_tilt_laser.ino``:
    P <pan> <tilt> <laser>\\n   atur kedua servo + laser (0/1)
"""

from __future__ import print_function

import atexit
import glob
import os
import select
import termios
import threading
import time

import config


class ArduinoLinkError(RuntimeError):
    pass


def _clamp_angle(angle):
    return max(0.0, min(180.0, float(angle)))


def resolve_port(port=None):
    """Tentukan port serial Arduino.

    ``port`` boleh berupa path eksplisit atau "auto". Mode auto memilih
    /dev/serial/by-id lebih dulu, lalu /dev/ttyUSB* / /dev/ttyACM*.
    """
    port = config.ARDUINO_PORT if port is None else port
    if port and port != "auto":
        if not os.path.exists(port):
            raise ArduinoLinkError(
                "Port Arduino tidak ditemukan: {}\n"
                "Cek sambungan USB atau atur ARDUINO_PORT di config.py."
                .format(port)
            )
        return port

    candidates = []
    for pattern in ("/dev/serial/by-id/*", "/dev/ttyUSB*", "/dev/ttyACM*"):
        candidates.extend(sorted(glob.glob(pattern)))
    if not candidates:
        raise ArduinoLinkError(
            "Tidak ada port serial Arduino (/dev/ttyUSB* atau /dev/ttyACM*). "
            "Pastikan board tercolok dan kabel USB berfungsi."
        )
    return candidates[0]


class ArduinoLink(object):
    def __init__(self, port=None, baud=None, timeout=None, verbose=False):
        self.port = resolve_port(port)
        self.baud = int(config.ARDUINO_BAUD if baud is None else baud)
        self.timeout = float(
            config.ARDUINO_READY_TIMEOUT_S if timeout is None else timeout
        )
        self.verbose = bool(verbose)
        self.pan = _clamp_angle(config.PAN_CENTER_DEG)
        self.tilt = _clamp_angle(config.TILT_CENTER_DEG)
        self.laser = False
        self._lock = threading.Lock()
        self._rxbuf = b""
        self.fd = None
        self._open()
        try:
            self._handshake()
        except Exception:
            self._close_fd()
            raise

    # ------------------------------------------------------------------ open
    def _open(self):
        try:
            fd = os.open(
                self.port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK
            )
        except OSError as exc:
            if exc.errno in (13,):  # EACCES
                raise ArduinoLinkError(
                    "Tidak punya izin membuka {}.\n"
                    "Jalankan sekali di terminal:\n"
                    "  sudo usermod -aG dialout $USER   (lalu logout/login)\n"
                    "atau sementara:\n"
                    "  sudo chmod a+rw {}".format(self.port, self.port)
                )
            raise ArduinoLinkError(
                "Gagal membuka port {}: {}".format(self.port, exc)
            )

        speed = getattr(termios, "B{}".format(self.baud), None)
        if speed is None:
            os.close(fd)
            raise ArduinoLinkError(
                "Baud rate tidak didukung termios: {}".format(self.baud)
            )
        attrs = termios.tcgetattr(fd)
        attrs[0] = 0  # iflag
        attrs[1] = 0  # oflag
        attrs[2] = termios.CS8 | termios.CREAD | termios.CLOCAL
        attrs[3] = 0  # lflag (raw)
        attrs[4] = speed  # ispeed
        attrs[5] = speed  # ospeed
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
        termios.tcflush(fd, termios.TCIOFLUSH)
        self.fd = fd

    # ------------------------------------------------------------- handshake
    def _read_available(self, timeout):
        """Baca byte yang tersedia selama timeout (detik), kembalikan bytes."""
        if timeout <= 0:
            timeout = 0.01
        try:
            ready, _, _ = select.select([self.fd], [], [], timeout)
        except (OSError, ValueError):
            return b""
        if not ready:
            return b""
        try:
            data = os.read(self.fd, 256)
        except OSError:
            return b""
        return data or b""

    def _wait_for(self, keywords, timeout):
        """Tunggu sampai salah satu keyword muncul pada baris yang diterima."""
        if isinstance(keywords, str):
            keywords = (keywords,)
        keywords = tuple(k.upper() for k in keywords)
        deadline = time.time() + timeout
        while time.time() < deadline:
            chunk = self._read_available(min(0.2, max(0.01, deadline - time.time())))
            if not chunk:
                continue
            self._rxbuf += chunk
            while b"\n" in self._rxbuf:
                raw, self._rxbuf = self._rxbuf.split(b"\n", 1)
                text = raw.decode("ascii", "ignore").strip()
                if self.verbose and text:
                    print("[ARDUINO] {}".format(text))
                upper = text.upper()
                for kw in keywords:
                    if kw in upper:
                        return True
        return False

    def _handshake(self):
        # Membuka port Uno memicu reset; firmware butuh ~1.5-2 detik untuk
        # mencetak READY. Tunggu sampai batas timeout.
        ready = self._wait_for(("READY",), self.timeout)
        if not ready:
            # Sebagian board tidak auto-reset saat port dibuka. Coba tanya
            # status secara aktif sebelum menyerah.
            self._write_line("?")
            ready = self._wait_for(("STATUS",), 0.8)
        if not ready:
            raise ArduinoLinkError(
                "Arduino di {} tidak menjawab READY/STATUS.\n"
                "Pastikan firmware pan_tilt_laser.ino sudah di-upload "
                "dan tidak ada program lain (Arduino IDE Serial Monitor) "
                "yang memakai port.".format(self.port)
            )
        self._rxbuf = b""

    # ---------------------------------------------------------------- write
    def _write_line(self, text):
        data = (text + "\n").encode("ascii")
        with self._lock:
            if self.fd is None:
                raise ArduinoLinkError("Koneksi serial Arduino sudah ditutup")
            sent = 0
            deadline = time.time() + 1.0
            while sent < len(data):
                remaining = deadline - time.time()
                if remaining <= 0:
                    raise ArduinoLinkError("Timeout menulis ke Arduino")
                try:
                    _, writable, _ = select.select(
                        [], [self.fd], [], remaining
                    )
                except (OSError, ValueError) as exc:
                    raise ArduinoLinkError(
                        "Serial Arduino terputus: {}".format(exc)
                    )
                if not writable:
                    continue
                try:
                    n = os.write(self.fd, data[sent:])
                except OSError as exc:
                    raise ArduinoLinkError(
                        "Gagal menulis ke Arduino: {}".format(exc)
                    )
                sent += max(1, n)

    # -------------------------------------------------------------- commands
    def _send_state(self):
        self._write_line(
            "P {:.2f} {:.2f} {}".format(
                self.pan, self.tilt, 1 if self.laser else 0
            )
        )

    def set_servos(self, pan, tilt):
        self.pan = _clamp_angle(pan)
        self.tilt = _clamp_angle(tilt)
        self._send_state()

    def set_laser(self, on):
        self.laser = bool(on)
        self._send_state()

    def center(self):
        self.pan = _clamp_angle(config.PAN_CENTER_DEG)
        self.tilt = _clamp_angle(config.TILT_CENTER_DEG)
        self.laser = False
        self._write_line("C")

    def self_test(self):
        self._write_line("T")

    def status(self):
        self._write_line("?")
        return self._wait_for(("STATUS",), 0.8)

    # ---------------------------------------------------------------- close
    def _close_fd(self):
        fd, self.fd = self.fd, None
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass

    def close(self):
        if self.fd is None:
            return
        try:
            self.laser = False
            self._send_state()
        except Exception:
            pass
        with self._lock:
            self._close_fd()


_LINKS = {}
_LINKS_LOCK = threading.Lock()


def get_arduino_link(port=None, baud=None, verbose=False):
    """Ambil satu ArduinoLink bersama untuk port yang sama."""
    key = (resolve_port(port), int(config.ARDUINO_BAUD if baud is None else baud))
    with _LINKS_LOCK:
        link = _LINKS.get(key)
        if link is None:
            link = ArduinoLink(
                port=key[0], baud=key[1], verbose=verbose
            )
            _LINKS[key] = link
        return link


def _close_all():
    with _LINKS_LOCK:
        links = list(_LINKS.values())
        _LINKS.clear()
    for link in links:
        try:
            link.close()
        except Exception:
            pass


atexit.register(_close_all)
