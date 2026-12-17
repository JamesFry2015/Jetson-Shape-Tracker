#!/usr/bin/env python3
"""Utilitas akses dua kamera CSI IMX219 pada NVIDIA Jetson Nano.

OpenCV di Jetson ini dibangun tanpa dukungan GStreamer, sehingga kamera tidak
bisa dibuka dengan cv2.VideoCapture(..., cv2.CAP_GSTREAMER). Frame tetap diambil
melalui pipeline GStreamer, tetapi process gst-launch-1.0 dijalankan terpisah
dan frame BGR mentah dibaca dari stdout (fdsink).
"""

from __future__ import print_function

import os
import select
import shutil
import subprocess
import tempfile
import time

import numpy as np


WIDTH = 1280
HEIGHT = 720
FPS = 30
LEFT_SENSOR_ID = 0
RIGHT_SENSOR_ID = 1
# Modul kamera pada rig ini terpasang rotasi 180 derajat. Flip 2 membuat
# orientasi gambar tegak dan menjaga disparitas SGBM bernilai positif.
DEFAULT_FLIP_METHOD = 2


class CameraError(RuntimeError):
    """Kesalahan saat membuka atau membaca frame dari kamera CSI."""


def gstreamer_pipeline(sensor_id, width=WIDTH, height=HEIGHT, fps=FPS,
                       flip_method=DEFAULT_FLIP_METHOD):
    """Kembalikan pipeline GStreamer IMX219 -> BGR di stdout."""
    return (
        "nvarguscamerasrc sensor-id={sensor_id} ! "
        "video/x-raw(memory:NVMM), width={width}, height={height}, "
        "framerate={fps}/1, format=NV12 ! "
        "nvvidconv flip-method={flip_method} ! "
        "video/x-raw, format=BGRx ! "
        "videoconvert ! "
        "video/x-raw, format=BGR ! "
        "videorate drop-only=true ! "
        "video/x-raw, format=BGR, framerate={fps}/1 ! "
        "fdsink fd=1"
    ).format(
        sensor_id=sensor_id,
        width=width,
        height=height,
        fps=fps,
        flip_method=flip_method,
    )


class GstCamera(object):
    """Kamera CSI yang membaca frame BGR dari pipeline GStreamer."""

    def __init__(self, sensor_id, width=WIDTH, height=HEIGHT, fps=FPS,
                 name=None, open_timeout=12.0,
                 flip_method=DEFAULT_FLIP_METHOD):
        if shutil.which("gst-launch-1.0") is None:
            raise CameraError(
                "gst-launch-1.0 tidak ditemukan. Pastikan paket "
                "gstreamer1.0-tools terpasang."
            )

        self.sensor_id = int(sensor_id)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.flip_method = int(flip_method)
        self.name = name or "sensor {}".format(self.sensor_id)
        self.open_timeout = float(open_timeout)
        self.frame_size = self.width * self.height * 3

        self._cmd = [
            "gst-launch-1.0",
            "-q",
            "nvarguscamerasrc",
            "sensor-id={}".format(self.sensor_id),
            "!",
            "video/x-raw(memory:NVMM),width={},height={},"
            "framerate={}/1,format=NV12".format(
                self.width, self.height, self.fps
            ),
            "!",
            "nvvidconv",
            "flip-method={}".format(self.flip_method),
            "!",
            "video/x-raw,format=BGRx",
            "!",
            "videoconvert",
            "!",
            "video/x-raw,format=BGR",
            "!",
            "videorate",
            "drop-only=true",
            "!",
            "video/x-raw,format=BGR,framerate={}/1".format(self.fps),
            "!",
            "fdsink",
            "fd=1",
        ]
        self.proc = None
        self._stderr = None
        self._failed = False

    @property
    def pipeline(self):
        return gstreamer_pipeline(
            self.sensor_id,
            self.width,
            self.height,
            self.fps,
            self.flip_method,
        )

    def start(self):
        """Jalankan proses GStreamer tanpa menunggu frame pertama."""
        if self.proc is not None:
            if self.proc.poll() is None:
                return
            raise CameraError(
                "{}: proses kamera sudah berhenti.".format(self.name)
            )

        self._stderr = tempfile.TemporaryFile(mode="w+b")
        try:
            self.proc = subprocess.Popen(
                self._cmd,
                stdout=subprocess.PIPE,
                stderr=self._stderr,
                bufsize=0,
                close_fds=True,
            )
        except OSError as exc:
            self._close_stderr()
            raise CameraError(
                "{}: gagal menjalankan gst-launch-1.0: {}".format(
                    self.name, exc
                )
            )
        self._failed = False

    def read_frame(self, timeout=None):
        """Baca satu frame BGR. Melempar CameraError jika gagal/timeout."""
        if self.proc is None:
            raise CameraError("{}: kamera belum dibuka.".format(self.name))
        if self._failed:
            raise CameraError(
                "{}: kamera sudah dalam status gagal; buka ulang kamera."
                .format(self.name)
            )
        if self.proc.poll() is not None:
            self._failed = True
            raise CameraError(self._format_failure(
                "proses GStreamer berhenti (exit code {})"
                .format(self.proc.returncode)
            ))

        timeout = self.open_timeout if timeout is None else float(timeout)
        try:
            raw = self._read_exact(self.frame_size, timeout)
        except CameraError:
            self._failed = True
            raise

        frame = np.frombuffer(raw, dtype=np.uint8)
        return frame.reshape((self.height, self.width, 3)).copy()

    def _read_exact(self, size, timeout):
        if self.proc.stdout is None:
            raise CameraError("{}: stdout kamera tidak tersedia.".format(self.name))

        fd = self.proc.stdout.fileno()
        data = bytearray()
        deadline = time.monotonic() + timeout

        while len(data) < size:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise CameraError(self._format_failure(
                    "timeout menunggu frame ({} detik)".format(timeout)
                ))

            ready, _, _ = select.select([fd], [], [], remaining)
            if not ready:
                raise CameraError(self._format_failure(
                    "timeout menunggu frame ({} detik)".format(timeout)
                ))

            chunk = os.read(fd, min(65536, size - len(data)))
            if not chunk:
                raise CameraError(self._format_failure(
                    "pipe kamera tertutup sebelum frame lengkap"
                ))
            data.extend(chunk)

        return bytes(data)

    def warmup(self, frames=8):
        """Buang beberapa frame awal agar auto-exposure/white balance stabil."""
        for _ in range(max(0, int(frames))):
            self.read_frame(timeout=self.open_timeout)

    def _format_failure(self, message):
        log = self._stderr_tail()
        text = "{}: {}.".format(self.name, message)
        if log:
            text += "\n--- log GStreamer terakhir ---\n" + log
        return text

    def _stderr_tail(self, max_bytes=6000):
        if self._stderr is None:
            return ""
        try:
            self._stderr.flush()
            self._stderr.seek(0, os.SEEK_END)
            size = self._stderr.tell()
            self._stderr.seek(max(0, size - max_bytes), os.SEEK_SET)
            raw = self._stderr.read()
            if not raw:
                return ""
            lines = raw.decode("utf-8", "replace").splitlines()
            lines = [line.rstrip() for line in lines if line.strip()]
            return "\n".join(lines[-12:])
        except Exception:
            return ""

    def _close_stderr(self):
        if self._stderr is not None:
            try:
                self._stderr.close()
            except Exception:
                pass
            self._stderr = None

    def release(self):
        """Hentikan proses GStreamer dan bebaskan resource."""
        proc = self.proc
        self.proc = None

        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=2)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            try:
                if proc.stdout is not None:
                    proc.stdout.close()
            except Exception:
                pass

        self._close_stderr()
        self._failed = False

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
        return False


def open_stereo(width=WIDTH, height=HEIGHT, fps=FPS, warmup_frames=8,
                flip_method=DEFAULT_FLIP_METHOD):
    """Buka sensor-id=0 (kiri), sensor-id=1 (kanan), lalu warmup bersama."""
    left = GstCamera(
        LEFT_SENSOR_ID, width, height, fps,
        name="kamera kiri (sensor-id=0)", flip_method=flip_method
    )
    right = GstCamera(
        RIGHT_SENSOR_ID, width, height, fps,
        name="kamera kanan (sensor-id=1)", flip_method=flip_method
    )

    try:
        left.start()
        right.start()
        left.warmup(warmup_frames)
        right.warmup(warmup_frames)
    except Exception:
        left.release()
        right.release()
        raise

    return left, right
