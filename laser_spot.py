#!/usr/bin/env python3
"""Deteksi titik laser merah untuk closed-loop pointing.

Laser merah dianggap titik paling merah/terang. Pada target merah murni
deteksi ini bisa gagal karena warna menyatu; karena itu hasilnya opsional
dan bukan satu-satunya dasar keselamatan.
"""

from __future__ import print_function

import cv2
import numpy as np

import config


def detect_laser_spot(image_bgr, search_bbox=None):
    """Kembalikan dict (u, v, area, score) atau None."""
    if image_bgr is None or image_bgr.size == 0:
        return None

    image = image_bgr
    offset_x = 0
    offset_y = 0
    if search_bbox is not None:
        x, y, width, height = search_bbox
        image = image_bgr[y:y + height, x:x + width]
        offset_x, offset_y = x, y
        if image.size == 0:
            return None

    b, g, r = cv2.split(image.astype(np.int16))
    redness = r - np.maximum(g, b)
    idx = int(np.argmax(redness))
    peak_y, peak_x = divmod(idx, redness.shape[1])
    peak_red = int(redness[peak_y, peak_x])
    peak_r = int(r[peak_y, peak_x])
    # Ambang ketat supaya kain/plastik pink (redness ~80-100) tidak dianggap
    # titik laser. Titik laser nyata punya peak redness >= 115 dan r > 200.
    if peak_red < 110 or peak_r < 200:
        return None

    mask = (
        (redness > 80) & (r > 190)
    ).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    label = int(labels[peak_y, peak_x])
    if label <= 0:
        return None
    area = float(stats[label, cv2.CC_STAT_AREA])
    if not (config.LASER_SPOT_MIN_AREA <= area
            <= config.LASER_SPOT_MAX_AREA):
        return None

    ys, xs = np.where(labels == label)
    weights = redness[ys, xs].astype(np.float64) ** 2
    total = float(weights.sum())
    if total <= 0.0:
        return None
    u = float((xs * weights).sum() / total) + offset_x
    v = float((ys * weights).sum() / total) + offset_y
    return {
        "u": u,
        "v": v,
        "area": area,
        "score": float(peak_red),
    }
