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
    mask = (
        (redness > 45) & (r > 190)
    ).astype(np.uint8) * 255
    if not np.any(mask):
        return None

    result = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    contours = result[1] if len(result) == 3 else result[0]

    best = None
    for contour in contours:
        area = float(cv2.contourArea(contour))
        if not (config.LASER_SPOT_MIN_AREA <= area
                <= config.LASER_SPOT_MAX_AREA):
            continue
        moments = cv2.moments(contour)
        if moments["m00"] <= 0.0:
            continue
        u = moments["m10"] / moments["m00"] + offset_x
        v = moments["m01"] / moments["m00"] + offset_y
        score = float(redness.max())
        if best is None or area > best["area"]:
            best = {
                "u": float(u),
                "v": float(v),
                "area": area,
                "score": score,
            }
    return best
