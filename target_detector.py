#!/usr/bin/env python3
"""Deteksi tiga target warna + bentuk.

Target yang didukung (sesuai config.py):
  - lingkaran merah
  - kotak hijau
  - segitiga biru

Detektor mengembalikan kontur, centroid, bbox, dan mask lokal yang dipakai
oleh depth engine untuk mengambil disparity di sekitar target.
"""

from __future__ import print_function

import math

import cv2
import numpy as np

import config


SHAPE_TO_LABEL = {
    "circle": "red_circle",
    "square": "green_square",
    "triangle": "blue_triangle",
}


def _target_specs():
    return {spec["label"]: spec for spec in config.TARGETS}


def _classify_shape(contour):
    area = cv2.contourArea(contour)
    if area <= 0.0:
        return None

    perimeter = cv2.arcLength(contour, True)
    if perimeter <= 0.0:
        return None

    circularity = 4.0 * math.pi * area / (perimeter * perimeter)
    approx = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
    vertices = len(approx)
    x, y, width, height = cv2.boundingRect(approx)
    if width <= 0 or height <= 0:
        return None
    aspect = width / float(height)
    extent = area / float(width * height)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    solidity = area / hull_area if hull_area > 0.0 else 0.0

    # Ambang ketat supaya benda biru/merah/hijau lain di sekitar meja tidak
    # salah diklasifikasikan sebagai target. Nilai khas:
    #   segitiga sama sisi: aspect ~1.15, extent ~0.50, circularity ~0.60
    #   kotak: aspect ~1.0, extent ~1.0, circularity ~0.785
    #   lingkaran: aspect ~1.0, extent ~0.785, circularity ~1.0
    if 0.70 <= aspect <= 1.45 and 0.36 <= extent <= 0.62 \
            and 0.40 <= circularity <= 0.72 and solidity >= 0.88:
        if vertices == 3:
            return "triangle"
        if vertices == 4 and circularity <= 0.68:
            return "triangle"

    if 0.68 <= aspect <= 1.45 and extent >= 0.84 \
            and 0.64 <= circularity <= 0.88 and solidity >= 0.88:
        if vertices in (4, 5):
            return "square"

    if aspect >= 0.62 and aspect <= 1.60 and circularity >= 0.80 \
            and 0.66 <= extent <= 0.90 and solidity >= 0.90 \
            and vertices >= 5:
        return "circle"
    return None


def _mask_from_ranges(hsv, ranges):
    mask = None
    for lower, upper in ranges:
        part = cv2.inRange(
            hsv,
            np.array(lower, dtype=np.uint8),
            np.array(upper, dtype=np.uint8),
        )
        mask = part if mask is None else cv2.bitwise_or(mask, part)
    return mask


def _find_contours(mask):
    """Kompatibel dengan OpenCV 3.2 (3 nilai) dan OpenCV 4.x (2 nilai)."""
    result = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(result) == 3:
        _, contours, hierarchy = result
    else:
        contours, hierarchy = result
    return contours, hierarchy


class TargetDetector(object):
    def __init__(self, targets=None, min_area=None, morph_kernel=None,
                 detect_scale=None):
        self.specs = _target_specs() if targets is None else {
            spec["label"]: spec for spec in targets
        }
        self.min_area = (
            config.MIN_CONTOUR_AREA if min_area is None else int(min_area)
        )
        kernel_size = (
            config.TARGET_MORPH_KERNEL if morph_kernel is None
            else int(morph_kernel)
        )
        self.detect_scale = float(
            config.DETECT_SCALE if detect_scale is None else detect_scale
        )
        if not (0.15 <= self.detect_scale <= 1.0):
            raise ValueError("detect_scale harus 0.15-1.0")
        scaled_kernel = max(3, int(round(kernel_size * self.detect_scale)))
        if scaled_kernel % 2 == 0:
            scaled_kernel += 1
        self.kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (scaled_kernel, scaled_kernel)
        )

    def detect(self, image_bgr):
        if image_bgr is None or image_bgr.size == 0:
            return []

        height, width = image_bgr.shape[:2]
        scale = self.detect_scale
        if scale < 0.999:
            small_width = max(16, int(round(width * scale)))
            small_height = max(16, int(round(height * scale)))
            small = cv2.resize(
                image_bgr, (small_width, small_height),
                interpolation=cv2.INTER_AREA,
            )
            sx = small_width / float(width)
            sy = small_height / float(height)
        else:
            small = image_bgr
            sx = sy = 1.0
        small_height, small_width = small.shape[:2]

        max_area = config.MAX_CONTOUR_AREA_RATIO * small_width * small_height
        min_area = self.min_area * sx * sy
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        targets = []

        for label, spec in self.specs.items():
            mask = _mask_from_ranges(hsv, spec["hsv_ranges"])
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.kernel)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.kernel)

            contours, _ = _find_contours(mask)
            for contour_small in contours:
                area_small = cv2.contourArea(contour_small)
                if area_small < min_area or area_small > max_area:
                    continue

                shape = _classify_shape(contour_small)
                if shape != spec["shape"]:
                    continue

                # Kembalikan kontur ke koordinat resolusi penuh supaya
                # bbox, centroid, mask, dan depth memakai skala kalibrasi.
                if scale < 0.999:
                    contour = contour_small.astype(np.float32)
                    contour[:, 0, 0] /= sx
                    contour[:, 0, 1] /= sy
                    contour = np.round(contour).astype(np.int32)
                else:
                    contour = contour_small

                area = cv2.contourArea(contour)
                moments = cv2.moments(contour)
                if moments["m00"] <= 0.0:
                    continue
                center_x = moments["m10"] / moments["m00"]
                center_y = moments["m01"] / moments["m00"]

                x, y, box_width, box_height = cv2.boundingRect(contour)
                if box_width <= 0 or box_height <= 0:
                    continue
                local_mask = np.zeros((box_height, box_width), dtype=np.uint8)
                shifted = contour.copy()
                shifted[:, 0, 0] -= x
                shifted[:, 0, 1] -= y
                cv2.drawContours(
                    local_mask, [shifted], -1, 255, thickness=cv2.FILLED
                )

                targets.append({
                    "label": label,
                    "display": spec["display"],
                    "color": spec["color"],
                    "shape": shape,
                    "centroid": (float(center_x), float(center_y)),
                    "bbox": (int(x), int(y), int(box_width), int(box_height)),
                    "area": float(area),
                    "contour": contour,
                    "mask": local_mask,
                    "physical_size_m": float(spec["physical_size_m"]),
                    "size_kind": spec["size_kind"],
                })

        targets.sort(key=lambda item: item["area"], reverse=True)
        return targets

    @staticmethod
    def draw(image_bgr, targets, depth_by_label=None, selected_label=None):
        """Gambar bbox, label, dan centroid pada salinan gambar."""
        output = image_bgr.copy()
        colors = {
            "red_circle": (0, 0, 255),
            "green_square": (0, 230, 0),
            "blue_triangle": (255, 120, 0),
        }
        for target in targets:
            label = target["label"]
            color = colors.get(label, (0, 255, 255))
            x, y, width, height = target["bbox"]
            thickness = 3 if label == selected_label else 1
            cv2.rectangle(output, (x, y), (x + width, y + height), color,
                          thickness)
            center = (int(round(target["centroid"][0])),
                      int(round(target["centroid"][1])))
            cv2.drawMarker(output, center, color, cv2.MARKER_CROSS, 14, 2)

            text = target["display"]
            if depth_by_label and label in depth_by_label:
                text += " {:.2f} m".format(depth_by_label[label])
            text_y = y - 8 if y > 22 else y + height + 18
            cv2.putText(output, text, (x, text_y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.52, color, 2, cv2.LINE_AA)
        return output


def select_target(targets, preferred_label=None, preferred_centroid=None):
    """Pilih target: label yang sedang diikuti, atau yang terbesar.

    Jika ada beberapa kandidat dengan label yang sama, pilih yang centroid-nya
    paling dekat dengan posisi sebelumnya (kontinuitas tracking) agar deteksi
    palsu di latar tidak merebut target. Tanpa posisi sebelumnya, pilih area
    terbesar.
    """
    if not targets:
        return None
    if preferred_label is not None:
        candidates = [t for t in targets if t["label"] == preferred_label]
        if candidates:
            if preferred_centroid is None:
                return candidates[0]
            px, py = preferred_centroid

            def dist2(target):
                cx, cy = target["centroid"]
                return (cx - px) ** 2 + (cy - py) ** 2

            return min(candidates, key=dist2)
    return targets[0]


def next_target(targets, current_label):
    """Pilih target berikutnya secara siklik (untuk tombol 't')."""
    if not targets:
        return None
    labels = [target["label"] for target in targets]
    if current_label not in labels:
        return targets[0]
    index = (labels.index(current_label) + 1) % len(targets)
    return targets[index]


def estimate_distance_monocular(target, focal_px):
    """Perkiraan jarak dari ukuran target (known-size monocular)."""
    if focal_px <= 0.0:
        return None
    physical = float(target["physical_size_m"])

    if target["size_kind"] == "diameter":
        apparent = max(target["bbox"][2], target["bbox"][3])
    else:
        apparent = max(target["bbox"][2], target["bbox"][3])

    if apparent <= 1.0:
        return None
    return focal_px * physical / float(apparent)
