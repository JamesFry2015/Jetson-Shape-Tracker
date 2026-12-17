#!/usr/bin/env python3
"""Depth engine: rektifikasi, SGBM, dan 3D localization per target.

Disparity dihitung pada setengah resolusi (cepat di Jetson Nano), sedangkan
rektifikasi dan deteksi target tetap pada resolusi penuh. Koordinat 3D
memakai frame kamera kiri terrektifikasi:
  X ke kanan, Y ke bawah, Z ke depan (meter).
"""

from __future__ import print_function

import math

import cv2
import numpy as np

import config


def _scale_intrinsics(matrix, scale):
    scaled = np.array(matrix, dtype=np.float64, copy=True)
    scaled[0, 0] *= scale
    scaled[1, 1] *= scale
    scaled[0, 2] *= scale
    scaled[1, 2] *= scale
    return scaled


class DepthEngine(object):
    def __init__(self, calib_path=None, scale=None, num_disparities=None,
                 block_size=None):
        self.calib_path = calib_path or config.CALIB_PATH
        self.scale = float(config.DEPTH_SCALE if scale is None else scale)
        self.num_disparities = int(
            config.DEPTH_NUM_DISPARITIES if num_disparities is None
            else num_disparities
        )
        self.block_size = int(
            config.DEPTH_BLOCK_SIZE if block_size is None else block_size
        )

        if not (0.05 <= self.scale <= 1.0):
            raise ValueError("scale disparity harus 0.05-1.0")
        if self.num_disparities <= 0 or self.num_disparities % 16 != 0:
            raise ValueError("num_disparities harus kelipatan 16")

        data = np.load(self.calib_path)
        try:
            required = (
                "K1", "D1", "K2", "D2", "R", "T", "P1", "P2",
                "mapLx", "mapLy", "mapRx", "mapRy", "image_size",
            )
            missing = [key for key in required if key not in data.files]
            if missing:
                raise KeyError(
                    "kalibrasi {} tidak memiliki: {}".format(
                        self.calib_path, ", ".join(missing)
                    )
                )

            self.image_size = (
                int(data["image_size"][0]), int(data["image_size"][1])
            )
            self.width, self.height = self.image_size
            self.K1 = np.array(data["K1"], dtype=np.float64)
            self.D1 = np.array(data["D1"], dtype=np.float64)
            self.K2 = np.array(data["K2"], dtype=np.float64)
            self.D2 = np.array(data["D2"], dtype=np.float64)
            self.R = np.array(data["R"], dtype=np.float64)
            self.T = np.array(data["T"], dtype=np.float64)
            self.P1 = np.array(data["P1"], dtype=np.float64)
            self.P2 = np.array(data["P2"], dtype=np.float64)
            self.mapLx = np.array(data["mapLx"])
            self.mapLy = np.array(data["mapLy"])
            self.mapRx = np.array(data["mapRx"])
            self.mapRy = np.array(data["mapRy"])
            if "baseline" in data.files:
                self.baseline = float(data["baseline"])
            else:
                self.baseline = float(np.linalg.norm(self.T))
            self.stereo_rms = (
                float(data["stereo_rms"]) if "stereo_rms" in data.files
                else None
            )
        finally:
            data.close()

        if self.mapLx.shape[:2] != (self.height, self.width):
            raise ValueError("ukuran peta rektifikasi tidak cocok dengan "
                             "image_size")
        if self.P1[0, 0] <= 0.0 or self.P2[0, 0] <= 0.0:
            raise ValueError(
                "focal length P1/P2 tidak valid; kalibrasi rusak"
            )

        self.fx = float(self.P1[0, 0])
        self.fy = float(self.P1[1, 1])
        self.cx = float(self.P1[0, 2])
        self.cy = float(self.P1[1, 2])

        self.half_width = max(16, int(round(self.width * self.scale)))
        self.half_height = max(16, int(round(self.height * self.scale)))

        self.stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=self.num_disparities,
            blockSize=self.block_size,
            P1=8 * self.block_size * self.block_size,
            P2=32 * self.block_size * self.block_size,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=2,
        )

        self.rectified_left = None
        self.rectified_right = None
        self.disparity = None
        self._viz_disparity = None
        self._roi = None
        self.limit_ratio = 0.0
        self.valid_ratio = 0.0
        self.min_range = (
            self.fx * self.baseline / float(self.num_disparities - 1)
        )

    def rectify(self, left_bgr, right_bgr):
        """Rektifikasi penuh tanpa SGBM (disparity di-reset)."""
        if left_bgr is None or right_bgr is None:
            raise ValueError("frame kamera kosong")
        if left_bgr.shape[:2] != (self.height, self.width):
            raise ValueError(
                "resolusi frame {}x{} != kalibrasi {}x{}".format(
                    left_bgr.shape[1], left_bgr.shape[0],
                    self.width, self.height
                )
            )

        self.rectified_left = cv2.remap(
            left_bgr, self.mapLx, self.mapLy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        self.rectified_right = cv2.remap(
            right_bgr, self.mapRx, self.mapRy,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        self.disparity = None
        self._viz_disparity = None
        self._roi = None
        self.limit_ratio = 0.0
        self.valid_ratio = 0.0
        return self.rectified_left

    def _half_gray(self):
        """Frame terrektifikasi -> grayscale setengah resolusi."""
        left_small = cv2.resize(
            self.rectified_left, (self.half_width, self.half_height),
            interpolation=cv2.INTER_AREA,
        )
        right_small = cv2.resize(
            self.rectified_right, (self.half_width, self.half_height),
            interpolation=cv2.INTER_AREA,
        )
        left_gray = cv2.cvtColor(left_small, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right_small, cv2.COLOR_BGR2GRAY)
        return left_gray, right_gray

    def _update_stats(self, disparity):
        valid = int(np.count_nonzero(disparity > 0))
        limit = float(self.num_disparities - 1)
        hits = int(np.count_nonzero(disparity >= limit - 0.01))
        self.limit_ratio = hits / float(max(1, valid))
        self.valid_ratio = valid / float(max(1, disparity.size))

    def compute(self, left_bgr, right_bgr):
        """Rektifikasi penuh + SGBM setengah resolusi ( seluruh frame )."""
        self.rectify(left_bgr, right_bgr)
        left_gray, right_gray = self._half_gray()

        raw = self.stereo.compute(left_gray, right_gray)
        self.disparity = raw.astype(np.float32) / 16.0
        self._viz_disparity = None
        self._roi = None
        self._update_stats(self.disparity)
        return self.disparity

    def locate_roi(self, target):
        """Cepat: SGBM hanya pada potongan ROI di sekitar target.

        SGBM dijalankan pada crop kiri & kanan dengan rentang x yang sama
        [cx0, cx1). Crop diperlebar ke kiri sebesar numDisparities sehingga
        semua piksel target (termasuk cincin di sekitarnya) memiliki kandidat
        pasangan kanan di dalam crop; hasil disparity-nya identik dengan SGBM
        penuh pada rentang tersebut.
        """
        if self.rectified_left is None or self.rectified_right is None:
            raise RuntimeError("panggil rectify() sebelum locate_roi()")
        if target is None:
            return None

        x, y, width, height = target["bbox"]
        sx = self.half_width / float(self.width)
        sy = self.half_height / float(self.height)
        margin_x = max(18, int(round(0.40 * width)))
        margin_y = max(18, int(round(0.40 * height)))
        rx = max(0, x - margin_x)
        ry = max(0, y - margin_y)
        rx1 = min(self.width, x + width + margin_x)
        ry1 = min(self.height, y + height + margin_y)

        rhx0 = max(0, int(math.floor(rx * sx)))
        rhy0 = max(0, int(math.floor(ry * sy)))
        rhx1 = min(self.half_width, int(math.ceil(rx1 * sx)))
        rhy1 = min(self.half_height, int(math.ceil(ry1 * sy)))
        if rhx1 <= rhx0 or rhy1 <= rhy0:
            return None

        pad = 4
        cx0 = max(0, rhx0 - self.num_disparities - pad)
        cx1 = min(self.half_width, rhx1 + pad)
        cy0 = max(0, rhy0 - pad)
        cy1 = min(self.half_height, rhy1 + pad)
        if cx1 - cx0 < 16 or cy1 - cy0 < 4:
            return None

        left_gray, right_gray = self._half_gray()
        left_crop = np.ascontiguousarray(left_gray[cy0:cy1, cx0:cx1])
        right_crop = np.ascontiguousarray(right_gray[cy0:cy1, cx0:cx1])
        raw = self.stereo.compute(left_crop, right_crop)
        roi_disparity = raw.astype(np.float32) / 16.0

        full = np.zeros(
            (self.half_height, self.half_width), dtype=np.float32
        )
        full[cy0:cy1, cx0:cx1] = roi_disparity
        self.disparity = full
        self._roi = (cx0, cy0, cx1 - cx0, cy1 - cy0)
        self._viz_disparity = roi_disparity
        self._update_stats(roi_disparity)
        return self.locate(target)

    def point_from_pixel(self, u, v, depth_z):
        """Ubah piksel terrektifikasi + Z menjadi koordinat 3D kamera."""
        x = (float(u) - self.cx) * float(depth_z) / self.fx
        y = (float(v) - self.cy) * float(depth_z) / self.fy
        return x, y, float(depth_z)

    def _mask_for_region(self, target, region, half_region, dilate=0):
        """Buat mask half-res untuk bbox target di dalam region."""
        rx, ry, rw, rh = region
        hx, hy, hw, hh = half_region
        mask = np.zeros((rh, rw), dtype=np.uint8)

        contour = target["contour"].copy()
        contour[:, 0, 0] -= rx
        contour[:, 0, 1] -= ry
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)

        if dilate > 0:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (dilate, dilate)
            )
            mask = cv2.dilate(mask, kernel)

        mask_small = cv2.resize(
            mask, (hw, hh), interpolation=cv2.INTER_NEAREST
        )
        return mask_small

    def _depth_from_mask(self, disparity_region, mask, source):
        values = disparity_region[(mask > 0) & (disparity_region > 0)]
        if values.size < config.DEPTH_MIN_PIXELS:
            return None

        limit = float(self.num_disparities - 1)
        median_disparity = float(np.median(values))
        if median_disparity >= limit - config.DEPTH_MIN_DISPARITY_MARGIN:
            return None

        depth_values = (
            self.fx * self.baseline * self.scale / values.astype(np.float64)
        )
        depth_values = depth_values[np.isfinite(depth_values)]
        if depth_values.size < config.DEPTH_MIN_PIXELS:
            return None

        median_z = float(np.median(depth_values))
        mad = float(np.median(np.abs(depth_values - median_z)))
        area = float(np.count_nonzero(mask))
        valid_ratio = values.size / max(1.0, area)

        if not (config.DEPTH_MIN_RANGE_M <= median_z
                <= config.DEPTH_MAX_RANGE_M):
            return None
        if median_z > 0.0 and (mad / median_z) > config.DEPTH_MAX_MAD_RATIO:
            return None

        confidence = min(1.0, valid_ratio / 0.5)
        confidence *= max(0.0, 1.0 - (mad / median_z)
                          / config.DEPTH_MAX_MAD_RATIO)
        return {
            "Z": median_z,
            "disparity": median_disparity,
            "valid_pixels": int(values.size),
            "valid_ratio": float(valid_ratio),
            "mad_m": mad,
            "source": source,
            "confidence": float(confidence),
        }

    def locate(self, target):
        """Hitung X, Y, Z target memakai interior lalu cincin di sekitarnya."""
        if self.disparity is None or self.rectified_left is None:
            raise RuntimeError("panggil compute() sebelum locate()")

        x, y, width, height = target["bbox"]
        sx = self.half_width / float(self.width)
        sy = self.half_height / float(self.height)

        hx0 = max(0, int(math.floor(x * sx)))
        hy0 = max(0, int(math.floor(y * sy)))
        hx1 = min(self.half_width, int(math.ceil((x + width) * sx)))
        hy1 = min(self.half_height, int(math.ceil((y + height) * sy)))
        if hx1 <= hx0 or hy1 <= hy0:
            return None
        interior_mask = self._mask_for_region(
            target, (x, y, width, height), (hx0, hy0, hx1 - hx0, hy1 - hy0)
        )
        interior = self._depth_from_mask(
            self.disparity[hy0:hy1, hx0:hx1], interior_mask, "interior"
        )
        if interior is not None and interior["valid_ratio"] >= \
                config.DEPTH_MIN_INTERIOR_RATIO:
            result = interior
        else:
            margin_x = max(18, int(round(0.40 * width)))
            margin_y = max(18, int(round(0.40 * height)))
            rx = max(0, x - margin_x)
            ry = max(0, y - margin_y)
            rx1 = min(self.width, x + width + margin_x)
            ry1 = min(self.height, y + height + margin_y)
            if rx1 <= rx or ry1 <= ry:
                return None

            rhx0 = max(0, int(math.floor(rx * sx)))
            rhy0 = max(0, int(math.floor(ry * sy)))
            rhx1 = min(self.half_width, int(math.ceil(rx1 * sx)))
            rhy1 = min(self.half_height, int(math.ceil(ry1 * sy)))
            if rhx1 <= rhx0 or rhy1 <= rhy0:
                return None

            target_mask = self._mask_for_region(
                target, (rx, ry, rx1 - rx, ry1 - ry),
                (rhx0, rhy0, rhx1 - rhx0, rhy1 - rhy0), dilate=9
            )
            ring_mask = np.where(target_mask > 0, 0, 255).astype(np.uint8)
            ring = self._depth_from_mask(
                self.disparity[rhy0:rhy1, rhx0:rhx1], ring_mask, "ring"
            )
            if ring is None or ring["valid_ratio"] < config.DEPTH_MIN_RING_RATIO:
                return None
            result = ring

        u, v = target["centroid"]
        point_x, point_y, depth_z = self.point_from_pixel(u, v, result["Z"])
        distance = math.sqrt(point_x * point_x + point_y * point_y
                             + depth_z * depth_z)

        return {
            "label": target["label"],
            "display": target["display"],
            "u": float(u),
            "v": float(v),
            "X": float(point_x),
            "Y": float(point_y),
            "Z": float(depth_z),
            "distance": float(distance),
            "disparity": result["disparity"],
            "valid_pixels": result["valid_pixels"],
            "valid_ratio": result["valid_ratio"],
            "mad_m": result["mad_m"],
            "source": result["source"],
            "confidence": result["confidence"],
        }

    def disparity_visualization(self):
        source = (
            self._viz_disparity if self._viz_disparity is not None
            else self.disparity
        )
        if source is None:
            return None
        valid = source > 0
        output = np.zeros_like(source, dtype=np.float32)
        if np.any(valid):
            maximum = float(source[valid].max())
            if maximum > 0.0:
                output[valid] = source[valid] * (255.0 / maximum)
        output = np.clip(output, 0.0, 255.0).astype(np.uint8)
        return cv2.applyColorMap(output, cv2.COLORMAP_JET)

    def depth_at_roi(self, u, v, size=30):
        """Kedalaman pada ROI persegi di sekitar piksel terrektifikasi."""
        if self.disparity is None:
            raise RuntimeError("panggil compute() sebelum depth_at_roi()")

        half_size = max(2, int(round(size * self.scale)))
        hu = u * self.scale
        hv = v * self.scale
        x0 = max(0, int(round(hu)) - half_size // 2)
        y0 = max(0, int(round(hv)) - half_size // 2)
        x1 = min(self.half_width, x0 + half_size)
        y1 = min(self.half_height, y0 + half_size)

        roi = self.disparity[y0:y1, x0:x1]
        values = roi[roi > 0]
        if values.size < config.DEPTH_MIN_PIXELS:
            return None

        limit = float(self.num_disparities - 1)
        median_disparity = float(np.median(values))
        if median_disparity >= limit - config.DEPTH_MIN_DISPARITY_MARGIN:
            return None

        median_z = float(
            np.median(self.fx * self.baseline * self.scale
                      / values.astype(np.float64))
        )
        if not (config.DEPTH_MIN_RANGE_M <= median_z
                <= config.DEPTH_MAX_RANGE_M):
            return None

        point_x, point_y, depth_z = self.point_from_pixel(u, v, median_z)
        return {
            "u": float(u),
            "v": float(v),
            "X": float(point_x),
            "Y": float(point_y),
            "Z": float(depth_z),
            "disparity": median_disparity,
            "valid_pixels": int(values.size),
            "valid_ratio": values.size / float(max(1, roi.size)),
        }
