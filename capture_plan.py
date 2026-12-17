#!/usr/bin/env python3
"""Rencana pose checkerboard untuk dataset kalibrasi stereo.

Tujuan: memastikan papan pernah muncul di tepi/sudut gambar dan pada jarak
yang bervariasi. Tanpa sebaran ini, koefisien distorsi lensa tidak bisa
diestimasi dan rektifikasi bisa rusak walau RMS terlihat kecil.
"""

CAPTURE_PLAN = (
    "tengah, dekat (~0.4 m), tegak",
    "tengah, sedang (~0.7 m), tegak",
    "tengah, jauh (~1.2 m), tegak",
    "kiri atas, sedang, miring kiri ~20 deg",
    "kanan atas, sedang, miring kanan ~20 deg",
    "kiri bawah, sedang, miring kiri ~20 deg",
    "kanan bawah, sedang, miring kanan ~20 deg",
    "tengah, dekat, putar (roll) +30 deg",
    "tengah, dekat, putar (roll) -30 deg",
    "kiri tengah, dekat, hadap kiri ~25 deg",
    "kanan tengah, dekat, hadap kanan ~25 deg",
    "atas tengah, sedang, hadap atas ~25 deg",
    "bawah tengah, sedang, hadap bawah ~25 deg",
    "sudut kiri atas, dekat",
    "sudut kanan atas, dekat",
    "sudut kiri bawah, dekat",
    "sudut kanan bawah, dekat",
    "tengah, sedang, hadap kiri ~35 deg",
    "tengah, sedang, hadap kanan ~35 deg",
    "kiri tengah, sedang, hadap atas ~30 deg",
    "kanan tengah, sedang, hadap bawah ~30 deg",
    "tengah, jauh, putar (roll) +20 deg",
    "tengah, jauh, putar (roll) -20 deg",
    "kiri atas, jauh, miring",
    "kanan bawah, jauh, miring",
)


def suggestion(index):
    if 0 <= index < len(CAPTURE_PLAN):
        return CAPTURE_PLAN[index]
    return "posisi bebas (tetap di tepi/sudut dan jarak bervariasi)"
