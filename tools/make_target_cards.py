#!/usr/bin/env python3
"""Buat kartu target A4 siap cetak (ukuran fisik eksak).

Target (sesuai config.py):
  - Lingkaran merah, diameter 10 cm
  - Kotak hijau, sisi 10 cm
  - Segitiga biru, sisi 12 cm

Halaman A4; cetak pada 100% / "Actual size" (tanpa fit to page). Setelah
dicetak, ukur garis skala 10 cm di bawah target untuk memastikan skala benar.
Permukaan sebaiknya matte (kertas HVS biasa atau dilaminasi doff).

Contoh:
  python3 tools/make_target_cards.py --output targets
"""

from __future__ import print_function

import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, Rectangle

A4 = (8.27, 11.69)  # inci
CM = 1.0 / 2.54

TARGETS = (
    ("red_circle", "Lingkaran Merah - diameter 10 cm", "#d00000", "circle", 10.0),
    ("green_square", "Kotak Hijau - sisi 10 cm", "#009a44", "square", 10.0),
    ("blue_triangle", "Segitiga Biru - sisi 12 cm", "#0047ab", "triangle", 12.0),
)


def draw_target(ax, color, shape, size_cm, center=(0.0, 0.0)):
    cx, cy = center
    if shape == "circle":
        ax.add_patch(Circle((cx, cy), size_cm / 2.0, facecolor=color, edgecolor="none"))
    elif shape == "square":
        ax.add_patch(Rectangle(
            (cx - size_cm / 2.0, cy - size_cm / 2.0), size_cm, size_cm,
            facecolor=color, edgecolor="none",
        ))
    elif shape == "triangle":
        h = size_cm * (3.0 ** 0.5) / 2.0
        pts = [
            (cx, cy + h * 2.0 / 3.0),
            (cx - size_cm / 2.0, cy - h / 3.0),
            (cx + size_cm / 2.0, cy - h / 3.0),
        ]
        ax.add_patch(Polygon(pts, closed=True, facecolor=color, edgecolor="none"))


def make_card(path, label, color, shape, size_cm):
    fig = plt.figure(figsize=A4, dpi=150)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-10.5, 10.5)
    ax.set_ylim(-14.85, 14.85)  # rasio A4 dalam cm
    ax.set_aspect("equal")
    ax.axis("off")

    # Target di tengah halaman, sedikit ke atas agar ruang untuk label & skala.
    draw_target(ax, color, shape, size_cm, center=(0.0, 2.3))

    # Label di luar area target.
    ax.text(0.0, 12.9, label, ha="center", va="center", fontsize=15)
    ax.text(
        0.0, 12.0, "UAS AI for Robotics - kelompok 7 - cetak A4 skala 100%",
        ha="center", va="center", fontsize=8.5, color="#444444",
    )

    # Garis skala 10 cm untuk verifikasi hasil cetak.
    x0 = -5.0
    y0 = -9.8
    ax.plot([x0, x0 + 10.0], [y0, y0], color="black", linewidth=1.4)
    for i in range(11):
        h = 0.35 if i % 5 else 0.6
        ax.plot([x0 + i, x0 + i], [y0, y0 + h], color="black", linewidth=1.0)
    ax.text(0.0, y0 - 0.9, "Garis skala = 10,0 cm (verifikasi setelah cetak)",
            ha="center", va="top", fontsize=9)
    ax.text(
        0.0, -13.9,
        "Permukaan target harus matte. Jangan menutupi target dengan tulisan.\n"
        "Tempel di dinding/karton datar; latar di sekitar target harus bertekstur.",
        ha="center", va="center", fontsize=8, color="#444444",
    )

    fig.savefig(path, format="pdf")
    png_path = os.path.splitext(path)[0] + ".png"
    fig.savefig(png_path, format="png", dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="targets", help="Folder output")
    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    for name, label, color, shape, size_cm in TARGETS:
        pdf = os.path.join(args.output, "target_%s.pdf" % name)
        make_card(pdf, label, color, shape, size_cm)
        print("OK:", pdf)
    print("Cetak PDF pada kertas A4 dengan skala 100% (bukan fit to page).")


if __name__ == "__main__":
    main()
