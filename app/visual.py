"""Lapisan gambar untuk antarmuka: citra asli, isian mask (PNG transparan), dan kontur per objek (koordinat untuk SVG)."""
import base64
import io

import cv2
import numpy as np
from PIL import Image

# Warna sama dengan render_bone_overlay notebook (Step 11): kortikal oranye, trabekular sian.
WARNA_KORTIKAL = (255, 140, 0)
WARNA_TRABEKULAR = (0, 220, 255)
WARNA_ALV_MENTAH = (255, 64, 160)
WARNA_TRAB_MENTAH = (64, 128, 255)
ALPHA = 150


def png_data_url(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def lapisan_mask(shape, pasangan) -> np.ndarray:
    """RGBA transparan. pasangan = [(mask boolean, warna RGB), ...], yang belakangan menimpa yang awal."""
    h, w = shape
    out = np.zeros((h, w, 4), np.uint8)
    for m, warna in pasangan:
        out[m] = (*warna, ALPHA)
    return out


def kontur(mask: np.ndarray) -> list:
    """Kontur luar sebagai daftar poligon [[x, y], ...] di tengah piksel (untuk SVG dengan viewBox ukuran citra)."""
    cs, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [[[float(p[0][0]) + 0.5, float(p[0][1]) + 0.5] for p in c] for c in cs if len(c) >= 3]
