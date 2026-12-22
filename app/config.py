"""Lokasi berkas model. Bisa diganti lewat variabel lingkungan."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "model"

BOBOT_YOLO = Path(os.environ.get("TA_BOBOT_YOLO", MODEL_DIR / "best.pt"))
PENGKLASIFIKASI = Path(os.environ.get("TA_PENGKLASIFIKASI", MODEL_DIR / "final_classifier.json"))
MASK_SETTINGS = Path(os.environ.get("TA_MASK_SETTINGS", MODEL_DIR / "mask_settings.json"))
CONTOH_DIR = Path(os.environ.get("TA_CONTOH", ROOT / "contoh"))
STATIC_DIR = ROOT / "static"

# Ukuran satu piksel citra ekspor irisan koronal, menurut aplikasi pembaca citra CBCT.
# Hanya untuk menampilkan ukuran dalam mm; ciri dan batas luas tetap dihitung dalam piksel.
UKURAN_PIKSEL_MM = float(os.environ.get("TA_UKURAN_PIKSEL_MM", 0.3))

MAKS_UKURAN_UNGGAH = 20 * 1024 * 1024   # 20 MB
EKSTENSI_CITRA = {".bmp", ".png", ".jpg", ".jpeg", ".tif", ".tiff"}
