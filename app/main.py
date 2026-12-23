"""Prototipe web: segmentasi YOLO26n-seg dan klasifikasi kualitas tulang alveolar D1-D4 dari irisan CBCT koronal 2D.

Jalankan dari folder ta-dental:
    .venv/Scripts/python -m uvicorn app.main:app --port 8000
lalu buka http://127.0.0.1:8000
"""
from __future__ import annotations

import hashlib
import io
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from . import config
from .klasifikasi import KELAS, PengklasifikasiAkhir
from .pipeline import INFER_CONF, MIN_ALVEOLAR_AREA_PX, MaskSettings, ekstrak_objek
from .visual import (WARNA_ALV_MENTAH, WARNA_KORTIKAL, WARNA_TRAB_MENTAH, WARNA_TRABEKULAR, kontur, lapisan_mask,
                     png_data_url)

S: dict = {}
_kunci = threading.Lock()


def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    from ultralytics import YOLO
    import ultralytics

    if not config.BOBOT_YOLO.exists():
        raise RuntimeError(f"Bobot YOLO tidak ditemukan: {config.BOBOT_YOLO}. Lihat model/README.md.")
    model = YOLO(str(config.BOBOT_YOLO))
    ta = getattr(model, "ckpt", {}) or {}
    S.update(
        model=model,
        ms=MaskSettings.load(config.MASK_SETTINGS),
        clf=PengklasifikasiAkhir(config.PENGKLASIFIKASI),
        info_bobot={
            "berkas": config.BOBOT_YOLO.name,
            "md5": _md5(config.BOBOT_YOLO),
            "run": (ta.get("train_args") or {}).get("name"),
            "versi_ultralytics_latih": ta.get("version"),
            "tanggal_latih": ta.get("date"),
            "kelas": list(model.names.values()),
        },
        versi_ultralytics=ultralytics.__version__,
    )
    # pemanasan agar permintaan pertama tidak lambat
    model.predict(Image.new("RGB", (266, 200)), conf=INFER_CONF, verbose=False)
    yield
    S.clear()


app = FastAPI(title="Prototipe Klasifikasi Kualitas Tulang Alveolar", lifespan=lifespan)


def label_nama_berkas(nama: str) -> list:
    """Label D1-D4 pada nama berkas dataset (pola sama dengan extract_ground_truth notebook)."""
    return re.findall(r"_(D[1-4])(?:_|\.)", nama)


def analisis(img: Image.Image, nama: str) -> dict:
    t0 = time.perf_counter()
    with _kunci:
        res = S["model"].predict(img, conf=INFER_CONF, verbose=False)[0]
    t1 = time.perf_counter()
    hs = ekstrak_objek(res, S["ms"])
    t2 = time.perf_counter()
    h, w = hs.gray.shape

    objek = []
    for o in hs.objek:
        if not o.dievaluasi:
            k = {"kelas": None, "status": "terlalu_kecil"}
        else:
            k = S["clf"].prediksi(o.ciri)
        objek.append({
            "no": o.no,
            "conf": o.conf,
            "kotak": o.kotak,
            "luas": o.luas,
            "ciri": o.ciri,
            "info": o.info,
            **k,
            "kontur": {"alveolar": kontur(o.alveolar), "trabekular": kontur(o.trabekular)},
        })
    t3 = time.perf_counter()

    akhir = lapisan_mask((h, w), [(o.kortikal, WARNA_KORTIKAL) for o in hs.objek]
                         + [(o.trabekular, WARNA_TRABEKULAR) for o in hs.objek])
    mentah = lapisan_mask((h, w), [(m, WARNA_ALV_MENTAH) for m in hs.mentah_alveolar] + [(hs.mentah_trabekular, WARNA_TRAB_MENTAH)])

    pesan = []
    if not hs.objek:
        pesan.append(f"Tidak ada objek alveolar terdeteksi pada ambang keyakinan {INFER_CONF}.")
    elif not any(x["status"] == "diklasifikasi" for x in objek):
        pesan.append("Ada deteksi, tetapi tidak ada objek yang dapat diklasifikasi.")
    if any(x["status"] == "terlalu_kecil" for x in objek):
        luas_mm2 = MIN_ALVEOLAR_AREA_PX * config.UKURAN_PIKSEL_MM ** 2
        pesan.append(f"Objek dengan luas alveolar < {MIN_ALVEOLAR_AREA_PX:,} px ({luas_mm2:g} mm²) dianggap terpotong dan tidak "
                     f"diklasifikasi.".replace(",", "."))
    if any(x["status"] == "fitur_tidak_lengkap" for x in objek):
        pesan.append("Sebagian fitur tidak dapat dihitung (trabekular terlalu kecil), sehingga kelas tidak tersedia.")

    hitung = {c: sum(1 for x in objek if x.get("kelas") == c) for c in KELAS}
    return {
        "berkas": nama,
        "ukuran": [w, h],
        "label_nama_berkas": label_nama_berkas(nama),
        "deteksi": {"alveolar": hs.n_alveolar, "trabekular": hs.n_trabekular},
        "jumlah_kelas": hitung,
        "objek": objek,
        "pesan": pesan,
        "citra": png_data_url(hs.rgb),
        "lapisan": {"akhir": png_data_url(akhir), "mentah": png_data_url(mentah)},
        "waktu_ms": {"inferensi": round(1000 * (t1 - t0), 1), "pascaproses_ciri": round(1000 * (t2 - t1), 1),
                     "klasifikasi": round(1000 * (t3 - t2), 1), "total": round(1000 * (time.perf_counter() - t0), 1)},
    }


def buka_citra(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "Berkas tidak dapat dibaca sebagai citra. Gunakan BMP, PNG, JPG, atau TIFF.")
    if img.mode in ("I;16", "I;16B", "I;16L", "I"):
        a = np.asarray(img, dtype=np.float32)
        lo, hi = float(a.min()), float(a.max())
        img = Image.fromarray(((a - lo) / max(hi - lo, 1e-6) * 255).astype(np.uint8))
    return img.convert("RGB")


@app.get("/api/info")
def info():
    ms = S["ms"]
    return {
        "bobot": S["info_bobot"],
        "versi_ultralytics": S["versi_ultralytics"],
        "ukuran_piksel_mm": config.UKURAN_PIKSEL_MM,
        "inferensi": {"conf": INFER_CONF, "luas_alveolar_min_px": MIN_ALVEOLAR_AREA_PX},
        "pascaproses": {"mode_alveolar": ms.ALV_MODE, "closing_px": ms.ALV_UNION_CLOSE_PX, "jarak_kaitan_px": ms.ALV_UNION_LINK_PX,
                        "serpihan_min": ms.ALV_UNION_MIN_FRAG, "perbaikan_trabekular": ms.USE_MASK_REFINEMENT,
                        "kulit_kortikal_min_px": ms.MASK_REFINE_MIN_CORT_PX, "opening_trabekular_px": ms.MASK_REFINE_OPEN_PX,
                        "sumber": ms.sumber, "waktu": ms.waktu},
        "pengklasifikasi": S["clf"].ringkasan(),
    }


@app.post("/api/analisis")
async def analisis_unggah(berkas: UploadFile = File(...)):
    data = await berkas.read()
    if len(data) > config.MAKS_UKURAN_UNGGAH:
        raise HTTPException(413, "Berkas terlalu besar (maksimum 20 MB).")
    if not data:
        raise HTTPException(400, "Berkas kosong.")
    img = buka_citra(data)
    return await run_in_threadpool(analisis, img, berkas.filename or "unggahan")   # agar server tetap responsif


def _daftar_contoh() -> dict:
    d = config.CONTOH_DIR
    if not d.is_dir():
        return {}
    return {p.name: p for p in sorted(d.iterdir()) if p.suffix.lower() in config.EKSTENSI_CITRA}


@app.get("/api/contoh")
def contoh():
    return [{"nama": n, "label": label_nama_berkas(n)} for n in _daftar_contoh()]


@app.get("/api/contoh/{nama}/gambar")
def contoh_gambar(nama: str):
    p = _daftar_contoh().get(nama)
    if p is None:
        raise HTTPException(404, "Contoh tidak ditemukan.")
    img = buka_citra(p.read_bytes())
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return Response(buf.getvalue(), media_type="image/png")


@app.post("/api/contoh/{nama}/analisis")
def contoh_analisis(nama: str):
    p = _daftar_contoh().get(nama)
    if p is None:
        raise HTTPException(404, "Contoh tidak ditemukan.")
    return analisis(buka_citra(p.read_bytes()), p.name)


@app.get("/")
def beranda():
    return FileResponse(config.STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=config.STATIC_DIR), name="static")
