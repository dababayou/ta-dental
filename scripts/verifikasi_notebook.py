"""Bandingkan keluaran pipeline prototipe dengan keluaran notebook run final (_26).

Pemakaian (dari folder ta-dental):
    .venv/Scripts/python scripts/verifikasi_notebook.py <dental_bone_metrics.csv> <folder citra> [<folder citra> ...]

CSV acuan: dental_bone_metrics.csv dari Step 14 notebook _26 (satu baris per objek alveolar).
Untuk tiap citra yang ada di CSV, pipeline dijalankan dengan bobot di model/best.pt, lalu dibandingkan:
jumlah objek, luas (px), rasio kortikal, Trab_Rel, 7 ciri tekstur, dan kelas model akhir
(kelas dari ciri lokal dibandingkan kelas dari ciri CSV, keduanya dengan pengklasifikasi yang sama).
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.stdout.reconfigure(encoding="utf-8")

from PIL import Image  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from app import config  # noqa: E402
from app.klasifikasi import PengklasifikasiAkhir  # noqa: E402
from app.pipeline import INFER_CONF, MIN_ALVEOLAR_AREA_PX, MaskSettings, ekstrak_objek  # noqa: E402

CIRI = ["Cortical_Ratio_%", "Trab_Rel", "Tex_Strand_Frac", "Tex_Cover", "Tex_Void_Max", "Tex_Dark_Ratio", "Tex_Dark_Soft",
        "Tex_Dark_Depth", "Tex_VeryDark_Frac"]
LUAS = {"alveolar": "Alveolar_Area_px", "kortikal": "Cortical_Area_px", "trabekular": "Trabecular_Area_px"}


def f(v):
    return None if v in ("", None) else float(v)


def main():
    csv_path, folders = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    acuan = defaultdict(dict)
    for r in csv.DictReader(open(csv_path, encoding="utf-8")):
        acuan[r["Image_Name"]][int(r["Object_Index"])] = r
    paths = [p for d in folders for p in sorted(d.glob("*")) if p.name in acuan]
    print(f"Bobot: {config.BOBOT_YOLO}")
    print(f"Citra yang ada di CSV acuan: {len(paths)}")
    model = YOLO(str(config.BOBOT_YOLO))
    ms = MaskSettings.load(config.MASK_SETTINGS)
    clf = PengklasifikasiAkhir(config.PENGKLASIFIKASI)

    n_img_sama_jumlah = 0
    n_obj = 0
    sama_luas = 0
    maks_beda = {c: 0.0 for c in CIRI}
    sama_ciri = {c: 0 for c in CIRI}
    kelas_sama = kelas_n = 0
    contoh_beda = []
    for p in paths:
        res = model.predict(Image.open(p).convert("RGB"), conf=INFER_CONF, verbose=False)[0]
        hs = ekstrak_objek(res, ms)
        ref = acuan[p.name]
        if len(hs.objek) == len(ref):
            n_img_sama_jumlah += 1
        else:
            contoh_beda.append(f"{p.name}: objek lokal {len(hs.objek)}, CSV {len(ref)}")
        for o in hs.objek:
            r = ref.get(o.no)
            if r is None:
                continue
            n_obj += 1
            if all(o.luas[k] == int(r[v]) for k, v in LUAS.items()):
                sama_luas += 1
            elif len(contoh_beda) < 15:
                contoh_beda.append(f"{p.name} objek {o.no}: luas lokal {[o.luas[k] for k in LUAS]}, CSV {[r[v] for v in LUAS.values()]}")
            for c in CIRI:
                a, b = o.ciri.get(c), f(r[c])
                if a is None and b is None:
                    sama_ciri[c] += 1
                elif a is not None and b is not None:
                    d = abs(a - b)
                    maks_beda[c] = max(maks_beda[c], d)
                    sama_ciri[c] += d < 1e-9
            if o.luas["alveolar"] >= MIN_ALVEOLAR_AREA_PX:
                k_lok = clf.prediksi(o.ciri).get("kelas")
                k_csv = clf.prediksi({c: f(r[c]) for c in CIRI}).get("kelas")
                kelas_n += 1
                kelas_sama += k_lok == k_csv
    print(f"Citra dengan jumlah objek sama: {n_img_sama_jumlah} dari {len(paths)}")
    print(f"Objek dibandingkan: {n_obj}; luas alveolar/kortikal/trabekular identik: {sama_luas}")
    print("Ciri identik (setelah pembulatan notebook) dan selisih maksimum:")
    for c in CIRI:
        print(f"  {c:18s} identik {sama_ciri[c]:4d} dari {n_obj}, selisih maks {maks_beda[c]:.4f}")
    print(f"Kelas model akhir (objek >= {MIN_ALVEOLAR_AREA_PX} px): sama pada {kelas_sama} dari {kelas_n}")
    if contoh_beda:
        print("Contoh perbedaan:")
        for s in contoh_beda[:15]:
            print("  " + s)


if __name__ == "__main__":
    main()
