"""Klasifikasi akhir D1-D4 (versi A Step 20 notebook _26: 9 ciri, regresi logistik ordinal).

Aturan sama dengan classify_final_A:
1. Bila ada ciri yang kosong, kelas "tidak tersedia".
2. D4 bila rasio kortikal < batas D4 (D4 hanya dari rasio kortikal).
3. Selain itu skor z = sum(b_j * (x_j - mu_j) / sd_j); D1 bila z < tau1, D2 bila z < tau2, selain itu D3.

Probabilitas kumulatif-logit (P(D1) = sigmoid(tau1 - z), dst.) ditampilkan sebagai informasi. Kelas tetap
ditentukan aturan ambang di atas, sama dengan notebook.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

KELAS = ["D1", "D2", "D3", "D4"]

NAMA_CIRI = {
    "Cortical_Ratio_%": "Rasio kortikal (%)",
    "Trab_Rel": "Trab_Rel (trabekular / kortikal)",
    "Tex_Strand_Frac": "Fraksi serabut",
    "Tex_Cover": "Cakupan serabut",
    "Tex_Void_Max": "Ruang gelap terbesar (px)",
    "Tex_Dark_Ratio": "Rasio gelap / serabut",
    "Tex_Dark_Soft": "Kegelapan terhadap jaringan lunak",
    "Tex_Dark_Depth": "Kedalaman gelap",
    "Tex_VeryDark_Frac": "Fraksi sangat gelap",
}


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


class PengklasifikasiAkhir:
    def __init__(self, path: Path):
        self.path = Path(path)
        spec = json.loads(self.path.read_text(encoding="utf-8"))
        self.spec = spec
        self.fitur = list(spec["fitur"])
        self.mu = [float(v) for v in spec["mu"]]
        self.sd = [float(v) for v in spec["sd"]]
        self.b = [float(v) for v in spec["b"]]
        self.t1, self.t2 = float(spec["t1"]), float(spec["t2"])
        self.batas_d4 = float(spec["batas_D4_rasio_kortikal"])
        if not (len(self.fitur) == len(self.mu) == len(self.sd) == len(self.b)) or self.fitur[0] != "Cortical_Ratio_%":
            raise ValueError(f"Spesifikasi pengklasifikasi tidak valid: {self.path}")
        if not self.t1 < self.t2:
            raise ValueError("tau1 harus lebih kecil dari tau2")
        # rasio kortikal efektif: r_eff = mu_kortikal + z / a, a = b_kortikal / sd_kortikal (Step 14g bagian 4)
        self._a = self.b[0] / self.sd[0]

    @property
    def ambang_rasio_efektif(self) -> dict:
        return {"D1_bila_lebih_dari": self.mu[0] + self.t1 / self._a, "D2_bila_lebih_dari": self.mu[0] + self.t2 / self._a}

    def prediksi(self, ciri: dict) -> dict:
        x = [ciri.get(f) for f in self.fitur]
        kosong = [f for f, v in zip(self.fitur, x) if v is None or (isinstance(v, float) and math.isnan(v))]
        if kosong:
            return {"kelas": None, "status": "fitur_tidak_lengkap", "ciri_kosong": kosong}
        zs = [(xi - m) / s for xi, m, s in zip(x, self.mu, self.sd)]
        kontrib = [bi * zi for bi, zi in zip(self.b, zs)]
        z = sum(kontrib)
        idx = int(z >= self.t1) + int(z >= self.t2)
        f1, f2 = _sigmoid(self.t1 - z), _sigmoid(self.t2 - z)
        prob = {"D1": f1, "D2": f2 - f1, "D3": 1.0 - f2}
        rasio = float(x[0])
        if rasio < self.batas_d4:
            kelas, aturan = "D4", "batas_D4"
        else:
            kelas, aturan = KELAS[idx], "ordinal"
        return {
            "kelas": kelas,
            "status": "diklasifikasi",
            "aturan": aturan,
            "skor_z": z,
            "kelas_ordinal": KELAS[idx],
            "probabilitas_ordinal": prob,
            "rasio_efektif": self.mu[0] + z / self._a,
            "kontribusi": [
                {"fitur": f, "nama": NAMA_CIRI.get(f, f), "nilai": xi, "z": zi, "bobot": bi, "kontribusi": ci}
                for f, xi, zi, bi, ci in zip(self.fitur, x, zs, self.b, kontrib)
            ],
        }

    def ringkasan(self) -> dict:
        return {
            "fitur": [{"kode": f, "nama": NAMA_CIRI.get(f, f)} for f in self.fitur],
            "tau1": self.t1, "tau2": self.t2, "batas_D4_rasio_kortikal": self.batas_d4,
            "ambang_rasio_efektif": self.ambang_rasio_efektif,
            "sumber": self.spec.get("sumber"),
            "evaluasi_loso": self.spec.get("evaluasi_loso"),
        }
