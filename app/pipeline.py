"""Segmentasi, pascaproses mask, dan ekstraksi ciri satu citra.

Port dari notebook run final `latest_dental_segmentation_classification_updated_26 (1).ipynb`:
- Step 11 (cell 28): mask_to_original, alveolar_union_region, assign_trab_to_alveolar, build_alveolar,
  fill_mask_holes, refine_trab_mask, trabecular_relative_density, trabecular_texture_features.
- Step 14 (cell 44): INFER_CONF = 0.15, MIN_ALVEOLAR_AREA_PX = 1500, pembulatan nilai ciri.

Hanya jalur yang aktif pada konfigurasi akhir (`model/mask_settings.json`) yang disalin:
ALV_MODE = union, USE_MASK_REFINEMENT = True, USE_BG_TRIM = False, CONNECT_COR_PX = 0,
USE_BOTTOM_CORRECTION = False. Fungsi yang disalin tidak diubah logikanya, agar nilai ciri sama
dengan notebook. Pengaturan lain yang tidak didukung ditolak saat program dimulai.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Konstanta Step 11 dan Step 14 (nilai bawaan notebook). Pengaturan mask dimuat dari mask_settings.json.
INFER_CONF = 0.15
MIN_ALVEOLAR_AREA_PX = 1500
MIN_TRAB_PX = 30
NORM_FOV_MIN = 5

TEX_SMOOTH_SIGMA = 1.0
TEX_ERODE_PX = 1
TEX_TILE_PX = 8
TEX_TILE_MIN_COVER = 0.6
TEX_TILE_MIN_STRAND = 0.2
TEX_SOFT_BAND_PX = 12
TEX_DARK_FRAC_REF = 0.5
TEX_FEATURES = ("Tex_Strand_Frac", "Tex_Cover", "Tex_Void_Max", "Tex_Dark_Ratio", "Tex_Dark_Soft", "Tex_Dark_Depth", "Tex_VeryDark_Frac",
                "Trab_Dark_Frac", "Trab_CV", "Cort_Width_norm")

MASK_REFINE_WIDTH_Q = 75
MASK_REFINE_KEEP_FRAC = 0.15
HULL_CLOSE_PX = 9                # close_kernel_size bawaan extract_bone_structures_per_instance


@dataclass
class MaskSettings:
    ALV_MODE: str = "union"
    ALV_UNION_CLOSE_PX: float = 9
    ALV_UNION_LINK_PX: float = 6
    ALV_UNION_MIN_FRAG: float = 0.05
    USE_MASK_REFINEMENT: bool = True
    MASK_REFINE_MIN_CORT_PX: float = 1.5
    MASK_REFINE_MIN_CORT_REL: float = 0.0
    MASK_REFINE_OPEN_PX: float = 3
    USE_BG_TRIM: bool = False
    CONNECT_COR_PX: float = 0.0
    sumber: str = "nilai bawaan"
    waktu: str | None = None

    @classmethod
    def load(cls, path: Path) -> "MaskSettings":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        s = cls(**{k: data[k] for k in cls.__dataclass_fields__ if k in data and k not in ("sumber", "waktu")})
        s.sumber, s.waktu = Path(path).name, data.get("waktu")
        if s.ALV_MODE not in ("union", "hull"):
            raise ValueError(f"ALV_MODE {s.ALV_MODE} tidak dikenal")
        if s.USE_BG_TRIM or float(s.CONNECT_COR_PX) > 0:
            raise ValueError("USE_BG_TRIM dan CONNECT_COR_PX tidak dipakai pada run final dan tidak disalin ke prototipe")
        return s


# ---------------------------------------------------------------------------
# Fungsi Step 11 (disalin dari notebook, parameter global diganti argumen)

def mask_to_original(mask_small, img_h, img_w):
    """Kembalikan mask YOLO (ukuran input letterbox) ke koordinat citra asli. Sama dengan Step 11."""
    mh, mw = mask_small.shape[:2]
    if (mh, mw) == (img_h, img_w):
        return mask_small > 0.5
    gain = min(mh / img_h, mw / img_w)
    pad_w = (mw - round(img_w * gain)) / 2
    pad_h = (mh - round(img_h * gain)) / 2
    top, left = round(pad_h - 0.1), round(pad_w - 0.1)
    crop = mask_small[top:top + round(img_h * gain), left:left + round(img_w * gain)].astype(np.float32)
    interp = cv2.INTER_AREA if mh > img_h else cv2.INTER_LINEAR
    return cv2.resize(crop, (img_w, img_h), interpolation=interp) > 0.5


def fill_mask_holes(binary_mask, close_kernel_size=9, solidity_threshold=0.6, use_hull_fallback=True):
    """Mode lama (hull). Dipakai hanya bila mode union tidak menemukan trabekular yang menyentuh alveolar."""
    mask_uint8 = (binary_mask > 0).astype(np.uint8) * 255
    if close_kernel_size and close_kernel_size > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_kernel_size, close_kernel_size))
        mask_uint8 = cv2.morphologyEx(mask_uint8, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(mask_uint8) > 0
    filled_mask = np.zeros_like(mask_uint8)
    cv2.drawContours(filled_mask, contours, -1, 255, thickness=cv2.FILLED)
    if use_hull_fallback:
        largest = max(contours, key=cv2.contourArea)
        contour_area = cv2.contourArea(largest)
        hull = cv2.convexHull(largest)
        hull_area = cv2.contourArea(hull)
        solidity = contour_area / hull_area if hull_area > 0 else 0.0
        if solidity < solidity_threshold:
            all_points = np.vstack([c.reshape(-1, 2) for c in contours])
            combined_hull = cv2.convexHull(all_points)
            hull_mask = np.zeros_like(mask_uint8)
            cv2.drawContours(hull_mask, [combined_hull], -1, 255, thickness=cv2.FILLED)
            filled_mask = hull_mask
    return filled_mask > 0


def compute_shape_metrics(binary_mask):
    mask_uint8 = (binary_mask > 0).astype(np.uint8) * 255
    contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0, 0.0
    largest = max(contours, key=cv2.contourArea)
    contour_area = cv2.contourArea(largest)
    hull = cv2.convexHull(largest)
    hull_area = cv2.contourArea(hull)
    solidity = contour_area / hull_area if hull_area > 0 else 0.0
    x, y, w, h = cv2.boundingRect(largest)
    aspect_ratio = max(w, h) / max(1, min(w, h))
    return round(solidity, 3), round(aspect_ratio, 2)


def _alv_se(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(size), int(size)))


def alveolar_union_region(mask_alv, trab_full, close_px, link_px, min_frag_frac):
    """Alveolar padat tanpa convex hull untuk satu objek (Step 11)."""
    a = np.asarray(mask_alv, dtype=bool)
    tf = np.asarray(trab_full, dtype=bool)
    if not a.any():
        return None
    n, lab, st, _ = cv2.connectedComponentsWithStats(a.astype(np.uint8), connectivity=8)
    if n > 1:
        big = int(st[1:, cv2.CC_STAT_AREA].max())
        a = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_frag_frac * big])
    near = cv2.dilate(a.astype(np.uint8), _alv_se(2 * int(link_px) + 1)).astype(bool)
    n, lab = cv2.connectedComponents(tf.astype(np.uint8), connectivity=8)
    mine = np.isin(lab, [i for i in range(1, n) if np.logical_and(near, lab == i).any()])
    if not mine.any():
        return None
    u = np.logical_or(a, mine).astype(np.uint8)
    if close_px and close_px > 1:
        u = cv2.morphologyEx(u, cv2.MORPH_CLOSE, _alv_se(close_px))
    cs, _ = cv2.findContours(u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    full = np.zeros(u.shape, np.uint8)
    cv2.drawContours(full, [max(cs, key=cv2.contourArea)], -1, 1, thickness=cv2.FILLED)
    return full.astype(bool), a, mine


def assign_trab_to_alveolar(alv_masks, trab_full, link_px):
    """Tiap komponen trabekular dimiliki satu objek alveolar: kontak terbanyak, seri dipecah luas alveolar (Step 11)."""
    trab = np.asarray(trab_full, dtype=bool)
    owned = [np.zeros(trab.shape, dtype=bool) for _ in alv_masks]
    n, lab = cv2.connectedComponents(trab.astype(np.uint8), connectivity=8)
    if n <= 1 or not alv_masks:
        return owned
    near = [cv2.dilate(np.asarray(a, dtype=bool).astype(np.uint8), _alv_se(2 * int(link_px) + 1)).astype(bool) for a in alv_masks]
    areas = [int(np.sum(a)) for a in alv_masks]
    for c in range(1, n):
        comp = lab == c
        score = [int(np.logical_and(comp, nr).sum()) for nr in near]
        if max(score) == 0:
            continue
        best = max(range(len(score)), key=lambda j: (score[j], areas[j]))
        owned[best] = np.logical_or(owned[best], comp)
    return owned


def build_alveolar(mask_alv, trab_full, ms: MaskSettings, trab_owned=None):
    """(alveolar padat, alveolar mentah yang dipakai, trabekular objek, mode terpakai). Union kembali ke hull bila tidak ada trabekular yang menyentuh."""
    if ms.ALV_MODE == "union":
        r = alveolar_union_region(mask_alv, trab_full if trab_owned is None else trab_owned,
                                  ms.ALV_UNION_CLOSE_PX, ms.ALV_UNION_LINK_PX, ms.ALV_UNION_MIN_FRAG)
        if r is not None:
            return r[0], r[1], r[2], "union"
    return fill_mask_holes(mask_alv, close_kernel_size=HULL_CLOSE_PX), np.asarray(mask_alv, dtype=bool), trab_full, "hull"


def _clean_trab(m, open_px, keep_frac):
    out = m.astype(np.uint8)
    if open_px and open_px > 1:
        out = cv2.morphologyEx(out, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(open_px), int(open_px))))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    if n <= 1:
        return np.zeros(m.shape, dtype=bool)
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= keep_frac * areas.max()]
    out = np.isin(lab, keep).astype(np.uint8)
    cnts, _ = cv2.findContours(out, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(out)
    cv2.drawContours(filled, cnts, -1, 1, thickness=cv2.FILLED)
    return filled.astype(bool)


def distance_to_outside(mask_alv):
    pad = np.pad(np.asarray(mask_alv, dtype=bool).astype(np.uint8), 1)
    return cv2.distanceTransform(pad, cv2.DIST_L2, 5)[1:-1, 1:-1]


def cortical_width_profile(mask_alv, mask_trab):
    alv = np.asarray(mask_alv, dtype=bool)
    trab = np.asarray(mask_trab, dtype=bool)
    er = cv2.erode(alv.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    edge = np.logical_and(alv, np.logical_not(er))
    if not trab.any() or not edge.any():
        return np.zeros(0, dtype=np.float32)
    d = cv2.distanceTransform(np.logical_not(trab).astype(np.uint8), cv2.DIST_L2, 5)
    return d[edge].astype(np.float32)


def refine_trab_mask(mask_trab, mask_full_alv, ms: MaskSettings, min_trab_px=MIN_TRAB_PX):
    """Perbaikan trabekular: buang lengan sempit, satu daerah utama, kulit kortikal minimum (Step 11). Mengembalikan (mask, info)."""
    min_cort_px, open_px = ms.MASK_REFINE_MIN_CORT_PX, ms.MASK_REFINE_OPEN_PX
    keep_frac, min_cort_rel = MASK_REFINE_KEEP_FRAC, ms.MASK_REFINE_MIN_CORT_REL
    alv = np.asarray(mask_full_alv, dtype=bool)
    t0 = np.logical_and(np.asarray(mask_trab, dtype=bool), alv)
    info = {"shell_px": 0.0, "applied": False, "removed_px": 0, "area_before": int(t0.sum()), "area_after": int(t0.sum())}
    if t0.sum() < min_trab_px or alv.sum() == 0:
        return t0, info
    t = _clean_trab(t0, open_px, keep_frac)
    shell = float(min_cort_px or 0.0)
    if min_cort_rel and min_cort_rel > 0:
        w = cortical_width_profile(alv, t)
        if w.size:
            shell = max(shell, float(min_cort_rel) * float(np.percentile(w, MASK_REFINE_WIDTH_Q)))
    info["shell_px"] = round(shell, 2)
    if shell > 0:
        t = np.logical_and(t, distance_to_outside(alv) > shell)
        t = _clean_trab(t, open_px, keep_frac)
    if t.sum() < min_trab_px:
        return t0, info
    info.update(applied=True, removed_px=int(t0.sum() - t.sum()), area_after=int(t.sum()))
    return t, info


def trabecular_relative_density(gray, mask_trab, mask_cortical):
    """Trab_Rel = rata-rata intensitas trabekular / rata-rata intensitas kortikal."""
    if gray is None or int(np.sum(mask_trab)) < MIN_TRAB_PX or int(np.sum(mask_cortical)) == 0:
        return None
    return float(gray[mask_trab].mean() / max(float(gray[mask_cortical].mean()), 1e-6))


def _otsu_threshold(values, bins=128):
    v = np.asarray(values, dtype=float)
    hist, edges = np.histogram(v, bins=bins)
    p = hist / max(hist.sum(), 1)
    mids = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p)
    m0 = np.cumsum(p * mids)
    with np.errstate(divide="ignore", invalid="ignore"):
        sb = (m0[-1] * w0 - m0) ** 2 / (w0 * (1 - w0))
    sb[~np.isfinite(sb)] = -1
    return float(edges[int(np.argmax(sb)) + 1])


def trabecular_texture_maps(gray, mask_trab):
    m = np.asarray(mask_trab, dtype=bool)
    m_in = m
    if TEX_ERODE_PX > 0:
        k = np.ones((2 * TEX_ERODE_PX + 1, 2 * TEX_ERODE_PX + 1), np.uint8)
        m_in = cv2.erode(m.astype(np.uint8), k).astype(bool)
        if int(m_in.sum()) < MIN_TRAB_PX:
            m_in = m
    if gray is None or int(m_in.sum()) < MIN_TRAB_PX:
        return None
    g = np.asarray(gray, dtype=np.float32)
    gs = cv2.GaussianBlur(g, (0, 0), TEX_SMOOTH_SIGMA) if TEX_SMOOTH_SIGMA > 0 else g
    thr = _otsu_threshold(gs[m_in])
    return {"mask": m_in, "smooth": gs, "thr": thr, "strand": m_in & (gs >= thr), "marrow": m_in & (gs < thr)}


def trabecular_texture_features(gray, mask_trab, mask_alv, mask_cortical, maps=None):
    """Ciri tekstur Otsu (Step 11). Nilai None bila tidak dapat dihitung."""
    out = {f: None for f in TEX_FEATURES}
    if gray is None:
        return out
    g = np.asarray(gray, dtype=np.float32)
    m_t, m_a, m_c = (np.asarray(x, dtype=bool) for x in (mask_trab, mask_alv, mask_cortical))
    a_area = int(m_a.sum())
    if a_area > 0 and m_c.any():
        cnts, _ = cv2.findContours(m_a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        perim = float(sum(cv2.arcLength(c, True) for c in cnts))
        out["Cort_Width_norm"] = float(m_c.sum()) / max(perim, 1.0) / np.sqrt(a_area)
    if int(m_t.sum()) >= MIN_TRAB_PX:
        gt_ = g[m_t]
        out["Trab_CV"] = float(gt_.std() / max(float(gt_.mean()), 1e-6))
        if m_c.any():
            out["Trab_Dark_Frac"] = float((gt_ < TEX_DARK_FRAC_REF * np.percentile(g[m_c], 90)).mean())
    mp = trabecular_texture_maps(g, m_t) if maps is None else maps
    if mp is None:
        return out
    m_in, gs, st, mr = mp["mask"], mp["smooth"], mp["strand"], mp["marrow"]
    out["Tex_Strand_Frac"] = float(st.sum() / m_in.sum())
    if st.any() and mr.any():
        out["Tex_Dark_Ratio"] = float(gs[mr].mean() / max(float(gs[st].mean()), 1e-6))
    if st.any():
        out["Tex_Dark_Depth"] = float(np.percentile(gs[m_in], 5) / max(float(gs[st].mean()), 1e-6))
    out["Tex_Void_Max"] = float(cv2.distanceTransform(mr.astype(np.uint8), cv2.DIST_L2, 3).max()) if mr.any() else 0.0
    k = 2 * TEX_SOFT_BAND_PX + 1
    band = cv2.dilate(m_a.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) & ~m_a & (g > NORM_FOV_MIN)
    if int(band.sum()) >= 20:
        soft = max(float(np.median(g[band])), 1e-6)
        out["Tex_Dark_Soft"] = float(np.percentile(gs[m_in], 10) / soft)
        out["Tex_VeryDark_Frac"] = float((gs[m_in] < soft).mean())
    ys, xs = np.where(m_in)
    T = TEX_TILE_PX
    y0, x0 = ys.min(), xs.min()
    hh, ww = ys.max() - y0 + 1, xs.max() - x0 + 1
    Hp, Wp = int(np.ceil(hh / T) * T), int(np.ceil(ww / T) * T)
    mm = np.zeros((Hp, Wp), bool)
    ss = np.zeros((Hp, Wp), bool)
    mm[:hh, :ww] = m_in[y0:y0 + hh, x0:x0 + ww]
    ss[:hh, :ww] = st[y0:y0 + hh, x0:x0 + ww]
    cov = mm.reshape(Hp // T, T, Wp // T, T).sum(axis=(1, 3)) / (T * T)
    stc = ss.reshape(Hp // T, T, Wp // T, T).sum(axis=(1, 3))
    valid = cov >= TEX_TILE_MIN_COVER
    if valid.any():
        frac = stc[valid] / np.maximum(mm.reshape(Hp // T, T, Wp // T, T).sum(axis=(1, 3))[valid], 1)
        out["Tex_Cover"] = float((frac >= TEX_TILE_MIN_STRAND).mean())
    return out


def _r(v, nd=4):
    return None if v is None else round(float(v), nd)


# ---------------------------------------------------------------------------
# Satu citra: inferensi dan ekstraksi per objek (setara extract_bone_structures_per_instance pada konfigurasi akhir)

@dataclass
class ObjekTulang:
    no: int
    conf: float
    kotak: list
    alveolar_mentah: np.ndarray
    alveolar: np.ndarray            # alveolar padat (mask akhir)
    trabekular: np.ndarray
    kortikal: np.ndarray
    luas: dict
    ciri: dict
    info: dict = field(default_factory=dict)

    @property
    def dievaluasi(self) -> bool:
        return self.luas["alveolar"] >= MIN_ALVEOLAR_AREA_PX


@dataclass
class HasilSegmentasi:
    gray: np.ndarray
    rgb: np.ndarray
    objek: list
    mentah_alveolar: list           # mask alveolar mentah per deteksi
    mentah_trabekular: np.ndarray   # gabungan mask trabekular mentah
    n_alveolar: int
    n_trabekular: int


def ekstrak_objek(result, ms: MaskSettings, gray_img=None) -> HasilSegmentasi:
    """Setara extract_bone_structures_per_instance (Step 11) dengan konfigurasi akhir.
    Urutan objek = urutan deteksi alveolar pada result (sama dengan Object_Index di dental_bone_metrics.csv)."""
    img_h, img_w = result.orig_shape
    orig = np.asarray(result.orig_img)
    if gray_img is None:
        gray_img = orig.astype(np.float32)
        if gray_img.ndim == 3:
            gray_img = gray_img.mean(axis=2)
    rgb = orig[..., ::-1].copy() if orig.ndim == 3 else np.stack([orig] * 3, axis=-1)
    trab_full = np.zeros((img_h, img_w), dtype=bool)
    if result.masks is None or len(result.masks) == 0:
        return HasilSegmentasi(gray_img, rgb, [], [], trab_full, 0, 0)

    boxes = result.boxes
    masks = result.masks.data.cpu().numpy()
    alv_idx, n_trab = [], 0
    for i, box in enumerate(boxes):
        nama = result.names[int(box.cls[0].cpu().numpy())].lower()
        if "alveolar" in nama:
            alv_idx.append(i)
        elif "trab" in nama:
            n_trab += 1
            trab_full = np.logical_or(trab_full, mask_to_original(masks[i], img_h, img_w))

    alv_pre = [mask_to_original(masks[i], img_h, img_w) for i in alv_idx]
    owned = assign_trab_to_alveolar(alv_pre, trab_full, ms.ALV_UNION_LINK_PX) if (ms.ALV_MODE == "union" and alv_pre) else None

    objek = []
    for k, idx in enumerate(alv_idx):
        raw = alv_pre[k]
        full, alv_used, trab_obj, mode = build_alveolar(raw, trab_full, ms, trab_owned=(owned[k] if owned is not None else None))
        solidity, aspect = compute_shape_metrics(raw)
        inner_hole = np.logical_and(full, np.logical_not(alv_used))
        trab = np.logical_and(trab_obj, full)
        fallback = False
        if np.sum(trab) == 0:
            trab, fallback = inner_hole, True
        else:
            trab = np.logical_or(trab, inner_hole)
        ref = {"applied": False, "shell_px": 0.0}
        if ms.USE_MASK_REFINEMENT:
            trab, ref = refine_trab_mask(trab, full, ms)
        kort = np.logical_and(full, np.logical_not(trab))

        c_area, t_area, a_area = int(kort.sum()), int(trab.sum()), int(full.sum())
        c_ratio = round((c_area / max(1, a_area)) * 100, 2) if a_area > 0 else 0
        trab_rel = trabecular_relative_density(gray_img, trab, kort)
        tex = trabecular_texture_features(gray_img, trab, full, kort)
        ciri = {"Cortical_Ratio_%": c_ratio, "Trab_Rel": _r(trab_rel), **{f: _r(v) for f, v in tex.items()}}

        objek.append(ObjekTulang(
            no=k + 1,
            conf=float(boxes[idx].conf[0].cpu().numpy()),
            kotak=[float(v) for v in boxes[idx].xyxy[0].cpu().numpy()],
            alveolar_mentah=raw, alveolar=full, trabekular=trab, kortikal=kort,
            luas={"alveolar": a_area, "kortikal": c_area, "trabekular": t_area, "alveolar_mentah": int(raw.sum())},
            ciri=ciri,
            info={"mode_alveolar": mode, "trabekular_dari_lubang": fallback, "perbaikan_trabekular": bool(ref["applied"]),
                  "solidity_mentah": solidity, "rasio_aspek": aspect,
                  "rasio_isi": round(a_area / max(1, int(raw.sum())), 3)},
        ))
    return HasilSegmentasi(gray_img, rgb, objek, alv_pre, trab_full, len(alv_idx), n_trab)
