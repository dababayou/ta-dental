"use strict";

const $ = (s, el = document) => el.querySelector(s);
const WARNA = { D1: "#1e6f35", D2: "#3d8b37", D3: "#b8620a", D4: "#c03636" };
const SVGNS = "http://www.w3.org/2000/svg";

let berkasDipilih = null;
let hasil = null;
let info = null;
let infoSiap = null;
let analisisAktif = 0;   // permintaan bisa tumpang tindih (mis. klik ganda pada contoh)

// ---------- format angka Indonesia ----------
function fmt(v, d = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return "-";
  return Number(v).toLocaleString("id-ID", { minimumFractionDigits: d, maximumFractionDigits: d });
}
const fmtInt = (v) => (v === null || v === undefined ? "-" : Number(v).toLocaleString("id-ID"));
const pct = (v, d = 1) => fmt(100 * v, d) + "%";

// ---------- ukuran fisik (1 piksel = info.ukuran_piksel_mm mm) ----------
const ukPiksel = () => (info && info.ukuran_piksel_mm) || null;
function fmtMM(v) {
  const r = Math.round(v * 10) / 10;
  return fmt(r, Number.isInteger(r) ? 0 : 1);
}
const mm2 = (px) => (ukPiksel() && px !== null && px !== undefined ? fmtMM(px * ukPiksel() ** 2) : "");
const mm = (px) => (ukPiksel() && px !== null && px !== undefined ? fmtMM(px * ukPiksel()) : "");
const luasPx = (px) => `${fmtInt(px)} px` + (mm2(px) ? ` (${mm2(px)} mm²)` : "");
const panjangPx = (px, d = 0) => `${fmt(px, d)} px` + (mm(px) ? ` (${mm(px)} mm)` : "");

function el(tag, attrs = {}, ...anak) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "html") e.innerHTML = v;
    else if (k === "style") e.style.cssText = v;
    else e.setAttribute(k, v);
  }
  for (const a of anak.flat()) if (a !== null && a !== undefined) e.append(a);
  return e;
}

// ---------- info model ----------
async function muatInfo() {
  try {
    const r = await fetch("/api/info");
    info = await r.json();
  } catch (e) {
    $("#info-model").innerHTML = "<dt>Status</dt><dd>server tidak menjawab</dd>";
    return;
  }
  const b = info.bobot, k = info.pengklasifikasi;
  const baris = [
    ["Segmentasi", "YOLO26n-seg"],
    ["Run bobot", b.run || b.berkas],
    ["MD5 bobot", (b.md5 || "").slice(0, 12)],
    ["Ultralytics", `${info.versi_ultralytics} (latih ${b.versi_ultralytics_latih || "?"})`],
    ["Ambang conf", fmt(info.inferensi.conf, 2)],
    ["Luas min.", luasPx(info.inferensi.luas_alveolar_min_px)],
    ["Ukuran piksel", info.ukuran_piksel_mm ? `${fmt(info.ukuran_piksel_mm, 1)} mm (citra ekspor)` : "-"],
    ["Klasifikasi", "Regresi logistik ordinal, 9 fitur"],
    ["τ1, τ2", `${fmt(k.tau1, 4)}; ${fmt(k.tau2, 4)}`],
    ["Batas D4", `rasio kortikal < ${fmt(k.batas_D4_rasio_kortikal, 3)}%`],
  ];
  $("#info-model").replaceChildren(...baris.flatMap(([a, v]) => [el("dt", {}, a), el("dd", {}, v)]));

  const ev = k.evaluasi_loso;
  if (ev) {
    const ukuran = [
      ["Akurasi", ev["akurasi_%"], 2, "%"],
      ["Balanced accuracy", ev["balanced_%"], 2, "%"],
      ["Macro F1", ev["macro_F1_%"], 2, "%"],
      ["Kappa", ev["kappa"], 3, ""],
      ["Kappa kuadratik", ev["kappa_kuadratik"], 3, ""],
      ["Akurasi D1-D3", ev["akurasi_D1-D3_%"], 2, "%"],
      ["Nested LOSO", ev["loso_bersarang_akurasi_%"], 2, "%"],
    ];
    $("#info-loso").replaceChildren(
      el("tr", {}, el("th", {}, "Ukuran"), el("th", { class: "r" }, "Nilai"), el("th", { class: "r" }, "Selang 95%")),
      ...ukuran.map(([n, v, d, s]) => el("tr", {},
        el("td", {}, n), el("td", { class: "r num" }, fmt(v[0], d) + s),
        el("td", { class: "r num" }, `${fmt(v[1], d)}-${fmt(v[2], d)}`))),
    );
    $("#info-loso-sumber").textContent =
      `${ev.n_objek} objek, ${ev.n_sesi} pasien. Tebakan kelas terbanyak ${fmt(ev["tebakan_kelas_terbanyak_%"], 2)}%. Sumber: ${ev.sumber}.`;
  }
  const p = info.pascaproses;
  const bm = [
    ["Mode alveolar", p.mode_alveolar === "union" ? "gabungan (union)" : p.mode_alveolar],
    ["Closing", panjangPx(p.closing_px)],
    ["Jarak kaitan", panjangPx(p.jarak_kaitan_px)],
    ["Serpihan min.", fmt(p.serpihan_min, 2)],
    ["Perbaikan trabekular", p.perbaikan_trabekular ? "aktif" : "mati"],
    ["Kulit kortikal min.", panjangPx(p.kulit_kortikal_min_px, 1)],
    ["Opening trabekular", panjangPx(p.opening_trabekular_px)],
    ["Sumber", `${p.sumber} (${p.waktu || "?"})`],
  ];
  $("#info-mask").replaceChildren(...bm.flatMap(([a, v]) => [el("dt", {}, a), el("dd", {}, v)]));
}

async function muatContoh() {
  try {
    const daftar = await (await fetch("/api/contoh")).json();
    if (!daftar.length) return;
    $("#card-contoh").hidden = false;
    $("#contoh").replaceChildren(...daftar.map((c) => {
      const b = el("button", { title: c.nama, type: "button" },
        el("img", { src: `/api/contoh/${encodeURIComponent(c.nama)}/gambar`, alt: c.nama, loading: "lazy" }),
        c.label.length ? el("span", {}, c.label.join("+")) : null);
      b.addEventListener("click", () => jalankan(() => fetch(`/api/contoh/${encodeURIComponent(c.nama)}/analisis`, { method: "POST" })));
      return b;
    }));
  } catch (e) { /* contoh tidak wajib */ }
}

// ---------- pilih berkas ----------
function pilihBerkas(f) {
  if (!f) return;
  berkasDipilih = f;
  $("#preview").hidden = false;
  $("#preview-name").textContent = `${f.name} (${fmtInt(Math.round(f.size / 1024))} KB)`;
  const img = $("#preview-img");
  img.src = URL.createObjectURL(f);
  img.onerror = () => { img.removeAttribute("src"); };   // BMP/TIFF mungkin tidak tampil di pratinjau browser
  $("#btn-analisis").disabled = false;
}

function pasangUnggah() {
  const dz = $("#dropzone");
  $("#file").addEventListener("change", (e) => pilihBerkas(e.target.files[0]));
  ["dragenter", "dragover"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((t) => dz.addEventListener(t, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
  dz.addEventListener("drop", (e) => pilihBerkas(e.dataTransfer.files[0]));
  $("#btn-analisis").addEventListener("click", () => {
    if (!berkasDipilih) return;
    const fd = new FormData();
    fd.append("berkas", berkasDipilih);
    jalankan(() => fetch("/api/analisis", { method: "POST", body: fd }));
  });
}

async function jalankan(kirim) {
  const btn = $("#btn-analisis");
  analisisAktif++;
  btn.disabled = true;
  btn.replaceChildren(el("span", { class: "spinner" }), "Menganalisis...");
  $("#galat").hidden = true;
  try {
    const r = await kirim();
    const data = await r.json().catch(() => ({}));
    if (!r.ok) throw new Error(data.detail || `Galat server (${r.status}).`);
    await infoSiap;
    hasil = data;
    tampilkan(hasil);
  } catch (e) {
    $("#galat").textContent = e.message || String(e);
    $("#galat").hidden = false;
  } finally {
    analisisAktif--;
    if (analisisAktif === 0) {
      btn.textContent = "Analisis";
      btn.disabled = !berkasDipilih;
    }
  }
}

// ---------- tampilkan hasil ----------
function tampilkan(h) {
  $("#kosong").hidden = true;
  $("#hasil").hidden = false;
  $("#h-berkas").textContent = h.berkas;

  const diklas = h.objek.filter((o) => o.status === "diklasifikasi");
  const tags = [el("span", { class: "tag" }, `${h.objek.length} objek alveolar terdeteksi`)];
  for (const o of diklas) tags.push(el("span", { class: `badge ${o.kelas}`, style: "font-size:12px;padding:2px 8px" }, `${o.no}: ${o.kelas}`));
  if (h.label_nama_berkas.length) tags.push(el("span", { class: "tag" }, `Label pada nama berkas: ${h.label_nama_berkas.join(", ")}`));
  $("#h-ringkasan").replaceChildren(...tags);
  $("#pesan").replaceChildren(...h.pesan.map((p) => el("div", { class: "alert info" }, p)));
  const w = h.waktu_ms;
  $("#h-waktu").replaceChildren(`Waktu: ${fmt(w.total, 0)} ms (inferensi ${fmt(w.inferensi, 0)} ms, `, el("i", {}, "postprocessing"),
    ` dan fitur ${fmt(w.pascaproses_ciri, 0)} ms), CPU.`);

  // penampil
  const [W, H] = h.ukuran;
  const v = $("#viewer");
  v.style.aspectRatio = `${W} / ${H}`;
  $("#v-citra").src = h.citra;
  $("#v-akhir").src = h.lapisan.akhir;
  $("#v-mentah").src = h.lapisan.mentah;
  const svg = $("#v-svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.replaceChildren(...h.objek.map((o) => {
    const g = document.createElementNS(SVGNS, "g");
    g.dataset.no = o.no;
    for (const [jenis, cls] of [["trabekular", "trab"], ["alveolar", "alv"]]) {
      for (const poli of o.kontur[jenis]) {
        const p = document.createElementNS(SVGNS, "polygon");
        p.setAttribute("points", poli.map((q) => q.join(",")).join(" "));
        p.setAttribute("class", cls);
        g.append(p);
      }
    }
    return g;
  }));
  $("#v-label").replaceChildren(...h.objek.map((o) => {
    const [x1, y1, x2, y2] = o.kotak;
    // objek tanpa kelas (mis. serpihan kecil) diberi label di bawah kotaknya agar tidak menumpuk dengan objek utama
    const bawah = !o.kelas && y2 < 0.9 * H;
    const y = bawah ? y2 : Math.max(y1, 0);
    const s = el("span", {
      class: bawah || y1 < 0.1 * H ? "dalam" : "",
      // objek di dekat tepi kanan: label dijangkarkan ke kanan agar tidak terpotong
      style: `${x1 > 0.8 * W ? `right:${(100 * (W - x2)) / W}%` : `left:${(100 * x1) / W}%`};top:${(100 * y) / H}%;background:${WARNA[o.kelas] || "#6b7280"}`,
    }, o.kelas ? `${o.no} · ${o.kelas}` : `${o.no} · -`);
    s.dataset.no = o.no;
    return s;
  }));
  terapkanLapisan();

  $("#objek-list").replaceChildren(...h.objek.map(kartuObjek));
  pasangSorot();
}

function terapkanLapisan() {
  const op = $("#ly-opasitas").value / 100;
  $("#v-akhir").hidden = !$("#ly-akhir").checked;
  $("#v-mentah").hidden = !$("#ly-mentah").checked;
  $("#v-akhir").style.opacity = op;
  $("#v-mentah").style.opacity = op;
  $("#v-svg").style.display = $("#ly-kontur").checked ? "" : "none";
  $("#v-label").style.display = $("#ly-label").checked ? "" : "none";
  document.querySelectorAll(".legend .mentah").forEach((li) => (li.style.display = $("#ly-mentah").checked ? "" : "none"));
}

function sorot(no, aktif) {
  document.querySelectorAll("#v-svg g").forEach((g) => {
    g.classList.toggle("hl", aktif && g.dataset.no == no);
    g.classList.toggle("redup", aktif && g.dataset.no != no);
  });
  document.querySelectorAll(".obj").forEach((c) => c.classList.toggle("hl", aktif && c.dataset.no == no));
}

function pasangSorot() {
  document.querySelectorAll(".obj, #v-label span").forEach((e) => {
    e.addEventListener("mouseenter", () => sorot(e.dataset.no, true));
    e.addEventListener("mouseleave", () => sorot(e.dataset.no, false));
  });
}

function skalaZ(o) {
  const k = info.pengklasifikasi;
  const lo = Math.min(k.tau1 - 4, o.skor_z - 1), hi = Math.max(k.tau2 + 4, o.skor_z + 1);
  const x = (v) => (100 * (v - lo)) / (hi - lo);
  return el("div", { class: "zskala" },
    el("div", { class: "zona D1", style: `left:0;width:${x(k.tau1)}%` }, "D1"),
    el("div", { class: "zona D2", style: `left:${x(k.tau1)}%;width:${x(k.tau2) - x(k.tau1)}%` }, "D2"),
    el("div", { class: "zona D3", style: `left:${x(k.tau2)}%;width:${100 - x(k.tau2)}%` }, "D3"),
    el("div", { class: "tau", style: `left:${x(k.tau1)}%` }, `τ1 = ${fmt(k.tau1, 2)}`),
    el("div", { class: "tau", style: `left:${x(k.tau2)}%` }, `τ2 = ${fmt(k.tau2, 2)}`),
    el("div", { class: "penanda", style: `left:${x(o.skor_z)}%` }, el("span", {}, `z = ${fmt(o.skor_z, 2)}`)),
  );
}

function kartuObjek(o) {
  const k = info.pengklasifikasi;
  const r = o.ciri["Cortical_Ratio_%"];
  let badge, keputusan;
  if (o.status === "diklasifikasi") {
    badge = el("span", { class: `badge ${o.kelas}` }, o.kelas);
    const kalimat = o.aturan === "batas_D4"
      ? `Rasio kortikal ${fmt(r, 2)}% di bawah batas D4 (${fmt(k.batas_D4_rasio_kortikal, 3)}%), jadi kelas D4. Tanpa aturan D4, skor ordinal memberi ${o.kelas_ordinal}.`
      : `Rasio kortikal ${fmt(r, 2)}% tidak di bawah batas D4 (${fmt(k.batas_D4_rasio_kortikal, 3)}%), jadi kelas ditentukan skor ordinal z.`;
    const p = o.probabilitas_ordinal;
    keputusan = el("div", { class: "keputusan" },
      el("h4", {}, "Keputusan kelas"),
      el("p", {}, kalimat),
      skalaZ(o),
      el("p", { class: "muted small" },
        `Skor z setara rasio kortikal efektif ${fmt(o.rasio_efektif, 1)} (D1 bila > ${fmt(k.ambang_rasio_efektif.D1_bila_lebih_dari, 1)}, D2 bila > ${fmt(k.ambang_rasio_efektif.D2_bila_lebih_dari, 1)}).`),
      el("h4", {}, "Probabilitas model ordinal (D1-D3)"),
      el("div", { class: "prob" }, ...["D1", "D2", "D3"].flatMap((c) => [
        el("b", {}, c),
        el("div", { class: "bar" }, el("i", { style: `width:${100 * p[c]}%;background:${WARNA[c]}` })),
        el("span", { class: "num" }, pct(p[c])),
      ])),
    );
  } else if (o.status === "terlalu_kecil") {
    badge = el("span", { class: "badge na" }, "Tidak diklasifikasi");
    keputusan = el("div", { class: "keputusan" }, el("h4", {}, "Keputusan kelas"),
      el("p", {}, `Luas alveolar ${luasPx(o.luas.alveolar)} di bawah ${luasPx(info.inferensi.luas_alveolar_min_px)}. Objek dianggap terpotong dan tidak diklasifikasi.`));
  } else {
    badge = el("span", { class: "badge na" }, "Kelas tidak tersedia");
    keputusan = el("div", { class: "keputusan" }, el("h4", {}, "Keputusan kelas"),
      el("p", {}, `Fitur berikut tidak dapat dihitung: ${(o.ciri_kosong || []).join(", ")}. Biasanya karena trabekular terlalu kecil.`));
  }

  const ukuran = el("div", {},
    el("h4", {}, "Hasil segmentasi"),
    el("table", { class: "ukuran" },
      el("tr", {}, el("td", {}, "Luas alveolar (mask akhir)"), el("td", {}, luasPx(o.luas.alveolar))),
      el("tr", {}, el("td", {}, "Luas kortikal"), el("td", {}, luasPx(o.luas.kortikal))),
      el("tr", {}, el("td", {}, "Luas trabekular"), el("td", {}, luasPx(o.luas.trabekular))),
      el("tr", {}, el("td", {}, el("b", {}, "Rasio kortikal")), el("td", {}, el("b", {}, `${fmt(r, 2)}%`))),
      el("tr", {}, el("td", {}, "Luas alveolar mentah YOLO"), el("td", {}, luasPx(o.luas.alveolar_mentah))),
      el("tr", {}, el("td", {}, "Keyakinan deteksi"), el("td", {}, fmt(o.conf, 3))),
      el("tr", {}, el("td", {}, "Mode alveolar"), el("td", {}, o.info.mode_alveolar === "union" ? "gabungan" : "convex hull (cadangan)")),
      el("tr", {}, el("td", {}, "Perbaikan trabekular"), el("td", {}, o.info.perbaikan_trabekular ? "diterapkan" : "tidak")),
    ),
  );

  const kartu = el("article", { class: "card obj", "data-no": o.no },
    el("div", { class: "obj-head" }, el("span", { class: "obj-no" }, o.no), el("h3", {}, `Objek ${o.no}`), badge),
    el("div", { class: "obj-grid" }, keputusan, ukuran),
    tabelCiri(o),
  );
  return kartu;
}

function tabelCiri(o) {
  const k = info.pengklasifikasi;
  if (o.kontribusi) {
    const maks = Math.max(1, ...o.kontribusi.map((c) => Math.abs(c.kontribusi)));
    const baris = o.kontribusi.map((c) => {
      const w = (50 * Math.abs(c.kontribusi)) / maks;
      const bar = el("div", { class: "kbar" }, el("i", {
        class: c.kontribusi >= 0 ? "pos" : "neg",
        style: c.kontribusi >= 0 ? `left:50%;width:${w}%` : `left:${50 - w}%;width:${w}%`,
      }));
      return el("tr", {},
        el("td", {}, c.nama, el("br"), el("code", {}, c.fitur)),
        el("td", { class: "r" }, fmt(c.nilai, c.fitur === "Cortical_Ratio_%" ? 2 : 4)),
        el("td", { class: "r" }, fmt(c.z, 2)),
        el("td", { class: "r" }, fmt(c.bobot, 3)),
        el("td", { class: "r" }, fmt(c.kontribusi, 2)),
        el("td", {}, bar));
    });
    return el("div", { class: "ciri-wrap" },
      el("h4", {}, "Sembilan fitur dan kontribusinya pada skor z"),
      el("table", { class: "ciri" },
        el("tr", {}, el("th", {}, "Fitur"), el("th", { class: "r" }, "Nilai"), el("th", { class: "r" }, "Terstandar"),
          el("th", { class: "r" }, "Bobot β"), el("th", { class: "r" }, "β × terstandar"), el("th", {}, "← D1 | D3 →")),
        ...baris,
        el("tr", {}, el("td", { colspan: 4 }, el("b", {}, "Skor z (jumlah kontribusi)")),
          el("td", { class: "r" }, el("b", {}, fmt(o.skor_z, 2))), el("td", {}))),
      el("p", { class: "muted small" }, "Terstandar = (nilai - rata-rata data latih) / simpangan baku. Kontribusi positif mendorong ke D3, negatif ke D1."),
    );
  }
  // tanpa klasifikasi: tampilkan nilai ciri saja
  return el("div", { class: "ciri-wrap" },
    el("h4", {}, "Nilai fitur"),
    el("table", { class: "ciri" },
      el("tr", {}, el("th", {}, "Fitur"), el("th", { class: "r" }, "Nilai")),
      ...k.fitur.map((f) => el("tr", {}, el("td", {}, f.nama, el("br"), el("code", {}, f.kode)),
        el("td", { class: "r" }, fmt(o.ciri[f.kode], f.kode === "Cortical_Ratio_%" ? 2 : 4))))));
}

// ---------- unduhan ----------
function unduh(blob, nama) {
  const a = el("a", { href: URL.createObjectURL(blob), download: nama });
  document.body.append(a);
  a.click();
  setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 1000);
}

function namaDasar() {
  return (hasil.berkas || "hasil").replace(/\.[^.]+$/, "");
}

function unduhCSV() {
  if (!hasil) return;
  const fitur = info.pengklasifikasi.fitur.map((f) => f.kode);
  const kol = ["berkas", "objek", "status", "kelas", "aturan", "conf", "luas_alveolar_px", "luas_kortikal_px", "luas_trabekular_px",
    "luas_alveolar_mm2", "luas_kortikal_mm2", "luas_trabekular_mm2",
    ...fitur, "skor_z", "P_D1", "P_D2", "P_D3", "label_nama_berkas"];
  const q = (v) => (v === null || v === undefined ? "" : /[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  const baris = hasil.objek.map((o) => [
    hasil.berkas, o.no, o.status, o.kelas, o.aturan, o.conf, o.luas.alveolar, o.luas.kortikal, o.luas.trabekular,
    ...[o.luas.alveolar, o.luas.kortikal, o.luas.trabekular].map((v) => (ukPiksel() && v !== null && v !== undefined ? +(v * ukPiksel() ** 2).toFixed(2) : "")),
    ...fitur.map((f) => o.ciri[f]), o.skor_z,
    ...(o.probabilitas_ordinal ? ["D1", "D2", "D3"].map((c) => o.probabilitas_ordinal[c]) : ["", "", ""]),
    hasil.label_nama_berkas.join("+"),
  ].map(q).join(","));
  unduh(new Blob([[kol.join(","), ...baris].join("\n")], { type: "text/csv" }), `${namaDasar()}_hasil.csv`);
}

function muatGambar(src) {
  return new Promise((ok, gagal) => { const i = new Image(); i.onload = () => ok(i); i.onerror = gagal; i.src = src; });
}

async function unduhPNG() {
  if (!hasil) return;
  const [W, H] = hasil.ukuran;
  const s = Math.max(1, Math.round(900 / W));
  const cv = el("canvas", { width: W * s, height: H * s });
  const ctx = cv.getContext("2d");
  ctx.drawImage(await muatGambar(hasil.citra), 0, 0, W * s, H * s);
  ctx.imageSmoothingEnabled = false;
  ctx.globalAlpha = $("#ly-opasitas").value / 100;
  if ($("#ly-akhir").checked) ctx.drawImage(await muatGambar(hasil.lapisan.akhir), 0, 0, W * s, H * s);
  if ($("#ly-mentah").checked) ctx.drawImage(await muatGambar(hasil.lapisan.mentah), 0, 0, W * s, H * s);
  ctx.globalAlpha = 1;
  if ($("#ly-kontur").checked) {
    for (const o of hasil.objek) {
      for (const [jenis, warna, lebar] of [["trabekular", "#ffffff", 1.5], ["alveolar", "#ffe14d", 2]]) {
        ctx.strokeStyle = warna;
        ctx.lineWidth = lebar;
        for (const poli of o.kontur[jenis]) {
          ctx.beginPath();
          poli.forEach(([x, y], i) => (i ? ctx.lineTo(x * s, y * s) : ctx.moveTo(x * s, y * s)));
          ctx.closePath();
          ctx.stroke();
        }
      }
    }
  }
  if ($("#ly-label").checked) {
    ctx.font = "bold 16px Segoe UI, sans-serif";
    for (const o of hasil.objek) {
      const t = o.kelas ? `${o.no} · ${o.kelas}` : `${o.no} · -`;
      const bawah = !o.kelas && o.kotak[3] < 0.9 * H;
      const x = o.kotak[0] * s, y = bawah ? o.kotak[3] * s + 22 : Math.max(o.kotak[1] * s, 22);
      const lw = ctx.measureText(t).width + 12;
      const xl = x + lw > W * s ? Math.max(0, o.kotak[2] * s - lw) : x;
      ctx.fillStyle = WARNA[o.kelas] || "#6b7280";
      ctx.fillRect(xl, y - 22, lw, 22);
      ctx.fillStyle = "#fff";
      ctx.fillText(t, xl + 6, y - 6);
    }
  }
  cv.toBlob((b) => unduh(b, `${namaDasar()}_hasil.png`), "image/png");
}

// ---------- mulai ----------
document.addEventListener("DOMContentLoaded", () => {
  pasangUnggah();
  ["ly-akhir", "ly-kontur", "ly-label", "ly-mentah", "ly-opasitas"].forEach((id) => $("#" + id).addEventListener("input", terapkanLapisan));
  $("#btn-csv").addEventListener("click", unduhCSV);
  $("#btn-png").addEventListener("click", unduhPNG);
  infoSiap = muatInfo();
  muatContoh();
  // ?contoh=<nama berkas> langsung menganalisis contoh itu (untuk demo)
  const q = new URLSearchParams(location.search).get("contoh");
  if (q) jalankan(() => fetch(`/api/contoh/${encodeURIComponent(q)}/analisis`, { method: "POST" }));
});
