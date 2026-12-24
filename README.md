# Prototipe Web Klasifikasi Kualitas Tulang Alveolar D1-D4

Prototipe tugas akhir: *instance segmentation* YOLO26n-seg dan klasifikasi kualitas tulang alveolar
(Lekholm dan Zarb, D1-D4) dari satu irisan CBCT koronal 2D. Pengguna mengunggah citra, lalu aplikasi
menampilkan kontur segmentasi, kelas per objek, dan nilai yang dipakai untuk menentukan kelas.

Prototipe ini untuk demonstrasi penelitian, bukan alat diagnosis klinis.

## Alur

1. YOLO26n-seg memprediksi mask Alveolar dan Trabekular (ambang keyakinan 0,15).
2. *Postprocessing* mask sesuai `model/mask_settings.json`: alveolar gabungan (*union*), *closing* 9 px (2,7 mm),
   pembagian trabekular antarobjek, dan perbaikan trabekular. Kortikal = alveolar dikurangi trabekular.
3. Objek dengan luas alveolar < 1.500 px (135 mm²) dianggap terpotong dan tidak diklasifikasi.
4. Sembilan fitur: rasio kortikal, Trab_Rel, dan 7 fitur tekstur Otsu.
5. Kelas: D4 bila rasio kortikal < 33,725%; selain itu regresi logistik ordinal (skor z dibanding τ1 dan τ2).

Kode pipeline (`app/pipeline.py`, `app/klasifikasi.py`) disalin dari notebook run final
`latest_dental_segmentation_classification_updated_26 (1).ipynb` (Step 11, 14, dan 20), tanpa mengubah logika.

## Tampilan

- Citra dengan lapisan yang bisa dinyalakan atau dimatikan: mask akhir, kontur, nomor objek, dan mask mentah YOLO.
- Per objek: kelas, aturan yang menentukan kelas (batas D4 atau skor ordinal), skala skor z terhadap τ1 dan τ2,
  probabilitas model ordinal D1-D3, luas alveolar/kortikal/trabekular, rasio kortikal, dan tabel 9 fitur beserta
  kontribusinya pada skor z.
- Ukuran ditampilkan dalam piksel dan mm. Satu piksel citra ekspor = 0,3 mm menurut aplikasi pembaca citra CBCT
  (`UKURAN_PIKSEL_MM` di `app/config.py`, bisa diganti lewat variabel `TA_UKURAN_PIKSEL_MM`). Fitur dan batas luas
  tetap dihitung dalam piksel.
- Unduh hasil sebagai CSV (satu baris per objek) atau PNG (citra dengan lapisan yang sedang tampil).
- Panel model: bobot yang dimuat (nama run dan MD5), pengaturan *postprocessing*, dan kinerja LOSO dari notebook.

## Menjalankan (Windows)

Prasyarat: Python 3.13.

```
python -m venv --system-site-packages .venv
.venv\Scripts\python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

Bobot YOLO ada di `model/best.pt` (lihat `model/README.md`). Jalankan:

```
.venv\Scripts\python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Buka http://127.0.0.1:8000. Cara cepat: klik dua kali `jalankan.bat`.

Citra contoh (opsional): salin beberapa citra ke folder `contoh/`. Folder ini tidak masuk git.
URL `http://127.0.0.1:8000/?contoh=<nama berkas>` langsung menganalisis satu contoh.

## Deploy (Render, paket gratis)

Server dibangun dari `Dockerfile` (Python 3.13, torch 2.12.0 CPU). Versi paket di `requirements-server.txt`
dikunci sama dengan lingkungan verifikasi lokal.

1. Di Render: New > Web Service, hubungkan repositori ini, pilih runtime Docker dan instance Free.
2. Tidak perlu variabel lingkungan tambahan. Port diambil dari variabel `PORT` yang diberikan Render.

Paket gratis Render: 512 MB RAM dan 0,1 CPU. Layanan tidur setelah 15 menit tanpa akses, lalu bangun lagi
saat diakses (sekitar 1 menit, ditambah waktu memuat model). Citra `contoh/` tidak ikut ke server.

## Verifikasi terhadap notebook

`scripts/verifikasi_notebook.py` menjalankan pipeline pada citra dataset, lalu membandingkannya dengan
`dental_bone_metrics.csv` keluaran Step 14 notebook _26:

```
.venv\Scripts\python scripts\verifikasi_notebook.py <dental_bone_metrics.csv> <folder citra> ...
```

Hasil 2026-12-06 (bobot `gigi_instance_yolo26-22`, CPU, 245 citra lokal: 136 train, 61 valid, 48 test, 21 pasien):

- jumlah objek sama pada 245 dari 245 citra;
- luas alveolar, kortikal, dan trabekular identik pada 286 dari 286 objek;
- kesembilan fitur identik pada 286 dari 286 objek;
- kelas model akhir sama pada 255 dari 255 objek yang diklasifikasi.

Uji fungsi API dan pengukuran waktu (median 224 ms per citra di CPU Intel Core i5-12500H, 48 citra test lokal)
ada di `_konteks_buku/data/gambar_web/` folder buku (`uji_web.py`, `uji_web_out.txt`).

## Catatan

- Parameter pengklasifikasi (`model/final_classifier.json`) adalah hasil reproduksi model akhir Step 14g/20,
  karena `final_classifier.json` asli run _26 hilang. Prediksi LOSO reproduksi sama dengan notebook pada 514/514 objek.
- Angka kinerja di panel model adalah validasi *leave-one-subject-out* (21 pasien, 514 objek) dari output Step 20b.
- Citra dataset yang diunggah ke prototipe memberi prediksi *in-sample*, karena model akhir dilatih pada semua pasien berlabel.

## Struktur

```
app/
  main.py           API FastAPI dan halaman
  pipeline.py       inferensi YOLO, postprocessing mask, ekstraksi fitur (port Step 11 dan 14)
  klasifikasi.py    batas D4 dan regresi logistik ordinal (port Step 20, versi A)
  visual.py         lapisan PNG dan kontur
  config.py         lokasi berkas model
model/
  best.pt           bobot YOLO26n-seg (gigi_instance_yolo26-22)
  final_classifier.json
  mask_settings.json
static/             index.html, style.css, app.js
scripts/            verifikasi_notebook.py
contoh/             citra contoh lokal (tidak masuk git)
```
