# Berkas model

| Berkas | Isi | Masuk git |
|---|---|---|
| `best.pt` | Bobot YOLO26n-seg (kelas Alveolar dan Trabekular) | ya (dipakai server deploy) |
| `final_classifier.json` | Parameter klasifikasi akhir: 9 fitur, mu, sd, bobot b, τ1, τ2, batas D4, dan ringkasan LOSO | ya |
| `mask_settings.json` | Pengaturan *postprocessing* mask dari Step 12g notebook _26 | ya |

## Bobot YOLO

`model/best.pt` adalah bobot run final buku, `gigi_instance_yolo26-22`
(MD5 `74cc360d70667b24c40e8234393bf10d`, Ultralytics 8.4.226, mAP50-95 validasi tersimpan 0,897 kotak dan 0,418 mask).
Salinan asli ada di Google Drive: `MyDrive/TA_Dental/runs/segment/gigi_instance_yolo26-22/weights/best.pt`.
Pipeline prototipe dengan bobot ini memberi luas dan nilai fitur yang identik dengan CSV run _26
pada 286 objek yang diperiksa (lihat README utama).

Panel "Model" di halaman web menampilkan nama run dan MD5 bobot yang sedang dimuat.
Lokasi lain bisa dipakai lewat variabel lingkungan `TA_BOBOT_YOLO`.
