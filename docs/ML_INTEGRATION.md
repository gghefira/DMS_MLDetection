# Integrasi model ML

Struktur aplikasi lama tetap digunakan. Paket yang diberikan sudah ditempatkan
di `models/active/` dengan model, `export.json`, dan `report.json` asli.
Checksum SHA-256 model dan laporan cocok dengan ekspor.

## Status implementasi

Sudah tersedia: validasi paket, pemuatan pipeline joblib, penyusunan input menurut
metadata, pemasangan paket pengganti, dan jalur ML ke HUD, buzzer, serta logger.
Mode ML tidak memanggil detektor threshold lama. Kegagalan input/inferensi tidak
diterjemahkan menjadi NORMAL dan tidak mengaktifkan fallback threshold otomatis.

Runtime asli sudah diimpor dari folder Drive yang diberikan pengguna. Factory
`src.ml.dms_runtime:create_runtime` sudah dipilih di konfigurasi. Namespace
`ml_lab.features.lateral_pose_magnitude` tersedia untuk pipeline joblib.
**Inferensi model asli/kamera belum diuji**, karena pemasangan dependensi di
environment ini gagal mendapatkan paket dari pip. Tidak ada klaim bahwa tes
kontrak menggantikan pengujian model terlatih atau perangkat keras.

Validasi implementasi: 39 tes lulus, termasuk matematika temporal/guard asli
dengan observasi sintetis serta boundary detector yang dimock. Checksum model,
laporan, dan EfficientDet cocok. Pengujian ini belum mencakup predict_proba
artefak asli, solver pose OpenCV nyata, atau deteksi kamera. Percobaan instalasi
dependensi gagal karena koneksi tidak dapat me-resolve `pypi.org`.

Paket ini memiliki 58 fitur dengan schema
`dms-ml-feature-schema-v7-hand-phone-timeweighted`. Contohnya: EAR normalisasi,
iris, statistik kausal 0,5/2/10 detik, indikator validitas, deteksi ponsel, usia
observasi ponsel, dan jarak relatif. Dalam mode ML, matematika dan HUD memakai
ekstraktor asli training. MAR mengikuti celah bibir 13–14 dibagi lebar 61–291,
EAR memakai koordinat float, dan head pose memakai solver asli tanpa smoothing
lama. Inferensi tangan lama dinonaktifkan agar tidak berjalan dua kali.

Source runtime ada di `ml_lab/`; provenance dan hash asal dicatat di
`ml_lab/SOURCE.json`. Adaptasi pada calibration.py hanya memperbaiki lokasi
root proyek. Fungsi fitur, temporal builder, observer, dan behavior guard tetap
berasal dari source pengguna. Aset EfficientDet berada di
`models/assets/drowsyMLv2/` dan SHA-256-nya diverifikasi sebelum dipakai.

## Menjalankan pemeriksaan

Dari root proyek, tanpa kamera, database, buzzer, atau pengiriman API:

```sh
python3 -m src.ml.check --metadata-only
python3 -m src.ml.check
python3 -m unittest discover -s tests -v
```

Pemeriksaan pertama hanya memvalidasi metadata dan checksum. Pemeriksaan kedua
melaporkan blocker dependensi/runtime dan keluar dengan kode 1 jika belum siap.
Ini bukan pengujian akurasi maupun inferensi video.

Gunakan environment Python 3.12 dengan dependensi yang cocok:

```sh
python3.12 -m venv .venv-ml
.venv-ml/bin/python -m pip install -r requirements-ml.txt
source .venv-ml/bin/activate
```

Dependensi hardware, PyTorch, facenet-pytorch, dan requests dari proyek lama juga
perlu tersedia untuk aplikasi lengkap. requirements-ml.txt menyediakan runtime
model, OpenCV, dan PyYAML; bukan daftar lengkap dependensi identifikasi pengguna.

## Runtime yang sudah terpasang

Adapter aktif tersedia di `src/ml/dms_runtime.py` dengan factory:

```python
def create_runtime(*, bundle, config):
    return DMSRuntime(bundle, config)
```

Adapter menggunakan kontrak di `src/ml/runtime.py`:

| Anggota | Ketentuan |
|---|---|
| `feature_schema_version` | Sama dengan `export.json` |
| `face_extractor_version` | Sama dengan `report.json` |
| `temporal_version` | Sama dengan `report.json` |
| `extract(observation)` | Mengembalikan `FeatureSample` dengan timestamp observasi yang sama |
| `decide(prediction=..., sample=...)` | Mengembalikan `RuntimeDecision` sesuai policy runtime asli |
| `set_active_user(profile)` | Menyiapkan kalibrasi driver sesuai training |
| `reset()` | Menghapus riwayat temporal/policy; mempertahankan kalibrasi driver aktif jika sesuai runtime |
| `close()` | Melepas resource runtime |

`Observation` berisi frame RGB, hasil FaceMesh, tangan cache aplikasi lama,
fitur HUD lama, dan timestamp `time.monotonic()` dalam detik. Runtime harus
mengelola freshness inferensi tangan dan aset/inferensi ponselnya sendiri.
Observer asli melakukan inferensi tangan di setiap frame dan ponsel sesuai
cadence/cache yang tercantum pada manifest aset; cache tangan lama tidak dipakai.
Temporal builder menerima setiap frame tetapi menghasilkan fitur sekitar 2 Hz.
`NO_UPDATE` mempertahankan keputusan yang masih segar di antara emisi, tanpa
memanggil classifier/guard lagi. Setelah 0,75 detik tanpa prediksi baru,
keputusan perilaku kedaluwarsa menjadi UNCERTAIN. Input tidak valid menghapus
keputusan yang tertahan sehingga tidak dapat hidup kembali tanpa prediksi baru.

Jika data belum siap, `FeatureSample.status` harus `NEED_DATA`,
`MONITORING_UNAVAILABLE`, atau `UNCERTAIN`, disertai alasan. Jika READY,
`values` wajib memuat setiap nama fitur tepat satu kali. Missing measurement
boleh menjadi NaN hanya jika definisi runtime training memang mengaturnya;
jangan mengisi fitur ponsel dengan 0 seolah deteksi sudah dilakukan.
Berikan fitur sebelum transformasi internal pipeline. Jangan menerapkan ulang
imputer atau `lateral_pose_magnitude` jika pipeline artefak sudah menjalankannya.

`decide()` boleh mengonfirmasi kelas prediksi atau menundanya ke status di atas.
Policy tidak boleh mengganti kelas ML menjadi kelas perilaku lain. BehaviorGuard
asli dijalankan dengan threshold pada report paket aktif. Model baru dengan
versi guard yang tidak didukung ditolak sebelum monitoring dimulai.

`ml.runtime_factory` sudah berisi `src.ml.dms_runtime:create_runtime`.
Lokasi aset berada pada `ml.runtime_options.assets_dir`. Generic baseline
dinonaktifkan; runtime menunggu profil pengguna yang telah dikalibrasi.
Tidak perlu mengisi mapping driver training untuk pengguna live.

```sh
python3 -m src.ml.check --config config/detector_config.yaml
python3 main.py
```

Pengecekan versi runtime mencakup schema, ekstraktor wajah, dan versi temporal.
Pengecekan ini belum membuktikan kesetaraan numerik: bandingkan keluaran adapter
dengan fitur referensi dari runtime training pada video/timestamp yang sama.
Uji video berlabel, latensi, alarm, dan kehilangan kamera sebelum penggunaan.

## Model utama dan event

`ml.backend: ml` sudah dipilih dalam konfigurasi. Mode ini berhenti dengan pesan
kesalahan sebelum kamera/buzzer dibuka jika runtime/dependensi/aset tidak siap.
Untuk menjalankan perilaku lama secara eksplisit:

```sh
DS_DETECTION_BACKEND=threshold python3 main.py
```

Identifikasi/registrasi pengguna lama tetap menjadi pintu masuk mode DETECTING.
Baseline dipulihkan dari threshold profil dibagi 0,75, sesuai bridge kalibrasi
asli training. Rasio dan bounds kini memakai konstanta bersama dengan calibrator
aplikasi. User baru mendapat temporal builder, cache observasi, dan guard baru.

Kelas aktif dicatat sekali saat episode mulai; event dengan suffix `_END`
membawa durasi ketika episode selesai. Field `value` berisi confidence awal
episode, dan `alert_detail` memuat run_id model. Status NEED_DATA/UNCERTAIN/
MONITORING_UNAVAILABLE tidak dianggap NORMAL atau mengaktifkan buzzer risiko.
Kantuk dan distraksi menggunakan buzzer yang sudah ada; YAWN tetap berupa
status/event tanpa bunyi alarm. Pergantian user dan gap observasi mereset state.

## Mengganti model hasil improvement

1. Hentikan aplikasi/service.
2. Ekstrak paket baru ke folder terpisah. Jangan menimpa file aktif satu per satu.
3. Instal paket lengkap:

```sh
python3 -m src.ml.install /path/ke/paket-model-baru
python3 -m src.ml.check --config config/detector_config.yaml
```

4. Jika lolos, restart aplikasi/service.

Installer memeriksa paket sumber dan salinannya sebelum mengganti folder aktif.
Paket lama disimpan di `models/previous-.../` sehingga dapat dipasang kembali.
Path model diambil dari manifest, bukan path absolut komputer training di report.
Gunakan hanya paket joblib milikmu yang dipercaya karena format ini dapat
menjalankan kode Python saat dimuat. Checksum memeriksa konsistensi paket,
bukan membuktikan asal/penerbit model.

Model dengan kontrak dan runtime yang didukung dapat diganti tanpa mengubah
kode utama. Perubahan schema, ekstraktor, input, kelas, atau format model
memerlukan adapter/runtime yang mendukung perubahan itu. Metadata paket baru
harus ikut diganti bersama artefak; hanya mengganti .joblib akan ditolak.

## Evaluasi paket yang diberikan

Laporan menyebut status `EXPERIMENTAL_SELECTIVE_BEHAVIOR_GUARD`, serta scope
classifier mentah yang terpisah dari policy temporal. Metrik diagnostic bukan
final independent test baru. Integrasi perangkat lunak tidak membuktikan
akurasi atau kesiapan produksi model tersebut.
