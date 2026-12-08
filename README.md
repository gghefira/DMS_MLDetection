# DMS_MLDetection

Aplikasi deteksi dengan kamera, identifikasi pengguna, buzzer, SQLite, dan API.

Integrasi model ML dan cara mengganti paket aktif dijelaskan di
[docs/ML_INTEGRATION.md](docs/ML_INTEGRATION.md).

```sh
python3 -m src.ml.check --metadata-only
```

Mode ML sudah dipilih di konfigurasi. Runtime DMS asli (58 fitur, transformer,
kalibrasi, observasi tangan/ponsel, dan behavior guard) sudah terpasang.
Jalankan pemeriksaan dependensi sebelum membuka aplikasi:

```sh
python3 -m src.ml.check --config config/detector_config.yaml
```

Pemeriksaan hardware/inferensi nyata masih perlu dilakukan di environment
Python 3.12 yang dependensinya sesuai ekspor. Lihat panduan untuk setup dan
cara menjalankan mode threshold lama secara eksplisit.
