# Backend Inferensi PlantVile

FastAPI service yang menyajikan `dashboard.html` dan menjalankan inferensi model
`.keras` dari `results/artifacts/models/`.

## Menjalankan

```bash
/home/josjiez/my_env/ai_env/bin/python -m uvicorn backend.app:app --host 127.0.0.1 --port 8011
```

Buka <http://127.0.0.1:8011/>.

## Endpoint

| Method | Path | Kegunaan |
| :--- | :--- | :--- |
| `GET` | `/` | Menyajikan `dashboard.html` |
| `GET` | `/api/health` | Status service + jumlah kelas |
| `GET` | `/api/models` | Model yang tersedia beserta ukuran & suhu kalibrasi |
| `GET` | `/api/metrics` | Metrik setiap run di `results/reports/<run_id>/` |
| `GET` | `/api/runs` | Run yang bisa dibuka dashboard, plus ketersediaan aset |
| `POST` | `/api/predict` | Upload gambar daun → prediksi terkalibrasi + Grad-CAM |

Contoh:

```bash
curl -F "file=@data/Tomato_Late_blight/foo.JPG" \
     "http://127.0.0.1:8011/api/predict?model=m4b_mobilenetv3l_ft&gradcam=1"
```

Parameter query `POST /api/predict`:

| Nama | Default | Keterangan |
| :--- | :--- | :--- |
| `model` | `m4b_mobilenetv3l_ft` | Kunci model di `model_metadata.json` |
| `gradcam` | `1` | `0` untuk mematikan Grad-CAM (lebih cepat) |
| `top_k` | `3` | Jumlah prediksi teratas |
| `alpha` | `0.4` | Opasitas overlay Grad-CAM |

Response memuat `pred_class`, `pred_prob` (setelah *temperature scaling*),
`raw_prob`, `low_confidence`, `top_k[]`, `infer_ms`, dan `gradcam_png`
(base64, hanya bila `gradcam=1`).

## Keputusan desain

- **Bobot model tidak masuk git.** `results/artifacts/models/` berisi 111 MB
  `.keras`/`.tflite` dan di-ignore `.gitignore`. Backend mengembalikan
  `503` dengan pesan jelas bila file model tidak ada — bukan crash.
- **Import TensorFlow lazy.** `keras`/`tensorflow` diimpor di dalam fungsi,
  sehingga route bisa diuji dan CI tetap ringan tanpa mengunduh TF.
- **Prapemrosesan memakai `src.data.preprocess_image`.** Satu sumber
  kebenaran dengan training: resize bilinear + normalisasi per arsitektur
  (`mobilenetv2` → `[-1,1]`, `mobilenetv3_large` → `[0,255]`).
- **Kalibrasi sesuai `INFERENCE_PIPELINE.md`.** Suhu `T` diambil dari
  `model_metadata.json` (`m4b` = 0.64288, `m2` = 0.60732).
- **Model di-cache per kunci.** Dimuat sekali saat request pertama, dipakai
  ulang — bukan per request.

## Tes

```bash
/home/josjiez/my_env/ai_env/bin/python -m pytest tests/test_backend_api.py -q
```

Sepuluh tes berjalan tanpa TensorFlow dan tanpa bobot model.

## Catatan

Model INT8 `m4b` dan `m3b` **jangan dipakai** — F1 jatuh ke 0.44 dan 0.95
akibat kuantisasi. Lihat `results/artifacts/INFERENCE_PIPELINE.md`.
