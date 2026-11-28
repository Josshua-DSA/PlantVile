# Panduan Singkat Pipeline CI/CD

Repo ini memakai GitHub Actions. Satu workflow: [`.github/workflows/ci.yml`](../.github/workflows/ci.yml).

## Kapan berjalan

- Setiap `push` ke `main`
- Setiap `pull_request` yang menargetkan `main`

Push ke branch lain hanya memicu CI kalau branch itu sedang punya PR ke `main`.
Untuk memaksa CI jalan di branch bebas, pakai **Actions → CI → Run workflow**
(atau tambahkan branch pada `on.push.branches`).

## Tiga job

| Job | Isi | Durasi kira-kira |
| :--- | :--- | :--- |
| `lint` | `compileall` seluruh `.py` + cek YAML config | ~20 s |
| `backend` | 10 tes FastAPI, **tanpa** TensorFlow | ~1 m |
| `tests` | Suite `tests/` dengan TensorFlow + model kecil | ~6 m |

`lint` dan `backend` sengaja tidak memasang TensorFlow: `backend/app.py`
mengimpor `keras` secara lazy, jadi route dan kontrak JSON bisa diuji tanpa
mengunduh 600 MB dependensi.

## Kenapa ada job `tests` yang lebih berat

`tests/test_error_analysis.py` menguji `src.evaluate`, `src.gradcam`, dan
`scripts/audit_dataset` yang bergantung pada TensorFlow. TensorFlow tidak
tersedia untuk Python 3.12 di runner, jadi job ini memakai Python 3.11
(build wheel TF 2.21 resmi).

Bobot model 111 MB **tidak** ada di repo (ter-gitignore), sehingga job ini
hanya menguji kode — bukan akurasi model. Akurasi dilaporkan lewat
`results/reports/experiment_leaderboard.csv` yang ikut ter-commit.

## Yang sengaja tidak dilakukan CI

- **Deploy otomatis.** Repo ini punya remote yang dipakai bersama tim;
  deployment dilakukan manual setelah PR di-merge.
- **Latihan model.** Dataset 370 MB tidak ada di repo dan training CPU
  memakan berjam-jam. Latihan dijalankan lokal atau di Kaggle
  (`notebook/kaggle_experiment_runner.ipynb`).
- **Unggah artefak besar.** Hanya log tes yang diunggah saat gagal.

## Menjalankan CI secara lokal

Mirip dengan runner, tanpa Docker:

```bash
# job backend (cepat, tanpa TF)
/home/josjiez/my_env/ai_env/bin/python -m pip install -r backend/requirements.txt
PYTHONPATH=. /home/josjiez/my_env/ai_env/bin/python -m pytest tests/test_backend_api.py -q

# job lint
/home/josjiez/my_env/ai_env/bin/python -m compileall -q main.py src scripts backend tests
```

## Menambah job

Tambahkan blok baru di `jobs:` pada `ci.yml`. Jaga agar `backend` dan `tests`
tetap terpisah — menggabungkannya memaksa setiap perubahan kecil menunggu
unduhan TensorFlow.
