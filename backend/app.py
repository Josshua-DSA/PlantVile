"""Backend inferensi PlantVile: FastAPI + model .keras dari results/artifacts.

Jalankan:
    uvicorn backend.app:app --host 127.0.0.1 --port 8000

Endpoint:
    GET  /                     dashboard.html
    GET  /api/health           status + model aktif
    GET  /api/models           daftar model & benchmark dari model_metadata.json
    GET  /api/metrics          metrik semua run dari results/reports/*
    POST /api/predict          body = bytes gambar -> top-3 + Grad-CAM
"""
from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ARTIFACTS = ROOT / "results" / "artifacts"
REPORTS = ROOT / "results" / "reports"
METADATA_PATH = ARTIFACTS / "model_metadata.json"

# Arch -> keluarga preprocessing. Nilai `normalize` dipakai _make_normalizer di src/data.py
# supaya skala piksel identik dengan saat training; tidak ada angka yang di-hardcode di sini.
ARCH_FOR_MODEL = {
    "m4b_mobilenetv3l_ft": "mobilenetv3_large",
    "m2_mobilenetv2_ft": "mobilenetv2",
    "m3b_effnetb0_ft": "efficientnetb0",
    "m4a_mobilenetv3l_head": "mobilenetv3_large",
    "m3a_effnetb0_head": "efficientnetb0",
    "m1_mobilenetv2_head": "mobilenetv2",
}

app = FastAPI(title="PlantVile Inference API", version="1.0.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

_cache: dict[str, dict] = {}


def metadata() -> dict:
    if not METADATA_PATH.is_file():
        raise HTTPException(503, f"metadata tidak ditemukan: {METADATA_PATH}")
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def class_names() -> list[str]:
    raw = json.loads((ARTIFACTS / "class_names.json").read_text(encoding="utf-8"))
    return raw["class_names"] if isinstance(raw, dict) else raw


def run_dir_for(run_id: str) -> Path:
    """Direktori run, divalidasi supaya tidak bisa keluar dari results/reports."""
    if not run_id or "/" in run_id or "\\" in run_id or run_id.startswith("."):
        raise HTTPException(400, f"run_id tidak valid: {run_id!r}")
    run_dir = REPORTS / run_id
    if not run_dir.is_dir():
        raise HTTPException(404, f"run '{run_id}' tidak ada di {REPORTS}")
    return run_dir


def split_for(run_dir: Path) -> str:
    for split in ("test", "val"):
        if (run_dir / f"{split}_metrics.json").is_file():
            return split
    raise HTTPException(404, f"tidak ada metrik di {run_dir.name}")


def build_confusion_matrix(run_dir: Path, split: str) -> dict:
    """Susun ulang matriks dari per_class + confused_pairs.

    Artefak deliverable hanya menyimpan PNG matriks; angkanya dapat direkonstruksi
    persis karena diagonal = round(support x recall) dan seluruh sel di luar diagonal
    dijumlahkan pada confused_pairs. Divalidasi: diagonal + off-diagonal == total support.
    """
    per_class = json.loads((run_dir / f"{split}_per_class.json").read_text(encoding="utf-8"))
    pairs_path = run_dir / f"{split}_confused_pairs.json"
    pairs = json.loads(pairs_path.read_text(encoding="utf-8")) if pairs_path.is_file() else []

    names = [row["class"] for row in per_class]
    n = len(names)
    index = {name: i for i, name in enumerate(names)}

    matrix = [[0] * n for _ in range(n)]
    for row in per_class:
        i = index[row["class"]]
        matrix[i][i] = int(round(row["support"] * row["recall"]))
    off_diagonal = 0
    for pair in pairs:
        i = index.get(pair["true_class"])
        j = index.get(pair["pred_class"])
        if i is None or j is None or i == j:
            continue
        matrix[i][j] = int(pair["count"])
        off_diagonal += int(pair["count"])

    total = sum(row["support"] for row in per_class)
    diagonal = sum(matrix[i][i] for i in range(n))
    unaccounted = total - diagonal - off_diagonal
    return {
        "run_id": run_dir.name,
        "split": split,
        "classes": names,
        "matrix": matrix,
        "supports": [row["support"] for row in per_class],
        "total": total,
        "correct": diagonal,
        "misclassified": off_diagonal,
        # confused_pairs hanya menyimpan N pasangan teratas; pada model yang
        # salah lebih banyak daripada isi daftar, sel di luar diagonal tidak
        # lengkap sehingga matriks hanya batas bawah
        "unaccounted": max(0, unaccounted),
        "reconstructed_exactly": unaccounted == 0,
    }


def cfg_data_for(arch: str) -> dict:
    """Blok `data` minimal yang dibutuhkan src.data.preprocess_image."""
    return {
        "img_height": 224,
        "img_width": 224,
        "channels": 3,
        "rescale": True,          # decoder -> [0,1], lalu normalizer mengembalikan skala backbone
        "normalize": "imagenet",  # v3 = identity, v2 = [-1,1], effnetb0 = [-1,1]
        "arch": arch,
    }


def load_model(model_key: str | None = None) -> dict:
    """Muat model sekali per key; dipakai ulang sepanjang proses hidup."""
    meta = metadata()
    key = model_key or meta["recommended_web_model"]
    # validasi dilakukan sebelum impor keras supaya instalasi tanpa TensorFlow
    # tetap bisa menjawab "model tidak ada" alih-alih ModuleNotFoundError
    if key not in meta["models"]:
        raise HTTPException(404, f"model '{key}' tidak ada di metadata")
    if key in _cache:
        return _cache[key]

    import keras

    spec = meta["models"][key]
    rel = spec["files"].get("keras_fp32")
    if not rel:
        raise HTTPException(503, f"{key} tidak punya bobot keras_fp32")
    path = ARTIFACTS / rel
    if not path.is_file():
        raise HTTPException(503, f"bobot tidak ada: {path}")

    started = time.time()
    model = keras.models.load_model(path, compile=False)
    arch = ARCH_FOR_MODEL.get(key) or spec.get("arch") or "mobilenetv3_large"
    entry = {
        "key": key,
        "arch": arch,
        "model": model,
        "path": str(path),
        "temperature": float(spec.get("temperature_T") or 1.0),
        "threshold": float(meta.get("low_confidence_threshold", 0.5)),
        "cfg_data": cfg_data_for(arch),
        "load_ms": (time.time() - started) * 1000.0,
    }
    _cache[key] = entry
    return entry


def calibrate(probs, temperature: float):
    """Temperature scaling sesuai INFERENCE_PIPELINE.md langkah 5."""
    import numpy as np

    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0)
    scaled = np.log(p) / max(temperature, 1e-6)
    scaled -= scaled.max()
    exp = np.exp(scaled)
    return exp / exp.sum()


@app.get("/api/health")
def health():
    try:
        meta = metadata()
        return {
            "status": "ok",
            "classes": meta.get("num_classes", len(class_names())),
            "recommended_web_model": meta.get("recommended_web_model"),
            "loaded": sorted(_cache),
        }
    except HTTPException as exc:
        return JSONResponse({"status": "degraded", "detail": exc.detail}, status_code=exc.status_code)


@app.get("/api/models")
def models():
    return metadata()


@app.get("/api/metrics")
def metrics():
    """Ringkas setiap run di results/reports/<run_id>/ jadi satu payload."""
    runs: list[dict] = []
    if REPORTS.is_dir():
        for run_dir in sorted(p for p in REPORTS.iterdir() if p.is_dir()):
            entry: dict = {"run_id": run_dir.name}
            for split in ("test", "val"):
                f = run_dir / f"{split}_metrics.json"
                if f.is_file():
                    data = json.loads(f.read_text(encoding="utf-8"))
                    entry[split] = {
                        k: v for k, v in data.items() if not isinstance(v, (list, dict))
                    }
                    entry[split]["per_class"] = data.get("per_class", [])
                    entry[split]["confused_pairs"] = data.get("top_confused_pairs", [])
                    break
            for extra in ("history.json", "config_used.json", "device.json"):
                f = run_dir / extra
                if f.is_file():
                    entry[extra[:-5]] = json.loads(f.read_text(encoding="utf-8"))
            if len(entry) > 1:
                runs.append(entry)

    leaderboard = REPORTS / "experiment_leaderboard.csv"
    return {
        "count": len(runs),
        "leaderboard_csv": leaderboard.read_text(encoding="utf-8") if leaderboard.is_file() else None,
        "runs": runs,
    }


@app.get("/api/runs")
def runs():
    """Daftar run yang bisa dibuka dashboard, lengkap dengan path asetnya."""
    out = []
    if REPORTS.is_dir():
        for run_dir in sorted(p for p in REPORTS.iterdir() if p.is_dir()):
            splits = [
                s for s in ("test", "val") if (run_dir / f"{s}_metrics.json").is_file()
            ]
            if not splits:
                continue
            split = splits[0]
            out.append(
                {
                    "run_id": run_dir.name,
                    "path": f"results/reports/{run_dir.name}",
                    "split": split,
                    "has_matrix_json": (run_dir / f"{split}_confusion_matrix.json").is_file(),
                    "has_matrix_png": (run_dir / f"{split}_confusion_matrix.png").is_file(),
                    "has_samples_png": (run_dir / f"{split}_sample_predictions.png").is_file(),
                    "has_gradcam_png": (run_dir / f"{split}_gradcam_grid.png").is_file(),
                }
            )
    return {"count": len(out), "runs": out}


@app.get("/api/confusion")
def confusion(run: str = Query(..., description="nama direktori di results/reports")):
    """Matriks konfusi sebagai angka (bukan PNG) untuk dirender HTML."""
    run_dir = run_dir_for(run)
    split = split_for(run_dir)
    return build_confusion_matrix(run_dir, split)


def _data_root() -> Path | None:
    cfg = ROOT / "configs" / "default.yaml"
    try:
        import yaml

        root = Path(str(yaml.safe_load(cfg.read_text(encoding="utf-8"))["data"]["root"]))
    except Exception:
        root = ROOT / "data"
    if not root.is_absolute():
        root = ROOT / root
    return root if root.is_dir() else None


@app.get("/api/samples")
def samples(
    n: int = Query(4, ge=1, le=24),
    seed: int | None = Query(None),
    model: str | None = Query(None),
):
    """Prediksi nyata model pada n gambar acak dari dataset lokal (untuk carousel)."""
    import numpy as np
    from PIL import Image

    root = _data_root()
    if root is None:
        raise HTTPException(503, "folder dataset tidak ada; set data.root di configs/default.yaml")

    folders = sorted(p for p in root.iterdir() if p.is_dir())
    if not folders:
        raise HTTPException(503, f"tidak ada folder kelas di {root}")

    rng = np.random.default_rng(seed)
    order_idx = rng.permutation(len(folders))[: min(n, len(folders))]
    picked = []
    for idx in order_idx:
        folder = folders[int(idx)]
        files = sorted(f for f in folder.iterdir() if f.is_file() and f.suffix.lower() in
                       {".jpg", ".jpeg", ".png", ".bmp"})
        if files:
            picked.append((folder.name, files[int(rng.integers(len(files)))]))

    entry = load_model(model)
    from src.data import preprocess_image

    names = class_names()
    out = []
    for folder_name, path in picked:
        image = Image.open(path).convert("RGB")
        display_rgb, batch = preprocess_image(image, entry["cfg_data"], entry["arch"])
        raw = entry["model"].predict(batch, verbose=0)[0]
        cal = calibrate(raw, entry["temperature"])
        order = np.argsort(cal)[::-1][:3]
        best = int(order[0])
        buf = io.BytesIO()
        Image.fromarray(display_rgb).save(buf, format="JPEG", quality=82, optimize=True)
        out.append(
            {
                "file": path.name,
                "folder": folder_name,
                "thumb": "data:image/jpeg;base64,"
                + base64.b64encode(buf.getvalue()).decode("ascii"),
                "pred_class": names[best],
                "pred_prob": float(cal[best]),
                "correct": names[best] == folder_name,
                "top_k": [
                    {"class": names[int(i)], "prob": float(cal[int(i)])} for i in order
                ],
            }
        )
    return {"model": entry["key"], "count": len(out), "items": out}


@app.post("/api/predict")
async def predict(
    request: Request,
    model: str | None = Query(None, description="kunci model di model_metadata.json"),
    gradcam: bool = Query(True, description="sertakan overlay Grad-CAM (butuh keras_fp32)"),
    alpha: float = Query(0.4, ge=0.0, le=1.0, description="opasitas heatmap"),
    top_k: int = Query(3, ge=1, le=15),
):
    """Terima bytes gambar pada body request (bukan multipart), balikkan prediksi JSON."""
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    payload = await request.body()
    if not payload:
        raise HTTPException(400, "body kosong: kirim bytes gambar")
    if len(payload) > 20 * 1024 * 1024:
        raise HTTPException(413, "gambar melebihi 20 MB")

    try:
        image = Image.open(io.BytesIO(payload))
        image.load()
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(400, f"bukan gambar yang valid: {exc}") from exc
    image = image.convert("RGB")

    entry = load_model(model)
    from src.data import preprocess_image
    from src.gradcam import compute_gradcam, overlay_heatmap

    display_rgb, batch = preprocess_image(image, entry["cfg_data"], entry["arch"])

    started = time.time()
    raw_probs = None
    heatmap = None
    overlay = None
    gradcam_error = None

    if gradcam:
        try:
            heatmap, raw_probs, _ = compute_gradcam(entry["model"], batch)
            overlay = overlay_heatmap(display_rgb, heatmap, alpha=alpha)
        except Exception as exc:  # model tanpa layer spasial -> tetap balas prediksi
            gradcam, heatmap, overlay = False, None, None
            gradcam_error = str(exc)

    if raw_probs is None:
        raw_probs = entry["model"].predict(batch, verbose=0)[0]

    infer_ms = (time.time() - started) * 1000.0

    cal = calibrate(raw_probs, entry["temperature"])
    names = class_names()
    order = np.argsort(cal)[::-1][:top_k]
    best = int(order[0])

    response = {
        "model": entry["key"],
        "arch": entry["arch"],
        "pred_index": best,
        "pred_class": names[best],
        "pred_prob": float(cal[best]),
        "raw_prob": float(raw_probs[best]),
        "temperature": entry["temperature"],
        "low_confidence": bool(cal[best] < entry["threshold"]),
        "threshold": entry["threshold"],
        "top_k": [
            {"index": int(i), "class": names[int(i)], "prob": float(cal[int(i)])}
            for i in order
        ],
        "infer_ms": round(infer_ms, 1),
        "gradcam": None,
    }

    if gradcam and overlay is not None:
        buf = io.BytesIO()
        Image.fromarray(overlay).save(buf, format="PNG", optimize=True)
        response["gradcam"] = {
            "png": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii"),
            "shape": list(heatmap.shape),
            "alpha": alpha,
        }
    if gradcam_error:
        response["gradcam_error"] = gradcam_error

    return response


# --- aset statis: dashboard + artefak hasil ------------------------------------
app.mount("/results", StaticFiles(directory=str(ROOT / "results"), html=False), name="results")


@app.get("/")
def dashboard():
    page = ROOT / "dashboard.html"
    if not page.is_file():
        raise HTTPException(404, "dashboard.html tidak ditemukan")
    return FileResponse(page, media_type="text/html")


@app.get("/predict")
def predict_page():
    page = ROOT / "predict.html"
    if not page.is_file():
        raise HTTPException(404, "predict.html tidak ditemukan")
    return FileResponse(page, media_type="text/html")
