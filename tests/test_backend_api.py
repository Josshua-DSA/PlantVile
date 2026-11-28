"""Tes backend inferensi tanpa TensorFlow: route & kontrak data saja.

Jalankan:
    python -m pytest tests/test_backend_api.py -q

Tes ini sengaja tidak memuat model (bobot .keras ter-gitignore, 111 MB) dan
tidak mengimpor TensorFlow: backend/app.py mengimpor keras secara lazy, jadi
kontrak HTTP bisa diuji di CI tanpa dependensi berat.
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import ARCH_FOR_MODEL, app, calibrate  # noqa: E402

client = TestClient(app)
ARTIFACTS = ROOT / "results" / "artifacts"


def test_health_reports_classes_from_metadata():
    res = client.get("/api/health")
    assert res.status_code == 200
    body = res.json()
    meta = json.loads((ARTIFACTS / "model_metadata.json").read_text(encoding="utf-8"))
    assert body["status"] == "ok"
    assert body["classes"] == meta["num_classes"]
    assert body["recommended_web_model"] == meta["recommended_web_model"]


def test_models_endpoint_returns_all_benchmarked_models():
    body = client.get("/api/models").json()
    assert body["models"], "metadata harus punya model"
    for name, spec in body["models"].items():
        assert spec["benchmarks"], f"{name} tanpa benchmark"
        formats = {b["format"] for b in spec["benchmarks"]}
        assert "keras_fp32" in formats


def test_metrics_aggregates_every_run_dir():
    body = client.get("/api/metrics").json()
    # hanya direktori yang benar-benar punya *_metrics.json yang dihitung;
    # reports/ juga berisi gradient_descent_plots/ dan mobile_export/ tanpa metrik
    run_dirs = [
        p
        for p in (ROOT / "results" / "reports").iterdir()
        if p.is_dir()
        and any((p / f"{s}_metrics.json").is_file() for s in ("test", "val"))
    ]
    assert body["count"] == len(run_dirs)
    assert body["count"] > 0, "harus ada minimal satu run dengan metrik"
    assert {r["run_id"] for r in body["runs"]} == {p.name for p in run_dirs}
    for run in body["runs"]:
        split = run.get("test") or run.get("val")
        assert split is not None, f"{run['run_id']} tanpa metrics"
        assert 0.0 <= split["accuracy"] <= 1.0


def test_runs_endpoint_lists_openable_runs_with_assets():
    body = client.get("/api/runs").json()
    assert body["count"] > 0
    for run in body["runs"]:
        assert run["path"] == f"results/reports/{run['run_id']}"
        assert run["split"] in ("test", "val")
        # setiap run deliverable punya minimal satu PNG evaluasi
        assert run["has_matrix_png"] or run["has_samples_png"]


def test_predict_rejects_empty_body():
    res = client.post("/api/predict", content=b"")
    assert res.status_code == 400
    assert "kosong" in res.json()["detail"]


def test_predict_rejects_non_image_bytes():
    res = client.post("/api/predict", content=b"bukan gambar sama sekali")
    assert res.status_code == 400
    assert "gambar" in res.json()["detail"]


def test_predict_rejects_unknown_model():
    # body harus gambar valid supaya yang dievaluasi adalah lookup model, bukan body
    buf = io.BytesIO()
    Image.new("RGB", (32, 32), (10, 120, 30)).save(buf, format="PNG")
    res = client.post(
        "/api/predict", content=buf.getvalue(), params={"model": "model_tidak_ada"}
    )
    assert res.status_code in (404, 503)


def test_predict_does_not_leak_traceback_on_bad_image_payload():
    res = client.post("/api/predict", content=b"\x89PNG\r\n\x1a\nrusak")
    assert res.status_code == 400
    assert "Traceback" not in res.text


def test_dashboard_route_serves_html():
    res = client.get("/")
    assert res.status_code == 200
    assert "PlantVile" in res.text


def test_calibration_is_monotonic_and_normalised():
    raw = np.array([0.7, 0.2, 0.1], dtype=np.float32)
    hot = calibrate(raw, 0.5)
    cold = calibrate(raw, 2.0)
    assert abs(hot.sum() - 1.0) < 1e-9
    assert abs(cold.sum() - 1.0) < 1e-9
    # suhu < 1 mempertajam distribusi, suhu > 1 memadatkannya
    assert hot[0] > cold[0]
    assert hot[0] > raw[0]


def test_arch_mapping_covers_every_metadata_model():
    meta = json.loads((ARTIFACTS / "model_metadata.json").read_text(encoding="utf-8"))
    for name in meta["models"]:
        assert name in ARCH_FOR_MODEL, f"{name} belum punya mapping arch"
