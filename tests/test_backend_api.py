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
import pytest
from fastapi.testclient import TestClient
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app import ARCH_FOR_MODEL, app, calibrate  # noqa: E402

client = TestClient(app)
ARTIFACTS = ROOT / "results" / "artifacts"
REPORTS = ROOT / "results" / "reports"

# results/reports/* dan bobot model ter-gitignore, jadi checkout CI bersih tidak
# punya run sama sekali. Tes yang butuh artefak deliverable di-skip, bukan gagal:
# yang diuji di CI adalah kontrak API, bukan kelengkapan data lokal.
needs_reports = pytest.mark.skipif(
    not REPORTS.is_dir() or not any(REPORTS.glob("*/*_metrics.json")),
    reason="artefak run tidak ada di checkout ini (results/reports ter-gitignore)",
)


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


@needs_reports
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


@needs_reports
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


def _first_run_dir() -> str:
    body = client.get("/api/runs").json()
    assert body["count"] > 0
    return body["runs"][0]["run_id"]


def test_predict_page_serves_html():
    res = client.get("/predict")
    assert res.status_code == 200
    assert "Coba klasifikasi daun" in res.text
    # halaman ini memakai endpoint yang sama dengan dashboard
    assert "api/models" in res.text and "api/predict" in res.text


@needs_reports
def test_confusion_reconstructs_runs_with_complete_pairs():
    # m4b salah 20 kali dan seluruhnya masuk confused_pairs -> eksak
    body = client.get("/api/confusion", params={"run": "m4b_mobilenetv3l_ft"}).json()

    assert len(body["classes"]) == len(body["matrix"]) == 15
    assert all(len(row) == 15 for row in body["matrix"])
    flat = sum(sum(row) for row in body["matrix"])
    assert flat == body["total"]
    assert body["correct"] + body["misclassified"] == body["total"]
    assert body["unaccounted"] == 0
    assert body["reconstructed_exactly"] is True
    assert body["correct"] > body["misclassified"]


@needs_reports
def test_confusion_flags_runs_with_truncated_pairs():
    # m1/m3a/m4a salah lebih banyak daripada isi confused_pairs -> matriks
    # hanya batas bawah, dan API harus mengatakannya, bukan mengarang angka
    body = client.get("/api/confusion", params={"run": "m1_mobilenetv2_head"}).json()
    assert body["reconstructed_exactly"] is False
    assert body["unaccounted"] > 0
    assert sum(sum(r) for r in body["matrix"]) < body["total"]


@needs_reports
def test_confusion_rejects_traversal_and_unknown_run():
    assert client.get("/api/confusion", params={"run": "../artifacts"}).status_code == 400
    assert client.get("/api/confusion", params={"run": "tidak_ada"}).status_code == 404
