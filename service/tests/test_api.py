"""Pytest suite for the SECOM FastAPI prediction service."""

from __future__ import annotations

import json
import math
from pathlib import Path

import onnxruntime  # noqa: F401
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from service.app import app


def _real_test_samples(n: int = 3) -> list[list[float | None]]:
    """Load real wafer feature vectors from data/processed/test.parquet (with real NaNs -> None)."""
    df = pd.read_parquet("e:/rgr/data/processed/test.parquet")
    cols = [f"f_{i}" for i in range(590)]
    rows: list[list[float | None]] = []
    for _, row in df[cols].head(n).iterrows():
        rows.append([None if pd.isna(v) else float(v) for v in row.tolist()])
    return rows


def test_root_and_health() -> None:
    with TestClient(app) as client:
        r_root = client.get("/")
        assert r_root.status_code == 200
        assert r_root.json()["expected_features"] == 590

        r_health = client.get("/health")
        assert r_health.status_code == 200
        data = r_health.json()
        assert data["status"] == "healthy"
        assert data["model_loaded"] is True
        assert data["model_type"] == "sklearn"
        assert data["expected_features"] == 590


def test_predict_single_and_background_audit(tmp_path: Path) -> None:
    samples = _real_test_samples(1)
    with TestClient(app) as client:
        # Isolate audit log to tmp_path so tests don't pollute repo logs
        client.app.state.manager.audit_log_path = tmp_path / "audit.jsonl"

        resp = client.post(
            "/predict",
            json={"sample_id": "wafer_test_0", "features": samples[0]},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["sample_id"] == "wafer_test_0"
        assert 0.0 <= body["defect_probability"] <= 1.0
        assert body["predicted_class"] in (0, 1)
        assert body["predicted_label"] in ("normal", "defect")
        assert body["model_type"] == "sklearn"

        # BackgroundTasks runs after response in TestClient
        assert (tmp_path / "audit.jsonl").exists()
        lines = (tmp_path / "audit.jsonl").read_text(encoding="utf-8").strip().splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["sample_id"] == "wafer_test_0"


def test_predict_batch_and_stats(tmp_path: Path) -> None:
    samples = _real_test_samples(3)
    with TestClient(app) as client:
        client.app.state.manager.audit_log_path = tmp_path / "audit_batch.jsonl"
        payload = {
            "records": [
                {"sample_id": f"w_{i}", "features": vec}
                for i, vec in enumerate(samples)
            ]
        }
        resp = client.post("/predict/batch", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["total_records"] == 3
        assert len(body["predictions"]) == 3

        stats = client.get("/stats").json()
        assert stats["total_predictions"] >= 3
        info = client.get("/model-info").json()
        assert info["n_input_features"] == 590


@pytest.mark.parametrize(
    "raw_json",
    [
        json.dumps({"features": [1.0, 2.0, 3.0]}),  # wrong length != 590
        '{"features": [1e400, ' + ", ".join(["0.0"] * 589) + "]}",  # Inf forbidden
        json.dumps({"features": ["not_a_number"] + [0.0] * 589}),  # invalid type
        json.dumps({"features": [0.0] * 590, "unexpected_key": 123}),  # extra field forbidden
    ],
)
def test_validation_errors_return_422_without_traceback(raw_json: str) -> None:
    with TestClient(app) as client:
        resp = client.post(
            "/predict",
            content=raw_json,
            headers={"Content-Type": "application/json"},
        )
        assert resp.status_code == 422
        body = resp.json()
        assert body["error"] == "ValidationError"
        assert "Traceback" not in resp.text


def test_hot_reload_onnx_and_rollback(tmp_path: Path) -> None:
    samples = _real_test_samples(1)
    with TestClient(app) as client:
        client.app.state.manager.backups_dir = tmp_path / "backups"
        client.app.state.manager.backups_dir.mkdir(parents=True, exist_ok=True)
        client.app.state.manager.audit_log_path = tmp_path / "audit_reload.jsonl"

        # Hot reload from sklearn -> onnx
        upd = client.post(
            "/admin/update-model",
            json={"model_type": "onnx", "reason": "pytest_switch_to_onnx"},
        )
        assert upd.status_code == 200
        upd_body = upd.json()
        assert upd_body["active_model_type"] == "onnx"
        assert upd_body["backup_created"] is not None
        assert Path(upd_body["backup_created"]).exists()

        pred_onnx = client.post("/predict", json={"features": samples[0]})
        assert pred_onnx.status_code == 200
        assert pred_onnx.json()["model_type"] == "onnx"

        # Failed reload must return 400 and keep onnx working (rollback)
        bad_upd = client.post(
            "/admin/update-model",
            json={"model_type": "sklearn", "model_path": str(tmp_path / "missing.joblib")},
        )
        assert bad_upd.status_code == 400
        assert client.get("/health").json()["model_type"] == "onnx"
