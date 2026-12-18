"""Thread-safe model manager with hot-reload, backup/rollback, and audit logging."""

from __future__ import annotations

import json
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import onnxruntime as ort  # noqa: E402
import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, PROJECT_ROOT

SENSOR_COLS = [f"f_{i}" for i in range(590)]


class ModelManager:
    """Manage active Sklearn or ONNX SECOM model, stats, and atomic hot-reload with backup."""

    def __init__(
        self,
        models_dir: Path = MODELS_DIR,
        audit_log_path: Path | None = None,
    ) -> None:
        self.models_dir = models_dir
        self.backups_dir = models_dir / "backups"
        self.backups_dir.mkdir(parents=True, exist_ok=True)
        self.audit_log_path = audit_log_path or (PROJECT_ROOT / "logs" / "predictions_audit.jsonl")
        self.audit_log_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self.model_loaded: bool = False
        self.model_type: str = "sklearn"
        self.model_name: str = ""
        self.model_path: Path = models_dir / "classical_best_pipeline.joblib"
        self.preprocessor_path: Path | None = None
        self.threshold: float = 0.123
        self.loaded_at: str = ""
        self.metadata: dict[str, Any] = {}

        self._sklearn_pipe: Any = None
        self._onnx_session: ort.InferenceSession | None = None
        self._onnx_input_name: str = ""
        self._dl_preproc: Any = None

        # Runtime statistics
        self.total_requests: int = 0
        self.total_predictions: int = 0
        self.defects_predicted: int = 0
        self.total_latency_ms: float = 0.0
        self.error_count: int = 0
        self.model_updates_count: int = 0

    def load_sklearn(
        self,
        model_path: Path | None = None,
        threshold: float | None = None,
    ) -> None:
        """Load the tuned scikit-learn pipeline and metadata."""
        target_path = Path(model_path) if model_path else (self.models_dir / "classical_best_pipeline.joblib")
        if not target_path.exists():
            raise FileNotFoundError(f"Sklearn model artifact not found: {target_path}")

        meta_path = self.models_dir / "classical_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        pipe = joblib.load(target_path)
        # Smoke check on dummy NaN-compatible vector
        smoke_df = pd.DataFrame(np.zeros((1, 590), dtype=np.float32), columns=SENSOR_COLS)
        _ = pipe.predict_proba(smoke_df)

        with self._lock:
            self._sklearn_pipe = pipe
            self._onnx_session = None
            self._dl_preproc = None
            self.model_type = "sklearn"
            self.model_name = meta.get("champion_model", "RandomForestClassifier (tuned)")
            self.model_path = target_path
            self.preprocessor_path = None
            self.threshold = float(threshold if threshold is not None else meta.get("chosen_threshold", 0.123))
            self.metadata = meta
            self.loaded_at = datetime.now(timezone.utc).isoformat()
            self.model_loaded = True

    def load_onnx(
        self,
        model_path: Path | None = None,
        preprocessor_path: Path | None = None,
        threshold: float | None = None,
    ) -> None:
        """Load ONNX Runtime session and its sklearn preprocessor."""
        target_onnx = Path(model_path) if model_path else (self.models_dir / "dl_best_model.onnx")
        target_prep = (
            Path(preprocessor_path) if preprocessor_path else (self.models_dir / "dl_preprocessor.joblib")
        )
        if not target_onnx.exists():
            raise FileNotFoundError(f"ONNX model artifact not found: {target_onnx}")
        if not target_prep.exists():
            raise FileNotFoundError(f"Preprocessor artifact not found: {target_prep}")

        meta_path = self.models_dir / "dl_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

        preproc = joblib.load(target_prep)
        session = ort.InferenceSession(str(target_onnx), providers=["CPUExecutionProvider"])
        input_name = session.get_inputs()[0].name

        smoke_df = pd.DataFrame(np.zeros((1, 590), dtype=np.float32), columns=SENSOR_COLS)
        smoke_x = preproc.transform(smoke_df).astype(np.float32)
        _ = session.run(None, {input_name: smoke_x})

        with self._lock:
            self._onnx_session = session
            self._onnx_input_name = input_name
            self._dl_preproc = preproc
            self._sklearn_pipe = None
            self.model_type = "onnx"
            self.model_name = meta.get("best_experiment", "TabularResNet (ONNX)")
            self.model_path = target_onnx
            self.preprocessor_path = target_prep
            self.threshold = float(threshold if threshold is not None else meta.get("chosen_threshold", 0.3266))
            self.metadata = meta
            self.loaded_at = datetime.now(timezone.utc).isoformat()
            self.model_loaded = True

    def _backup_current_artifact(self) -> str | None:
        if not self.model_path.exists():
            return None
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        backup_name = f"{self.model_path.stem}_{ts}{self.model_path.suffix}"
        backup_path = self.backups_dir / backup_name
        shutil.copy2(self.model_path, backup_path)
        return str(backup_path)

    def hot_reload(
        self,
        model_type: str,
        model_path: str | None = None,
        preprocessor_path: str | None = None,
        threshold: float | None = None,
        reason: str = "manual_hot_reload",
    ) -> dict[str, Any]:
        """Atomically switch active model after creating a backup of the current artifact."""
        with self._lock:
            backup_path = self._backup_current_artifact()
            prev_type = self.model_type
            prev_path = str(self.model_path)
            prev_prep = str(self.preprocessor_path) if self.preprocessor_path else None
            prev_thresh = self.threshold

            try:
                if model_type == "sklearn":
                    self.load_sklearn(Path(model_path) if model_path else None, threshold=threshold)
                elif model_type == "onnx":
                    self.load_onnx(
                        Path(model_path) if model_path else None,
                        Path(preprocessor_path) if preprocessor_path else None,
                        threshold=threshold,
                    )
                else:
                    raise ValueError(f"Unsupported model_type: {model_type}")
                self.model_updates_count += 1
                return {
                    "status": "updated",
                    "reason": reason,
                    "backup_created": backup_path,
                    "active_model_type": self.model_type,
                    "active_model_name": self.model_name,
                    "active_model_path": str(self.model_path),
                    "active_threshold": self.threshold,
                }
            except Exception as exc:
                # Rollback to previous working model if reload fails
                if prev_type == "sklearn":
                    self.load_sklearn(Path(prev_path), threshold=prev_thresh)
                else:
                    self.load_onnx(Path(prev_path), Path(prev_prep) if prev_prep else None, threshold=prev_thresh)
                raise RuntimeError(f"Hot reload failed and rolled back to {prev_type}: {exc}") from exc

    def predict_batch(self, feature_rows: list[list[float]]) -> tuple[np.ndarray, float]:
        """Run thread-safe batch prediction returning defect probabilities and latency in ms."""
        t0 = time.perf_counter()
        df = pd.DataFrame(np.asarray(feature_rows, dtype=np.float32), columns=SENSOR_COLS)

        with self._lock:
            if not self.model_loaded:
                raise RuntimeError("No active model is loaded.")
            if self.model_type == "sklearn":
                probs = self._sklearn_pipe.predict_proba(df)[:, 1]
            elif self.model_type == "onnx":
                assert self._onnx_session is not None
                x_np = self._dl_preproc.transform(df).astype(np.float32)
                logits = self._onnx_session.run(None, {self._onnx_input_name: x_np})[0].reshape(-1)
                probs = 1.0 / (1.0 + np.exp(-logits))
            else:
                raise RuntimeError(f"Unsupported active model_type: {self.model_type}")

            latency_ms = (time.perf_counter() - t0) * 1000.0
            n_items = len(feature_rows)
            n_def = int(np.sum(probs >= self.threshold))
            self.total_requests += 1
            self.total_predictions += n_items
            self.defects_predicted += n_def
            self.total_latency_ms += latency_ms

        return probs, latency_ms

    def write_audit_log(self, entry: dict[str, Any]) -> None:
        """Append prediction event to JSONL audit log (executed via FastAPI BackgroundTasks)."""
        with self._lock:
            with self.audit_log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            avg_lat = self.total_latency_ms / self.total_requests if self.total_requests > 0 else 0.0
            def_rate = (
                self.defects_predicted / self.total_predictions * 100.0
                if self.total_predictions > 0
                else 0.0
            )
            return {
                "total_requests": self.total_requests,
                "total_predictions": self.total_predictions,
                "defects_predicted": self.defects_predicted,
                "defect_rate_pct": round(def_rate, 2),
                "avg_latency_ms": round(avg_lat, 3),
                "error_count": self.error_count,
                "model_updates_count": self.model_updates_count,
                "audit_log_path": str(self.audit_log_path),
            }

    def get_model_info(self) -> dict[str, Any]:
        with self._lock:
            test_m = self.metadata.get("test_metrics", {})
            return {
                "model_name": self.model_name,
                "model_type": self.model_type,
                "model_path": str(self.model_path),
                "threshold": self.threshold,
                "n_input_features": 590,
                "loaded_at": self.loaded_at,
                "test_pr_auc": test_m.get("pr_auc"),
                "test_roc_auc": test_m.get("roc_auc"),
                "backups_dir": str(self.backups_dir),
                "details": {
                    "stage": self.metadata.get("stage"),
                    "threshold_strategy": self.metadata.get("threshold_strategy"),
                },
            }
