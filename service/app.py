"""FastAPI prediction service for UCI SECOM wafer defect prediction (Stage 4 / KT-4)."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from service.model_manager import ModelManager
from service.schemas import (
    EXPECTED_FEATURE_COUNT,
    HealthResponse,
    ModelInfoResponse,
    PredictBatchRequest,
    PredictBatchResponse,
    PredictRequest,
    PredictResponse,
    StatsResponse,
    UpdateModelRequest,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the production SECOM model once on startup and release resources on shutdown."""
    manager = ModelManager()
    manager.load_sklearn()
    app.state.manager = manager
    yield


app = FastAPI(
    title="SECOM Wafer Defect Prediction API",
    description="Production inference service for UCI SECOM semiconductor quality prediction (KT-4).",
    version="1.0.0",
    lifespan=lifespan,
)


def _get_manager(request: Request) -> ModelManager:
    manager = getattr(request.app.state, "manager", None)
    if manager is None or not manager.model_loaded:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")
    return manager


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Return clean HTTP 422 JSON without stack traces and increment error counter."""
    manager = getattr(request.app.state, "manager", None)
    if manager is not None:
        manager.error_count += 1
    errors = [
        {"loc": [str(part) for part in err.get("loc", [])], "msg": err.get("msg", "Invalid value")}
        for err in exc.errors()
    ]
    return JSONResponse(
        status_code=422,
        content={
            "error": "ValidationError",
            "message": "Invalid input payload. Check feature count (590) and numeric values (Inf forbidden).",
            "details": errors,
        },
    )


@app.get("/")
def root() -> dict[str, Any]:
    """Service overview endpoint."""
    return {
        "service": "SECOM Wafer Defect Prediction API",
        "version": "1.0.0",
        "expected_features": EXPECTED_FEATURE_COUNT,
        "endpoints": [
            "GET /health",
            "POST /predict",
            "POST /predict/batch",
            "GET /stats",
            "GET /model-info",
            "POST /admin/update-model",
        ],
    }


@app.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    """Return liveness and active model readiness status."""
    manager = _get_manager(request)
    return HealthResponse(
        status="healthy",
        model_loaded=manager.model_loaded,
        model_name=manager.model_name,
        model_type=manager.model_type,
        expected_features=EXPECTED_FEATURE_COUNT,
    )


@app.post("/predict", response_model=PredictResponse)
def predict_single(
    payload: PredictRequest,
    background_tasks: BackgroundTasks,
    request: Request,
) -> PredictResponse:
    """Predict defect probability for a single wafer (590 sensor features)."""
    manager = _get_manager(request)
    probs, latency_ms = manager.predict_batch([payload.features])
    prob = float(probs[0])
    pred_cls = int(prob >= manager.threshold)
    label = "defect" if pred_cls == 1 else "normal"

    background_tasks.add_task(
        manager.write_audit_log,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": "/predict",
            "sample_id": payload.sample_id,
            "model_type": manager.model_type,
            "threshold": manager.threshold,
            "probability": round(prob, 6),
            "predicted_class": pred_cls,
            "latency_ms": round(latency_ms, 3),
        },
    )

    return PredictResponse(
        sample_id=payload.sample_id,
        defect_probability=round(prob, 6),
        predicted_class=pred_cls,
        predicted_label=label,
        threshold_used=manager.threshold,
        model_name=manager.model_name,
        model_type=manager.model_type,
        latency_ms=round(latency_ms, 3),
    )


@app.post("/predict/batch", response_model=PredictBatchResponse)
def predict_batch(
    payload: PredictBatchRequest,
    background_tasks: BackgroundTasks,
    request: Request,
) -> PredictBatchResponse:
    """Predict defect probabilities for a batch of wafers."""
    manager = _get_manager(request)
    rows = [rec.features for rec in payload.records]
    probs, total_ms = manager.predict_batch(rows)
    per_item_ms = total_ms / max(len(rows), 1)

    preds: list[PredictResponse] = []
    defects_count = 0
    for rec, p in zip(payload.records, probs):
        prob = float(p)
        pred_cls = int(prob >= manager.threshold)
        defects_count += pred_cls
        preds.append(
            PredictResponse(
                sample_id=rec.sample_id,
                defect_probability=round(prob, 6),
                predicted_class=pred_cls,
                predicted_label="defect" if pred_cls == 1 else "normal",
                threshold_used=manager.threshold,
                model_name=manager.model_name,
                model_type=manager.model_type,
                latency_ms=round(per_item_ms, 3),
            )
        )

    background_tasks.add_task(
        manager.write_audit_log,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": "/predict/batch",
            "batch_size": len(rows),
            "defects_predicted": defects_count,
            "model_type": manager.model_type,
            "threshold": manager.threshold,
            "total_latency_ms": round(total_ms, 3),
        },
    )

    return PredictBatchResponse(
        total_records=len(rows),
        defects_predicted=defects_count,
        model_name=manager.model_name,
        model_type=manager.model_type,
        threshold_used=manager.threshold,
        total_latency_ms=round(total_ms, 3),
        predictions=preds,
    )


@app.get("/stats", response_model=StatsResponse)
def stats(request: Request) -> StatsResponse:
    """Return runtime request/prediction counters."""
    manager = _get_manager(request)
    return StatsResponse(**manager.get_stats())


@app.get("/model-info", response_model=ModelInfoResponse)
def model_info(request: Request) -> ModelInfoResponse:
    """Return metadata of the currently active production model."""
    manager = _get_manager(request)
    return ModelInfoResponse(**manager.get_model_info())


@app.post("/admin/update-model")
def update_model(payload: UpdateModelRequest, request: Request) -> dict[str, Any]:
    """Hot-reload active model (sklearn or onnx) with automatic backup and rollback on failure."""
    manager = _get_manager(request)
    try:
        return manager.hot_reload(
            model_type=payload.model_type,
            model_path=payload.model_path,
            preprocessor_path=payload.preprocessor_path,
            threshold=payload.threshold,
            reason=payload.reason,
        )
    except Exception as exc:
        manager.error_count += 1
        raise HTTPException(status_code=400, detail=str(exc)) from exc
