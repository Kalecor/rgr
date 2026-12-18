"""Pydantic v2 request and response schemas for the SECOM FastAPI service."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


EXPECTED_FEATURE_COUNT = 590


def _validate_feature_vector(values: list[float | None]) -> list[float]:
    """Validate 590 sensor values, allowing None (missing) while rejecting Inf/NaN."""
    if len(values) != EXPECTED_FEATURE_COUNT:
        raise ValueError(
            f"Expected exactly {EXPECTED_FEATURE_COUNT} features, got {len(values)}."
        )
    cleaned: list[float] = []
    for idx, val in enumerate(values):
        if val is None:
            cleaned.append(math.nan)
            continue
        fval = float(val)
        if math.isinf(fval):
            raise ValueError(f"Feature at index {idx} contains Inf/-Inf, which is not allowed.")
        cleaned.append(fval)
    return cleaned


class PredictRequest(BaseModel):
    """Single wafer sensor vector prediction request."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str | None = Field(default=None, description="Optional wafer/sample identifier")
    features: list[float | None] = Field(
        ...,
        description="List of exactly 590 numeric SECOM sensor measurements (null allowed for missing values)",
    )

    @field_validator("features")
    @classmethod
    def check_features(cls, value: list[float | None]) -> list[float]:
        return _validate_feature_vector(value)


class PredictBatchRequest(BaseModel):
    """Batch prediction request for multiple wafers."""

    model_config = ConfigDict(extra="forbid")

    records: list[PredictRequest] = Field(..., min_length=1, max_length=1000)


class PredictResponse(BaseModel):
    """Prediction response for a single wafer."""

    model_config = ConfigDict(protected_namespaces=())

    sample_id: str | None
    defect_probability: float
    predicted_class: int
    predicted_label: str
    threshold_used: float
    model_name: str
    model_type: str
    latency_ms: float


class PredictBatchResponse(BaseModel):
    """Batch prediction response."""

    model_config = ConfigDict(protected_namespaces=())

    total_records: int
    defects_predicted: int
    model_name: str
    model_type: str
    threshold_used: float
    total_latency_ms: float
    predictions: list[PredictResponse]


class UpdateModelRequest(BaseModel):
    """Admin request for hot-reloading the active model without restarting the server."""

    model_config = ConfigDict(protected_namespaces=(), extra="forbid")

    model_type: str = Field(..., pattern="^(sklearn|onnx)$")
    model_path: str | None = Field(default=None, description="Optional custom path to .joblib or .onnx artifact")
    preprocessor_path: str | None = Field(default=None, description="Optional preprocessor path for ONNX mode")
    threshold: float | None = Field(default=None, gt=0.0, lt=1.0)
    reason: str = Field(default="manual_hot_reload", min_length=1, max_length=200)


class HealthResponse(BaseModel):
    """Service health status response."""

    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_loaded: bool
    model_name: str
    model_type: str
    expected_features: int


class StatsResponse(BaseModel):
    """Aggregated prediction statistics."""

    model_config = ConfigDict(protected_namespaces=())

    total_requests: int
    total_predictions: int
    defects_predicted: int
    defect_rate_pct: float
    avg_latency_ms: float
    error_count: int
    model_updates_count: int
    audit_log_path: str


class ModelInfoResponse(BaseModel):
    """Active model metadata and backup history."""

    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    model_type: str
    model_path: str
    threshold: float
    n_input_features: int
    loaded_at: str
    test_pr_auc: float | None = None
    test_roc_auc: float | None = None
    backups_dir: str
    details: dict[str, Any] = Field(default_factory=dict)
