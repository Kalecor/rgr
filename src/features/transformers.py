"""Custom scikit-learn transformers for UCI SECOM without data leakage."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def _to_float_array(X: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Convert DataFrame or ndarray to a 2D float64 NumPy array and column names."""
    if isinstance(X, pd.DataFrame):
        return X.to_numpy(dtype=np.float64), [str(c) for c in X.columns]
    arr = np.asarray(X, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D input, got shape {arr.shape}")
    return arr, [f"f_{i}" for i in range(arr.shape[1])]


class SecomSensorCleaner(BaseEstimator, TransformerMixin):
    """Drop constant sensors and sensors exceeding max_missing_ratio (fit on train only)."""

    def __init__(self, max_missing_ratio: float = 0.50) -> None:
        self.max_missing_ratio = max_missing_ratio

    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray | None = None) -> "SecomSensorCleaner":
        arr, col_names = _to_float_array(X)
        self.n_features_in_ = arr.shape[1]
        self.feature_names_in_ = np.asarray(col_names, dtype=object)

        keep_indices: list[int] = []
        keep_names: list[str] = []
        for idx in range(arr.shape[1]):
            col = arr[:, idx]
            miss_ratio = float(np.mean(np.isnan(col)))
            if miss_ratio > self.max_missing_ratio:
                continue
            valid = col[~np.isnan(col)]
            if valid.size == 0:
                continue
            # Drop constant columns (zero spread)
            if float(np.nanstd(valid)) <= 0.0 or np.unique(valid).size <= 1:
                continue
            keep_indices.append(idx)
            keep_names.append(col_names[idx])

        self.keep_indices_ = np.asarray(keep_indices, dtype=np.int64)
        self.selected_feature_names_ = np.asarray(keep_names, dtype=object)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        arr, _ = _to_float_array(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {arr.shape[1]}."
            )
        return arr[:, self.keep_indices_].astype(np.float32)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return self.selected_feature_names_


class SecomRowAggregator(BaseEstimator, TransformerMixin):
    """Compute leak-free row-level sensor statistics and deduplicated MAR/MNAR missing flags."""

    def __init__(
        self,
        add_missing_flags: bool = True,
        min_flag_missing: float = 0.05,
        max_flag_missing: float = 0.60,
    ) -> None:
        self.add_missing_flags = add_missing_flags
        self.min_flag_missing = min_flag_missing
        self.max_flag_missing = max_flag_missing

    def fit(self, X: pd.DataFrame | np.ndarray, y: np.ndarray | None = None) -> "SecomRowAggregator":
        arr, col_names = _to_float_array(X)
        self.n_features_in_ = arr.shape[1]
        self.feature_names_in_ = np.asarray(col_names, dtype=object)

        n_cols = arr.shape[1]
        active_indices: list[int] = []
        iqr_low: list[float] = []
        iqr_high: list[float] = []
        means: list[float] = []
        stds: list[float] = []

        for idx in range(n_cols):
            col = arr[:, idx]
            valid = col[~np.isnan(col)]
            if valid.size < 10:
                continue
            std_val = float(np.std(valid, ddof=1))
            if std_val <= 1e-12:
                continue
            q1, q3 = np.percentile(valid, [25.0, 75.0])
            iqr = float(q3 - q1)
            active_indices.append(idx)
            if iqr > 1e-12:
                iqr_low.append(float(q1 - 1.5 * iqr))
                iqr_high.append(float(q3 + 1.5 * iqr))
            else:
                iqr_low.append(-np.inf)
                iqr_high.append(np.inf)
            means.append(float(np.mean(valid)))
            stds.append(std_val)

        self.active_indices_ = np.asarray(active_indices, dtype=np.int64)
        self.iqr_low_ = np.asarray(iqr_low, dtype=np.float64)
        self.iqr_high_ = np.asarray(iqr_high, dtype=np.float64)
        self.means_ = np.asarray(means, dtype=np.float64)
        self.stds_ = np.asarray(stds, dtype=np.float64)

        # Deduplicate synchronous missingness indicators (MAR/MNAR regimes found in Stage 1)
        flag_indices: list[int] = []
        flag_patterns: list[np.ndarray] = []
        if self.add_missing_flags:
            miss_ratios = np.mean(np.isnan(arr), axis=0)
            candidates = [
                i
                for i in range(n_cols)
                if self.min_flag_missing <= float(miss_ratios[i]) <= self.max_flag_missing
            ]
            for idx in candidates:
                ind = np.isnan(arr[:, idx]).astype(np.float64)
                is_dup = False
                for prev in flag_patterns:
                    corr = float(np.corrcoef(ind, prev)[0, 1])
                    if np.isnan(corr) or abs(corr) > 0.98:
                        is_dup = True
                        break
                if not is_dup:
                    flag_indices.append(idx)
                    flag_patterns.append(ind)

        self.flag_indices_ = np.asarray(flag_indices, dtype=np.int64)
        base_names = [
            "row_missing_count",
            "row_missing_ratio",
            "row_zero_count",
            "row_iqr_outlier_count",
            "row_z_extreme_count",
        ]
        flag_names = [f"miss_{col_names[i]}" for i in flag_indices]
        self.output_names_ = np.asarray(base_names + flag_names, dtype=object)
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        arr, _ = _to_float_array(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {arr.shape[1]}."
            )

        is_nan = np.isnan(arr)
        row_miss_count = np.sum(is_nan, axis=1, dtype=np.float64)
        row_miss_ratio = row_miss_count / float(self.n_features_in_)
        row_zero_count = np.sum(arr == 0.0, axis=1, dtype=np.float64)

        # Outlier counts against train-fitted IQR and Z-score bounds (NaNs are ignored safely)
        sub = arr[:, self.active_indices_]
        sub_nan = np.isnan(sub)
        below_iqr = (~sub_nan) & (sub < self.iqr_low_)
        above_iqr = (~sub_nan) & (sub > self.iqr_high_)
        row_iqr_out = np.sum(below_iqr | above_iqr, axis=1, dtype=np.float64)

        z_abs = np.abs((sub - self.means_) / self.stds_)
        row_z_out = np.sum((~sub_nan) & (z_abs > 3.0), axis=1, dtype=np.float64)

        cols = [
            row_miss_count,
            row_miss_ratio,
            row_zero_count,
            row_iqr_out,
            row_z_out,
        ]
        if self.add_missing_flags and len(self.flag_indices_) > 0:
            for idx in self.flag_indices_:
                cols.append(is_nan[:, idx].astype(np.float64))

        return np.column_stack(cols).astype(np.float32)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return self.output_names_


def build_preprocessor(
    sensor_cols: list[str],
    max_missing_ratio: float = 0.50,
    scaler_type: Literal["standard", "minmax"] = "standard",
    add_row_stats: bool = True,
    add_missing_flags: bool = True,
) -> ColumnTransformer:
    """Build a leak-free ColumnTransformer combining cleaned sensors and row aggregates."""
    scaler_cls = StandardScaler if scaler_type == "standard" else MinMaxScaler

    sensor_pipe = Pipeline(
        steps=[
            ("cleaner", SecomSensorCleaner(max_missing_ratio=max_missing_ratio)),
            ("imputer", SimpleImputer(strategy="median")),
            ("var_thresh", VarianceThreshold(threshold=1e-4)),
            ("scaler", scaler_cls()),
        ]
    )

    transformers: list[tuple[str, Pipeline, list[str]]] = [
        ("sensors", sensor_pipe, sensor_cols),
    ]

    if add_row_stats:
        agg_pipe = Pipeline(
            steps=[
                ("row_agg", SecomRowAggregator(add_missing_flags=add_missing_flags)),
                ("imputer", SimpleImputer(strategy="median")),
                ("var_thresh", VarianceThreshold(threshold=0.0)),
                ("scaler", scaler_cls()),
            ]
        )
        transformers.append(("aggregates", agg_pipe, sensor_cols))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )
