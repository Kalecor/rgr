"""Reproducible data loading, dtype optimization, and stratified splitting for UCI SECOM."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    RANDOM_SEED,
    TEST_SIZE,
)

EXPECTED_ROWS = 1567
EXPECTED_FEATURES = 590
EXPECTED_DEFECTS = 104


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 hex digest for a file."""
    hasher = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_raw_secom(raw_dir: Path = DATA_RAW_DIR) -> pd.DataFrame:
    """Load raw SECOM features, labels, and timestamps with invariant checks.

    Mapping of target labels:
        -1 (pass / normal) -> 0
         1 (fail / defect) -> 1
    """
    features_path = raw_dir / "secom.data"
    labels_path = raw_dir / "secom_labels.data"

    if not features_path.exists():
        raise FileNotFoundError(f"Missing features file: {features_path}")
    if not labels_path.exists():
        raise FileNotFoundError(f"Missing labels file: {labels_path}")

    feature_cols = [f"f_{i}" for i in range(EXPECTED_FEATURES)]
    features_df = pd.read_csv(
        features_path,
        sep=r"\s+",
        header=None,
        names=feature_cols,
        na_values=["NaN"],
        dtype=np.float64,
        engine="c",
    )

    labels_df = pd.read_csv(
        labels_path,
        sep=r"\s+",
        header=None,
        names=["raw_label", "timestamp"],
        quotechar='"',
    )

    if len(features_df) != EXPECTED_ROWS or features_df.shape[1] != EXPECTED_FEATURES:
        raise ValueError(
            f"Unexpected features shape {features_df.shape}; "
            f"expected ({EXPECTED_ROWS}, {EXPECTED_FEATURES})."
        )
    if len(labels_df) != EXPECTED_ROWS:
        raise ValueError(
            f"Unexpected labels row count {len(labels_df)}; expected {EXPECTED_ROWS}."
        )

    # Validate raw target values before mapping
    unique_raw = set(labels_df["raw_label"].dropna().unique().tolist())
    if unique_raw != {-1, 1}:
        raise ValueError(f"Unexpected raw target values: {unique_raw}")

    target = labels_df["raw_label"].map({-1: 0, 1: 1}).astype(np.int64)
    timestamp = pd.to_datetime(
        labels_df["timestamp"],
        format="%d/%m/%Y %H:%M:%S",
        errors="raise",
    )

    if target.isna().any() or timestamp.isna().any():
        raise ValueError("Missing values found in target or timestamp after parsing.")

    n_defects = int((target == 1).sum())
    if n_defects != EXPECTED_DEFECTS:
        raise ValueError(f"Expected {EXPECTED_DEFECTS} defects, got {n_defects}.")

    df = features_df.copy()
    df["target"] = target
    df["timestamp"] = timestamp
    df["sample_id"] = np.arange(len(df), dtype=np.int32)
    return df


def optimize_dtypes(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Downcast float64 sensor features to float32 and target to int8.

    Returns the optimized DataFrame and memory/precision statistics.
    """
    mem_before_bytes = int(df.memory_usage(deep=True).sum())
    feature_cols = [c for c in df.columns if c.startswith("f_")]

    optimized = df.copy()
    # Compute max relative rounding error on non-zero, non-NaN values
    vals_64 = optimized[feature_cols].to_numpy(dtype=np.float64)
    vals_32 = vals_64.astype(np.float32)
    valid_mask = (~np.isnan(vals_64)) & (vals_64 != 0.0)
    rel_err = np.abs(vals_64[valid_mask] - vals_32[valid_mask].astype(np.float64)) / np.abs(
        vals_64[valid_mask]
    )
    max_rel_error = float(np.max(rel_err)) if rel_err.size > 0 else 0.0
    mean_rel_error = float(np.mean(rel_err)) if rel_err.size > 0 else 0.0

    for col in feature_cols:
        optimized[col] = optimized[col].astype(np.float32)
    optimized["target"] = optimized["target"].astype(np.int8)

    mem_after_bytes = int(optimized.memory_usage(deep=True).sum())
    saved_bytes = mem_before_bytes - mem_after_bytes
    saved_pct = (saved_bytes / mem_before_bytes) * 100.0

    stats = {
        "mem_before_bytes": mem_before_bytes,
        "mem_after_bytes": mem_after_bytes,
        "mem_before_mb": round(mem_before_bytes / (1024**2), 4),
        "mem_after_mb": round(mem_after_bytes / (1024**2), 4),
        "saved_bytes": saved_bytes,
        "saved_pct": round(saved_pct, 2),
        "max_rel_error": max_rel_error,
        "mean_rel_error": mean_rel_error,
    }
    return optimized, stats


def split_and_save(
    df: pd.DataFrame,
    output_dir: Path = DATA_PROCESSED_DIR,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> dict[str, Any]:
    """Perform stratified train/test split BEFORE any preprocessing and save to Parquet."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Stratified split guarantees class ratio preservation without data leakage
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["target"],
    )

    # Verify zero index overlap between splits
    if not set(train_df["sample_id"]).isdisjoint(set(test_df["sample_id"])):
        raise RuntimeError("Data leakage detected: train and test sample_ids overlap!")

    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_path = output_dir / "train.parquet"
    test_path = output_dir / "test.parquet"
    train_df.to_parquet(train_path, index=False, compression="snappy")
    test_df.to_parquet(test_path, index=False, compression="snappy")

    split_info = {
        "random_seed": random_state,
        "test_size": test_size,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_defects": int((train_df["target"] == 1).sum()),
        "test_defects": int((test_df["target"] == 1).sum()),
        "train_defect_rate_pct": round(float(train_df["target"].mean() * 100.0), 4),
        "test_defect_rate_pct": round(float(test_df["target"].mean() * 100.0), 4),
        "train_parquet_bytes": int(train_path.stat().st_size),
        "test_parquet_bytes": int(test_path.stat().st_size),
        "train_sha256": compute_sha256(train_path),
        "test_sha256": compute_sha256(test_path),
    }
    return split_info


def run_preparation(
    raw_dir: Path = DATA_RAW_DIR,
    output_dir: Path = DATA_PROCESSED_DIR,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute the full Stage 1 data preparation pipeline with step timings."""
    timings: dict[str, float] = {}

    t0 = time.perf_counter()
    raw_df = load_raw_secom(raw_dir=raw_dir)
    timings["load_raw_sec"] = round(time.perf_counter() - t0, 4)

    t1 = time.perf_counter()
    opt_df, mem_stats = optimize_dtypes(raw_df)
    timings["optimize_dtypes_sec"] = round(time.perf_counter() - t1, 4)

    t2 = time.perf_counter()
    split_info = split_and_save(
        opt_df,
        output_dir=output_dir,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
    )
    timings["split_and_save_sec"] = round(time.perf_counter() - t2, 4)

    timings["total_sec"] = round(
        timings["load_raw_sec"]
        + timings["optimize_dtypes_sec"]
        + timings["split_and_save_sec"],
        4,
    )

    metadata: dict[str, Any] = {
        "dataset": "UCI SECOM",
        "source_url": "https://archive.ics.uci.edu/dataset/179/secom",
        "license": "CC BY 4.0",
        "raw_files": {
            "secom.data": {
                "bytes": int((raw_dir / "secom.data").stat().st_size),
                "sha256": compute_sha256(raw_dir / "secom.data"),
            },
            "secom_labels.data": {
                "bytes": int((raw_dir / "secom_labels.data").stat().st_size),
                "sha256": compute_sha256(raw_dir / "secom_labels.data"),
            },
        },
        "shape": {
            "rows": int(len(opt_df)),
            "features": EXPECTED_FEATURES,
            "defects": int((opt_df["target"] == 1).sum()),
            "normal": int((opt_df["target"] == 0).sum()),
        },
        "memory_optimization": mem_stats,
        "split": split_info,
        "timings_sec": timings,
    }

    meta_path = output_dir / "split_metadata.json"
    with meta_path.open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    if verbose:
        print("=== UCI SECOM Data Preparation Complete ===")
        print(
            f"Shape: {metadata['shape']['rows']} x {metadata['shape']['features']} | "
            f"Defects: {metadata['shape']['defects']} / {metadata['shape']['rows']} "
            f"({metadata['shape']['defects'] / metadata['shape']['rows'] * 100:.2f}%)"
        )
        print(
            f"Memory: {mem_stats['mem_before_mb']:.3f} MB -> {mem_stats['mem_after_mb']:.3f} MB "
            f"(-{mem_stats['saved_pct']:.2f}%, max rel err={mem_stats['max_rel_error']:.2e})"
        )
        print(
            f"Train: {split_info['train_rows']} rows ({split_info['train_defects']} defects, "
            f"{split_info['train_defect_rate_pct']:.2f}%)"
        )
        print(
            f"Test:  {split_info['test_rows']} rows ({split_info['test_defects']} defects, "
            f"{split_info['test_defect_rate_pct']:.2f}%)"
        )
        print(f"Train SHA-256: {split_info['train_sha256']}")
        print(f"Test  SHA-256: {split_info['test_sha256']}")
        print(f"Timings (sec): {timings}")

    return metadata


if __name__ == "__main__":
    run_preparation()
