"""Stream-generate a ~1.6 GB synthetic scaled SECOM CSV preserving statistical properties."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psutil

from src.config import DATA_DIR, DATA_RAW_DIR, RANDOM_SEED, REPORTS_DIR
from src.data.prepare import load_raw_secom


def generate_scaled_secom(
    scale_factor: int = 300,
    chunk_blocks: int = 10,
    output_path: Path | None = None,
    noise_ratio: float = 0.01,
) -> dict[str, Any]:
    """Generate a scaled synthetic SECOM CSV (~1.6 GB) in streaming chunks.

    Note: Scaling is synthetic and used solely to benchmark out-of-core PySpark processing
    under strict driver memory limits (spark.driver.memory=512m).
    """
    out_file = output_path or (DATA_DIR / "bigdata" / "secom_scaled.csv")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        out_file.unlink()

    t0 = time.perf_counter()
    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024**2)

    raw_df = load_raw_secom(DATA_RAW_DIR)
    feature_cols = [f"f_{i}" for i in range(590)]
    base_x = raw_df[feature_cols].to_numpy(dtype=np.float32)
    base_nan_mask = np.isnan(base_x)
    base_y = raw_df["target"].to_numpy(dtype=np.int8)
    base_month = raw_df["timestamp"].dt.to_period("M").astype(str).to_numpy()

    col_stds = np.nanstd(base_x, axis=0).astype(np.float32)
    col_stds = np.where(np.isnan(col_stds) | (col_stds <= 0.0), 0.0, col_stds)

    out_cols = ["target", "month"] + feature_cols
    n_base = len(raw_df)
    total_rows = 0
    n_chunks = (scale_factor + chunk_blocks - 1) // chunk_blocks

    for chunk_idx in range(n_chunks):
        blocks_in_chunk = min(chunk_blocks, scale_factor - chunk_idx * chunk_blocks)
        rng = np.random.default_rng(RANDOM_SEED + chunk_idx)

        x_rep = np.tile(base_x, (blocks_in_chunk, 1))
        nan_rep = np.tile(base_nan_mask, (blocks_in_chunk, 1))
        y_rep = np.tile(base_y, blocks_in_chunk)
        m_rep = np.tile(base_month, blocks_in_chunk)

        # Add small Gaussian perturbation to non-constant, non-missing cells
        noise = rng.normal(loc=0.0, scale=noise_ratio, size=x_rep.shape).astype(np.float32)
        noise *= col_stds[None, :]
        x_rep = np.where(nan_rep, np.nan, x_rep + noise)

        chunk_df = pd.DataFrame(x_rep, columns=feature_cols)
        chunk_df.insert(0, "month", m_rep)
        chunk_df.insert(0, "target", y_rep)

        chunk_df.to_csv(
            out_file,
            mode="w" if chunk_idx == 0 else "a",
            header=(chunk_idx == 0),
            index=False,
            float_format="%.5g",
        )
        total_rows += len(chunk_df)
        rss_mb = proc.memory_info().rss / (1024**2)
        peak_rss_mb = max(peak_rss_mb, rss_mb)

    elapsed = round(time.perf_counter() - t0, 2)
    size_bytes = int(out_file.stat().st_size)
    meta = {
        "synthetic_scaling_note": (
            "Dataset is synthetically scaled from UCI SECOM (1567 rows x 300) "
            "to validate out-of-core PySpark execution on >1.5 GB data."
        ),
        "output_path": str(out_file),
        "scale_factor": scale_factor,
        "base_rows": n_base,
        "total_rows": total_rows,
        "n_features": len(feature_cols),
        "defect_rate_pct": round(float(base_y.mean() * 100.0), 2),
        "file_size_bytes": size_bytes,
        "file_size_gb": round(size_bytes / (1024**3), 3),
        "generation_time_sec": elapsed,
        "peak_rss_mb": round(peak_rss_mb, 2),
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = REPORTS_DIR / "stage4_bigdata_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== Scaled SECOM CSV Generation Complete ===")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return meta


if __name__ == "__main__":
    generate_scaled_secom()
