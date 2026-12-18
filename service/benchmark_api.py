"""Benchmark FastAPI latency and throughput under sequential vs concurrent load."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd

from src.config import PROJECT_ROOT, REPORTS_DIR


def _load_sample_payloads(n: int = 40) -> list[dict[str, Any]]:
    df = pd.read_parquet(PROJECT_ROOT / "data" / "processed" / "test.parquet")
    cols = [f"f_{i}" for i in range(590)]
    payloads: list[dict[str, Any]] = []
    for i in range(n):
        row = df[cols].iloc[i % len(df)]
        vec = [None if pd.isna(v) else float(v) for v in row.tolist()]
        payloads.append({"sample_id": f"bench_{i}", "features": vec})
    return payloads


def _single_post(client: httpx.Client, url: str, payload: dict[str, Any]) -> float:
    t0 = time.perf_counter()
    resp = client.post(url, json=payload, timeout=15.0)
    resp.raise_for_status()
    return (time.perf_counter() - t0) * 1000.0


def run_benchmark(n_requests: int = 40, port: int = 8011) -> dict[str, Any]:
    """Start uvicorn locally, benchmark sequential vs concurrent (4, 8 workers), and stop."""
    base_url = f"http://127.0.0.1:{port}"
    payloads = _load_sample_payloads(n_requests)

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "service.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        # Wait for /health readiness
        deadline = time.perf_counter() + 25.0
        ready = False
        with httpx.Client() as client:
            while time.perf_counter() < deadline:
                try:
                    r = client.get(f"{base_url}/health", timeout=2.0)
                    if r.status_code == 200 and r.json().get("model_loaded"):
                        ready = True
                        break
                except Exception:
                    time.sleep(0.3)

            if not ready:
                stderr_out = ""
                if proc.stderr is not None:
                    proc.terminate()
                    stderr_out = proc.stderr.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"FastAPI server failed to become ready within 25s. stderr={stderr_out}")

            # Warmup
            for p in payloads[:5]:
                _single_post(client, f"{base_url}/predict", p)

            results: dict[str, Any] = {"n_requests": n_requests, "modes": {}}
            for workers in [1, 4, 8]:
                t_wall_start = time.perf_counter()
                if workers == 1:
                    latencies = [_single_post(client, f"{base_url}/predict", p) for p in payloads]
                else:
                    def _worker(p: dict[str, Any]) -> float:
                        with httpx.Client() as c:
                            return _single_post(c, f"{base_url}/predict", p)

                    with ThreadPoolExecutor(max_workers=workers) as pool:
                        latencies = list(pool.map(_worker, payloads))
                wall_sec = time.perf_counter() - t_wall_start
                arr = np.asarray(latencies, dtype=np.float64)
                key = f"workers_{workers}"
                results["modes"][key] = {
                    "workers": workers,
                    "wall_sec": round(wall_sec, 4),
                    "rps": round(n_requests / wall_sec, 2),
                    "mean_ms": round(float(np.mean(arr)), 2),
                    "std_ms": round(float(np.std(arr, ddof=1)), 2),
                    "p50_ms": round(float(np.percentile(arr, 50)), 2),
                    "p95_ms": round(float(np.percentile(arr, 95)), 2),
                }

            stats = client.get(f"{base_url}/stats", timeout=5.0).json()
            results["server_stats"] = stats
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()

    out_path = REPORTS_DIR / "stage4_api_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== FastAPI Benchmark Complete ===")
    print(json.dumps(results["modes"], indent=2))
    return results


if __name__ == "__main__":
    run_benchmark()
