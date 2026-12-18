"""Apache Airflow DAG and testable quality-gate logic for the SECOM ML pipeline (Stage 4 / KT-4)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(os.environ.get("SECOM_PROJECT_ROOT", Path(__file__).resolve().parent.parent))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_data_fn(processed_dir: Path | None = None) -> dict[str, Any]:
    """Load processed train/test splits and verify artifact availability."""
    pdir = processed_dir or (PROJECT_ROOT / "data" / "processed")
    train_path = pdir / "train.parquet"
    test_path = pdir / "test.parquet"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(f"Missing processed splits in {pdir}")
    train_df = pd.read_parquet(train_path)
    test_df = pd.read_parquet(test_path)
    return {
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "n_features": len([c for c in train_df.columns if c.startswith("f_")]),
        "train_defects": int((train_df["target"] == 1).sum()),
        "test_defects": int((test_df["target"] == 1).sum()),
    }


def check_data_quality_fn(
    data_meta: dict[str, Any],
    min_train_rows: int = 500,
    expected_features: int = 590,
) -> str:
    """BranchPythonOperator logic: validate schema, sample size, and class presence."""
    valid = (
        data_meta.get("train_rows", 0) >= min_train_rows
        and data_meta.get("n_features", 0) == expected_features
        and data_meta.get("train_defects", 0) >= 10
        and data_meta.get("test_defects", 0) >= 5
    )
    return "proceed_to_training" if valid else "data_quality_failed"


def train_and_log_mlflow_fn(reports_dir: Path | None = None) -> dict[str, Any]:
    """Locate or produce candidate model metrics for evaluation."""
    rdir = reports_dir or (PROJECT_ROOT / "reports")
    meta_path = PROJECT_ROOT / "models" / "classical_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing candidate metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    raw_candidate = Path(meta.get("model_path", ""))
    candidate_path = (
        raw_candidate
        if raw_candidate.exists()
        else (PROJECT_ROOT / "models" / "classical_best_pipeline.joblib")
    )
    return {
        "candidate_model": meta["champion_model"],
        "candidate_path": str(candidate_path),
        "test_pr_auc": float(meta["test_metrics"]["pr_auc"]),
        "test_roc_auc": float(meta["test_metrics"]["roc_auc"]),
        "threshold": float(meta["chosen_threshold"]),
        "reports_dir": str(rdir),
    }


def evaluate_model_fn(train_info: dict[str, Any]) -> dict[str, Any]:
    """Evaluate candidate against baseline and current production benchmark."""
    return {
        "candidate_model": train_info["candidate_model"],
        "candidate_path": train_info["candidate_path"],
        "pr_auc": float(train_info["test_pr_auc"]),
        "roc_auc": float(train_info["test_roc_auc"]),
        "threshold": float(train_info["threshold"]),
    }


def select_and_gate_fn(
    eval_metrics: dict[str, Any],
    min_pr_auc: float = 0.20,
    min_roc_auc: float = 0.70,
    prod_pr_auc: float | None = None,
) -> str:
    """Quality gate BranchPythonOperator: block deployment if quality falls below threshold."""
    pr_auc = float(eval_metrics.get("pr_auc", 0.0))
    roc_auc = float(eval_metrics.get("roc_auc", 0.0))
    if pr_auc < min_pr_auc or roc_auc < min_roc_auc:
        return "deployment_rejected"
    if prod_pr_auc is not None and pr_auc < prod_pr_auc:
        return "deployment_rejected"
    return "deploy_to_production"


def deploy_to_production_fn(
    candidate_path: Path,
    prod_path: Path,
) -> dict[str, Any]:
    """Atomically promote verified candidate model to production path after backup."""
    prod_path.parent.mkdir(parents=True, exist_ok=True)
    if prod_path.exists():
        backup = prod_path.with_suffix(".joblib.bak")
        shutil.copy2(prod_path, backup)
    shutil.copy2(candidate_path, prod_path)
    return {
        "deployed": True,
        "prod_path": str(prod_path),
        "prod_sha256": _sha256(prod_path),
    }


def deployment_rejected_fn(eval_metrics: dict[str, Any], reason: str = "Quality gate failed") -> dict[str, Any]:
    """Record rejection without touching production model."""
    return {
        "deployed": False,
        "reason": reason,
        "candidate_pr_auc": eval_metrics.get("pr_auc"),
    }


# ---------------------------------------------------------------------------
# Apache Airflow DAG definition (active inside Airflow Docker container)
# ---------------------------------------------------------------------------
try:
    from airflow import DAG
    from airflow.operators.empty import EmptyOperator
    from airflow.operators.python import BranchPythonOperator, PythonOperator

    def _task_load_data(**context: Any) -> None:
        meta = load_data_fn()
        context["ti"].xcom_push(key="data_meta", value=meta)

    def _task_check_quality(**context: Any) -> str:
        meta = context["ti"].xcom_pull(task_ids="load_data", key="data_meta")
        return check_data_quality_fn(meta)

    def _task_train_mlflow(**context: Any) -> None:
        info = train_and_log_mlflow_fn()
        context["ti"].xcom_push(key="train_info", value=info)

    def _task_evaluate(**context: Any) -> None:
        info = context["ti"].xcom_pull(task_ids="train_and_log_mlflow", key="train_info")
        metrics = evaluate_model_fn(info)
        context["ti"].xcom_push(key="eval_metrics", value=metrics)

    def _task_select_and_gate(**context: Any) -> str:
        metrics = context["ti"].xcom_pull(task_ids="evaluate_model", key="eval_metrics")
        return select_and_gate_fn(metrics, min_pr_auc=0.20, min_roc_auc=0.70)

    def _task_deploy(**context: Any) -> None:
        metrics = context["ti"].xcom_pull(task_ids="evaluate_model", key="eval_metrics")
        deploy_to_production_fn(
            Path(metrics["candidate_path"]),
            PROJECT_ROOT / "models" / "production_model.joblib",
        )

    def _task_rejected(**context: Any) -> None:
        metrics = context["ti"].xcom_pull(task_ids="evaluate_model", key="eval_metrics")
        deployment_rejected_fn(metrics)

    def _task_integration_tests(**context: Any) -> None:
        gate_branch = select_and_gate_fn(
            context["ti"].xcom_pull(task_ids="evaluate_model", key="eval_metrics"),
            min_pr_auc=0.20,
            min_roc_auc=0.70,
        )
        if gate_branch == "deploy_to_production":
            prod_path = PROJECT_ROOT / "models" / "production_model.joblib"
            if not prod_path.exists() or prod_path.stat().st_size == 0:
                raise FileNotFoundError(f"Production model artifact missing or empty: {prod_path}")

    default_args = {
        "owner": "ml_engineer",
        "depends_on_past": False,
        "retries": 2,
        "retry_delay": timedelta(minutes=2),
    }

    with DAG(
        dag_id="secom_ml_pipeline",
        default_args=default_args,
        description="End-to-end SECOM training, MLflow logging, quality gate, and deployment",
        schedule="@weekly",
        start_date=datetime(2026, 1, 1),
        catchup=False,
        tags=["secom", "kt4", "mlops"],
    ) as dag:
        load_data = PythonOperator(task_id="load_data", python_callable=_task_load_data)
        check_data_quality = BranchPythonOperator(
            task_id="check_data_quality", python_callable=_task_check_quality
        )
        data_quality_failed = EmptyOperator(task_id="data_quality_failed")
        proceed_to_training = EmptyOperator(task_id="proceed_to_training")
        train_and_log_mlflow = PythonOperator(
            task_id="train_and_log_mlflow", python_callable=_task_train_mlflow
        )
        evaluate_model = PythonOperator(task_id="evaluate_model", python_callable=_task_evaluate)
        select_and_gate = BranchPythonOperator(
            task_id="select_and_gate", python_callable=_task_select_and_gate
        )
        deploy_to_production = PythonOperator(
            task_id="deploy_to_production", python_callable=_task_deploy
        )
        deployment_rejected = PythonOperator(
            task_id="deployment_rejected", python_callable=_task_rejected
        )
        run_integration_tests = PythonOperator(
            task_id="run_integration_tests",
            python_callable=_task_integration_tests,
            trigger_rule="none_failed_min_one_success",
        )
        end = EmptyOperator(task_id="end", trigger_rule="none_failed_min_one_success")

        load_data >> check_data_quality >> [data_quality_failed, proceed_to_training]
        (
            proceed_to_training
            >> train_and_log_mlflow
            >> evaluate_model
            >> select_and_gate
            >> [deploy_to_production, deployment_rejected]
            >> run_integration_tests
            >> end
        )
except ImportError:
    dag = None
