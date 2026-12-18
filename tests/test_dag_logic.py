"""Unit tests for Airflow DAG branching, quality gate protection, and docker-compose validity."""

from __future__ import annotations

import ast
import hashlib
from pathlib import Path

import yaml

from dags.secom_ml_pipeline import (
    check_data_quality_fn,
    deploy_to_production_fn,
    deployment_rejected_fn,
    load_data_fn,
    select_and_gate_fn,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_data_quality_branching() -> None:
    real_meta = load_data_fn()
    assert real_meta["train_rows"] == 1175
    assert real_meta["n_features"] == 590
    assert check_data_quality_fn(real_meta) == "proceed_to_training"

    broken_meta = {"train_rows": 100, "n_features": 590, "train_defects": 2, "test_defects": 1}
    assert check_data_quality_fn(broken_meta) == "data_quality_failed"


def test_quality_gate_protects_production_model_on_failure(tmp_path: Path) -> None:
    prod_model = tmp_path / "production_model.joblib"
    prod_model.write_bytes(b"VALID_PROD_MODEL_V1")
    prod_hash_before = _sha256(prod_model)

    bad_candidate = tmp_path / "bad_candidate.joblib"
    bad_candidate.write_bytes(b"BROKEN_CANDIDATE_V2")

    # Case 1: Candidate PR-AUC below threshold -> rejected, prod untouched
    branch_low = select_and_gate_fn(
        {"pr_auc": 0.1439, "roc_auc": 0.6242},
        min_pr_auc=0.20,
        min_roc_auc=0.70,
    )
    assert branch_low == "deployment_rejected"
    if branch_low == "deploy_to_production":
        deploy_to_production_fn(bad_candidate, prod_model)
    else:
        res = deployment_rejected_fn({"pr_auc": 0.1439})
        assert res["deployed"] is False
    assert _sha256(prod_model) == prod_hash_before

    # Case 2: Candidate passes gate -> promoted and SHA-256 updates
    good_candidate = tmp_path / "good_candidate.joblib"
    good_candidate.write_bytes(b"GOOD_CHAMPION_V2")
    branch_ok = select_and_gate_fn(
        {"pr_auc": 0.2257, "roc_auc": 0.8063},
        min_pr_auc=0.20,
        min_roc_auc=0.70,
    )
    assert branch_ok == "deploy_to_production"
    deploy_res = deploy_to_production_fn(good_candidate, prod_model)
    assert deploy_res["deployed"] is True
    assert _sha256(prod_model) == _sha256(good_candidate)
    assert (tmp_path / "production_model.joblib.bak").exists()


def test_dag_ast_structure_and_docker_compose_yaml() -> None:
    dag_src = Path("e:/rgr/dags/secom_ml_pipeline.py").read_text(encoding="utf-8")
    tree = ast.parse(dag_src)
    assert tree is not None
    for required_task in [
        "load_data",
        "check_data_quality",
        "data_quality_failed",
        "proceed_to_training",
        "train_and_log_mlflow",
        "evaluate_model",
        "select_and_gate",
        "deploy_to_production",
        "deployment_rejected",
        "run_integration_tests",
        "BranchPythonOperator",
        "xcom_push",
    ]:
        assert required_task in dag_src

    compose = yaml.safe_load(Path("e:/rgr/docker-compose.yaml").read_text(encoding="utf-8"))
    assert "services" in compose
    assert {"postgres", "airflow-init", "airflow-webserver", "airflow-scheduler"} <= set(
        compose["services"].keys()
    )
    assert compose["x-airflow-common"]["image"] == "secom-airflow:2.10.5"
    dockerfile = Path("e:/rgr/Dockerfile.airflow").read_text(encoding="utf-8")
    assert "FROM apache/airflow:2.10.5" in dockerfile
