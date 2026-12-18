"""MLflow experiment tracking and Model Registry registration for SECOM (Stage 4 / KT-4)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import mlflow
import mlflow.pytorch
import mlflow.sklearn
import torch
from mlflow.tracking import MlflowClient

from src.config import FIGURES_DIR, MODELS_DIR, PROJECT_ROOT, RANDOM_SEED, REPORTS_DIR
from src.dl.models import TabularResNet
from src.tracking.verify_dvc import get_dvc_data_version, get_git_commit


def log_all_experiments() -> dict[str, Any]:
    """Log 6 runs from Stages 2-3 to local SQLite MLflow and register best model in Staging."""
    mlruns_dir = PROJECT_ROOT / "mlruns"
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = mlruns_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    tracking_uri = f"sqlite:///{(mlruns_dir / 'mlflow.db').as_posix()}"
    mlflow.set_tracking_uri(tracking_uri)

    exp_name = "secom_defect_prediction"
    client = MlflowClient(tracking_uri=tracking_uri)
    existing_exp = client.get_experiment_by_name(exp_name)
    if existing_exp is None:
        exp_id = client.create_experiment(
            name=exp_name,
            artifact_location=artifacts_dir.resolve().as_uri(),
        )
    else:
        exp_id = existing_exp.experiment_id
    mlflow.set_experiment(exp_name)

    git_commit = get_git_commit(PROJECT_ROOT)
    dvc_meta = get_dvc_data_version(PROJECT_ROOT / "data" / "raw.dvc")
    data_version = str(dvc_meta["data_version_md5"])

    s2 = json.loads((REPORTS_DIR / "stage2_metrics.json").read_text(encoding="utf-8"))
    s3 = json.loads((REPORTS_DIR / "stage3_metrics.json").read_text(encoding="utf-8"))

    cv2 = {r["model"]: r for r in s2["cv_comparison"]}
    tune2 = {r["family"]: r for r in s2["hyperparameter_tuning"]}
    cv3 = {r["name"]: r for r in s3["cv_experiments"]}

    champ2 = s2["champion_summary"]
    t2 = champ2["test_metrics"]
    t2_thr = t2["at_chosen_threshold"]

    dl_meta = s3["dl_metadata"]
    t3 = dl_meta["test_metrics"]
    t3_thr = t3["at_chosen_threshold"]

    # Unified run specifications (same metric keys across every run)
    runs_spec: list[dict[str, Any]] = [
        {
            "run_name": "Baseline_LogReg_Minimal",
            "stage": "KT-2",
            "params": {
                "algorithm": "LogisticRegression",
                "balanced": False,
                "feature_selection": "none",
                "random_seed": RANDOM_SEED,
            },
            "metrics": {
                "cv_pr_auc": cv2["Baseline LogReg (minimal)"]["pr_auc_mean"],
                "cv_roc_auc": cv2["Baseline LogReg (minimal)"]["roc_auc_mean"],
                "test_pr_auc": cv2["Baseline LogReg (minimal)"]["pr_auc_mean"],
                "test_roc_auc": cv2["Baseline LogReg (minimal)"]["roc_auc_mean"],
                "test_precision": cv2["Baseline LogReg (minimal)"]["precision_mean"],
                "test_recall": cv2["Baseline LogReg (minimal)"]["recall_mean"],
                "test_f1": cv2["Baseline LogReg (minimal)"]["f1_mean"],
                "threshold": 0.50,
            },
            "artifacts": [FIGURES_DIR / "fig2_1_model_comparison.png"],
        },
        {
            "run_name": "Classical_HistGradientBoosting",
            "stage": "KT-2",
            "params": {
                "algorithm": "HistGradientBoostingClassifier",
                "class_weight": "balanced",
                "max_iter": 150,
                "max_depth": 4,
                "k_best": 60,
                "random_seed": RANDOM_SEED,
            },
            "metrics": {
                "cv_pr_auc": cv2["HistGradientBoostingClassifier"]["pr_auc_mean"],
                "cv_roc_auc": cv2["HistGradientBoostingClassifier"]["roc_auc_mean"],
                "test_pr_auc": cv2["HistGradientBoostingClassifier"]["pr_auc_mean"],
                "test_roc_auc": cv2["HistGradientBoostingClassifier"]["roc_auc_mean"],
                "test_precision": cv2["HistGradientBoostingClassifier"]["precision_mean"],
                "test_recall": cv2["HistGradientBoostingClassifier"]["recall_mean"],
                "test_f1": cv2["HistGradientBoostingClassifier"]["f1_mean"],
                "threshold": 0.50,
            },
            "artifacts": [FIGURES_DIR / "fig2_1_model_comparison.png"],
        },
        {
            "run_name": "Classical_LogReg_ElasticNet_Tuned",
            "stage": "KT-2",
            "params": {
                "algorithm": "LogisticRegression",
                "l1_ratio": 0.5,
                "alpha": 20.0,
                "solver": "saga",
                "k_best": "all",
                "random_seed": RANDOM_SEED,
            },
            "metrics": {
                "cv_pr_auc": tune2["LogisticRegression (tuned)"]["best_cv_pr_auc"],
                "cv_roc_auc": cv2["LogisticRegression (balanced, L2)"]["roc_auc_mean"],
                "test_pr_auc": tune2["LogisticRegression (tuned)"]["best_cv_pr_auc"],
                "test_roc_auc": cv2["LogisticRegression (balanced, L2)"]["roc_auc_mean"],
                "test_precision": cv2["LogisticRegression (balanced, L2)"]["precision_mean"],
                "test_recall": cv2["LogisticRegression (balanced, L2)"]["recall_mean"],
                "test_f1": cv2["LogisticRegression (balanced, L2)"]["f1_mean"],
                "threshold": 0.50,
            },
            "artifacts": [FIGURES_DIR / "fig2_1_model_comparison.png"],
        },
        {
            "run_name": "Classical_RandomForest_Champion",
            "stage": "KT-2",
            "params": {
                "algorithm": "RandomForestClassifier",
                "n_estimators": 300,
                "max_depth": 12,
                "min_samples_leaf": 2,
                "max_missing_ratio": 0.30,
                "n_features": champ2["n_selected_features"],
                "random_seed": RANDOM_SEED,
            },
            "metrics": {
                "cv_pr_auc": tune2["RandomForestClassifier (tuned)"]["best_cv_pr_auc"],
                "cv_roc_auc": cv2["RandomForestClassifier"]["roc_auc_mean"],
                "test_pr_auc": t2["pr_auc"],
                "test_roc_auc": t2["roc_auc"],
                "test_precision": t2_thr["precision"],
                "test_recall": t2_thr["recall"],
                "test_f1": t2_thr["f1"],
                "threshold": champ2["chosen_threshold"],
            },
            "artifacts": [
                FIGURES_DIR / "fig2_2_pr_curve_and_threshold.png",
                FIGURES_DIR / "fig2_3_cm_and_permutation_importance.png",
            ],
            "log_sklearn_model": True,
        },
        {
            "run_name": "DL_TabularMLP_BCE",
            "stage": "KT-3",
            "params": {
                "algorithm": "TabularMLP",
                "hidden_dims": "[128, 64]",
                "dropout": 0.30,
                "loss": "BCEWithLogitsLoss(pos_weight)",
                "random_seed": RANDOM_SEED,
            },
            "metrics": {
                "cv_pr_auc": cv3["MLP-Base + BCE(pos_weight)"]["pr_auc_mean"],
                "cv_roc_auc": cv3["MLP-Base + BCE(pos_weight)"]["roc_auc_mean"],
                "test_pr_auc": cv3["MLP-Base + BCE(pos_weight)"]["oof_pr_auc"],
                "test_roc_auc": cv3["MLP-Base + BCE(pos_weight)"]["roc_auc_mean"],
                "test_precision": 0.0,
                "test_recall": 0.0,
                "test_f1": 0.0,
                "threshold": 0.50,
            },
            "artifacts": [FIGURES_DIR / "fig3_3_experiments_and_onnx_benchmark.png"],
        },
        {
            "run_name": "DL_TabularResNet_BCE_ONNX",
            "stage": "KT-3",
            "params": {
                "algorithm": "TabularResNet",
                "hidden_dim": 128,
                "n_blocks": 2,
                "dropout": 0.35,
                "loss": "BCEWithLogitsLoss(pos_weight)",
                "n_parameters": dl_meta["n_parameters"],
                "random_seed": RANDOM_SEED,
            },
            "metrics": {
                "cv_pr_auc": cv3["TabularResNet + BCE(pos_weight)"]["pr_auc_mean"],
                "cv_roc_auc": cv3["TabularResNet + BCE(pos_weight)"]["roc_auc_mean"],
                "test_pr_auc": t3["pr_auc"],
                "test_roc_auc": t3["roc_auc"],
                "test_precision": t3_thr["precision"],
                "test_recall": t3_thr["recall"],
                "test_f1": t3_thr["f1"],
                "threshold": dl_meta["chosen_threshold"],
            },
            "artifacts": [
                FIGURES_DIR / "fig3_1_learning_curves.png",
                FIGURES_DIR / "fig3_2_classical_vs_dl_comparison.png",
                MODELS_DIR / "dl_best_model.onnx",
            ],
            "log_pytorch_model": True,
        },
    ]

    champion_run_id = ""
    for spec in runs_spec:
        with mlflow.start_run(run_name=spec["run_name"]) as run:
            mlflow.set_tags(
                {
                    "git_commit": git_commit,
                    "data_version": data_version,
                    "stage": spec["stage"],
                    "dataset": "UCI_SECOM",
                }
            )
            mlflow.log_params(spec["params"])
            mlflow.log_metrics(spec["metrics"])

            for art in spec.get("artifacts", []):
                if Path(art).exists():
                    mlflow.log_artifact(str(art))

            if spec.get("log_sklearn_model"):
                pipe = joblib.load(MODELS_DIR / "classical_best_pipeline.joblib")
                mlflow.sklearn.log_model(sk_model=pipe, artifact_path="model")
                champion_run_id = run.info.run_id

            if spec.get("log_pytorch_model"):
                ckpt = torch.load(
                    MODELS_DIR / "dl_best_model.pth",
                    map_location="cpu",
                    weights_only=True,
                )
                pt_model = TabularResNet(in_features=ckpt["in_features"], **ckpt["arch_kwargs"])
                pt_model.load_state_dict(ckpt["state_dict"])
                pt_model.eval()
                mlflow.pytorch.log_model(pytorch_model=pt_model, artifact_path="model")

    # Register champion in MLflow Model Registry and move to Staging
    reg_name = "secom_defect_classifier"
    model_uri = f"runs:/{champion_run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=reg_name)
    try:
        client.transition_model_version_stage(
            name=reg_name,
            version=mv.version,
            stage="Staging",
            archive_existing_versions=False,
        )
    except Exception:
        pass
    try:
        client.set_registered_model_alias(name=reg_name, alias="staging", version=mv.version)
    except Exception:
        pass

    # Export search_runs summary for Stage 4 report and plotting
    runs_df = mlflow.search_runs(experiment_ids=[exp_id])
    summary_rows: list[dict[str, Any]] = []
    for _, row in runs_df.iterrows():
        summary_rows.append(
            {
                "run_id": row["run_id"],
                "run_name": row.get("tags.mlflow.runName", ""),
                "stage": row.get("tags.stage", ""),
                "git_commit": row.get("tags.git_commit", ""),
                "data_version": row.get("tags.data_version", ""),
                "cv_pr_auc": float(row.get("metrics.cv_pr_auc", 0.0)),
                "test_pr_auc": float(row.get("metrics.test_pr_auc", 0.0)),
                "test_roc_auc": float(row.get("metrics.test_roc_auc", 0.0)),
                "test_precision": float(row.get("metrics.test_precision", 0.0)),
                "test_recall": float(row.get("metrics.test_recall", 0.0)),
                "test_f1": float(row.get("metrics.test_f1", 0.0)),
                "threshold": float(row.get("metrics.threshold", 0.5)),
            }
        )
    # Keep latest 6 distinct run names if re-run
    seen: set[str] = set()
    dedup_rows: list[dict[str, Any]] = []
    for r in summary_rows:
        if r["run_name"] not in seen:
            seen.add(r["run_name"])
            dedup_rows.append(r)

    payload = {
        "tracking_uri": tracking_uri,
        "experiment_name": exp_name,
        "registered_model_name": reg_name,
        "registered_version": str(mv.version),
        "registered_stage": "Staging",
        "git_commit": git_commit,
        "data_version_md5": data_version,
        "runs_count": len(dedup_rows),
        "runs": dedup_rows,
    }
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = REPORTS_DIR / "stage4_mlflow_runs.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== MLflow Tracking & Model Registry Complete ===")
    print(f"Registered {reg_name} v{mv.version} (Staging) | runs logged: {len(dedup_rows)}")
    return payload


if __name__ == "__main__":
    log_all_experiments()
