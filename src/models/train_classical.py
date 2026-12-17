"""Stage 2 (KT-2): Baseline, classical ML comparison, tuning, OOF threshold, and evaluation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    average_precision_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

from src.config import (
    BASELINE_PR_AUC,
    DATA_PROCESSED_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    PALETTE,
    RANDOM_SEED,
    REPORTS_DIR,
    TARGET_PRECISION,
    TARGET_PR_AUC,
    TARGET_RECALL,
    setup_plot_style,
)
from src.features.transformers import build_preprocessor


def load_splits(
    processed_dir: Path = DATA_PROCESSED_DIR,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray, list[str]]:
    """Load pre-split train and test Parquet files without data leakage."""
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    test_df = pd.read_parquet(processed_dir / "test.parquet")
    sensor_cols = [f"f_{i}" for i in range(590)]

    x_train = train_df[sensor_cols]
    y_train = train_df["target"].to_numpy(dtype=np.int64)
    x_test = test_df[sensor_cols]
    y_test = test_df["target"].to_numpy(dtype=np.int64)
    return x_train, y_train, x_test, y_test, sensor_cols


def _cv_scoring_dict() -> dict[str, Any]:
    return {
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
        "f1": make_scorer(f1_score, zero_division=0),
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
    }


def _summarize_cv_results(name: str, res: dict[str, np.ndarray], fit_sec: float) -> dict[str, Any]:
    summary: dict[str, Any] = {"model": name, "cv_time_sec": round(fit_sec, 3)}
    for metric in ["pr_auc", "roc_auc", "f1", "precision", "recall"]:
        vals = res[f"test_{metric}"]
        summary[f"{metric}_mean"] = round(float(np.mean(vals)), 4)
        summary[f"{metric}_std"] = round(float(np.std(vals, ddof=1)), 4)
        summary[f"{metric}_folds"] = [round(float(v), 4) for v in vals]
    return summary


def build_classical_pipeline(
    sensor_cols: list[str],
    clf: Any,
    k_best: int | str = 60,
    max_missing_ratio: float = 0.50,
    scaler_type: str = "standard",
    add_row_stats: bool = True,
) -> Pipeline:
    """Create a complete leak-free preprocessing + feature selection + classifier pipeline."""
    preprocessor = build_preprocessor(
        sensor_cols=sensor_cols,
        max_missing_ratio=max_missing_ratio,
        scaler_type=scaler_type,  # type: ignore[arg-type]
        add_row_stats=add_row_stats,
        add_missing_flags=True,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("var_guard", VarianceThreshold(threshold=0.0)),
            ("selector", SelectKBest(score_func=f_classif, k=k_best)),
            ("clf", clf),
        ]
    )


def evaluate_baselines_and_models(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    sensor_cols: list[str],
    cv: StratifiedKFold,
) -> tuple[list[dict[str, Any]], dict[str, Pipeline]]:
    """Run 5-fold CV for 3 baselines and 5 classical scikit-learn algorithms."""
    scoring = _cv_scoring_dict()
    results: list[dict[str, Any]] = []
    pipelines: dict[str, Pipeline] = {}

    # 1. Baselines
    baseline_specs: list[tuple[str, Pipeline]] = [
        (
            "Dummy (most_frequent)",
            Pipeline([("clf", DummyClassifier(strategy="most_frequent"))]),
        ),
        (
            "Dummy (stratified)",
            Pipeline([("clf", DummyClassifier(strategy="stratified", random_state=RANDOM_SEED))]),
        ),
        (
            "Baseline LogReg (minimal)",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "clf",
                        LogisticRegression(
                            alpha=1.0,
                            l1_ratio=0.0,
                            max_iter=2000,
                            random_state=RANDOM_SEED,
                        ),
                    ),
                ]
            ),
        ),
    ]

    for name, pipe in baseline_specs:
        t0 = time.perf_counter()
        cv_res = cross_validate(pipe, x_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        results.append(_summarize_cv_results(name, cv_res, time.perf_counter() - t0))
        pipelines[name] = pipe

    # 2. Five classical algorithms with leak-free feature engineering & selection
    classical_specs: list[tuple[str, Any]] = [
        (
            "LogisticRegression (balanced, L2)",
            LogisticRegression(
                class_weight="balanced",
                alpha=1.0,
                l1_ratio=0.0,
                max_iter=2000,
                random_state=RANDOM_SEED,
            ),
        ),
        (
            "RandomForestClassifier",
            RandomForestClassifier(
                n_estimators=300,
                max_depth=8,
                min_samples_leaf=3,
                class_weight="balanced_subsample",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
        ),
        (
            "HistGradientBoostingClassifier",
            HistGradientBoostingClassifier(
                class_weight="balanced",
                max_iter=150,
                max_depth=4,
                learning_rate=0.05,
                l2_regularization=1.0,
                random_state=RANDOM_SEED,
            ),
        ),
        (
            "SVC (RBF, balanced)",
            SVC(
                class_weight="balanced",
                probability=True,
                kernel="rbf",
                C=1.0,
                random_state=RANDOM_SEED,
            ),
        ),
        (
            "GradientBoostingClassifier",
            GradientBoostingClassifier(
                n_estimators=150,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                random_state=RANDOM_SEED,
            ),
        ),
    ]

    for name, clf in classical_specs:
        pipe = build_classical_pipeline(sensor_cols=sensor_cols, clf=clf, k_best=60)
        t0 = time.perf_counter()
        cv_res = cross_validate(pipe, x_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        results.append(_summarize_cv_results(name, cv_res, time.perf_counter() - t0))
        pipelines[name] = pipe

    return results, pipelines


def run_preprocessing_ablation(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    sensor_cols: list[str],
    cv: StratifiedKFold,
) -> list[dict[str, Any]]:
    """Compare preprocessing choices on 5-fold CV using balanced LogisticRegression."""
    scoring = _cv_scoring_dict()
    configs: list[tuple[str, dict[str, Any]]] = [
        ("StandardScaler + RowAgg + k=60", {"scaler_type": "standard", "add_row_stats": True, "k_best": 60}),
        ("MinMaxScaler + RowAgg + k=60", {"scaler_type": "minmax", "add_row_stats": True, "k_best": 60}),
        ("StandardScaler + No RowAgg + k=60", {"scaler_type": "standard", "add_row_stats": False, "k_best": 60}),
        ("StandardScaler + RowAgg + k=40", {"scaler_type": "standard", "add_row_stats": True, "k_best": 40}),
        ("StandardScaler + RowAgg + k=80", {"scaler_type": "standard", "add_row_stats": True, "k_best": 80}),
        ("StandardScaler + RowAgg + k=all", {"scaler_type": "standard", "add_row_stats": True, "k_best": "all"}),
    ]

    ablation_rows: list[dict[str, Any]] = []
    for label, cfg in configs:
        clf = LogisticRegression(
            class_weight="balanced",
            alpha=1.0,
            l1_ratio=0.0,
            max_iter=2000,
            random_state=RANDOM_SEED,
        )
        pipe = build_classical_pipeline(sensor_cols=sensor_cols, clf=clf, **cfg)
        t0 = time.perf_counter()
        cv_res = cross_validate(pipe, x_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        ablation_rows.append(_summarize_cv_results(label, cv_res, time.perf_counter() - t0))
    return ablation_rows


def tune_top_families(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    sensor_cols: list[str],
    cv: StratifiedKFold,
    cv_results: list[dict[str, Any]],
) -> tuple[str, Pipeline, list[dict[str, Any]]]:
    """Run GridSearchCV on LogisticRegression and the best non-linear model family."""
    tuning_logs: list[dict[str, Any]] = []
    candidates_best: list[tuple[str, float, Pipeline, dict[str, Any]]] = []

    # 1. GridSearchCV for LogisticRegression (L1, ElasticNet, L2)
    lr_pipe = build_classical_pipeline(
        sensor_cols=sensor_cols,
        clf=LogisticRegression(class_weight="balanced", max_iter=6000, tol=1e-3, random_state=RANDOM_SEED),
        k_best=60,
    )
    lr_grid = [
        {
            "preprocessor__sensors__cleaner__max_missing_ratio": [0.30, 0.50],
            "preprocessor__sensors__scaler": [StandardScaler(), MinMaxScaler()],
            "selector__k": [30, 50, 80, 120],
            "clf__l1_ratio": [0.0],
            "clf__solver": ["lbfgs"],
            "clf__alpha": [0.5, 2.0, 10.0, 50.0],
        },
        {
            "preprocessor__sensors__cleaner__max_missing_ratio": [0.50],
            "preprocessor__sensors__scaler": [StandardScaler()],
            "selector__k": [40, 80, "all"],
            "clf__l1_ratio": [0.5, 1.0],
            "clf__solver": ["saga"],
            "clf__alpha": [1.0, 5.0, 20.0],
        },
    ]
    t0 = time.perf_counter()
    gs_lr = GridSearchCV(
        estimator=lr_pipe,
        param_grid=lr_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    gs_lr.fit(x_train, y_train)
    lr_sec = round(time.perf_counter() - t0, 2)
    lr_best_params = {k: str(v) for k, v in gs_lr.best_params_.items()}
    tuning_logs.append(
        {
            "family": "LogisticRegression (tuned)",
            "n_candidates": int(len(gs_lr.cv_results_["params"])),
            "search_time_sec": lr_sec,
            "best_cv_pr_auc": round(float(gs_lr.best_score_), 4),
            "best_params": lr_best_params,
        }
    )
    candidates_best.append(
        ("LogisticRegression (tuned)", float(gs_lr.best_score_), gs_lr.best_estimator_, lr_best_params)
    )

    # 2. Pick top non-linear family from CV comparison and tune it
    nonlinear_names = {
        "RandomForestClassifier",
        "HistGradientBoostingClassifier",
        "SVC (RBF, balanced)",
        "GradientBoostingClassifier",
    }
    nonlinear_rows = [r for r in cv_results if r["model"] in nonlinear_names]
    top_nl_name = max(nonlinear_rows, key=lambda r: r["pr_auc_mean"])["model"]

    if top_nl_name == "RandomForestClassifier":
        nl_pipe = build_classical_pipeline(
            sensor_cols=sensor_cols,
            clf=RandomForestClassifier(
                class_weight="balanced_subsample",
                random_state=RANDOM_SEED,
                n_jobs=-1,
            ),
        )
        nl_grid = {
            "preprocessor__sensors__cleaner__max_missing_ratio": [0.30, 0.50],
            "selector__k": [40, 80, 120, "all"],
            "clf__n_estimators": [300, 500],
            "clf__max_depth": [5, 8, 12],
            "clf__min_samples_leaf": [2, 5],
        }
    elif top_nl_name == "HistGradientBoostingClassifier":
        nl_pipe = build_classical_pipeline(
            sensor_cols=sensor_cols,
            clf=HistGradientBoostingClassifier(
                class_weight="balanced",
                random_state=RANDOM_SEED,
            ),
        )
        nl_grid = {
            "preprocessor__sensors__cleaner__max_missing_ratio": [0.30, 0.50],
            "selector__k": [40, 80, 120],
            "clf__max_iter": [100, 200],
            "clf__max_depth": [3, 5],
            "clf__learning_rate": [0.03, 0.08],
            "clf__l2_regularization": [0.5, 2.0],
        }
    elif top_nl_name == "SVC (RBF, balanced)":
        nl_pipe = build_classical_pipeline(
            sensor_cols=sensor_cols,
            clf=SVC(class_weight="balanced", probability=True, random_state=RANDOM_SEED),
        )
        nl_grid = {
            "preprocessor__sensors__cleaner__max_missing_ratio": [0.30, 0.50],
            "selector__k": [30, 60, 100],
            "clf__kernel": ["rbf", "linear"],
            "clf__C": [0.1, 0.5, 1.0, 5.0],
            "clf__gamma": ["scale", "auto"],
        }
    else:
        nl_pipe = build_classical_pipeline(
            sensor_cols=sensor_cols,
            clf=GradientBoostingClassifier(random_state=RANDOM_SEED),
        )
        nl_grid = {
            "preprocessor__sensors__cleaner__max_missing_ratio": [0.30, 0.50],
            "selector__k": [40, 80, 120],
            "clf__n_estimators": [100, 200],
            "clf__max_depth": [2, 3],
            "clf__learning_rate": [0.03, 0.08],
            "clf__subsample": [0.8],
        }

    t0 = time.perf_counter()
    gs_nl = GridSearchCV(
        estimator=nl_pipe,
        param_grid=nl_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=-1,
        refit=True,
    )
    gs_nl.fit(x_train, y_train)
    nl_sec = round(time.perf_counter() - t0, 2)
    nl_best_params = {k: str(v) for k, v in gs_nl.best_params_.items()}
    tuned_nl_label = f"{top_nl_name} (tuned)"
    tuning_logs.append(
        {
            "family": tuned_nl_label,
            "n_candidates": int(len(gs_nl.cv_results_["params"])),
            "search_time_sec": nl_sec,
            "best_cv_pr_auc": round(float(gs_nl.best_score_), 4),
            "best_params": nl_best_params,
        }
    )
    candidates_best.append(
        (tuned_nl_label, float(gs_nl.best_score_), gs_nl.best_estimator_, nl_best_params)
    )

    champion_name, _, champion_pipe, _ = max(candidates_best, key=lambda x: x[1])
    return champion_name, champion_pipe, tuning_logs


def _eval_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "flagged_total": int(tp + fp),
        "flagged_pct": round(float((tp + fp) / len(y_true) * 100.0), 2),
    }


def select_oof_threshold(y_train: np.ndarray, oof_probs: np.ndarray) -> dict[str, Any]:
    """Select classification threshold strictly on OOF predictions (never on test)."""
    precisions, recalls, thresholds = precision_recall_curve(y_train, oof_probs)
    # precision_recall_curve returns n+1 precision/recall points for n thresholds
    p_arr = precisions[:-1]
    r_arr = recalls[:-1]
    t_arr = thresholds
    f1_arr = np.where((p_arr + r_arr) > 0, 2.0 * p_arr * r_arr / (p_arr + r_arr), 0.0)

    # 1. Default 0.50 (for comparison)
    eval_050 = _eval_at_threshold(y_train, oof_probs, 0.50)

    # 2. Max F1 threshold
    idx_f1 = int(np.argmax(f1_arr))
    t_f1 = float(t_arr[idx_f1])
    eval_f1 = _eval_at_threshold(y_train, oof_probs, t_f1)

    # 3. Operational threshold aligned with pre-registered criterion (Recall >= 0.65, Precision >= 0.20)
    both_mask = (r_arr >= TARGET_RECALL) & (p_arr >= TARGET_PRECISION)
    recall_mask = r_arr >= TARGET_RECALL
    if np.any(both_mask):
        cand_indices = np.where(both_mask)[0]
        best_idx = cand_indices[int(np.argmax(f1_arr[cand_indices]))]
        strategy = "max_f1_satisfying_recall_and_precision_targets"
    elif np.any(recall_mask):
        cand_indices = np.where(recall_mask)[0]
        # Among thresholds achieving Recall >= 0.65, pick highest Precision (tie-break by F1)
        best_prec = np.max(p_arr[cand_indices])
        top_p_indices = cand_indices[p_arr[cand_indices] >= best_prec - 1e-6]
        best_idx = top_p_indices[int(np.argmax(f1_arr[top_p_indices]))]
        strategy = "highest_precision_satisfying_recall_target"
    else:
        best_idx = idx_f1
        strategy = "fallback_max_f1"

    t_ops = float(t_arr[best_idx])
    eval_ops = _eval_at_threshold(y_train, oof_probs, t_ops)

    # Choose operational threshold if Precision >= 0.12 (reasonable inspection load), else max_f1
    if eval_ops["precision"] >= 0.12:
        chosen_threshold = t_ops
        chosen_strategy = strategy
    else:
        chosen_threshold = t_f1
        chosen_strategy = "max_f1_to_bound_false_alarms"

    return {
        "oof_pr_auc": round(float(average_precision_score(y_train, oof_probs)), 4),
        "oof_roc_auc": round(float(roc_auc_score(y_train, oof_probs)), 4),
        "threshold_050": eval_050,
        "threshold_max_f1": eval_f1,
        "threshold_operational": eval_ops,
        "chosen_threshold": round(float(chosen_threshold), 4),
        "chosen_strategy": chosen_strategy,
        "chosen_oof_metrics": _eval_at_threshold(y_train, oof_probs, chosen_threshold),
    }


def _plot_fig2_1_model_comparison(cv_results: list[dict[str, Any]], out_path: Path) -> None:
    """Figure 2.1: 5-fold CV PR-AUC and ROC-AUC across baselines and classical models with fold spread."""
    setup_plot_style()
    ordered = sorted(cv_results, key=lambda r: r["pr_auc_mean"], reverse=False)
    names = [r["model"] for r in ordered]
    y_pos = np.arange(len(names))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0), dpi=300, sharey=True)

    # Panel A: PR-AUC with error bars and individual fold markers
    pr_means = [r["pr_auc_mean"] for r in ordered]
    pr_stds = [r["pr_auc_std"] for r in ordered]
    bar_colors = [
        PALETTE["neutral"] if ("Dummy" in n or "Baseline" in n) else PALETTE["primary"]
        for n in names
    ]
    best_idx = int(np.argmax(pr_means))
    bar_colors[best_idx] = PALETTE["secondary"]

    bars1 = ax1.barh(
        y_pos,
        pr_means,
        xerr=pr_stds,
        capsize=4,
        color=bar_colors,
        alpha=0.88,
        edgecolor="#222222",
        linewidth=0.7,
        error_kw={"ecolor": "#222222", "elinewidth": 1.2},
    )
    for i, r in enumerate(ordered):
        folds = r["pr_auc_folds"]
        jitter = np.linspace(-0.14, 0.14, len(folds))
        ax1.scatter(folds, np.full(len(folds), i) + jitter, color=PALETTE["warning"], edgecolor="#222222", s=26, zorder=4)
        text_x = max(r["pr_auc_mean"] + r["pr_auc_std"], max(folds)) + 0.010
        ax1.text(
            text_x,
            i,
            f"{r['pr_auc_mean']:.3f} ± {r['pr_auc_std']:.3f}",
            va="center",
            fontsize=8.5,
            fontweight="bold" if i == best_idx else "normal",
        )

    ax1.axvline(BASELINE_PR_AUC, color=PALETTE["neutral"], linestyle=":", linewidth=1.4, label=f"Базовый уровень ({BASELINE_PR_AUC:.3f})")
    ax1.axvline(TARGET_PR_AUC, color=PALETTE["accent"], linestyle="--", linewidth=1.5, label=f"Критерий успеха ({TARGET_PR_AUC:.2f})")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=9)
    max_pr_x = max(max(r["pr_auc_mean"] + r["pr_auc_std"], max(r["pr_auc_folds"])) for r in ordered)
    ax1.set_xlim(0, max(0.42, max_pr_x + 0.12))
    ax1.set_xlabel("PR-AUC (average_precision), безразм.")
    ax1.set_title("а) Основная метрика PR-AUC (5-fold StratifiedKFold)")
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel B: ROC-AUC
    roc_means = [r["roc_auc_mean"] for r in ordered]
    roc_stds = [r["roc_auc_std"] for r in ordered]
    ax2.barh(
        y_pos,
        roc_means,
        xerr=roc_stds,
        capsize=4,
        color=bar_colors,
        alpha=0.88,
        edgecolor="#222222",
        linewidth=0.7,
        error_kw={"ecolor": "#222222", "elinewidth": 1.2},
    )
    for i, r in enumerate(ordered):
        folds = r["roc_auc_folds"]
        jitter = np.linspace(-0.14, 0.14, len(folds))
        ax2.scatter(folds, np.full(len(folds), i) + jitter, color=PALETTE["warning"], edgecolor="#222222", s=26, zorder=4)
        text_x = max(r["roc_auc_mean"] + r["roc_auc_std"], max(folds)) + 0.014
        ax2.text(
            text_x,
            i,
            f"{r['roc_auc_mean']:.3f} ± {r['roc_auc_std']:.3f}",
            va="center",
            fontsize=8.5,
        )

    ax2.axvline(0.50, color=PALETTE["neutral"], linestyle=":", linewidth=1.4, label="Случайный уровень (0.50)")
    ax2.set_xlim(0.35, 0.99)
    ax2.set_xlabel("ROC-AUC, безразм.")
    ax2.set_title("б) Дополнительная метрика ROC-AUC (разброс по фолдам)")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.suptitle(
        "Рисунок 2.1 — Сравнение базовых и классических моделей на кросс-валидации (train, N = 1 175)",
        fontsize=13,
        fontweight="bold",
        y=1.01,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig2_2_pr_curve_and_threshold(
    y_train: np.ndarray,
    oof_probs: np.ndarray,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    threshold_info: dict[str, Any],
    test_eval_chosen: dict[str, Any],
    test_eval_050: dict[str, Any],
    champion_name: str,
    out_path: Path,
) -> None:
    """Figure 2.2: PrecisionRecallDisplay (OOF vs Test) and threshold trade-off curves."""
    setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=300)

    # Panel A: PrecisionRecallDisplay
    PrecisionRecallDisplay.from_predictions(
        y_train,
        oof_probs,
        name=f"OOF train (PR-AUC = {threshold_info['oof_pr_auc']:.3f})",
        ax=ax1,
        curve_kwargs={"color": PALETTE["primary"], "linewidth": 2.0},
    )
    test_pr_auc = average_precision_score(y_test, test_probs)
    PrecisionRecallDisplay.from_predictions(
        y_test,
        test_probs,
        name=f"Отложенный test (PR-AUC = {test_pr_auc:.3f})",
        ax=ax1,
        curve_kwargs={"color": PALETTE["secondary"], "linewidth": 2.2},
    )
    ax1.axhline(BASELINE_PR_AUC, color=PALETTE["neutral"], linestyle=":", linewidth=1.3, label=f"Базовый уровень ({BASELINE_PR_AUC:.3f})")

    # Highlight target zone (Recall >= 0.65, Precision >= 0.20)
    ax1.fill_between(
        [TARGET_RECALL, 1.0],
        TARGET_PRECISION,
        1.0,
        color=PALETTE["secondary"],
        alpha=0.10,
        label="Целевая зона (Rec≥0.65, Prec≥0.20)",
    )

    t_chosen = threshold_info["chosen_threshold"]
    ax1.scatter(
        [test_eval_chosen["recall"]],
        [test_eval_chosen["precision"]],
        color=PALETTE["accent"],
        s=90,
        zorder=5,
        edgecolor="#111111",
        label=f"Test при пороге {t_chosen:.3f} (R={test_eval_chosen['recall']:.2f}, P={test_eval_chosen['precision']:.2f})",
    )
    ax1.scatter(
        [test_eval_050["recall"]],
        [test_eval_050["precision"]],
        color=PALETTE["warning"],
        marker="s",
        s=75,
        zorder=5,
        edgecolor="#111111",
        label=f"Test при пороге 0.50 (R={test_eval_050['recall']:.2f}, P={test_eval_050['precision']:.2f})",
    )
    ax1.set_xlim(0.0, 1.02)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xlabel("Полнота (Recall), доля выявленного брака")
    ax1.set_ylabel("Точность (Precision), доля верных тревог")
    ax1.set_title(f"а) PR-кривые ({champion_name})")
    ax1.legend(loc="upper right", fontsize=8)

    # Panel B: Threshold sweep on OOF
    prec_oof, rec_oof, thr_oof = precision_recall_curve(y_train, oof_probs)
    p_a, r_a = prec_oof[:-1], rec_oof[:-1]
    f1_a = np.where((p_a + r_a) > 0, 2.0 * p_a * r_a / (p_a + r_a), 0.0)

    ax2.plot(thr_oof, p_a, color=PALETTE["primary"], linewidth=1.9, label="Precision (OOF)")
    ax2.plot(thr_oof, r_a, color=PALETTE["accent"], linewidth=1.9, label="Recall (OOF)")
    ax2.plot(thr_oof, f1_a, color=PALETTE["secondary"], linewidth=2.0, linestyle="-.", label="F1-мера (OOF)")

    ax2.axvline(t_chosen, color=PALETTE["accent"], linestyle="--", linewidth=1.6, label=f"Выбранный порог = {t_chosen:.3f}")
    ax2.axvline(0.50, color=PALETTE["warning"], linestyle=":", linewidth=1.6, label="Стандартный порог = 0.500")
    ax2.axhline(TARGET_RECALL, color=PALETTE["accent"], alpha=0.35, linestyle="--", linewidth=1.0)
    ax2.axhline(TARGET_PRECISION, color=PALETTE["primary"], alpha=0.35, linestyle="--", linewidth=1.0)

    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(0.0, 1.02)
    ax2.set_xlabel("Порог вероятности брака, усл. ед.")
    ax2.set_ylabel("Значение метрики, безразм.")
    ax2.set_title("б) Выбор порога классификации строго на OOF (train)")
    ax2.legend(loc="center right", fontsize=8)

    fig.suptitle(
        "Рисунок 2.2 — Precision-Recall кривая и обоснование порога классификации",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig2_3_cm_and_permutation_importance(
    y_test: np.ndarray,
    test_probs: np.ndarray,
    chosen_threshold: float,
    perm_records: list[dict[str, Any]],
    out_path: Path,
) -> None:
    """Figure 2.3: Test ConfusionMatrixDisplay and top-15 permutation_importance."""
    setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=300, gridspec_kw={"width_ratios": [0.95, 1.25]})

    # Panel A: ConfusionMatrixDisplay on test
    y_pred = (test_probs >= chosen_threshold).astype(np.int64)
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        y_pred,
        display_labels=["Годен (0)", "Брак (1)"],
        cmap="Blues",
        colorbar=False,
        ax=ax1,
        values_format="d",
    )
    ax1.grid(False)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    ax1.set_xlabel("Предсказанный класс")
    ax1.set_ylabel("Истинный класс")
    ax1.set_title(f"а) Матрица ошибок на test (порог = {chosen_threshold:.3f}, N = {len(y_test)})")
    ax1.text(
        0.5,
        -0.18,
        f"Выявлено брака (TP): {tp}/{tp + fn} ({tp / (tp + fn) * 100:.1f}%) | "
        f"Пропущено (FN): {fn} | Ложных тревог (FP): {fp}",
        transform=ax1.transAxes,
        ha="center",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": PALETTE["light"], "edgecolor": PALETTE["neutral"]},
    )

    # Panel B: Top-15 permutation importance (drop in test PR-AUC)
    top15 = list(reversed(perm_records[:15]))
    feat_names = [r["feature"] for r in top15]
    means = [r["importance_mean"] for r in top15]
    stds = [r["importance_std"] for r in top15]
    y_pos = np.arange(len(feat_names))
    bar_cols = [PALETTE["secondary"] if m > 0 else PALETTE["neutral"] for m in means]

    ax2.barh(
        y_pos,
        means,
        xerr=stds,
        capsize=3,
        color=bar_cols,
        edgecolor="#222222",
        linewidth=0.6,
        error_kw={"ecolor": "#222222", "elinewidth": 1.1},
    )
    ax2.axvline(0.0, color="#222222", linewidth=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(feat_names, fontsize=8.5)
    ax2.set_xlabel("Снижение PR-AUC при перестановке признака, безразм.")
    ax2.set_ylabel("Входной сенсор SECOM")
    ax2.set_title("б) Топ-15 признаков по permutation_importance (test, 15 повторов)")

    fig.suptitle(
        "Рисунок 2.3 — Матрица ошибок на тестовой выборке и важность признаков",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_classical_stage(
    processed_dir: Path = DATA_PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute full Stage 2 (KT-2) classical ML workflow."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train, x_test, y_test, sensor_cols = load_splits(processed_dir)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    # 1. Baselines + 5 classical algorithms
    cv_results, _ = evaluate_baselines_and_models(x_train, y_train, sensor_cols, cv)

    # 2. Preprocessing ablation study
    ablation_results = run_preprocessing_ablation(x_train, y_train, sensor_cols, cv)

    # 3. Hyperparameter tuning strictly on train
    champion_name, champion_pipe, tuning_logs = tune_top_families(
        x_train, y_train, sensor_cols, cv, cv_results
    )

    # 4. OOF probability predictions and threshold selection (strictly on train)
    oof_probs = cross_val_predict(
        clone(champion_pipe),
        x_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]
    threshold_info = select_oof_threshold(y_train, oof_probs)
    chosen_threshold = threshold_info["chosen_threshold"]

    # 5. Final fit on full train and evaluation on held-out test
    champion_pipe.fit(x_train, y_train)
    test_probs = champion_pipe.predict_proba(x_test)[:, 1]
    test_pr_auc = round(float(average_precision_score(y_test, test_probs)), 4)
    test_roc_auc = round(float(roc_auc_score(y_test, test_probs)), 4)
    test_eval_chosen = _eval_at_threshold(y_test, test_probs, chosen_threshold)
    test_eval_050 = _eval_at_threshold(y_test, test_probs, 0.50)

    # Success criterion check
    meets_pr_auc = bool(test_pr_auc >= TARGET_PR_AUC)
    meets_recall = bool(test_eval_chosen["recall"] >= TARGET_RECALL)
    meets_precision = bool(test_eval_chosen["precision"] >= TARGET_PRECISION)

    # 6. Permutation importance on held-out test across all 590 raw sensor columns
    perm = permutation_importance(
        champion_pipe,
        x_test,
        y_test,
        scoring="average_precision",
        n_repeats=15,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    order = np.argsort(perm.importances_mean)[::-1]
    perm_records = [
        {
            "feature": sensor_cols[idx],
            "importance_mean": round(float(perm.importances_mean[idx]), 5),
            "importance_std": round(float(perm.importances_std[idx]), 5),
        }
        for idx in order[:25]
    ]

    # Inspect selected features count after preprocessing + SelectKBest
    prep_out_names = champion_pipe.named_steps["preprocessor"].get_feature_names_out()
    var_mask = champion_pipe.named_steps["var_guard"].get_support()
    sel_mask = champion_pipe.named_steps["selector"].get_support()
    selected_internal_names = prep_out_names[var_mask][sel_mask].tolist()

    # 7. Save model artifact via joblib and verify reload equivalence
    model_path = models_dir / "classical_best_pipeline.joblib"
    joblib.dump(champion_pipe, model_path)
    reloaded_pipe = joblib.load(model_path)
    reloaded_probs = reloaded_pipe.predict_proba(x_test)[:, 1]
    reload_exact_match = bool(np.allclose(test_probs, reloaded_probs, atol=1e-12))

    metadata = {
        "stage": "KT-2",
        "random_seed": RANDOM_SEED,
        "champion_model": champion_name,
        "model_path": str(model_path),
        "model_size_bytes": int(model_path.stat().st_size),
        "reload_exact_match": reload_exact_match,
        "n_input_features": len(sensor_cols),
        "n_preprocessed_features": int(len(prep_out_names)),
        "n_selected_features": int(len(selected_internal_names)),
        "selected_features_sample": selected_internal_names[:20],
        "chosen_threshold": chosen_threshold,
        "threshold_strategy": threshold_info["chosen_strategy"],
        "success_criteria": {
            "target_pr_auc": TARGET_PR_AUC,
            "target_recall": TARGET_RECALL,
            "target_precision": TARGET_PRECISION,
            "test_pr_auc": test_pr_auc,
            "test_recall": test_eval_chosen["recall"],
            "test_precision": test_eval_chosen["precision"],
            "meets_pr_auc": meets_pr_auc,
            "meets_recall": meets_recall,
            "meets_precision": meets_precision,
            "meets_all": bool(meets_pr_auc and meets_recall and meets_precision),
        },
        "test_metrics": {
            "pr_auc": test_pr_auc,
            "roc_auc": test_roc_auc,
            "at_chosen_threshold": test_eval_chosen,
            "at_050_threshold": test_eval_050,
        },
    }

    with (models_dir / "classical_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(metadata, fh, indent=2, ensure_ascii=False)

    stage2_metrics = {
        "cv_comparison": cv_results,
        "preprocessing_ablation": ablation_results,
        "hyperparameter_tuning": tuning_logs,
        "champion_summary": metadata,
        "oof_threshold_analysis": threshold_info,
        "permutation_importance_top25": perm_records,
    }
    with (reports_dir / "stage2_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(stage2_metrics, fh, indent=2, ensure_ascii=False)

    # 8. Generate 3 PNG 300 DPI figures
    _plot_fig2_1_model_comparison(cv_results, figures_dir / "fig2_1_model_comparison.png")
    _plot_fig2_2_pr_curve_and_threshold(
        y_train,
        oof_probs,
        y_test,
        test_probs,
        threshold_info,
        test_eval_chosen,
        test_eval_050,
        champion_name,
        figures_dir / "fig2_2_pr_curve_and_threshold.png",
    )
    _plot_fig2_3_cm_and_permutation_importance(
        y_test,
        test_probs,
        chosen_threshold,
        perm_records,
        figures_dir / "fig2_3_cm_and_permutation_importance.png",
    )

    if verbose:
        print("=== Stage 2 (KT-2) Classical ML Complete ===")
        for r in cv_results:
            print(
                f"  {r['model']:34s} | PR-AUC: {r['pr_auc_mean']:.4f}±{r['pr_auc_std']:.4f} "
                f"| ROC-AUC: {r['roc_auc_mean']:.4f}±{r['roc_auc_std']:.4f}"
            )
        print(f"Champion: {champion_name} (selected features: {len(selected_internal_names)})")
        print(
            f"OOF threshold={chosen_threshold:.4f} ({threshold_info['chosen_strategy']}) -> "
            f"OOF PR-AUC={threshold_info['oof_pr_auc']:.4f}"
        )
        print(
            f"TEST: PR-AUC={test_pr_auc:.4f}, ROC-AUC={test_roc_auc:.4f} | "
            f"@t={chosen_threshold:.4f}: P={test_eval_chosen['precision']:.4f}, "
            f"R={test_eval_chosen['recall']:.4f}, F1={test_eval_chosen['f1']:.4f} "
            f"(TP={test_eval_chosen['tp']}, FP={test_eval_chosen['fp']}, FN={test_eval_chosen['fn']}, TN={test_eval_chosen['tn']})"
        )
        print(f"Success criteria met: {metadata['success_criteria']}")

    return stage2_metrics


if __name__ == "__main__":
    run_classical_stage()
