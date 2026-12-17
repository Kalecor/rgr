"""Stage 3 (KT-3): PyTorch tabular training, architecture experiments, classical comparison, and ONNX export."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.metrics import PrecisionRecallDisplay, average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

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
from src.dl.dataset import seed_everything
from src.dl.models import FocalLoss, TabularMLP, TabularResNet
from src.dl.trainer import Trainer
from src.features.transformers import build_preprocessor
from src.models.train_classical import _eval_at_threshold, load_splits, select_oof_threshold


def build_dl_preprocessor(sensor_cols: list[str], k_best: int | str = "all") -> Pipeline:
    """Create leak-free preprocessing pipeline returning float32 tensors."""
    prep = build_preprocessor(
        sensor_cols=sensor_cols,
        max_missing_ratio=0.30,
        scaler_type="standard",
        add_row_stats=True,
        add_missing_flags=True,
    )
    steps: list[tuple[str, Any]] = [
        ("preprocessor", prep),
        ("var_guard", VarianceThreshold(threshold=0.0)),
    ]
    if k_best != "all":
        steps.append(("selector", SelectKBest(score_func=f_classif, k=int(k_best))))
    return Pipeline(steps=steps)


def _instantiate_model(arch: str, in_features: int, arch_kwargs: dict[str, Any]) -> nn.Module:
    if arch == "mlp":
        return TabularMLP(in_features=in_features, **arch_kwargs)
    if arch == "resnet":
        return TabularResNet(in_features=in_features, **arch_kwargs)
    raise ValueError(f"Unknown architecture: {arch}")


def _instantiate_criterion(loss_name: str, y_train_fold: np.ndarray) -> nn.Module:
    if loss_name == "bce_weighted":
        n_pos = float(np.sum(y_train_fold == 1))
        n_neg = float(np.sum(y_train_fold == 0))
        pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], dtype=torch.float32)
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if loss_name == "focal":
        return FocalLoss(alpha=0.75, gamma=2.0)
    raise ValueError(f"Unknown loss_name: {loss_name}")


def run_cv_experiments(
    x_train: pd.DataFrame,
    y_train: np.ndarray,
    sensor_cols: list[str],
    cv: StratifiedKFold,
) -> tuple[list[dict[str, Any]], dict[str, np.ndarray], list[dict[str, Any]]]:
    """Run 6 controlled 5-fold CV experiments comparing losses, architectures, and regularization."""
    experiments: list[dict[str, Any]] = [
        {
            "name": "MLP-Base + BCE(pos_weight)",
            "arch": "mlp",
            "arch_kwargs": {"hidden_dims": [128, 64], "dropout": 0.30},
            "loss": "bce_weighted",
            "k_best": "all",
            "lr": 1e-3,
            "weight_decay": 1e-2,
        },
        {
            "name": "MLP-Base + FocalLoss",
            "arch": "mlp",
            "arch_kwargs": {"hidden_dims": [128, 64], "dropout": 0.30},
            "loss": "focal",
            "k_best": "all",
            "lr": 1e-3,
            "weight_decay": 1e-2,
        },
        {
            "name": "MLP-StrongReg + FocalLoss",
            "arch": "mlp",
            "arch_kwargs": {"hidden_dims": [128, 32], "dropout": 0.50},
            "loss": "focal",
            "k_best": "all",
            "lr": 1e-3,
            "weight_decay": 5e-2,
        },
        {
            "name": "MLP-SelectK80 + FocalLoss",
            "arch": "mlp",
            "arch_kwargs": {"hidden_dims": [128, 64], "dropout": 0.35},
            "loss": "focal",
            "k_best": 80,
            "lr": 1e-3,
            "weight_decay": 2e-2,
        },
        {
            "name": "TabularResNet + FocalLoss",
            "arch": "resnet",
            "arch_kwargs": {"hidden_dim": 128, "n_blocks": 2, "dropout": 0.35},
            "loss": "focal",
            "k_best": "all",
            "lr": 1e-3,
            "weight_decay": 2e-2,
        },
        {
            "name": "TabularResNet + BCE(pos_weight)",
            "arch": "resnet",
            "arch_kwargs": {"hidden_dim": 128, "n_blocks": 2, "dropout": 0.35},
            "loss": "bce_weighted",
            "k_best": "all",
            "lr": 1e-3,
            "weight_decay": 2e-2,
        },
    ]

    results: list[dict[str, Any]] = []
    oof_store: dict[str, np.ndarray] = {}

    for cfg in experiments:
        t0 = time.perf_counter()
        oof_probs = np.zeros(len(y_train), dtype=np.float64)
        fold_pr: list[float] = []
        fold_roc: list[float] = []
        fold_epochs: list[int] = []

        for fold_idx, (tr_idx, va_idx) in enumerate(cv.split(x_train, y_train)):
            seed_everything(RANDOM_SEED + fold_idx)
            preproc = build_dl_preprocessor(sensor_cols, k_best=cfg["k_best"])
            x_tr_np = preproc.fit_transform(x_train.iloc[tr_idx], y_train[tr_idx]).astype(np.float32)
            x_va_np = preproc.transform(x_train.iloc[va_idx]).astype(np.float32)
            y_tr_f = y_train[tr_idx]
            y_va_f = y_train[va_idx]

            model = _instantiate_model(cfg["arch"], x_tr_np.shape[1], cfg["arch_kwargs"])
            criterion = _instantiate_criterion(cfg["loss"], y_tr_f)
            trainer = Trainer(
                model=model,
                criterion=criterion,
                lr=cfg["lr"],
                weight_decay=cfg["weight_decay"],
                max_grad_norm=1.0,
                patience=18,
                lr_patience=6,
                device="cpu",
            )
            fit_info = trainer.fit(
                x_tr_np,
                y_tr_f,
                x_va_np,
                y_va_f,
                epochs=80,
                batch_size=64,
                seed=RANDOM_SEED + fold_idx,
            )
            va_probs = trainer.predict_proba(x_va_np)
            oof_probs[va_idx] = va_probs
            fold_pr.append(round(float(average_precision_score(y_va_f, va_probs)), 4))
            fold_roc.append(round(float(roc_auc_score(y_va_f, va_probs)), 4))
            fold_epochs.append(int(fit_info["best_epoch"]))

        elapsed = round(time.perf_counter() - t0, 2)
        oof_store[cfg["name"]] = oof_probs
        results.append(
            {
                "name": cfg["name"],
                "arch": cfg["arch"],
                "loss": cfg["loss"],
                "k_best": str(cfg["k_best"]),
                "pr_auc_mean": round(float(np.mean(fold_pr)), 4),
                "pr_auc_std": round(float(np.std(fold_pr, ddof=1)), 4),
                "pr_auc_folds": fold_pr,
                "roc_auc_mean": round(float(np.mean(fold_roc)), 4),
                "roc_auc_std": round(float(np.std(fold_roc, ddof=1)), 4),
                "roc_auc_folds": fold_roc,
                "oof_pr_auc": round(float(average_precision_score(y_train, oof_probs)), 4),
                "mean_best_epoch": round(float(np.mean(fold_epochs)), 1),
                "cv_time_sec": elapsed,
            }
        )

    return results, oof_store, experiments


def _benchmark_latency_ms(fn: Any, n_warmup: int = 10, n_runs: int = 100) -> dict[str, float]:
    for _ in range(n_warmup):
        fn()
    times_ms: list[float] = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 4),
        "std_ms": round(float(np.std(arr, ddof=1)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def export_and_benchmark_onnx(
    model: nn.Module,
    preproc: Pipeline,
    classical_pipe: Any,
    x_test_df: pd.DataFrame,
    x_test_np: np.ndarray,
    models_dir: Path,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Export PyTorch model to ONNX, verify numerical equivalence, and benchmark latency."""
    model.eval()
    onnx_path = models_dir / "dl_best_model.onnx"
    dummy_input = torch.randn(1, x_test_np.shape[1], dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )

    onnx_model = onnx.load(str(onnx_path))
    onnx.checker.check_model(onnx_model)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name

    with torch.no_grad():
        pt_logits = model(torch.from_numpy(x_test_np)).numpy()
    pt_probs = 1.0 / (1.0 + np.exp(-pt_logits))

    onnx_logits = session.run(None, {input_name: x_test_np})[0].reshape(-1)
    onnx_probs = 1.0 / (1.0 + np.exp(-onnx_logits))

    max_abs_diff = float(np.max(np.abs(pt_probs - onnx_probs)))
    is_close = bool(np.allclose(pt_probs, onnx_probs, atol=1e-5))

    # Latency benchmarks (single object & full batch=392)
    x_one_df = x_test_df.iloc[[0]]
    x_one_np = x_test_np[:1]
    x_one_t = torch.from_numpy(x_one_np)
    x_batch_t = torch.from_numpy(x_test_np)

    def pt_fwd_one() -> None:
        with torch.no_grad():
            _ = model(x_one_t)

    def pt_fwd_batch() -> None:
        with torch.no_grad():
            _ = model(x_batch_t)

    def pt_e2e_one() -> None:
        arr = preproc.transform(x_one_df).astype(np.float32)
        with torch.no_grad():
            _ = model(torch.from_numpy(arr))

    def pt_e2e_batch() -> None:
        arr = preproc.transform(x_test_df).astype(np.float32)
        with torch.no_grad():
            _ = model(torch.from_numpy(arr))

    def ort_fwd_one() -> None:
        _ = session.run(None, {input_name: x_one_np})

    def ort_fwd_batch() -> None:
        _ = session.run(None, {input_name: x_test_np})

    def ort_e2e_one() -> None:
        arr = preproc.transform(x_one_df).astype(np.float32)
        _ = session.run(None, {input_name: arr})

    def ort_e2e_batch() -> None:
        arr = preproc.transform(x_test_df).astype(np.float32)
        _ = session.run(None, {input_name: arr})

    def sk_e2e_one() -> None:
        _ = classical_pipe.predict_proba(x_one_df)

    def sk_e2e_batch() -> None:
        _ = classical_pipe.predict_proba(x_test_df)

    bench = {
        "onnx_path": str(onnx_path),
        "onnx_bytes": int(onnx_path.stat().st_size),
        "max_abs_diff_probs": max_abs_diff,
        "allclose_atol_1e5": is_close,
        "latency": {
            "pytorch_forward_single": _benchmark_latency_ms(pt_fwd_one, n_warmup=10, n_runs=100),
            "pytorch_forward_batch392": _benchmark_latency_ms(pt_fwd_batch, n_warmup=10, n_runs=50),
            "onnx_forward_single": _benchmark_latency_ms(ort_fwd_one, n_warmup=10, n_runs=100),
            "onnx_forward_batch392": _benchmark_latency_ms(ort_fwd_batch, n_warmup=10, n_runs=50),
            "pytorch_e2e_single": _benchmark_latency_ms(pt_e2e_one, n_warmup=10, n_runs=100),
            "pytorch_e2e_batch392": _benchmark_latency_ms(pt_e2e_batch, n_warmup=10, n_runs=50),
            "onnx_e2e_single": _benchmark_latency_ms(ort_e2e_one, n_warmup=10, n_runs=100),
            "onnx_e2e_batch392": _benchmark_latency_ms(ort_e2e_batch, n_warmup=10, n_runs=50),
            "sklearn_e2e_single": _benchmark_latency_ms(sk_e2e_one, n_warmup=10, n_runs=100),
            "sklearn_e2e_batch392": _benchmark_latency_ms(sk_e2e_batch, n_warmup=10, n_runs=50),
        },
    }
    return onnx_probs, bench


def _plot_fig3_1_learning_curves(fit_info: dict[str, Any], model_name: str, out_path: Path) -> None:
    """Figure 3.1: Train/Val Loss and Val PR-AUC/ROC-AUC curves with EarlyStopping & LR drops."""
    setup_plot_style()
    hist = fit_info["history"]
    epochs = hist["epoch"]
    best_ep = fit_info["best_epoch"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6), dpi=300)

    # Panel A: Loss curves
    ax1.plot(epochs, hist["train_loss"], color=PALETTE["primary"], linewidth=2.0, label="Train Loss")
    ax1.plot(epochs, hist["val_loss"], color=PALETTE["accent"], linewidth=2.0, label="Val Loss (15% train)")
    ax1.axvline(
        best_ep,
        color=PALETTE["secondary"],
        linestyle="--",
        linewidth=1.6,
        label=f"EarlyStopping: лучшая эпоха = {best_ep}",
    )
    ax1.set_xlabel("Эпоха обучения, шт.")
    ax1.set_ylabel("Функция потерь, усл. ед.")
    ax1.set_title(f"а) Динамика функции потерь ({model_name})")
    ax1.legend(loc="upper right", fontsize=8.5)

    # Panel B: Val PR-AUC, ROC-AUC, and LR steps on twin axis
    ax2.plot(epochs, hist["val_pr_auc"], color=PALETTE["secondary"], linewidth=2.2, label="Val PR-AUC")
    ax2.plot(epochs, hist["val_roc_auc"], color=PALETTE["primary"], linewidth=1.8, linestyle="-.", label="Val ROC-AUC")
    ax2.axvline(best_ep, color=PALETTE["accent"], linestyle="--", linewidth=1.5, label=f"Лучший Val PR-AUC = {fit_info['best_val_pr_auc']:.3f}")
    ax2.axhline(BASELINE_PR_AUC, color=PALETTE["neutral"], linestyle=":", linewidth=1.2, label=f"База PR-AUC ({BASELINE_PR_AUC:.3f})")

    ax_lr = ax2.twinx()
    ax_lr.step(epochs, hist["lr"], where="post", color=PALETTE["warning"], alpha=0.75, linewidth=1.4, label="Learning Rate")
    ax_lr.set_ylabel("Шаг обучения (LR)", color="#9A5B13")
    ax_lr.tick_params(axis="y", labelcolor="#9A5B13")
    ax_lr.set_yscale("log")
    ax_lr.grid(False)

    ax2.set_xlabel("Эпоха обучения, шт.")
    ax2.set_ylabel("Метрика качества (Val), безразм.")
    ax2.set_ylim(0.0, 1.0)
    ax2.set_title("б) Валидационные метрики и ReduceLROnPlateau")

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax_lr.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center left", bbox_to_anchor=(0.02, 0.44), fontsize=8)

    fig.suptitle(
        "Рисунок 3.1 — Кривые обучения нейросетевой модели (EarlyStopping + ReduceLROnPlateau)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig3_2_classical_vs_dl(
    y_test: np.ndarray,
    classical_probs: np.ndarray,
    dl_probs: np.ndarray,
    classical_metrics: dict[str, Any],
    dl_metrics: dict[str, Any],
    dl_name: str,
    out_path: Path,
) -> None:
    """Figure 3.2: Classical champion (KT-2) vs PyTorch model (KT-3) on the same test split."""
    setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.8), dpi=300)

    # Panel A: PR curves on held-out test
    PrecisionRecallDisplay.from_predictions(
        y_test,
        classical_probs,
        name=f"Классика: RandomForest (PR-AUC = {classical_metrics['pr_auc']:.3f})",
        ax=ax1,
        curve_kwargs={"color": PALETTE["primary"], "linewidth": 2.2},
    )
    PrecisionRecallDisplay.from_predictions(
        y_test,
        dl_probs,
        name=f"Нейросеть: {dl_name} (PR-AUC = {dl_metrics['pr_auc']:.3f})",
        ax=ax1,
        curve_kwargs={"color": PALETTE["accent"], "linewidth": 2.2},
    )
    ax1.axhline(BASELINE_PR_AUC, color=PALETTE["neutral"], linestyle=":", linewidth=1.3, label=f"Базовый уровень ({BASELINE_PR_AUC:.3f})")
    ax1.fill_between([TARGET_RECALL, 1.0], TARGET_PRECISION, 1.0, color=PALETTE["secondary"], alpha=0.10, label="Целевая зона (Rec≥0.65, Prec≥0.20)")

    cl_t = classical_metrics["at_chosen_threshold"]
    dl_t = dl_metrics["at_chosen_threshold"]
    ax1.scatter([cl_t["recall"]], [cl_t["precision"]], color=PALETTE["primary"], s=85, zorder=5, edgecolor="#111111")
    ax1.scatter([dl_t["recall"]], [dl_t["precision"]], color=PALETTE["accent"], s=85, zorder=5, edgecolor="#111111")

    ax1.set_xlim(0.0, 1.02)
    ax1.set_ylim(0.0, 1.02)
    ax1.set_xlabel("Полнота (Recall), доля выявленного брака")
    ax1.set_ylabel("Точность (Precision), доля верных тревог")
    ax1.set_title("а) PR-кривые на отложенном тесте (N = 392, 26 браков)")
    ax1.legend(loc="upper right", fontsize=8)

    # Panel B: Grouped bar chart of test metrics
    metric_labels = ["PR-AUC", "ROC-AUC", "Precision", "Recall", "F1-мера"]
    cl_vals = [
        classical_metrics["pr_auc"],
        classical_metrics["roc_auc"],
        cl_t["precision"],
        cl_t["recall"],
        cl_t["f1"],
    ]
    dl_vals = [
        dl_metrics["pr_auc"],
        dl_metrics["roc_auc"],
        dl_t["precision"],
        dl_t["recall"],
        dl_t["f1"],
    ]

    x = np.arange(len(metric_labels))
    w = 0.36
    b1 = ax2.bar(x - w / 2, cl_vals, width=w, color=PALETTE["primary"], edgecolor="#222222", label="Классика (RF, КТ-2)")
    b2 = ax2.bar(x + w / 2, dl_vals, width=w, color=PALETTE["accent"], edgecolor="#222222", label=f"Нейросеть (PyTorch, КТ-3)")

    for bar in b1:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.2)
    for bar in b2:
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.2)

    ax2.set_xticks(x)
    ax2.set_xticklabels(metric_labels, fontsize=9.5)
    ax2.set_ylim(0.0, 0.95)
    ax2.set_ylabel("Значение метрики на test, безразм.")
    ax2.set_title("б) Прямое сопоставление итоговых метрик (test)")
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Рисунок 3.2 — Сравнение классического (КТ-2) и нейросетевого (КТ-3) решений",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig3_3_experiments_and_onnx(
    cv_experiments: list[dict[str, Any]],
    bench: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 3.3: 6 DL architecture/loss experiments on CV and PyTorch vs ONNX vs Sklearn latency."""
    setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.2, 1.0]})

    # Panel A: 6 CV experiments
    ordered = sorted(cv_experiments, key=lambda r: r["pr_auc_mean"], reverse=False)
    names = [r["name"] for r in ordered]
    means = [r["pr_auc_mean"] for r in ordered]
    stds = [r["pr_auc_std"] for r in ordered]
    y_pos = np.arange(len(names))
    best_idx = int(np.argmax(means))
    colors = [PALETTE["secondary"] if i == best_idx else PALETTE["primary"] for i in range(len(names))]

    ax1.barh(
        y_pos,
        means,
        xerr=stds,
        capsize=4,
        color=colors,
        alpha=0.88,
        edgecolor="#222222",
        linewidth=0.7,
        error_kw={"ecolor": "#222222", "elinewidth": 1.2},
    )
    for i, r in enumerate(ordered):
        folds = r["pr_auc_folds"]
        jitter = np.linspace(-0.14, 0.14, len(folds))
        ax1.scatter(folds, np.full(len(folds), i) + jitter, color=PALETTE["warning"], edgecolor="#222222", s=24, zorder=4)
        tx = max(r["pr_auc_mean"] + r["pr_auc_std"], max(folds)) + 0.010
        ax1.text(tx, i, f"{r['pr_auc_mean']:.3f} ± {r['pr_auc_std']:.3f}", va="center", fontsize=8.3, fontweight="bold" if i == best_idx else "normal")

    ax1.axvline(BASELINE_PR_AUC, color=PALETTE["neutral"], linestyle=":", linewidth=1.3, label=f"База ({BASELINE_PR_AUC:.3f})")
    ax1.axvline(TARGET_PR_AUC, color=PALETTE["accent"], linestyle="--", linewidth=1.4, label=f"Критерий ({TARGET_PR_AUC:.2f})")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=8.8)
    max_x = max(max(r["pr_auc_mean"] + r["pr_auc_std"], max(r["pr_auc_folds"])) for r in ordered)
    ax1.set_xlim(0.0, max(0.38, max_x + 0.11))
    ax1.set_xlabel("5-fold CV PR-AUC, безразм.")
    ax1.set_title("а) Эксперименты с архитектурами и FocalLoss (CV)")
    ax1.legend(loc="lower right", fontsize=8)

    # Panel B: Inference latency comparison (forward & e2e, single vs batch392)
    lat = bench["latency"]
    labels = [
        "PyTorch\n(forward)",
        "ONNX RT\n(forward)",
        "PyTorch\n(e2e)",
        "ONNX RT\n(e2e)",
        "Sklearn RF\n(e2e)",
    ]
    single_means = [
        lat["pytorch_forward_single"]["mean_ms"],
        lat["onnx_forward_single"]["mean_ms"],
        lat["pytorch_e2e_single"]["mean_ms"],
        lat["onnx_e2e_single"]["mean_ms"],
        lat["sklearn_e2e_single"]["mean_ms"],
    ]
    single_stds = [
        lat["pytorch_forward_single"]["std_ms"],
        lat["onnx_forward_single"]["std_ms"],
        lat["pytorch_e2e_single"]["std_ms"],
        lat["onnx_e2e_single"]["std_ms"],
        lat["sklearn_e2e_single"]["std_ms"],
    ]
    batch_means = [
        lat["pytorch_forward_batch392"]["mean_ms"],
        lat["onnx_forward_batch392"]["mean_ms"],
        lat["pytorch_e2e_batch392"]["mean_ms"],
        lat["onnx_e2e_batch392"]["mean_ms"],
        lat["sklearn_e2e_batch392"]["mean_ms"],
    ]
    batch_stds = [
        lat["pytorch_forward_batch392"]["std_ms"],
        lat["onnx_forward_batch392"]["std_ms"],
        lat["pytorch_e2e_batch392"]["std_ms"],
        lat["onnx_e2e_batch392"]["std_ms"],
        lat["sklearn_e2e_batch392"]["std_ms"],
    ]

    x = np.arange(len(labels))
    w = 0.36
    b_s = ax2.bar(x - w / 2, single_means, yerr=single_stds, capsize=3, width=w, color=PALETTE["secondary"], edgecolor="#222222", label="1 объект (batch=1)")
    b_b = ax2.bar(x + w / 2, batch_means, yerr=batch_stds, capsize=3, width=w, color=PALETTE["primary"], edgecolor="#222222", label="Пакет (batch=392)")

    for bar, m, s in zip(b_s, single_means, single_stds):
        ax2.text(bar.get_x() + bar.get_width() / 2, (m + s) * 1.18 + 0.01, f"{m:.2f}", ha="center", va="bottom", fontsize=7.6)
    for bar, m, s in zip(b_b, batch_means, batch_stds):
        ax2.text(bar.get_x() + bar.get_width() / 2, (m + s) * 1.18 + 0.01, f"{m:.2f}", ha="center", va="bottom", fontsize=7.6)

    ax2.set_yscale("log")
    ax2.set_ylim(0.01, max(m + s for m, s in zip(batch_means, batch_stds)) * 4.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Время инференса, мс (лог. шкала)")
    ax2.set_title("б) Скорость инференса: PyTorch vs ONNX vs Sklearn")
    ax2.legend(loc="upper left", fontsize=8)

    fig.suptitle(
        "Рисунок 3.3 — Серия нейросетевых экспериментов и бенчмарк развёртывания в ONNX",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_dl_stage(
    processed_dir: Path = DATA_PROCESSED_DIR,
    models_dir: Path = MODELS_DIR,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute full Stage 3 (KT-3) PyTorch + ONNX pipeline."""
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(RANDOM_SEED)

    x_train, y_train, x_test, y_test, sensor_cols = load_splits(processed_dir)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)

    # 1. Run 6 controlled 5-fold CV experiments
    cv_experiments, oof_store, experiment_configs = run_cv_experiments(x_train, y_train, sensor_cols, cv)
    best_exp = max(cv_experiments, key=lambda r: r["pr_auc_mean"])
    best_name = best_exp["name"]
    best_cfg = next(c for c in experiment_configs if c["name"] == best_name)

    # 2. Select threshold strictly on OOF predictions of best DL config
    best_oof_probs = oof_store[best_name]
    oof_threshold_info = select_oof_threshold(y_train, best_oof_probs)
    chosen_threshold = oof_threshold_info["chosen_threshold"]

    # 3. Train deployable model on stratified 85/15 split of train.parquet with EarlyStopping
    seed_everything(RANDOM_SEED)
    x_tr_in, x_va_in, y_tr_in, y_va_in = train_test_split(
        x_train,
        y_train,
        test_size=0.15,
        stratify=y_train,
        random_state=RANDOM_SEED,
    )
    dl_preproc = build_dl_preprocessor(sensor_cols, k_best=best_cfg["k_best"])
    x_tr_in_np = dl_preproc.fit_transform(x_tr_in, y_tr_in).astype(np.float32)
    x_va_in_np = dl_preproc.transform(x_va_in).astype(np.float32)
    x_test_np = dl_preproc.transform(x_test).astype(np.float32)

    final_model = _instantiate_model(best_cfg["arch"], x_tr_in_np.shape[1], best_cfg["arch_kwargs"])
    final_criterion = _instantiate_criterion(best_cfg["loss"], y_tr_in)
    final_trainer = Trainer(
        model=final_model,
        criterion=final_criterion,
        lr=best_cfg["lr"],
        weight_decay=best_cfg["weight_decay"],
        max_grad_norm=1.0,
        patience=18,
        lr_patience=6,
        device="cpu",
    )
    fit_info = final_trainer.fit(
        x_tr_in_np,
        y_tr_in,
        x_va_in_np,
        y_va_in,
        epochs=80,
        batch_size=64,
        seed=RANDOM_SEED,
    )

    # Save PyTorch weights + preprocessor
    preproc_path = models_dir / "dl_preprocessor.joblib"
    pth_path = models_dir / "dl_best_model.pth"
    joblib.dump(dl_preproc, preproc_path)
    torch.save(
        {
            "model_name": best_name,
            "arch": best_cfg["arch"],
            "arch_kwargs": best_cfg["arch_kwargs"],
            "in_features": int(x_tr_in_np.shape[1]),
            "chosen_threshold": chosen_threshold,
            "state_dict": final_model.state_dict(),
        },
        pth_path,
    )

    # 4. Test evaluation + comparison with Stage 2 classical champion
    pt_test_probs = final_trainer.predict_proba(x_test_np)
    dl_test_metrics = {
        "pr_auc": round(float(average_precision_score(y_test, pt_test_probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, pt_test_probs)), 4),
        "at_chosen_threshold": _eval_at_threshold(y_test, pt_test_probs, chosen_threshold),
        "at_050_threshold": _eval_at_threshold(y_test, pt_test_probs, 0.50),
    }

    classical_pipe = joblib.load(models_dir / "classical_best_pipeline.joblib")
    with (models_dir / "classical_metadata.json").open("r", encoding="utf-8") as fh:
        classical_meta = json.load(fh)
    classical_test_probs = classical_pipe.predict_proba(x_test)[:, 1]
    classical_test_metrics = classical_meta["test_metrics"]

    # 5. Export to ONNX, verify equivalence, and benchmark latency
    onnx_probs, onnx_bench = export_and_benchmark_onnx(
        final_model,
        dl_preproc,
        classical_pipe,
        x_test,
        x_test_np,
        models_dir,
    )
    onnx_pr_auc = round(float(average_precision_score(y_test, onnx_probs)), 4)

    format_summary = [
        {
            "format": "Sklearn (.joblib)",
            "file_size_kb": round(classical_meta["model_size_bytes"] / 1024.0, 1),
            "single_e2e_ms": onnx_bench["latency"]["sklearn_e2e_single"]["mean_ms"],
            "batch392_e2e_ms": onnx_bench["latency"]["sklearn_e2e_batch392"]["mean_ms"],
            "test_pr_auc": classical_test_metrics["pr_auc"],
            "test_roc_auc": classical_test_metrics["roc_auc"],
        },
        {
            "format": "PyTorch (.pth + preproc)",
            "file_size_kb": round((pth_path.stat().st_size + preproc_path.stat().st_size) / 1024.0, 1),
            "single_forward_ms": onnx_bench["latency"]["pytorch_forward_single"]["mean_ms"],
            "batch392_forward_ms": onnx_bench["latency"]["pytorch_forward_batch392"]["mean_ms"],
            "single_e2e_ms": onnx_bench["latency"]["pytorch_e2e_single"]["mean_ms"],
            "batch392_e2e_ms": onnx_bench["latency"]["pytorch_e2e_batch392"]["mean_ms"],
            "test_pr_auc": dl_test_metrics["pr_auc"],
            "test_roc_auc": dl_test_metrics["roc_auc"],
        },
        {
            "format": "ONNX Runtime (.onnx + preproc)",
            "file_size_kb": round((onnx_bench["onnx_bytes"] + preproc_path.stat().st_size) / 1024.0, 1),
            "single_forward_ms": onnx_bench["latency"]["onnx_forward_single"]["mean_ms"],
            "batch392_forward_ms": onnx_bench["latency"]["onnx_forward_batch392"]["mean_ms"],
            "single_e2e_ms": onnx_bench["latency"]["onnx_e2e_single"]["mean_ms"],
            "batch392_e2e_ms": onnx_bench["latency"]["onnx_e2e_batch392"]["mean_ms"],
            "test_pr_auc": onnx_pr_auc,
            "test_roc_auc": round(float(roc_auc_score(y_test, onnx_probs)), 4),
        },
    ]

    dl_metadata = {
        "stage": "KT-3",
        "random_seed": RANDOM_SEED,
        "best_experiment": best_name,
        "arch": best_cfg["arch"],
        "arch_kwargs": best_cfg["arch_kwargs"],
        "loss": best_cfg["loss"],
        "in_features": int(x_tr_in_np.shape[1]),
        "n_parameters": int(sum(p.numel() for p in final_model.parameters())),
        "best_epoch_inner_val": fit_info["best_epoch"],
        "best_val_pr_auc_inner": fit_info["best_val_pr_auc"],
        "chosen_threshold": chosen_threshold,
        "threshold_strategy": oof_threshold_info["chosen_strategy"],
        "pth_path": str(pth_path),
        "preproc_path": str(preproc_path),
        "onnx_path": onnx_bench["onnx_path"],
        "onnx_max_abs_diff": onnx_bench["max_abs_diff_probs"],
        "onnx_allclose": onnx_bench["allclose_atol_1e5"],
        "test_metrics": dl_test_metrics,
        "success_criteria": {
            "target_pr_auc": TARGET_PR_AUC,
            "target_recall": TARGET_RECALL,
            "target_precision": TARGET_PRECISION,
            "test_pr_auc": dl_test_metrics["pr_auc"],
            "test_recall": dl_test_metrics["at_chosen_threshold"]["recall"],
            "test_precision": dl_test_metrics["at_chosen_threshold"]["precision"],
            "meets_pr_auc": bool(dl_test_metrics["pr_auc"] >= TARGET_PR_AUC),
            "meets_recall": bool(dl_test_metrics["at_chosen_threshold"]["recall"] >= TARGET_RECALL),
            "meets_precision": bool(dl_test_metrics["at_chosen_threshold"]["precision"] >= TARGET_PRECISION),
        },
    }
    with (models_dir / "dl_metadata.json").open("w", encoding="utf-8") as fh:
        json.dump(dl_metadata, fh, indent=2, ensure_ascii=False)

    stage3_metrics = {
        "cv_experiments": cv_experiments,
        "oof_threshold_analysis": oof_threshold_info,
        "final_training_history": fit_info,
        "dl_metadata": dl_metadata,
        "classical_vs_dl_test": {
            "classical_champion": classical_meta["champion_model"],
            "classical": classical_test_metrics,
            "dl_champion": best_name,
            "dl": dl_test_metrics,
        },
        "onnx_benchmark": onnx_bench,
        "format_comparison_table": format_summary,
    }
    with (reports_dir / "stage3_metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(stage3_metrics, fh, indent=2, ensure_ascii=False)

    # 6. Generate 3 PNG 300 DPI figures
    _plot_fig3_1_learning_curves(fit_info, best_name, figures_dir / "fig3_1_learning_curves.png")
    _plot_fig3_2_classical_vs_dl(
        y_test,
        classical_test_probs,
        pt_test_probs,
        classical_test_metrics,
        dl_test_metrics,
        best_name,
        figures_dir / "fig3_2_classical_vs_dl_comparison.png",
    )
    _plot_fig3_3_experiments_and_onnx(
        cv_experiments,
        onnx_bench,
        figures_dir / "fig3_3_experiments_and_onnx_benchmark.png",
    )

    if verbose:
        print("=== Stage 3 (KT-3) PyTorch + ONNX Complete ===")
        for r in cv_experiments:
            print(
                f"  {r['name']:32s} | CV PR-AUC: {r['pr_auc_mean']:.4f}±{r['pr_auc_std']:.4f} "
                f"| OOF PR-AUC: {r['oof_pr_auc']:.4f} | ROC-AUC: {r['roc_auc_mean']:.4f}"
            )
        print(
            f"Best DL: {best_name} | inner best_epoch={fit_info['best_epoch']} | "
            f"OOF threshold={chosen_threshold:.4f}"
        )
        print(
            f"TEST DL: PR-AUC={dl_test_metrics['pr_auc']:.4f}, ROC-AUC={dl_test_metrics['roc_auc']:.4f} | "
            f"@t={chosen_threshold:.4f}: P={dl_test_metrics['at_chosen_threshold']['precision']:.4f}, "
            f"R={dl_test_metrics['at_chosen_threshold']['recall']:.4f}, "
            f"F1={dl_test_metrics['at_chosen_threshold']['f1']:.4f}"
        )
        print(
            f"TEST Classical ({classical_meta['champion_model']}): "
            f"PR-AUC={classical_test_metrics['pr_auc']:.4f}, ROC-AUC={classical_test_metrics['roc_auc']:.4f}"
        )
        print(
            f"ONNX check: allclose={onnx_bench['allclose_atol_1e5']}, "
            f"max_abs_diff={onnx_bench['max_abs_diff_probs']:.2e}"
        )

    return stage3_metrics


if __name__ == "__main__":
    run_dl_stage()
