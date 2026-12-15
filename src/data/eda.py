"""Exploratory data analysis, performance profiling, parallelism benchmark, and Stage 1 figures."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

from src.config import (
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    FIGURES_DIR,
    PALETTE,
    RANDOM_SEED,
    REPORTS_DIR,
    setup_plot_style,
)
from src.data.prepare import load_raw_secom, optimize_dtypes, split_and_save


def _compute_feature_chunk_stats(
    args: tuple[list[str], np.ndarray, np.ndarray],
) -> list[dict[str, Any]]:
    """Top-level worker function for computing per-feature statistics (Windows spawn safe).

    Args:
        args: Tuple of (feature_names, feature_matrix_float32, binary_target_array).
    """
    col_names, x_chunk, y = args
    results: list[dict[str, Any]] = []
    pos_mask = y == 1
    neg_mask = y == 0

    for j, col_name in enumerate(col_names):
        col = x_chunk[:, j].astype(np.float64)
        valid_mask = ~np.isnan(col)
        n_valid = int(np.sum(valid_mask))
        missing_pct = float((1.0 - n_valid / len(col)) * 100.0)

        if n_valid < 10:
            results.append(
                {
                    "feature": col_name,
                    "n_valid": n_valid,
                    "missing_pct": missing_pct,
                    "is_constant": True,
                    "iqr_outlier_pct": 0.0,
                    "z_outlier_pct": 0.0,
                    "skew": 0.0,
                    "kurtosis": 0.0,
                    "mw_pvalue": 1.0,
                    "pb_corr_abs": 0.0,
                    "univariate_roc_auc": 0.5,
                }
            )
            continue

        vals = col[valid_mask]
        std_val = float(np.std(vals, ddof=1)) if n_valid > 1 else 0.0
        is_constant = bool(np.unique(vals).size <= 1 or std_val == 0.0)

        if is_constant:
            results.append(
                {
                    "feature": col_name,
                    "n_valid": n_valid,
                    "missing_pct": missing_pct,
                    "is_constant": True,
                    "iqr_outlier_pct": 0.0,
                    "z_outlier_pct": 0.0,
                    "skew": 0.0,
                    "kurtosis": 0.0,
                    "mw_pvalue": 1.0,
                    "pb_corr_abs": 0.0,
                    "univariate_roc_auc": 0.5,
                }
            )
            continue

        # Univariate IQR and Z-score outlier rates
        q1, q3 = np.percentile(vals, [25.0, 75.0])
        iqr = q3 - q1
        if iqr > 0:
            iqr_out = np.sum((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr))
            iqr_outlier_pct = float(iqr_out / n_valid * 100.0)
        else:
            iqr_outlier_pct = 0.0

        mean_val = float(np.mean(vals))
        z_scores = np.abs((vals - mean_val) / std_val)
        z_outlier_pct = float(np.sum(z_scores > 3.0) / n_valid * 100.0)

        skew_val = float(stats.skew(vals, bias=False))
        kurt_val = float(stats.kurtosis(vals, bias=False))

        # Target association on valid train samples
        vals_pos = col[valid_mask & pos_mask]
        vals_neg = col[valid_mask & neg_mask]
        if vals_pos.size >= 3 and vals_neg.size >= 3:
            _, mw_p = stats.mannwhitneyu(vals_pos, vals_neg, alternative="two-sided")
            y_valid = y[valid_mask]
            r_pb, _ = stats.pointbiserialr(y_valid, vals)
            pb_abs = float(abs(r_pb)) if not np.isnan(r_pb) else 0.0
            raw_auc = float(roc_auc_score(y_valid, vals))
            uni_auc = max(raw_auc, 1.0 - raw_auc)
        else:
            mw_p = 1.0
            pb_abs = 0.0
            uni_auc = 0.5

        results.append(
            {
                "feature": col_name,
                "n_valid": n_valid,
                "missing_pct": missing_pct,
                "is_constant": False,
                "iqr_outlier_pct": iqr_outlier_pct,
                "z_outlier_pct": z_outlier_pct,
                "skew": skew_val,
                "kurtosis": kurt_val,
                "mw_pvalue": float(mw_p),
                "pb_corr_abs": pb_abs,
                "univariate_roc_auc": uni_auc,
            }
        )

    return results


def benchmark_feature_statistics(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    n_repeats: int = 3,
    max_workers: int = 4,
    chunk_size: int = 25,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Benchmark Sequential vs ThreadPoolExecutor vs ProcessPoolExecutor on feature stats."""
    x_mat = train_df[feature_cols].to_numpy(dtype=np.float32)
    y_vec = train_df["target"].to_numpy(dtype=np.int8)

    chunks: list[tuple[list[str], np.ndarray, np.ndarray]] = []
    for start in range(0, len(feature_cols), chunk_size):
        end = min(start + chunk_size, len(feature_cols))
        chunks.append((feature_cols[start:end], x_mat[:, start:end], y_vec))

    modes = ["sequential", "thread_pool", "process_pool"]
    timings: dict[str, list[float]] = {m: [] for m in modes}
    last_rows: list[dict[str, Any]] = []

    for rep in range(n_repeats):
        # 1. Sequential execution
        t0 = time.perf_counter()
        seq_rows: list[dict[str, Any]] = []
        for ch in tqdm(
            chunks,
            desc=f"Sequential [rep {rep + 1}/{n_repeats}]",
            leave=False,
            disable=False,
        ):
            seq_rows.extend(_compute_feature_chunk_stats(ch))
        timings["sequential"].append(time.perf_counter() - t0)

        # 2. ThreadPoolExecutor
        t0 = time.perf_counter()
        thr_rows: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            for res in tqdm(
                pool.map(_compute_feature_chunk_stats, chunks),
                total=len(chunks),
                desc=f"ThreadPool [rep {rep + 1}/{n_repeats}]",
                leave=False,
            ):
                thr_rows.extend(res)
        timings["thread_pool"].append(time.perf_counter() - t0)

        # 3. ProcessPoolExecutor
        t0 = time.perf_counter()
        proc_rows: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=max_workers) as pool:
            for res in tqdm(
                pool.map(_compute_feature_chunk_stats, chunks),
                total=len(chunks),
                desc=f"ProcessPool [rep {rep + 1}/{n_repeats}]",
                leave=False,
            ):
                proc_rows.extend(res)
        timings["process_pool"].append(time.perf_counter() - t0)
        last_rows = seq_rows

    summary: dict[str, Any] = {
        "n_repeats": n_repeats,
        "max_workers": max_workers,
        "n_chunks": len(chunks),
        "cpu_count": os.cpu_count(),
    }
    seq_mean = float(np.mean(timings["sequential"]))
    for mode in modes:
        arr = np.array(timings[mode], dtype=np.float64)
        mean_t = float(np.mean(arr))
        std_t = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        summary[mode] = {
            "runs_sec": [round(float(x), 4) for x in arr],
            "mean_sec": round(mean_t, 4),
            "std_sec": round(std_t, 4),
            "speedup_vs_seq": round(seq_mean / mean_t, 3) if mean_t > 0 else 0.0,
        }

    stats_df = pd.DataFrame(last_rows)
    return stats_df, summary


def profile_pipeline_steps(
    raw_dir: Path = DATA_RAW_DIR,
    output_dir: Path = DATA_PROCESSED_DIR,
    n_repeats: int = 3,
) -> dict[str, Any]:
    """Profile each step of the data preparation pipeline across multiple repeats."""
    step_times: dict[str, list[float]] = {
        "load_raw_sec": [],
        "optimize_dtypes_sec": [],
        "split_and_save_sec": [],
        "total_sec": [],
    }
    for _ in range(n_repeats):
        t0 = time.perf_counter()
        raw_df = load_raw_secom(raw_dir=raw_dir)
        t1 = time.perf_counter()
        opt_df, _ = optimize_dtypes(raw_df)
        t2 = time.perf_counter()
        split_and_save(opt_df, output_dir=output_dir)
        t3 = time.perf_counter()

        step_times["load_raw_sec"].append(t1 - t0)
        step_times["optimize_dtypes_sec"].append(t2 - t1)
        step_times["split_and_save_sec"].append(t3 - t2)
        step_times["total_sec"].append(t3 - t0)

    profile: dict[str, Any] = {"n_repeats": n_repeats}
    for step, vals in step_times.items():
        arr = np.array(vals, dtype=np.float64)
        profile[step] = {
            "runs_sec": [round(float(v), 4) for v in arr],
            "mean_sec": round(float(np.mean(arr)), 4),
            "std_sec": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 4),
        }

    step_means = {
        k: profile[k]["mean_sec"]
        for k in ["load_raw_sec", "optimize_dtypes_sec", "split_and_save_sec"]
    }
    bottleneck = max(step_means, key=step_means.get)
    profile["bottleneck_step"] = bottleneck
    profile["bottleneck_share_pct"] = round(
        step_means[bottleneck] / profile["total_sec"]["mean_sec"] * 100.0, 2
    )
    return profile


def analyze_missing_mechanisms(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    feature_cols: list[str],
) -> dict[str, Any]:
    """Audit missingness structure (MCAR vs MAR/MNAR) across columns and rows."""
    x_full = full_df[feature_cols]
    total_cells = x_full.shape[0] * x_full.shape[1]
    total_missing = int(x_full.isna().sum().sum())
    col_miss_pct = x_full.isna().mean() * 100.0
    row_miss_count = x_full.isna().sum(axis=1)

    # Check synchronous missingness indicators on columns with partial missingness
    partial_cols = col_miss_pct[(col_miss_pct > 0.0) & (col_miss_pct < 100.0)].index.tolist()
    miss_ind = x_full[partial_cols].isna().astype(np.float32)
    # Remove indicator columns with zero variance (safety)
    miss_ind = miss_ind.loc[:, miss_ind.std() > 0]
    miss_corr = miss_ind.corr().abs().to_numpy()
    tri_mask = np.triu(np.ones_like(miss_corr, dtype=bool), k=1)
    upper_corr = miss_corr[tri_mask]

    sync_pairs_099 = int(np.sum(upper_corr > 0.99))
    sync_pairs_090 = int(np.sum(upper_corr > 0.90))
    total_partial_pairs = int(upper_corr.size)

    # Check association between row missing count and target on train_df (MAR/MNAR test)
    train_row_miss = train_df[feature_cols].isna().sum(axis=1)
    miss_pos = train_row_miss[train_df["target"] == 1]
    miss_neg = train_row_miss[train_df["target"] == 0]
    _, mw_row_miss_p = stats.mannwhitneyu(miss_pos, miss_neg, alternative="two-sided")

    # Fisher / Chi2 test on moderate-missingness features (5%..80%) vs target on train
    mod_cols = [
        c
        for c in feature_cols
        if 5.0 <= (train_df[c].isna().mean() * 100.0) <= 80.0
    ]
    significant_miss_target = []
    for c in mod_cols:
        is_na = train_df[c].isna().astype(int)
        table = pd.crosstab(is_na, train_df["target"])
        if table.shape == (2, 2):
            _, fisher_p = stats.fisher_exact(table.to_numpy())
            if fisher_p < 0.05:
                rate_na = float(train_df.loc[is_na == 1, "target"].mean() * 100.0)
                rate_ok = float(train_df.loc[is_na == 0, "target"].mean() * 100.0)
                significant_miss_target.append(
                    {
                        "feature": c,
                        "missing_pct_train": round(float(is_na.mean() * 100.0), 2),
                        "defect_rate_when_missing_pct": round(rate_na, 2),
                        "defect_rate_when_present_pct": round(rate_ok, 2),
                        "fisher_p": round(float(fisher_p), 5),
                    }
                )
    significant_miss_target.sort(key=lambda d: d["fisher_p"])

    return {
        "total_cells": int(total_cells),
        "total_missing": total_missing,
        "total_missing_pct": round(total_missing / total_cells * 100.0, 2),
        "cols_any_missing": int((col_miss_pct > 0.0).sum()),
        "cols_gt_5pct": int((col_miss_pct > 5.0).sum()),
        "cols_gt_20pct": int((col_miss_pct > 20.0).sum()),
        "cols_gt_50pct": int((col_miss_pct > 50.0).sum()),
        "cols_gt_80pct": int((col_miss_pct > 80.0).sum()),
        "rows_with_any_missing": int((row_miss_count > 0).sum()),
        "rows_with_any_missing_pct": round(float((row_miss_count > 0).mean() * 100.0), 2),
        "row_missing_min": int(row_miss_count.min()),
        "row_missing_median": float(row_miss_count.median()),
        "row_missing_p95": float(np.percentile(row_miss_count, 95)),
        "row_missing_max": int(row_miss_count.max()),
        "partial_missing_cols_count": len(partial_cols),
        "sync_missing_pairs_r_gt_099": sync_pairs_099,
        "sync_missing_pairs_r_gt_090": sync_pairs_090,
        "total_partial_pairs": total_partial_pairs,
        "train_row_missing_normal_median": float(miss_neg.median()),
        "train_row_missing_defect_median": float(miss_pos.median()),
        "train_row_missing_normal_mean": round(float(miss_neg.mean()), 2),
        "train_row_missing_defect_mean": round(float(miss_pos.mean()), 2),
        "train_row_missing_mw_pvalue": round(float(mw_row_miss_p), 5),
        "moderate_missing_cols_tested": len(mod_cols),
        "missing_vs_target_fisher_p005_count": len(significant_miss_target),
        "top_missing_vs_target": significant_miss_target[:5],
    }


def analyze_train_feature_quality(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    stats_df: pd.DataFrame,
) -> dict[str, Any]:
    """Analyze constants, low-variance features, outliers (IQR + IsolationForest), correlations, and VIF strictly on train."""
    x_train = train_df[feature_cols]
    y_train = train_df["target"].to_numpy()

    # 1. Constant and low-variance features (train only)
    nunique_vals = x_train.nunique(dropna=True)
    constant_cols = nunique_vals[nunique_vals <= 1].index.tolist()
    non_const_cols = [c for c in feature_cols if c not in set(constant_cols)]

    variances = x_train[non_const_cols].var(ddof=1)
    stds = x_train[non_const_cols].std(ddof=1)
    low_var_1e4 = variances[variances < 1e-4].index.tolist()
    low_std_1e3 = stds[stds < 1e-3].index.tolist()

    quasi_const_99 = []
    for c in non_const_cols:
        vals = x_train[c].dropna()
        if len(vals) > 0:
            top_freq = float(vals.value_counts(normalize=True).iloc[0])
            if top_freq > 0.99:
                quasi_const_99.append(c)

    # 2. Multivariate outlier detection via IsolationForest (train only)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    x_imp = imputer.fit_transform(x_train[non_const_cols])
    x_scaled = scaler.fit_transform(x_imp)

    iso = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    iso_preds = iso.fit_predict(x_scaled)  # -1 = anomaly, 1 = normal
    is_anomaly = iso_preds == -1

    anom_rate_all = float(np.mean(is_anomaly) * 100.0)
    anom_rate_normal = float(np.mean(is_anomaly[y_train == 0]) * 100.0)
    anom_rate_defect = float(np.mean(is_anomaly[y_train == 1]) * 100.0)
    anom_table = pd.crosstab(is_anomaly, y_train).to_numpy()
    _, iso_fisher_p = stats.fisher_exact(anom_table)

    # 3. Univariate outlier summary from stats_df
    non_const_stats = stats_df[~stats_df["is_constant"]].copy()
    top_iqr = (
        non_const_stats.sort_values("iqr_outlier_pct", ascending=False)
        .head(5)[["feature", "iqr_outlier_pct", "z_outlier_pct"]]
        .to_dict(orient="records")
    )

    # 4. Target association & BH FDR correction
    pvals = non_const_stats["mw_pvalue"].to_numpy()
    n_tests = len(pvals)
    order = np.argsort(pvals)
    bh_crit = (np.arange(1, n_tests + 1) / n_tests) * 0.05
    passed_bh = pvals[order] <= bh_crit
    fdr_sig_count = int(np.max(np.where(passed_bh)[0]) + 1) if np.any(passed_bh) else 0

    non_const_stats = non_const_stats.sort_values(
        ["mw_pvalue", "pb_corr_abs"], ascending=[True, False]
    ).reset_index(drop=True)
    top15_df = non_const_stats.head(15)
    top15_cols = top15_df["feature"].tolist()

    # 5. Correlation matrix on non-constant train features
    corr_mat = x_train[non_const_cols].corr().abs().to_numpy()
    tri = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
    upper_r = corr_mat[tri]
    upper_r = upper_r[~np.isnan(upper_r)]

    # 6. VIF on top-15 informative features (train median-imputed)
    top15_imp = pd.DataFrame(
        SimpleImputer(strategy="median").fit_transform(x_train[top15_cols]),
        columns=top15_cols,
    )
    vif_records = []
    for col in top15_cols:
        other_cols = [c for c in top15_cols if c != col]
        lr = LinearRegression()
        lr.fit(top15_imp[other_cols], top15_imp[col])
        r2 = float(lr.score(top15_imp[other_cols], top15_imp[col]))
        denom = max(1.0 - r2, 1e-10)
        vif_val = min(1.0 / denom, 1e6)
        vif_records.append(
            {
                "feature": col,
                "r2_against_others": round(r2, 4),
                "vif": round(vif_val, 2),
            }
        )

    return {
        "constant_features_count": len(constant_cols),
        "non_constant_features_count": len(non_const_cols),
        "low_variance_lt_1e4_count": len(low_var_1e4),
        "low_std_lt_1e3_count": len(low_std_1e3),
        "quasi_constant_gt_99pct_count": len(quasi_const_99),
        "outliers_iqr": {
            "mean_pct": round(float(non_const_stats["iqr_outlier_pct"].mean()), 2),
            "median_pct": round(float(non_const_stats["iqr_outlier_pct"].median()), 2),
            "max_pct": round(float(non_const_stats["iqr_outlier_pct"].max()), 2),
            "features_gt_5pct": int((non_const_stats["iqr_outlier_pct"] > 5.0).sum()),
            "top5": [
                {
                    "feature": r["feature"],
                    "iqr_outlier_pct": round(r["iqr_outlier_pct"], 2),
                    "z_outlier_pct": round(r["z_outlier_pct"], 2),
                }
                for r in top_iqr
            ],
        },
        "outliers_zscore": {
            "mean_pct": round(float(non_const_stats["z_outlier_pct"].mean()), 2),
            "median_pct": round(float(non_const_stats["z_outlier_pct"].median()), 2),
            "max_pct": round(float(non_const_stats["z_outlier_pct"].max()), 2),
            "features_gt_2pct": int((non_const_stats["z_outlier_pct"] > 2.0).sum()),
        },
        "outliers_isolation_forest": {
            "contamination": 0.05,
            "anomalies_total": int(np.sum(is_anomaly)),
            "anomaly_rate_total_pct": round(anom_rate_all, 2),
            "anomalies_in_normal": int(np.sum(is_anomaly & (y_train == 0))),
            "anomaly_rate_normal_pct": round(anom_rate_normal, 2),
            "anomalies_in_defect": int(np.sum(is_anomaly & (y_train == 1))),
            "anomaly_rate_defect_pct": round(anom_rate_defect, 2),
            "fisher_pvalue": round(float(iso_fisher_p), 5),
        },
        "target_association": {
            "mw_p_lt_005_count": int((non_const_stats["mw_pvalue"] < 0.05).sum()),
            "mw_p_lt_001_count": int((non_const_stats["mw_pvalue"] < 0.01).sum()),
            "bh_fdr_005_count": fdr_sig_count,
            "top15_features": [
                {
                    "feature": r["feature"],
                    "missing_pct": round(float(r["missing_pct"]), 2),
                    "mw_pvalue": float(r["mw_pvalue"]),
                    "pb_corr_abs": round(float(r["pb_corr_abs"]), 4),
                    "univariate_roc_auc": round(float(r["univariate_roc_auc"]), 4),
                }
                for _, r in top15_df.iterrows()
            ],
        },
        "multicollinearity": {
            "total_non_const_pairs": int(upper_r.size),
            "pairs_abs_r_gt_080": int(np.sum(upper_r > 0.80)),
            "pairs_abs_r_gt_090": int(np.sum(upper_r > 0.90)),
            "pairs_abs_r_gt_095": int(np.sum(upper_r > 0.95)),
            "pairs_abs_r_gt_099": int(np.sum(upper_r > 0.99)),
            "top15_vif": vif_records,
            "top15_vif_gt_5_count": int(sum(1 for v in vif_records if v["vif"] > 5.0)),
            "top15_vif_gt_10_count": int(sum(1 for v in vif_records if v["vif"] > 10.0)),
        },
    }


def _plot_fig1_1_target_and_features(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    top_features: list[str],
    out_path: Path,
) -> None:
    """Figure 1.1: Target class distribution, monthly defect rate, and top-4 features."""
    setup_plot_style()
    fig = plt.figure(figsize=(14, 9), dpi=300)
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.05], hspace=0.38, wspace=0.32)

    # Panel A: Class counts (full dataset)
    ax_cls = fig.add_subplot(gs[0, 0:2])
    counts = full_df["target"].value_counts().sort_index()
    labels = ["Годен (класс 0)", "Брак (класс 1)"]
    colors = [PALETTE["secondary"], PALETTE["accent"]]
    bars = ax_cls.bar(labels, counts.values, color=colors, width=0.52, edgecolor="#222222", linewidth=0.8)
    total = len(full_df)
    for bar, cnt in zip(bars, counts.values):
        pct = cnt / total * 100.0
        ax_cls.text(
            bar.get_x() + bar.get_width() / 2.0,
            cnt + 25,
            f"{cnt} шт.\n({pct:.2f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax_cls.set_ylim(0, counts.max() * 1.18)
    ax_cls.set_ylabel("Количество пластин, шт.")
    ax_cls.set_title("а) Дисбаланс классов в полном датасете (N = 1 567)")
    ax_cls.text(
        0.97,
        0.88,
        f"Отношение 0 : 1 = {counts[0] / counts[1]:.2f} : 1",
        transform=ax_cls.transAxes,
        ha="right",
        fontsize=9,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": PALETTE["light"], "edgecolor": PALETTE["neutral"]},
    )

    # Panel B: Monthly defect rate
    ax_time = fig.add_subplot(gs[0, 2:4])
    tmp = full_df[["timestamp", "target"]].copy()
    tmp["month"] = tmp["timestamp"].dt.to_period("M").astype(str)
    monthly = tmp.groupby("month", as_index=False).agg(
        total=("target", "count"),
        defects=("target", "sum"),
    )
    monthly["rate_pct"] = monthly["defects"] / monthly["total"] * 100.0

    ax_time.bar(
        monthly["month"],
        monthly["rate_pct"],
        color=PALETTE["primary"],
        alpha=0.82,
        width=0.6,
        label="Доля брака за месяц",
    )
    ax_time.axhline(
        full_df["target"].mean() * 100.0,
        color=PALETTE["accent"],
        linestyle="--",
        linewidth=1.5,
        label=f"Среднее: {full_df['target'].mean() * 100:.2f}%",
    )
    for idx, row in monthly.iterrows():
        y_pos = row["rate_pct"] + 0.55
        if abs(y_pos - full_df["target"].mean() * 100.0) < 1.2:
            y_pos = full_df["target"].mean() * 100.0 + 0.95
        ax_time.text(
            idx,
            y_pos,
            f"{int(row['defects'])}/{int(row['total'])}",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )
    ax_time.set_ylim(0, max(monthly["rate_pct"].max() * 1.28, 12.0))
    ax_time.set_xlabel("Месяц производства (год-месяц)")
    ax_time.set_ylabel("Доля брака, %")
    ax_time.set_title("б) Динамика уровня брака по месяцам (2008 г.)")
    ax_time.legend(loc="upper right")

    # Panel C..F: Top-4 informative features on train split (KDE / hist)
    for idx, feat in enumerate(top_features[:4]):
        ax = fig.add_subplot(gs[1, idx])
        s0 = train_df.loc[train_df["target"] == 0, feat].dropna()
        s1 = train_df.loc[train_df["target"] == 1, feat].dropna()
        # Clip extreme 0.5% tails only for visual readability; mention in caption
        lo = np.percentile(pd.concat([s0, s1]), 1.0)
        hi = np.percentile(pd.concat([s0, s1]), 99.0)
        s0_vis = s0[(s0 >= lo) & (s0 <= hi)]
        s1_vis = s1[(s1 >= lo) & (s1 <= hi)]

        sns.kdeplot(s0_vis, ax=ax, color=PALETTE["secondary"], fill=True, alpha=0.35, linewidth=1.8, label="Годен (0)")
        sns.kdeplot(s1_vis, ax=ax, color=PALETTE["accent"], fill=True, alpha=0.35, linewidth=1.8, label="Брак (1)")
        ax.axvline(s0.median(), color=PALETTE["secondary"], linestyle=":", linewidth=1.3)
        ax.axvline(s1.median(), color=PALETTE["accent"], linestyle="--", linewidth=1.3)
        ax.set_xlabel(f"Значение {feat}, усл. ед.")
        ax.set_ylabel("Плотность вероятности")
        ax.set_title(f"Признак {feat} (train)")
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    fig.suptitle(
        "Рисунок 1.1 — Распределение целевой переменной и топ-4 информативных признаков (SECOM)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig1_2_data_pipeline(
    prep_meta: dict[str, Any],
    eda_metrics: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 1.2: Vector diagram of the reproducible data preparation pipeline."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(14, 6.2), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 52)
    ax.axis("off")

    mem = prep_meta["memory_optimization"]
    spl = prep_meta["split"]
    tim = prep_meta["timings_sec"]

    boxes = [
        (
            3,
            26,
            20,
            16,
            PALETTE["primary"],
            "1. Загрузка сырых данных",
            f"secom.data + labels\n1 567 × 590 признаков\n104 брака (6.64%)\nfloat64 ({mem['mem_before_mb']:.2f} МБ)\n~{tim['load_raw_sec']:.3f} с",
        ),
        (
            27,
            26,
            20,
            16,
            PALETTE["secondary"],
            "2. Маппинг и оптимизация",
            f"Таргет: -1->0, 1->1 (int8)\nПризнаки: float64->float32\nRAM: {mem['mem_after_mb']:.2f} МБ (-{mem['saved_pct']:.1f}%)\nМакс. отн. погр.: {mem['max_rel_error']:.1e}\n~{tim['optimize_dtypes_sec']:.3f} с",
        ),
        (
            52,
            26,
            21,
            16,
            PALETTE["accent"],
            "3. Стратифицированный split",
            f"До любых статистик!\nRANDOM_SEED = 42 (75/25)\nTrain: {spl['train_rows']} ({spl['train_defects']} браков)\nTest:  {spl['test_rows']} ({spl['test_defects']} браков)\nПересечение ID = 0",
        ),
        (
            77,
            26,
            20,
            16,
            PALETTE["primary"],
            "4. Parquet + SHA-256",
            f"train.parquet ({spl['train_parquet_bytes'] // 1024} КБ)\ntest.parquet ({spl['test_parquet_bytes'] // 1024} КБ)\nsplit_metadata.json\nВоспроизводимость 100%\n~{tim['split_and_save_sec']:.3f} с",
        ),
    ]

    for x, y, w, h, color, title, body in boxes:
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            linewidth=1.5,
            edgecolor=color,
            facecolor="white",
        )
        ax.add_patch(rect)
        header = patches.FancyBboxPatch(
            (x, y + h - 3.6),
            w,
            3.6,
            boxstyle="round,pad=0.6,rounding_size=1.0",
            linewidth=0,
            facecolor=color,
        )
        ax.add_patch(header)
        ax.text(x + w / 2, y + h - 1.8, title, ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
        ax.text(x + w / 2, y + (h - 3.8) / 2, body, ha="center", va="center", color="#222222", fontsize=8.5, linespacing=1.35)

    for x1, x2 in [(23.7, 26.3), (47.7, 51.3), (73.7, 76.3)]:
        ax.annotate(
            "",
            xy=(x2, 34),
            xytext=(x1, 34),
            arrowprops={"arrowstyle": "->,head_width=0.35,head_length=0.4", "lw": 2.0, "color": PALETTE["neutral"]},
        )

    # Anti-leakage boundary line
    ax.plot([50.0, 50.0], [5.0, 46.0], linestyle="--", linewidth=1.6, color=PALETTE["accent"])
    ax.text(
        50.0,
        47.5,
        "Граница запрета утечки данных (Data Leakage Barrier)",
        ha="center",
        va="bottom",
        color=PALETTE["accent"],
        fontsize=9.5,
        fontweight="bold",
    )

    # Downstream train-only EDA box
    q_info = eda_metrics["train_quality"]
    m_info = eda_metrics["missingness"]
    eda_box = patches.FancyBboxPatch(
        (53, 5),
        45,
        15,
        boxstyle="round,pad=0.6,rounding_size=1.2",
        linewidth=1.4,
        edgecolor=PALETTE["warning"],
        facecolor="#FFF9F2",
    )
    ax.add_patch(eda_box)
    ax.text(
        75.5,
        18.0,
        "5. Диагностика строго на train (без касания test)",
        ha="center",
        va="center",
        color="#8A4B08",
        fontsize=9.2,
        fontweight="bold",
    )
    ax.text(
        75.5,
        11.2,
        (
            f"Константных: {q_info['constant_features_count']} | "
            f"Низкодисп. (var<1e-4): {q_info['low_variance_lt_1e4_count']}\n"
            f"Пропусков всего: {m_info['total_missing']} ({m_info['total_missing_pct']}%)\n"
            f"IsolationForest (5%): брак {q_info['outliers_isolation_forest']['anomaly_rate_defect_pct']}% "
            f"vs годен {q_info['outliers_isolation_forest']['anomaly_rate_normal_pct']}%\n"
            "Препроцессинг Этапа 2 — только внутри sklearn Pipeline"
        ),
        ha="center",
        va="center",
        color="#333333",
        fontsize=7.8,
        linespacing=1.35,
    )
    ax.annotate(
        "",
        xy=(62.5, 20.8),
        xytext=(62.5, 25.2),
        arrowprops={"arrowstyle": "->,head_width=0.35,head_length=0.4", "lw": 1.8, "color": PALETTE["warning"]},
    )

    # Caption/axis metadata box on left bottom
    note_box = patches.FancyBboxPatch(
        (2, 5),
        45,
        15,
        boxstyle="round,pad=0.6,rounding_size=1.2",
        linewidth=1.2,
        edgecolor=PALETTE["neutral"],
        facecolor=PALETTE["light"],
    )
    ax.add_patch(note_box)
    ax.text(
        24.5,
        18.0,
        "Инварианты и проверка воспроизводимости",
        ha="center",
        va="center",
        color=PALETTE["primary"],
        fontsize=9.2,
        fontweight="bold",
    )
    ax.text(
        24.5,
        11.2,
        (
            f"• Размеры: 1 567 × 590 сенсоров, 104 брака\n"
            f"• Полных дубликатов: {eda_metrics['dataset_passport']['exact_duplicate_rows']} | "
            f"Строк с ≥1 NaN: {m_info['rows_with_any_missing_pct']}%\n"
            f"• Скрипт: python -m src.data.prepare (~{tim['total_sec']:.3f} с)\n"
            "• Контроль идентичности по SHA-256"
        ),
        ha="center",
        va="center",
        color="#333333",
        fontsize=7.8,
        linespacing=1.35,
    )

    fig.suptitle(
        "Рисунок 1.2 — Схема воспроизводимого конвейера подготовки данных UCI SECOM",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig1_3_missing_and_outliers(
    full_df: pd.DataFrame,
    train_df: pd.DataFrame,
    feature_cols: list[str],
    top_features: list[str],
    iso_rates: dict[str, float],
    out_path: Path,
) -> None:
    """Figure 1.3: Missingness distribution, synchronous missingness (MAR/MNAR), and outliers."""
    setup_plot_style()
    fig = plt.figure(figsize=(15.5, 5.8), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.1, 1.2], wspace=0.38)

    # Panel A: Distribution of missing percentage across 590 features
    ax1 = fig.add_subplot(gs[0, 0])
    miss_pct = full_df[feature_cols].isna().mean() * 100.0
    bins = [0, 1e-6, 5, 20, 50, 80, 100.1]
    labels = ["0%", "0-5%", "5-20%", "20-50%", "50-80%", ">80%"]
    binned = pd.cut(miss_pct, bins=bins, labels=labels, include_lowest=True, right=True)
    bin_counts = binned.value_counts().reindex(labels, fill_value=0)
    bar_colors = [
        PALETTE["secondary"],
        PALETTE["primary"],
        PALETTE["warning"],
        PALETTE["warning"],
        PALETTE["accent"],
        PALETTE["accent"],
    ]
    bars = ax1.bar(labels, bin_counts.values, color=bar_colors, edgecolor="#222222", linewidth=0.7)
    for bar, cnt in zip(bars, bin_counts.values):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            cnt + 4,
            f"{cnt}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax1.set_ylim(0, bin_counts.max() * 1.15)
    ax1.set_xlabel("Доля пропусков в признаке, %")
    ax1.set_ylabel("Число признаков, шт.")
    ax1.set_title("а) Доля пропусков (590 признаков)", fontsize=10.5)
    ax1.tick_params(axis="x", rotation=20)

    # Panel B: Synchronous missingness heatmap of top-16 moderate/high missing features across sample blocks
    ax2 = fig.add_subplot(gs[0, 1])
    sorted_miss = miss_pct[(miss_pct > 5.0) & (miss_pct < 95.0)].sort_values(ascending=False)
    sample_cols = sorted_miss.head(16).index.tolist()
    # Sort by timestamp to show temporal / batch regime blocks
    ordered_df = full_df.sort_values("timestamp")[sample_cols].isna().astype(float)
    # Downsample rows into 50 chronological bins for clear visualization at 300 DPI
    n_bins = 50
    block_size = len(ordered_df) // n_bins
    mat_blocks = np.array(
        [
            ordered_df.iloc[i * block_size : (i + 1) * block_size].mean(axis=0).to_numpy()
            for i in range(n_bins)
        ]
    ).T * 100.0
    im = ax2.imshow(mat_blocks, aspect="auto", cmap="YlOrRd", vmin=0, vmax=100)
    ax2.set_yticks(np.arange(len(sample_cols)))
    ax2.set_yticklabels(sample_cols, fontsize=8)
    ax2.set_xlabel("Хронологические блоки партий (1..50, время ->)")
    ax2.set_ylabel("Сенсоры с пропусками 5-95%")
    ax2.set_title("б) Синхронность пропусков (MAR/MNAR)", fontsize=10.5)
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("Пропуски, %", fontsize=8)

    # Panel C: Standardized boxplots of top-6 informative features on train + IsolationForest note
    ax3 = fig.add_subplot(gs[0, 2])
    box_cols = top_features[:6]
    z_data = []
    for col in box_cols:
        vals = train_df[col].dropna()
        med = vals.median()
        mad_iqr = vals.quantile(0.75) - vals.quantile(0.25)
        scale = mad_iqr if mad_iqr > 0 else vals.std()
        z_vals = ((vals - med) / scale).clip(-8, 8)
        z_data.append(z_vals.to_numpy())

    bp = ax3.boxplot(
        z_data,
        tick_labels=box_cols,
        patch_artist=True,
        showfliers=True,
        flierprops={"marker": "o", "markersize": 2.5, "alpha": 0.45, "markerfacecolor": PALETTE["accent"]},
        medianprops={"color": "#111111", "linewidth": 1.4},
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(PALETTE["secondary"])
        patch.set_alpha(0.65)
    ax3.axhline(0, color=PALETTE["neutral"], linestyle="--", linewidth=0.9)
    ax3.set_xlabel("Топ-6 информативных признаков")
    ax3.set_ylabel("Робастный Z-масштаб, усл. ед. (отсечка [-8; 8])")
    ax3.set_title("в) Выбросы в топ-признаках (train)", fontsize=10.5)
    ax3.tick_params(axis="x", rotation=20)
    ax3.set_ylim(-7.5, 8.6)
    ax3.text(
        0.5,
        0.04,
        (
            f"IsolationForest (5%): аномалии у брака {iso_rates['defect']:.1f}%\n"
            f"vs у годных {iso_rates['normal']:.1f}%"
        ),
        transform=ax3.transAxes,
        ha="center",
        fontsize=7.8,
        bbox={"boxstyle": "round,pad=0.3", "facecolor": PALETTE["light"], "edgecolor": PALETTE["neutral"]},
    )

    fig.suptitle(
        "Рисунок 1.3 — Анализ пропусков (механизм MAR/MNAR) и выбросов (IQR и IsolationForest)",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig1_4_correlations_and_benchmark(
    train_df: pd.DataFrame,
    top_features: list[str],
    vif_records: list[dict[str, Any]],
    bench_summary: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 1.4: Correlation heatmap, VIF of top-15 features, and parallelism benchmark."""
    setup_plot_style()
    fig = plt.figure(figsize=(16.0, 5.8), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1.0, 1.05], wspace=0.40)

    # Panel A: Pearson correlation heatmap for top-10 informative features
    ax1 = fig.add_subplot(gs[0, 0])
    top10 = top_features[:10]
    corr_df = train_df[top10].corr()
    sns.heatmap(
        corr_df,
        ax=ax1,
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        annot=True,
        fmt=".2f",
        annot_kws={"size": 7},
        square=True,
        cbar_kws={"shrink": 0.8, "label": "Корреляция Пирсона r"},
    )
    ax1.set_title("а) Корреляция топ-10 (train)", fontsize=10.5, pad=10)
    ax1.set_xlabel("Признак")
    ax1.set_ylabel("Признак")

    # Panel B: VIF barplot for top-15 features
    ax2 = fig.add_subplot(gs[0, 1])
    vif_df = pd.DataFrame(vif_records).sort_values("vif", ascending=True)
    # Clip extreme VIF values for visual clarity while annotating true value
    vif_plot_vals = vif_df["vif"].clip(upper=50.0)
    bar_cols = [
        PALETTE["accent"] if v > 10.0 else (PALETTE["warning"] if v > 5.0 else PALETTE["secondary"])
        for v in vif_df["vif"]
    ]
    bars = ax2.barh(vif_df["feature"], vif_plot_vals, color=bar_cols, edgecolor="#222222", linewidth=0.6)
    ax2.axvline(5.0, color=PALETTE["warning"], linestyle="--", linewidth=1.3, label="Порог VIF = 5")
    ax2.axvline(10.0, color=PALETTE["accent"], linestyle="-.", linewidth=1.3, label="Порог VIF = 10")
    for bar, real_v in zip(bars, vif_df["vif"]):
        lbl = f"{real_v:.1f}" if real_v <= 50.0 else f"{real_v:.0f} (>50)"
        ax2.text(
            bar.get_width() + 0.6,
            bar.get_y() + bar.get_height() / 2,
            lbl,
            va="center",
            fontsize=7.5,
        )
    ax2.set_xlim(0, 58)
    ax2.set_xlabel("VIF (фактор инфляции дисперсии), безразм.")
    ax2.set_ylabel("Топ-15 признаков")
    ax2.set_title("б) Мультиколлинеарность (VIF, train)")
    ax2.legend(loc="lower right", fontsize=8)

    # Panel C: Parallelism benchmark mean +- std
    ax3 = fig.add_subplot(gs[0, 2])
    mode_labels = ["Sequential\n(1 поток)", "ThreadPool\n(4 потока)", "ProcessPool\n(4 процесса)"]
    mode_keys = ["sequential", "thread_pool", "process_pool"]
    means = [bench_summary[k]["mean_sec"] for k in mode_keys]
    stds = [bench_summary[k]["std_sec"] for k in mode_keys]
    colors = [PALETTE["primary"], PALETTE["warning"], PALETTE["secondary"]]

    bars3 = ax3.bar(
        mode_labels,
        means,
        yerr=stds,
        capsize=6,
        color=colors,
        width=0.52,
        edgecolor="#222222",
        linewidth=0.8,
        error_kw={"elinewidth": 1.5, "ecolor": "#222222"},
    )
    for bar, m, s, k in zip(bars3, means, stds, mode_keys):
        sp = bench_summary[k]["speedup_vs_seq"]
        ax3.text(
            bar.get_x() + bar.get_width() / 2,
            m + s + max(means) * 0.03,
            f"{m:.3f} ± {s:.3f} с\n({sp:.2f}x)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )
    ax3.set_xlim(-0.58, 2.58)
    ax3.set_ylim(0, max(m + s for m, s in zip(means, stds)) * 1.25)
    ax3.set_ylabel("Время выполнения, с")
    ax3.set_xlabel("Режим исполнения (3 повтора)")
    ax3.set_title("в) Бенчмарк расчёта 590 признаков (GIL)", fontsize=10.5)

    fig.suptitle(
        "Рисунок 1.4 — Корреляции, мультиколлинеарность (VIF) и производительность обработки",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def run_eda(
    raw_dir: Path = DATA_RAW_DIR,
    processed_dir: Path = DATA_PROCESSED_DIR,
    reports_dir: Path = REPORTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run full Stage 1 EDA, profiling, parallelism benchmark, and generate figures."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Ensure deterministic preparation exists and profile 3 repeats
    profile_stats = profile_pipeline_steps(raw_dir=raw_dir, output_dir=processed_dir, n_repeats=3)

    with (processed_dir / "split_metadata.json").open("r", encoding="utf-8") as fh:
        prep_meta = json.load(fh)

    full_df = load_raw_secom(raw_dir=raw_dir)
    train_df = pd.read_parquet(processed_dir / "train.parquet")
    feature_cols = [f"f_{i}" for i in range(590)]

    # 1. Dataset passport & duplicates
    exact_dups = int(full_df.duplicated(subset=feature_cols).sum())
    tmp_time = full_df[["timestamp", "target"]].copy()
    tmp_time["month"] = tmp_time["timestamp"].dt.to_period("M").astype(str)
    monthly_df = tmp_time.groupby("month", as_index=False).agg(
        total=("target", "count"),
        defects=("target", "sum"),
    )
    monthly_df["defect_rate_pct"] = (monthly_df["defects"] / monthly_df["total"] * 100.0).round(2)

    passport = {
        "rows": int(len(full_df)),
        "features": len(feature_cols),
        "normal_count": int((full_df["target"] == 0).sum()),
        "defect_count": int((full_df["target"] == 1).sum()),
        "defect_rate_pct": round(float(full_df["target"].mean() * 100.0), 2),
        "imbalance_ratio": round(
            float((full_df["target"] == 0).sum() / (full_df["target"] == 1).sum()), 2
        ),
        "timestamp_min": str(full_df["timestamp"].min()),
        "timestamp_max": str(full_df["timestamp"].max()),
        "duration_days": int((full_df["timestamp"].max() - full_df["timestamp"].min()).days),
        "exact_duplicate_rows": exact_dups,
        "monthly_breakdown": monthly_df.to_dict(orient="records"),
    }

    # 2. Missingness audit (MCAR vs MAR/MNAR)
    missingness = analyze_missing_mechanisms(full_df, train_df, feature_cols)

    # 3. Benchmark Parallel vs Sequential feature statistics on train
    stats_df, bench_summary = benchmark_feature_statistics(
        train_df, feature_cols, n_repeats=3, max_workers=4, chunk_size=25
    )

    # 4. Constants, low-variance, outliers (IQR/Z/IsolationForest), correlations, VIF on train
    train_quality = analyze_train_feature_quality(train_df, feature_cols, stats_df)

    eda_metrics: dict[str, Any] = {
        "dataset_passport": passport,
        "missingness": missingness,
        "train_quality": train_quality,
        "pipeline_profiling": profile_stats,
        "parallelism_benchmark": bench_summary,
    }

    # 5. Generate 4 PNG 300 DPI figures
    top_features = [r["feature"] for r in train_quality["target_association"]["top15_features"]]
    iso_rates = {
        "defect": train_quality["outliers_isolation_forest"]["anomaly_rate_defect_pct"],
        "normal": train_quality["outliers_isolation_forest"]["anomaly_rate_normal_pct"],
    }

    fig_paths = {
        "fig1_1": figures_dir / "fig1_1_target_and_features.png",
        "fig1_2": figures_dir / "fig1_2_data_pipeline.png",
        "fig1_3": figures_dir / "fig1_3_missing_and_outliers.png",
        "fig1_4": figures_dir / "fig1_4_correlations_and_benchmark.png",
    }

    _plot_fig1_1_target_and_features(full_df, train_df, top_features, fig_paths["fig1_1"])
    _plot_fig1_2_data_pipeline(prep_meta, eda_metrics, fig_paths["fig1_2"])
    _plot_fig1_3_missing_and_outliers(
        full_df, train_df, feature_cols, top_features, iso_rates, fig_paths["fig1_3"]
    )
    _plot_fig1_4_correlations_and_benchmark(
        train_df,
        top_features,
        train_quality["multicollinearity"]["top15_vif"],
        bench_summary,
        fig_paths["fig1_4"],
    )

    metrics_path = reports_dir / "stage1_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as fh:
        json.dump(eda_metrics, fh, indent=2, ensure_ascii=False)

    if verbose:
        print("=== Stage 1 EDA & Benchmark Complete ===")
        print(
            f"Missing cells: {missingness['total_missing']} / {missingness['total_cells']} "
            f"({missingness['total_missing_pct']}%), rows with >=1 NaN: {missingness['rows_with_any_missing_pct']}%"
        )
        print(
            f"Sync missing pairs (r>0.99): {missingness['sync_missing_pairs_r_gt_099']} / "
            f"{missingness['total_partial_pairs']}"
        )
        print(
            f"Train constants: {train_quality['constant_features_count']} | "
            f"var<1e-4: {train_quality['low_variance_lt_1e4_count']}"
        )
        print(
            f"IsolationForest anomalies: defect={iso_rates['defect']}% vs normal={iso_rates['normal']}% "
            f"(p={train_quality['outliers_isolation_forest']['fisher_pvalue']})"
        )
        print(
            f"Pipeline bottleneck: {profile_stats['bottleneck_step']} "
            f"({profile_stats['bottleneck_share_pct']}% of {profile_stats['total_sec']['mean_sec']}s)"
        )
        print(
            "Benchmark (mean+-std): "
            f"Seq={bench_summary['sequential']['mean_sec']}±{bench_summary['sequential']['std_sec']}s | "
            f"Thr={bench_summary['thread_pool']['mean_sec']}±{bench_summary['thread_pool']['std_sec']}s | "
            f"Proc={bench_summary['process_pool']['mean_sec']}±{bench_summary['process_pool']['std_sec']}s"
        )
        print(f"Saved metrics to {metrics_path}")

    return eda_metrics


if __name__ == "__main__":
    run_eda()
