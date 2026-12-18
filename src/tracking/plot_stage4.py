"""Generate Stage 4 (KT-4) 300 DPI figures from real Spark, MLflow, DVC, and FastAPI results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from src.config import BASELINE_PR_AUC, FIGURES_DIR, PALETTE, REPORTS_DIR, setup_plot_style


def _plot_fig4_1_architecture(
    dvc_info: dict[str, Any],
    spark_m: dict[str, Any],
    mlflow_m: dict[str, Any],
    api_m: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 4.1: Deployed production ML architecture diagram."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(15.5, 6.8), dpi=300)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 56)
    ax.axis("off")

    md5_short = str(dvc_info.get("data_version_md5", "unknown"))[:10]
    git_short = str(dvc_info.get("git_commit", "HEAD"))[:7]
    rps1 = api_m["modes"]["workers_1"]["rps"]
    rps8 = api_m["modes"]["workers_8"]["rps"]
    p95_1 = api_m["modes"]["workers_1"]["p95_ms"]

    boxes = [
        (
            2,
            31,
            21,
            18,
            PALETTE["primary"],
            "1. Данные + DVC",
            f"data/raw (1 567 × 590)\nDVC md5: {md5_short}...\nGit commit: {git_short}\nSplit 75/25 (Parquet)\nВоспроизводимость 100%",
        ),
        (
            27,
            31,
            22,
            18,
            PALETTE["secondary"],
            "2. PySpark Out-of-Core",
            f"Синтет. CSV: {spark_m['csv_size_gb']} ГБ\nЛимит driver: {spark_m['spark_driver_memory']}\nПик Python RSS: {spark_m['peak_driver_python_rss_mb']:.0f} МБ\nParquet: {spark_m['parquet_size_mb']:.0f} МБ ({spark_m['compression_ratio_vs_csv']}x)\nMLlib PR-AUC: {spark_m['pyspark_mllib_pipeline']['test_pr_auc']}",
        ),
        (
            53,
            31,
            22,
            18,
            PALETTE["warning"],
            "3. MLflow + Registry",
            f"SQLite + Artifacts\nЗапусков: {mlflow_m['runs_count']} (КТ-2 + КТ-3)\nТеги: git_commit, data_ver\nРеестр: {mlflow_m['registered_model_name']}\nСтадия: {mlflow_m['registered_stage']} (v{mlflow_m['registered_version']})",
        ),
        (
            79,
            31,
            19,
            18,
            PALETTE["accent"],
            "4. FastAPI Сервис",
            f"7 эндпоинтов + lifespan\nPydantic v2 (590, no Inf)\nBackgroundTasks аудит\nHot reload + backup\np95 (1 поток): {p95_1:.1f} мс\nRPS: {rps1:.1f} (1п) / {rps8:.1f} (8п)",
        ),
    ]

    for x, y, w, h, col, title, body in boxes:
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.6,rounding_size=1.2",
            linewidth=1.5,
            edgecolor=col,
            facecolor="white",
        )
        ax.add_patch(rect)
        hdr = patches.FancyBboxPatch(
            (x, y + h - 3.8),
            w,
            3.8,
            boxstyle="round,pad=0.6,rounding_size=1.0",
            linewidth=0,
            facecolor=col,
        )
        ax.add_patch(hdr)
        ax.text(x + w / 2, y + h - 1.9, title, ha="center", va="center", color="white", fontsize=9.2, fontweight="bold")
        ax.text(x + w / 2, y + (h - 4.0) / 2, body, ha="center", va="center", color="#222222", fontsize=8.0, linespacing=1.35)

    for x1, x2 in [(23.7, 26.3), (49.7, 52.3), (75.7, 78.3)]:
        ax.annotate(
            "",
            xy=(x2, 40),
            xytext=(x1, 40),
            arrowprops={"arrowstyle": "->,head_width=0.35,head_length=0.4", "lw": 2.0, "color": PALETTE["neutral"]},
        )

    # Bottom Airflow orchestration & quality gate strip
    orch = patches.FancyBboxPatch(
        (2, 5),
        96,
        19,
        boxstyle="round,pad=0.6,rounding_size=1.2",
        linewidth=1.5,
        edgecolor=PALETTE["primary"],
        facecolor="#F4F7FA",
    )
    ax.add_patch(orch)
    ax.text(
        50,
        21.6,
        "5. Оркестрация в Apache Airflow 2.10.5 (Docker Compose: Postgres + Webserver + Scheduler)",
        ha="center",
        va="center",
        color=PALETTE["primary"],
        fontsize=9.8,
        fontweight="bold",
    )
    ax.text(
        50,
        13.2,
        (
            "DAG secom_ml_pipeline (retries=2, XCom):\n"
            "load_data  >>  check_data_quality [Branch]  >>  [data_quality_failed | proceed_to_training]\n"
            "proceed_to_training  >>  train_and_log_mlflow  >>  evaluate_model  >>  select_and_gate [Branch]\n"
            "Quality Gate: при PR-AUC < порога -> deployment_rejected (production-модель защищена от перезаписи); "
            "при успехе -> deploy_to_production >> run_integration_tests >> end"
        ),
        ha="center",
        va="center",
        color="#222222",
        fontsize=8.2,
        linespacing=1.45,
    )

    for cx in [12.5, 64.0, 88.5]:
        ax.annotate(
            "",
            xy=(cx, 30.2),
            xytext=(cx, 24.8),
            arrowprops={"arrowstyle": "<->,head_width=0.3,head_length=0.35", "lw": 1.6, "color": PALETTE["primary"]},
        )

    fig.suptitle(
        "Рисунок 4.1 — Архитектура промышленного ML-конвейера (DVC → PySpark → MLflow → Airflow → FastAPI)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig4_2_pyspark_benchmark(spark_m: dict[str, Any], out_path: Path) -> None:
    """Figure 4.2: PySpark repartition/cache timing and out-of-core memory/size comparison."""
    setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.6), dpi=300)

    # Panel A: Repartition timing & Uncached vs Cached
    rep = spark_m["repartition_benchmark"]
    labels = [f"Repartition\n({r['partitions']})" for r in rep] + [
        "Без кэша\n(1 проход)",
        "Прогрев\n(.cache())",
        "Из кэша\n(cached hit)",
    ]
    c = spark_m["cache_benchmark"]
    times = [r["time_sec"] for r in rep] + [
        round(c["uncached_2pass_sec"] / 2.0, 3),
        c["cache_warmup_pass_sec"],
        c["cached_hit_pass_sec"],
    ]
    colors = [PALETTE["primary"]] * len(rep) + [PALETTE["neutral"], PALETTE["warning"], PALETTE["secondary"]]
    bars = ax1.bar(labels, times, color=colors, edgecolor="#222222", linewidth=0.7, width=0.58)
    for bar, t in zip(bars, times):
        ax1.text(bar.get_x() + bar.get_width() / 2, t + max(times) * 0.025, f"{t:.2f} с", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_ylim(0, max(times) * 1.22)
    ax1.set_ylabel("Время выполнения, с")
    ax1.set_xlabel("Режим партиционирования / кэширования в PySpark")
    ax1.set_title(
        f"а) Влияние числа партиций и .cache() (ускорение {c['speedup_cached_vs_uncached_single']}x)"
    )

    # Panel B: Data volume vs memory limits (in MB)
    csv_mb = spark_m["csv_size_bytes"] / (1024**2)
    pq_mb = spark_m["parquet_size_bytes"] / (1024**2)
    drv_limit_mb = 512.0
    rss_mb = spark_m["peak_driver_python_rss_mb"]

    vol_labels = [
        "Входной CSV\n(на диске)",
        "Лимит памяти\nspark.driver.memory",
        "Пик Python RSS\n(процесс драйвера)",
        "Итоговый Parquet\n(40 топ-признаков)",
    ]
    vol_vals = [csv_mb, drv_limit_mb, rss_mb, pq_mb]
    vol_cols = [PALETTE["accent"], PALETTE["warning"], PALETTE["primary"], PALETTE["secondary"]]
    bars2 = ax2.bar(vol_labels, vol_vals, color=vol_cols, edgecolor="#222222", linewidth=0.7, width=0.52)
    for bar, v in zip(bars2, vol_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + max(vol_vals) * 0.025, f"{v:.1f} МБ", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax2.axhline(drv_limit_mb, color=PALETTE["warning"], linestyle="--", linewidth=1.4, label="Лимит JVM драйвера (512 МБ)")
    ax2.set_ylim(0, max(vol_vals) * 1.20)
    ax2.set_ylabel("Объём данных / память, МБ")
    ax2.set_xlabel("Объект измерения")
    ax2.set_title("б) Out-of-Core режим: файл > лимита RAM драйвера")
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.suptitle(
        "Рисунок 4.2 — Производительность и потребление памяти PySpark при обработке ~1.6 ГБ данных",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def _plot_fig4_3_mlflow_and_api(
    mlflow_m: dict[str, Any],
    api_m: dict[str, Any],
    out_path: Path,
) -> None:
    """Figure 4.3: MLflow runs comparison and FastAPI latency/RPS benchmark."""
    setup_plot_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: MLflow runs (CV PR-AUC vs Test/OOF PR-AUC)
    runs = sorted(mlflow_m["runs"], key=lambda r: r["test_pr_auc"])
    names = [r["run_name"].replace("_", " ") for r in runs]
    cv_vals = [r["cv_pr_auc"] for r in runs]
    test_vals = [r["test_pr_auc"] for r in runs]
    y_pos = np.arange(len(names))
    h = 0.36

    b1 = ax1.barh(y_pos - h / 2, cv_vals, height=h, color=PALETTE["primary"], edgecolor="#222222", label="CV PR-AUC")
    b2 = ax1.barh(y_pos + h / 2, test_vals, height=h, color=PALETTE["secondary"], edgecolor="#222222", label="Test / OOF PR-AUC")
    ax1.axvline(BASELINE_PR_AUC, color=PALETTE["neutral"], linestyle=":", linewidth=1.3, label=f"База ({BASELINE_PR_AUC:.3f})")

    for bar in b2:
        w = bar.get_width()
        ax1.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=8.0, fontweight="bold")
    for bar in b1:
        w = bar.get_width()
        ax1.text(w + 0.005, bar.get_y() + bar.get_height() / 2, f"{w:.3f}", va="center", fontsize=7.8)

    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(names, fontsize=8.5)
    ax1.set_xlim(0.0, 0.36)
    ax1.set_xlabel("PR-AUC, безразм.")
    ax1.set_title(
        f"а) Запуски MLflow (реестр: {mlflow_m['registered_model_name']} [{mlflow_m['registered_stage']}])"
    )
    ax1.legend(loc="upper right", fontsize=8)

    # Panel B: FastAPI latency mean & p95 + RPS twin axis
    modes = [api_m["modes"]["workers_1"], api_m["modes"]["workers_4"], api_m["modes"]["workers_8"]]
    m_labels = [f"{m['workers']} поток\n(seq)" if m["workers"] == 1 else f"{m['workers']} потока\n(parallel)" for m in modes]
    means = [m["mean_ms"] for m in modes]
    p95s = [m["p95_ms"] for m in modes]
    rps = [m["rps"] for m in modes]

    x = np.arange(len(modes))
    w = 0.34
    bm = ax2.bar(x - w / 2, means, width=w, color=PALETTE["secondary"], edgecolor="#222222", label="Mean latency, мс")
    bp = ax2.bar(x + w / 2, p95s, width=w, color=PALETTE["primary"], edgecolor="#222222", label="p95 latency, мс")

    for bar, v in zip(bm, means):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + max(p95s) * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2)
    for bar, v in zip(bp, p95s):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + max(p95s) * 0.02, f"{v:.1f}", ha="center", va="bottom", fontsize=8.2)

    ax2.set_xticks(x)
    ax2.set_xticklabels(m_labels, fontsize=9)
    ax2.set_ylim(0, max(p95s) * 1.28)
    ax2.set_ylabel("Задержка ответа /predict, мс")
    ax2.set_xlabel("Режим нагрузки (40 запросов)")
    ax2.set_title("б) Задержки и пропускная способность FastAPI")

    ax_rps = ax2.twinx()
    ax_rps.plot(x, rps, color=PALETTE["accent"], marker="o", markersize=7, linewidth=2.2, label="Throughput (RPS)")
    for xi, rv in zip(x, rps):
        offset_y = max(rps) * 0.05 if xi != 2 else max(rps) * 0.06
        ax_rps.text(
            xi,
            rv + offset_y,
            f"{rv:.1f} rps",
            ha="center",
            color=PALETTE["accent"],
            fontsize=8.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
    ax_rps.set_ylim(0, max(rps) * 1.25)
    ax_rps.set_ylabel("Пропускная способность, запросов/с", color=PALETTE["accent"])
    ax_rps.tick_params(axis="y", labelcolor=PALETTE["accent"])
    ax_rps.grid(False)

    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax_rps.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", fontsize=8)

    fig.suptitle(
        "Рисунок 4.3 — Журнал экспериментов MLflow и нагрузочный бенчмарк FastAPI",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_stage4_figures() -> None:
    """Load real Stage 4 artifacts and render all three 300 DPI PNG figures."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    dvc_info = json.loads((REPORTS_DIR / "stage4_dvc_status.json").read_text(encoding="utf-8-sig"))
    (REPORTS_DIR / "stage4_dvc_status.json").write_text(json.dumps(dvc_info, indent=2, ensure_ascii=False), encoding="utf-8")
    spark_m = json.loads((REPORTS_DIR / "stage4_spark_metrics.json").read_text(encoding="utf-8"))
    mlflow_m = json.loads((REPORTS_DIR / "stage4_mlflow_runs.json").read_text(encoding="utf-8"))
    api_m = json.loads((REPORTS_DIR / "stage4_api_benchmark.json").read_text(encoding="utf-8"))

    _plot_fig4_1_architecture(dvc_info, spark_m, mlflow_m, api_m, FIGURES_DIR / "fig4_1_production_architecture.png")
    _plot_fig4_2_pyspark_benchmark(spark_m, FIGURES_DIR / "fig4_2_pyspark_benchmark.png")
    _plot_fig4_3_mlflow_and_api(mlflow_m, api_m, FIGURES_DIR / "fig4_3_mlflow_and_api_benchmark.png")
    print("Generated fig4_1, fig4_2, fig4_3 in", FIGURES_DIR)


if __name__ == "__main__":
    generate_stage4_figures()
