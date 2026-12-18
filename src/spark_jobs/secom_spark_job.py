"""Out-of-core PySpark processing, Parquet partitioning, repartition/cache benchmark, and MLlib."""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

# Configure JDK 17 and Python executable BEFORE importing pyspark on Windows
_JDK17 = r"C:\Program Files\Eclipse Adoptium\jdk-17.0.21.10002-hotspot"
if Path(_JDK17).exists():
    os.environ["JAVA_HOME"] = _JDK17
os.environ["PYSPARK_PYTHON"] = sys.executable
os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable

import psutil
import pyarrow as pa
import pyarrow.parquet as pq
from pyspark.ml import Pipeline as SparkPipeline
from pyspark.ml.classification import LogisticRegression as SparkLogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import Imputer as SparkImputer
from pyspark.ml.feature import StandardScaler as SparkStandardScaler
from pyspark.ml.feature import VectorAssembler
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import FloatType, IntegerType, StringType, StructField, StructType

from src.config import DATA_DIR, RANDOM_SEED, REPORTS_DIR

# Top-40 informative non-constant sensors identified in Stages 1-2
SELECTED_SENSORS = [
    "f_76", "f_571", "f_318", "f_341", "f_181", "f_129", "f_102", "f_210",
    "f_287", "f_122", "f_459", "f_270", "f_486", "f_407", "f_39", "f_55",
    "f_121", "f_565", "f_66", "f_123", "f_253", "f_510", "f_558", "f_411",
    "f_361", "f_103", "f_59", "f_247", "f_519", "f_477", "f_205", "f_95",
    "f_21", "f_33", "f_385", "f_316", "f_124", "f_132", "f_433", "f_348",
]


def _dir_size_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _write_partitioned_parquet_out_of_core(
    spark_df: DataFrame,
    parquet_dir: Path,
    batch_rows: int = 100000,
) -> str:
    """Write partitioned Parquet via Spark or streaming PyArrow fallback if Windows lacks winutils.exe."""
    if parquet_dir.exists():
        shutil.rmtree(parquet_dir)

    try:
        spark_df.write.mode("overwrite").partitionBy("month").parquet(str(parquet_dir))
        return "spark_native_parquet"
    except Exception:
        if parquet_dir.exists():
            shutil.rmtree(parquet_dir)
        parquet_dir.mkdir(parents=True, exist_ok=True)
        cols = spark_df.columns
        buffer: list[tuple[Any, ...]] = []

        def _flush(rows_buf: list[tuple[Any, ...]]) -> None:
            if not rows_buf:
                return
            col_lists = list(zip(*rows_buf))
            table = pa.table(dict(zip(cols, col_lists)))
            pq.write_to_dataset(table, root_path=str(parquet_dir), partition_cols=["month"])

        for row in spark_df.toLocalIterator(prefetchPartitions=False):
            buffer.append(tuple(row))
            if len(buffer) >= batch_rows:
                _flush(buffer)
                buffer.clear()
        _flush(buffer)
        return "streaming_pyarrow_partitioned_parquet"


def run_spark_job(
    csv_path: Path | None = None,
    parquet_dir: Path | None = None,
    driver_memory: str = "512m",
) -> dict[str, Any]:
    """Execute out-of-core PySpark ETL, repartition/cache benchmarks, and MLlib pipeline."""
    src_csv = csv_path or (DATA_DIR / "bigdata" / "secom_scaled.csv")
    dst_parquet = parquet_dir or (DATA_DIR / "bigdata" / "secom_parquet")
    if not src_csv.exists():
        raise FileNotFoundError(f"Scaled CSV not found: {src_csv}. Run generate_big_secom first.")

    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024**2)

    def _track_rss() -> float:
        nonlocal peak_rss_mb
        rss = proc.memory_info().rss / (1024**2)
        peak_rss_mb = max(peak_rss_mb, rss)
        return rss

    spark = (
        SparkSession.builder.appName("SECOM_OutOfCore_Stage4")
        .master("local[4]")
        .config("spark.driver.memory", driver_memory)
        .config("spark.sql.shuffle.partitions", "16")
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    try:
        # 1. Explicit schema avoids expensive inferSchema full pass on 1.6 GB CSV
        fields = [StructField("target", IntegerType(), True), StructField("month", StringType(), True)]
        fields.extend(StructField(f"f_{i}", FloatType(), True) for i in range(590))
        schema = StructType(fields)

        t_read_start = time.perf_counter()
        raw_sdf = spark.read.csv(str(src_csv), header=True, schema=schema)

        # 2. DataFrame API transformation: select 40 non-constant features + row_missing_40
        miss_expr = sum(F.when(F.col(c).isNull(), 1).otherwise(0) for c in SELECTED_SENSORS)
        clean_sdf = raw_sdf.select(
            F.col("target"),
            F.col("month"),
            miss_expr.alias("row_missing_40"),
            *[F.col(c) for c in SELECTED_SENSORS],
        ).filter(F.col("target").isin(0, 1))

        # Monthly aggregation from full 1.6 GB CSV (out-of-core execution)
        monthly_rows = (
            clean_sdf.groupBy("month")
            .agg(
                F.count("*").alias("total"),
                F.sum("target").alias("defects"),
                F.round(F.avg("row_missing_40"), 3).alias("avg_missing_40"),
            )
            .orderBy("month")
            .collect()
        )
        csv_etl_sec = round(time.perf_counter() - t_read_start, 2)
        _track_rss()

        # 3. Write partitioned Parquet
        t_pq_start = time.perf_counter()
        parquet_writer_mode = _write_partitioned_parquet_out_of_core(clean_sdf, dst_parquet)
        parquet_write_sec = round(time.perf_counter() - t_pq_start, 2)
        _track_rss()

        # 4. Read partitioned Parquet back into Spark (leaf-file list bypasses Windows NativeIO directory scan)
        try:
            pq_sdf = spark.read.parquet(str(dst_parquet))
        except Exception:
            parquet_files = sorted(str(p) for p in dst_parquet.rglob("*.parquet"))
            pq_sdf = spark.read.option("basePath", str(dst_parquet)).parquet(*parquet_files)

        # Benchmark repartition(4, 8, 16, 32) on groupBy aggregation
        repartition_bench: list[dict[str, Any]] = []
        for n_part in [4, 8, 16, 32]:
            t0 = time.perf_counter()
            _ = (
                pq_sdf.repartition(n_part)
                .groupBy("month", "target")
                .agg(
                    F.count("*").alias("n"),
                    F.avg("f_76").alias("avg_f76"),
                    F.stddev("f_103").alias("std_f103"),
                    F.avg("row_missing_40").alias("avg_miss"),
                )
                .collect()
            )
            repartition_bench.append(
                {
                    "partitions": n_part,
                    "time_sec": round(time.perf_counter() - t0, 3),
                    "rss_mb": round(_track_rss(), 2),
                }
            )

        # 5. Cache vs Uncached repeated aggregation benchmark
        def _agg_query(df_in: DataFrame) -> list[Any]:
            return (
                df_in.groupBy("month")
                .agg(
                    F.avg("f_76"),
                    F.avg("f_59"),
                    F.avg("f_103"),
                    F.stddev("f_341"),
                    F.sum("target"),
                )
                .collect()
            )

        t0 = time.perf_counter()
        _ = _agg_query(pq_sdf)
        _ = _agg_query(pq_sdf)
        uncached_2pass_sec = round(time.perf_counter() - t0, 3)

        cached_sdf = pq_sdf.repartition(8).cache()
        t_c1 = time.perf_counter()
        _ = _agg_query(cached_sdf)  # Materializes cache
        cache_warmup_sec = round(time.perf_counter() - t_c1, 3)

        t_c2 = time.perf_counter()
        _ = _agg_query(cached_sdf)  # Served from memory cache
        cached_hit_sec = round(time.perf_counter() - t_c2, 3)
        _track_rss()

        # 6. PySpark MLlib Pipeline (Imputer -> VectorAssembler -> StandardScaler -> LogisticRegression)
        t_ml_start = time.perf_counter()
        ml_cols = SELECTED_SENSORS + ["row_missing_40"]
        imputed_cols = [f"{c}_imp" for c in ml_cols]
        imputer = SparkImputer(strategy="median", inputCols=ml_cols, outputCols=imputed_cols)
        assembler = VectorAssembler(inputCols=imputed_cols, outputCol="raw_features", handleInvalid="skip")
        scaler = SparkStandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True)
        lr = SparkLogisticRegression(featuresCol="features", labelCol="target", maxIter=20, regParam=0.1)
        spark_pipe = SparkPipeline(stages=[imputer, assembler, scaler, lr])

        train_sdf, test_sdf = cached_sdf.randomSplit([0.8, 0.2], seed=RANDOM_SEED)
        ml_model = spark_pipe.fit(train_sdf)
        preds_sdf = ml_model.transform(test_sdf)

        pr_eval = BinaryClassificationEvaluator(
            labelCol="target", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
        )
        roc_eval = BinaryClassificationEvaluator(
            labelCol="target", rawPredictionCol="rawPrediction", metricName="areaUnderROC"
        )
        mllib_pr_auc = round(float(pr_eval.evaluate(preds_sdf)), 4)
        mllib_roc_auc = round(float(roc_eval.evaluate(preds_sdf)), 4)
        mllib_sec = round(time.perf_counter() - t_ml_start, 2)
        cached_sdf.unpersist()
        _track_rss()

        csv_bytes = int(src_csv.stat().st_size)
        pq_bytes = _dir_size_bytes(dst_parquet)

        metrics = {
            "spark_driver_memory": driver_memory,
            "spark_master": "local[4]",
            "csv_size_bytes": csv_bytes,
            "csv_size_gb": round(csv_bytes / (1024**3), 3),
            "parquet_size_bytes": pq_bytes,
            "parquet_size_mb": round(pq_bytes / (1024**2), 2),
            "compression_ratio_vs_csv": round(csv_bytes / max(pq_bytes, 1), 2),
            "parquet_writer_mode": parquet_writer_mode,
            "peak_driver_python_rss_mb": round(peak_rss_mb, 2),
            "csv_etl_sec": csv_etl_sec,
            "parquet_write_sec": parquet_write_sec,
            "monthly_summary": [
                {
                    "month": r["month"],
                    "total": int(r["total"]),
                    "defects": int(r["defects"]),
                    "defect_rate_pct": round(int(r["defects"]) / int(r["total"]) * 100.0, 2),
                    "avg_missing_40": float(r["avg_missing_40"]),
                }
                for r in monthly_rows
            ],
            "repartition_benchmark": repartition_bench,
            "cache_benchmark": {
                "uncached_2pass_sec": uncached_2pass_sec,
                "cache_warmup_pass_sec": cache_warmup_sec,
                "cached_hit_pass_sec": cached_hit_sec,
                "speedup_cached_vs_uncached_single": round(
                    (uncached_2pass_sec / 2.0) / max(cached_hit_sec, 1e-4), 2
                ),
            },
            "pyspark_mllib_pipeline": {
                "stages": ["Imputer(median)", "VectorAssembler", "StandardScaler", "LogisticRegression"],
                "n_features": len(ml_cols),
                "test_pr_auc": mllib_pr_auc,
                "test_roc_auc": mllib_roc_auc,
                "train_eval_sec": mllib_sec,
            },
        }

        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = REPORTS_DIR / "stage4_spark_metrics.json"
        out_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        print("=== PySpark Out-of-Core Job Complete ===")
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
        return metrics
    finally:
        spark.stop()


if __name__ == "__main__":
    run_spark_job()
