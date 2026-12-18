# Прогноз дефектности продукции в полупроводниковом производстве (UCI SECOM)

Сквозная расчётно-графическая работа (РГР) по дисциплине **«Б.1.2.2 Основы программирования систем искусственного интеллекта на языке Python»** (Вариант №1 — бинарная классификация дефектности пластин по технологическим параметрам).

## Источник данных
- **Датасет:** UCI SECOM ([archive.ics.uci.edu/dataset/179/secom](https://archive.ics.uci.edu/dataset/179/secom))
- **Лицензия:** CC BY 4.0 (авторы: Michael McCann, Adrian Johnston)
- **Объём:** 1 567 записей × 590 числовых показаний сенсоров + временная метка (`timestamp`), 104 случая брака (`1`, 6.64%) и 1 463 годных (`-1` -> `0`, 93.36%).

## Зафиксированный критерий успеха (до начала обучения)
- **Основная метрика:** `PR-AUC` (`average_precision`, базовый уровень = `0.066`), целевое значение `PR-AUC >= 0.25`.
- **Операционный порог:** `Recall >= 0.65` при `Precision >= 0.20` (пропуск бракованной пластины критичнее ложного срабатывания осмотра, при ограниченной пропускной способности инженера-технолога).
- **Дополнительные метрики:** `ROC-AUC` (база `0.50`), `Precision`, `Recall`, `F1` для класса `1`.

## Структура репозитория
```text
├── data/
│   ├── raw/                     # Исходные файлы UCI SECOM (под контролем DVC -> data/raw.dvc)
│   ├── processed/               # Стратифицированные train/test сплиты (Parquet) и split_metadata.json
│   └── bigdata/                 # Синтетический ~1.6 ГБ датасет и партиционированный Parquet (в .gitignore)
├── notebooks/
│   ├── 01_eda.ipynb             # Этап 1: EDA, пропуски MAR/MNAR, выбросы, VIF, бенчмарк
│   ├── 02_classical_ml.ipynb    # Этап 2: Baseline, 5-fold CV, GridSearchCV, OOF-порог, Test
│   ├── 03_deep_learning.ipynb   # Этап 3: PyTorch MLP/ResNet, FocalLoss, сравнение, ONNX
│   └── 04_pyspark_analysis.ipynb # Этап 4: Out-of-core обработка ~1.6 ГБ на PySpark (driver=512m)
├── src/
│   ├── config.py                # Пути, RANDOM_SEED=42, критерий успеха, единая палитра графиков
│   ├── data/
│   │   ├── prepare.py           # Воспроизводимая загрузка, оптимизация float32, split 75/25
│   │   └── eda.py               # EDA, MCAR/MAR/MNAR, VIF, профилирование и бенчмарк
│   ├── features/
│   │   └── transformers.py      # Leak-free трансформеры SecomSensorCleaner и SecomRowAggregator
│   ├── models/
│   │   └── train_classical.py   # Этап 2: 5-fold CV, абляция, GridSearchCV, OOF-порог, joblib
│   ├── dl/
│   │   ├── dataset.py           # SecomTabularDataset и seed_everything
│   │   ├── models.py            # FocalLoss, TabularMLP, TabularResNet
│   │   ├── trainer.py           # Trainer с AdamW, ReduceLROnPlateau, EarlyStopping, grad clipping
│   │   └── train_dl.py          # Этап 3: 6 экспериментов CV, сравнение с КТ-2, экспорт ONNX
│   ├── spark_jobs/
│   │   ├── generate_big_secom.py # Потоковая генерация масштабированного SECOM (~1.6 ГБ CSV)
│   │   └── secom_spark_job.py   # PySpark job: DataFrame API, Parquet, repartition, cache, MLlib
│   └── tracking/
│       ├── verify_dvc.py        # Проверка DVC-версии данных (data/raw.dvc) и git_commit
│       ├── log_experiments.py   # Логирование 6 запусков в MLflow + Model Registry (Staging)
│       └── plot_stage4.py       # Генерация графиков Этапа 4 (fig4_1..fig4_3)
├── service/
│   ├── app.py                   # FastAPI сервис (lifespan, BackgroundTasks, 7 эндпоинтов)
│   ├── schemas.py               # Pydantic v2 валидация (590 признаков, запрет Inf/типов)
│   ├── model_manager.py         # Менеджер моделей (Sklearn / ONNX), бэкапы, горячее обновление
│   ├── benchmark_api.py         # Бенчмарк latency и RPS (seq vs parallel 4/8)
│   └── tests/test_api.py        # Автотесты FastAPI на pytest
├── dags/
│   └── secom_ml_pipeline.py     # Apache Airflow DAG с BranchPythonOperator и quality gate
├── tests/
│   └── test_dag_logic.py        # Unit-тесты ветвлений и quality gate DAG без Docker
├── docker-compose.yaml          # Локальный стек Apache Airflow 2.10.5 + PostgreSQL
├── models/                      # Сериализованные артефакты (.joblib, .pth, .onnx, метаданные)
├── reports/
│   ├── figures/                 # 13 графиков PNG 300 DPI (fig1_* .. fig4_*)
│   ├── explanatory_note_secom_rgr.docx # Итоговая пояснительная записка (DOCX, 13 рис.)
│   ├── presentation_secom_rgr.pptx # Презентация к защите (12 слайдов, PPTX)
│   └── stage*_metrics.json      # Реальные метрики всех этапов
├── docs/
│   ├── stage1.md .. stage4.md   # Разделы пояснительной записки + шпаргалки к защите
│   ├── full_report.md           # Единый Markdown-текст пояснительной записки
│   └── defense_script.md        # Сценарий 8-минутного доклада и команды демонстрации
├── requirements.txt             # Зафиксированные версии пакетов .venv (без apache-airflow)
└── README.md
```

## Быстрый старт и воспроизведение по этапам

### Настройка окружения
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Этап 1 (КТ-1): Подготовка данных и EDA
```powershell
python -m src.data.prepare
python -m src.data.eda
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
```

### Этап 2 (КТ-2): Классическое решение (`scikit-learn`)
```powershell
python -m src.models.train_classical
jupyter nbconvert --to notebook --execute --inplace notebooks/02_classical_ml.ipynb
```

### Этап 3 (КТ-3): Нейросетевое решение (`PyTorch` + `ONNX`)
```powershell
python -m src.dl.train_dl
jupyter nbconvert --to notebook --execute --inplace notebooks/03_deep_learning.ipynb
```

### Этап 4 (КТ-4): Промышленное оформление (`DVC` + `PySpark` + `MLflow` + `FastAPI` + `Airflow`)
1. Проверка DVC-версии данных:
   ```powershell
   dvc status
   python -m src.tracking.verify_dvc
   ```
2. Out-of-core генерация (~1.6 ГБ CSV) и обработка на PySpark (`spark.driver.memory=512m`):
   ```powershell
   python -m src.spark_jobs.generate_big_secom
   python -m src.spark_jobs.secom_spark_job
   jupyter nbconvert --to notebook --execute --inplace notebooks/04_pyspark_analysis.ipynb
   ```
3. Учёт экспериментов и Model Registry в MLflow:
   ```powershell
   python -m src.tracking.log_experiments
   mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
   ```
4. Сервис предсказаний FastAPI, тесты и бенчмарк:
   ```powershell
   uvicorn service.app:app --host 127.0.0.1 --port 8000
   pytest service/tests/test_api.py tests/test_dag_logic.py -v
   python -m service.benchmark_api
   ```
5. Оркестрация в Apache Airflow (через Docker):
   ```powershell
   docker compose up -d
   ```

## Итоговая документация и защита (Неделя 18)
1. Пересобрать единую пояснительную записку (`DOCX` и `Markdown`):
   ```powershell
   python -m src.reporting.build_explanatory_note
   ```
2. Пересобрать презентацию к защите (`12` слайдов, `16:9`):
   ```powershell
   python -m src.reporting.build_presentation
   ```
3. Открыть сценарий доклада и команды живой демонстрации: [docs/defense_script.md](docs/defense_script.md).
