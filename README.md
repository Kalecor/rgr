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
│   ├── raw/                 # Исходные файлы UCI SECOM (secom.data, secom_labels.data, secom.names)
│   └── processed/           # Стратифицированные train/test сплиты (Parquet) и split_metadata.json
├── notebooks/
│   └── 01_eda.ipynb         # Разведочный анализ, диагностика пропусков/выбросов, бенчмарк
├── src/
│   ├── config.py            # Пути, RANDOM_SEED=42, критерий успеха, единая палитра графиков
│   └── data/
│       ├── prepare.py       # Воспроизводимая загрузка, оптимизация float32, split 75/25
│       └── eda.py           # EDA, MCAR/MAR/MNAR, VIF, профилирование и бенчмарк параллельности
├── reports/
│   ├── figures/             # Итоговые графики PNG 300 DPI
│   └── stage1_metrics.json  # Реальные метрики и тайминги Этапа 1
├── docs/
│   └── stage1.md            # Раздел 1 пояснительной записки + шпаргалка к защите КТ-1
├── requirements.txt         # Зафиксированные версии пакетов .venv
└── README.md
```

## Быстрый старт (Этап 1 / КТ-1)

1. Создать и активировать виртуальное окружение (Windows PowerShell):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. Запустить воспроизводимую подготовку данных (загрузка, оптимизация типов, стратифицированный split `75/25` при `RANDOM_SEED=42`):
   ```powershell
   python -m src.data.prepare
   ```

3. Запустить полный EDA, профилирование и генерацию графиков `reports/figures/fig1_*.png`:
   ```powershell
   python -m src.data.eda
   ```

4. Выполнить Jupyter-ноутбук:
   ```powershell
   jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda.ipynb
   ```
