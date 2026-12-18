"""Build a 12-slide defense presentation (PPTX, 16:9) with speaker notes and real figures."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

from src.config import FIGURES_DIR, REPORTS_DIR

C_PRIMARY = RGBColor(0x1B, 0x36, 0x5D)
C_SECONDARY = RGBColor(0x2A, 0x9D, 0x8F)
C_ACCENT = RGBColor(0xE6, 0x39, 0x46)
C_WARNING = RGBColor(0xF4, 0xA2, 0x61)
C_DARK = RGBColor(0x22, 0x22, 0x22)
C_MUTED = RGBColor(0x55, 0x5F, 0x6D)
C_LIGHT = RGBColor(0xF4, 0xF7, 0xFA)
C_WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def _add_header_bar(slide: Any, title_text: str, subtitle_text: str, slide_num: int) -> None:
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.0), Inches(0.0), Inches(13.333), Inches(1.05)
    )
    bar.fill.solid()
    bar.fill.fore_color.rgb = C_PRIMARY
    bar.line.fill.background()

    accent_line = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.0), Inches(1.05), Inches(13.333), Inches(0.05)
    )
    accent_line.fill.solid()
    accent_line.fill.fore_color.rgb = C_SECONDARY
    accent_line.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.12), Inches(11.6), Inches(0.85))
    tf = tb.text_frame
    tf.word_wrap = True
    p1 = tf.paragraphs[0]
    r1 = p1.add_run()
    r1.text = title_text
    r1.font.name = "Calibri"
    r1.font.size = Pt(24)
    r1.font.bold = True
    r1.font.color.rgb = C_WHITE

    p2 = tf.add_paragraph()
    r2 = p2.add_run()
    r2.text = subtitle_text
    r2.font.name = "Calibri"
    r2.font.size = Pt(13)
    r2.font.color.rgb = RGBColor(0xD0, 0xDF, 0xEE)

    # Slide number pill on bottom-right
    num_tb = slide.shapes.add_textbox(Inches(12.2), Inches(7.08), Inches(0.9), Inches(0.32))
    p_n = num_tb.text_frame.paragraphs[0]
    p_n.alignment = PP_ALIGN.RIGHT
    rn = p_n.add_run()
    rn.text = f"{slide_num} / 12"
    rn.font.name = "Calibri"
    rn.font.size = Pt(11)
    rn.font.color.rgb = C_MUTED


def _add_bullets_box(
    slide: Any,
    left: float,
    top: float,
    width: float,
    height: float,
    items: list[tuple[str, str]],
    bg_color: RGBColor = C_LIGHT,
    font_size: int = 14,
) -> None:
    card = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top), Inches(width), Inches(height)
    )
    card.fill.solid()
    card.fill.fore_color.rgb = bg_color
    card.line.color.rgb = RGBColor(0xD5, 0xDC, 0xE5)
    card.line.width = Pt(1)

    tb = slide.shapes.add_textbox(
        Inches(left + 0.18), Inches(top + 0.15), Inches(width - 0.36), Inches(height - 0.30)
    )
    tf = tb.text_frame
    tf.word_wrap = True
    for idx, (lead, body) in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.space_after = Pt(8)
        r_lead = p.add_run()
        r_lead.text = f"• {lead}: " if lead else "• "
        r_lead.font.name = "Calibri"
        r_lead.font.size = Pt(font_size)
        r_lead.font.bold = True
        r_lead.font.color.rgb = C_PRIMARY

        r_body = p.add_run()
        r_body.text = body
        r_body.font.name = "Calibri"
        r_body.font.size = Pt(font_size)
        r_body.font.color.rgb = C_DARK


def _add_figure_slide(
    prs: Presentation,
    slide_num: int,
    title: str,
    subtitle: str,
    fig_name: str,
    bullets: list[tuple[str, str]],
    notes: str,
    fig_on_right: bool = True,
) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    _add_header_bar(slide, title, subtitle, slide_num)

    fig_path = FIGURES_DIR / fig_name
    if fig_on_right:
        _add_bullets_box(slide, 0.45, 1.35, 4.35, 5.55, bullets, font_size=13)
        slide.shapes.add_picture(str(fig_path), Inches(5.0), Inches(1.42), width=Inches(7.9))
    else:
        slide.shapes.add_picture(str(fig_path), Inches(0.45), Inches(1.42), width=Inches(7.9))
        _add_bullets_box(slide, 8.55, 1.35, 4.35, 5.55, bullets, font_size=13)

    slide.notes_slide.notes_text_frame.text = notes


def build_presentation() -> dict[str, Any]:
    """Generate a 12-slide defense presentation PPTX using real project metrics and figures."""
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # Slide 1: Title
    s1 = prs.slides.add_slide(blank)
    bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
    bg.fill.solid()
    bg.fill.fore_color.rgb = C_PRIMARY
    bg.line.fill.background()

    stripe = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(5.55), Inches(13.333), Inches(0.10))
    stripe.fill.solid()
    stripe.fill.fore_color.rgb = C_SECONDARY
    stripe.line.fill.background()

    tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.1), Inches(11.5), Inches(4.2))
    tf = tb.text_frame
    tf.word_wrap = True
    p_top = tf.paragraphs[0]
    r_top = p_top.add_run()
    r_top.text = "ПГТУ • Кафедра радиотехники и связи • Дисциплина Б.1.2.2"
    r_top.font.size = Pt(16)
    r_top.font.color.rgb = RGBColor(0x9C, 0xC5, 0xE6)

    p_title = tf.add_paragraph()
    p_title.space_before = Pt(24)
    r_title = p_title.add_run()
    r_title.text = "Прогноз дефектности продукции\nпо технологическим параметрам (UCI SECOM)"
    r_title.font.size = Pt(36)
    r_title.font.bold = True
    r_title.font.color.rgb = C_WHITE

    p_sub = tf.add_paragraph()
    p_sub.space_before = Pt(20)
    r_sub = p_sub.add_run()
    r_sub.text = "Сквозная расчётно-графическая работа (Вариант №1): от разведочного анализа и классического ML до PyTorch/ONNX, PySpark, MLflow, FastAPI и Airflow"
    r_sub.font.size = Pt(18)
    r_sub.font.color.rgb = RGBColor(0xE0, 0xEB, 0xF5)

    tb_meta = s1.shapes.add_textbox(Inches(0.9), Inches(5.9), Inches(11.5), Inches(1.1))
    p_m = tb_meta.text_frame.paragraphs[0]
    rm = p_m.add_run()
    rm.text = "Обучающийся: [ФИО обучающегося]   |   Группа: [Группа]   |   Руководитель: [ФИО руководителя]   |   2026 г."
    rm.font.size = Pt(15)
    rm.font.color.rgb = C_WHITE
    s1.notes_slide.notes_text_frame.text = (
        "Приветствие комиссии. Тема работы — бинарная классификация дефектности полупроводниковых пластин UCI SECOM."
    )

    # Slide 2: Problem & Success Criterion
    s2 = prs.slides.add_slide(blank)
    _add_header_bar(
        s2,
        "Постановка задачи и критерий успеха (до обучения)",
        "Предметная цена ошибки, ограничения оператора и отказ от Accuracy",
        2,
    )
    _add_bullets_box(
        s2,
        0.5,
        1.4,
        6.0,
        5.4,
        [
            ("Данные UCI SECOM", "1 567 пластин × 590 показаний датчиков + timestamp; 104 брака (6.64%), дисбаланс 14.07 : 1."),
            ("Почему не Accuracy", "Тривиальный прогноз «всегда годен» даёт 93.36% точности при 0% выявленного брака."),
            ("Цена ошибки", "Пропуск брака (FN) уводит дефектную пластину на дорогой цикл; ложная тревога (FP) стоит лишь 20 минут осмотра."),
            ("Ограничение оператора", "Не менее 1 из 5 проверок должна подтверждать брак (Precision ≥ 0.20), иначе тревоги перестанут читать."),
        ],
        font_size=14,
    )
    _add_bullets_box(
        s2,
        6.8,
        1.4,
        6.0,
        5.4,
        [
            ("Основная метрика", "PR-AUC (average_precision): базовый уровень = 0.066."),
            ("Целевой критерий PR-AUC", "PR-AUC ≥ 0.25 (рост минимум в 3.8× от базы)."),
            ("Операционный критерий", "Recall ≥ 0.65 при Precision ≥ 0.20."),
            ("Дополнительные метрики", "ROC-AUC (база 0.50), F1-мера, матрица ошибок (TP/FP/FN/TN)."),
            ("Принцип честности", "Критерий зафиксирован до обучения; при недостижении — разбор причин без подгонки."),
        ],
        bg_color=RGBColor(0xFF, 0xF8, 0xF0),
        font_size=14,
    )
    s2.notes_slide.notes_text_frame.text = (
        "Объяснить, почему для дисбаланса 14:1 выбрана метрика PR-AUC (база 0.066) и откуда взяты пороги Recall>=0.65 и Precision>=0.20."
    )

    # Slide 3: Stage 1 EDA
    _add_figure_slide(
        prs,
        3,
        "КТ-1: Разведочный анализ данных (EDA)",
        "Дисбаланс классов, временной дрейф, пропуски MAR/MNAR и перекрытие признаков",
        "fig1_1_target_and_features.png",
        [
            ("Дисбаланс 14.07 : 1", "1 463 годных против 104 бракованных; 0 полных дубликатов."),
            ("Дрейф во времени", "Доля брака падает с 22.22% (июль 2008) до 2.88% (сентябрь)."),
            ("Пропуски 4.54% (MAR/MNAR)", "100% строк имеют от 4 до 152 NaN (dropna уничтожает данные); 7 824 пары сенсоров имеют синхронные пропуски (|r| > 0.99)."),
            ("Сигнал и мультиколлинеарность", "116 констант, 153 пары |r| > 0.99, VIF до 57.2; лучший одиночный ROC-AUC = 0.678 (f_103)."),
        ],
        "Описать нестационарность по месяцам, доказательство механизма MAR/MNAR и сильное перекрытие распределений классов.",
        fig_on_right=True,
    )

    # Slide 4: Stage 1 Pipeline & Parallelism
    _add_figure_slide(
        prs,
        4,
        "КТ-1: Воспроизводимый конвейер и производительность",
        "Запрет утечки данных, сжатие float32 и влияние GIL на параллельность",
        "fig1_2_data_pipeline.png",
        [
            ("Запрет Data Leakage", "Стратифицированный split 75/25 (1 175 train / 392 test, SEED=42) выполнен ДО расчёта любых статистик."),
            ("Оптимизация RAM", "float64 → float32 уменьшил память на 49.94% (7.08 → 3.55 МБ) при ошибке ≤ 5.94e-08."),
            ("Узкое место", "Запись сжатого Parquet + SHA-256 занимает 40.68% времени (0.131 с из 0.322 с)."),
            ("Бенчмарк параллельности", "Seq (1.18 с) быстрее ThreadPool (1.84 с, GIL) и ProcessPool (3.53 с, Windows spawn + IPC)."),
        ],
        "Подчеркнуть строгий барьер утечки данных и объяснить почему ProcessPool на малом датасете в Windows проигрывает из-за spawn.",
        fig_on_right=True,
    )

    # Slide 5: Stage 2 Comparison
    _add_figure_slide(
        prs,
        5,
        "КТ-2: Классические модели scikit-learn (5-fold CV)",
        "Сравнение baseline и 5 алгоритмов в leak-free Pipeline + GridSearchCV",
        "fig2_1_model_comparison.png",
        [
            ("Custom Pipeline", "SecomSensorCleaner + SecomRowAggregator (агрегаты и 4 MAR-флага) + SimpleImputer(median) + StandardScaler."),
            ("Базовая граница", "Dummy most_frequent PR-AUC = 0.0664; простая LogReg = 0.1708."),
            ("Сравнение 5 моделей", "Лидирует RandomForestClassifier (CV PR-AUC = 0.182 ± 0.072, ROC-AUC = 0.689 ± 0.066)."),
            ("GridSearchCV (train)", "После тюнинга (96 кан.) RandomForest достиг CV PR-AUC = 0.2308 (против 0.2199 у ElasticNet LogReg)."),
        ],
        "Указать, что все статистики и GridSearchCV считались внутри 5-fold CV строго на train без касания test.",
        fig_on_right=True,
    )

    # Slide 6: Stage 2 Threshold & Test
    _add_figure_slide(
        prs,
        6,
        "КТ-2: Подбор порога на OOF и итоги на отложенном тесте",
        "Почему порог 0.50 проваливается и что даёт оптимизация под цену ошибки",
        "fig2_2_pr_curve_and_threshold.png",
        [
            ("Провал порога 0.50", "При пороге 0.50 RandomForest пропускает 100% брака (Recall = 0.00), т. к. вероятности сжаты ниже 0.35."),
            ("Выбор порога на OOF", "t = 0.123 выбран по максимуму OOF F1, удерживая долю инспекций ~18–20%."),
            ("Итог на тесте (N=392, 26 браков)", "PR-AUC = 0.2257 (3.42× к базе), ROC-AUC = 0.8063, Precision = 0.2025 (✓), Recall = 0.6154 (16/26)."),
            ("Честная оценка", "До цели PR-AUC ≥ 0.25 и Recall ≥ 0.65 не хватило 0.024 и 1 пластины; критерий не подгонялся."),
        ],
        "Показать на графике разницу между красной точкой (t=0.123) и оранжевым квадратом (t=0.50).",
        fig_on_right=True,
    )

    # Slide 7: Stage 3 PyTorch & Learning Curves
    _add_figure_slide(
        prs,
        7,
        "КТ-3: Нейросетевое решение на PyTorch",
        "TabularMLP, TabularResNet, FocalLoss vs BCE(pos_weight) и контроль переобучения",
        "fig3_1_learning_curves.png",
        [
            ("Архитектуры", "TabularMLP и TabularResNet (Linear → BatchNorm1d → ReLU → Dropout, skip-connections) с AdamW, grad clipping, EarlyStopping."),
            ("FocalLoss vs BCE", "На 5-fold CV BCE(pos_weight) опередила FocalLoss: TabularResNet достиг CV PR-AUC = 0.2536 ± 0.0617."),
            ("Диагноз по кривым", "На 85/15-сплите (998 train) сеть со 118 913 параметрами быстро переобучается: Val Loss растёт с 3-й эпохи, EarlyStopping фиксирует 8-ю эпоху."),
        ],
        "Объяснить поведение Train/Val Loss и показать срабатывание ReduceLROnPlateau и EarlyStopping.",
        fig_on_right=True,
    )

    # Slide 8: Stage 3 Classical vs DL + ONNX
    _add_figure_slide(
        prs,
        8,
        "КТ-3: Классика vs Нейросеть и экспорт в ONNX",
        "Почему RandomForest победил на тесте, но ONNX ускорил инференс в 7.2×",
        "fig3_2_classical_vs_dl_comparison.png",
        [
            ("Отрицательный результат DL на test", "TabularResNet на тесте: PR-AUC = 0.1439, ROC-AUC = 0.6242 против 0.2257 и 0.8063 у RandomForest."),
            ("Причина", "Древесный ансамбль устойчив к шуму/выбросам при N ≈ 1 000 и p = 403, а нейросеть переобучается."),
            ("Экспорт ONNX (opset 17)", "dynamic_axes по batch_size; np.allclose == True (max diff = 4.17e-07)."),
            ("Скорость и размер", "ONNX forward = 0.024 мс (7.2× быстрее PyTorch), e2e = 3.22 мс (10× быстрее Sklearn), размер 544 КБ."),
        ],
        "Подчеркнуть научную ценность честного отрицательного результата и практическую пользу ONNX для latency.",
        fig_on_right=True,
    )

    # Slide 9: Stage 4 PySpark Out-of-Core
    _add_figure_slide(
        prs,
        9,
        "КТ-4: Out-of-Core обработка 1.644 ГБ на PySpark",
        "Превышение памяти драйвера (driver=512m), Parquet и MLlib Pipeline",
        "fig4_2_pyspark_benchmark.png",
        [
            ("Синтетический тест-объём", "Потоково сгенерирован CSV 1.644 ГБ (470 100 строк × 590) с сохранением статистик SECOM."),
            ("Режим Out-of-Core", "При жёстком лимите spark.driver.memory=512m пиковый RSS составил 338.7 МБ."),
            ("Parquet и кэш", "Партиционированный Parquet сжал данные в 17.33× (до 97.1 МБ); оптимум repartition(8) = 0.471 с; .cache() ускорил повторный проход в 1.51×."),
            ("PySpark MLlib", "Конвейер Imputer → VectorAssembler → StandardScaler → LogReg: PR-AUC = 0.2459, ROC-AUC = 0.7890."),
        ],
        "Обязательно проговорить, что масштабирование синтетическое исключительно для проверки out-of-core PySpark.",
        fig_on_right=True,
    )

    # Slide 10: Stage 4 Architecture
    _add_figure_slide(
        prs,
        10,
        "КТ-4: Промышленная архитектура MLOps",
        "Связка DVC → PySpark → MLflow + Registry → Apache Airflow (Docker) → FastAPI",
        "fig4_1_production_architecture.png",
        [
            ("DVC", "data/raw выведен из Git под контроль data/raw.dvc (md5 e2bb2a56...); dvc status чист."),
            ("Apache Airflow 2.10.5", "Развёрнут в Docker Compose (Postgres + Webserver + Scheduler); DAG с BranchPythonOperator, XCom и retries=2 успешно выполнен (state=success)."),
            ("Quality Gate", "Автотест доказал: при PR-AUC < 0.20 prod-модель не перезаписывается (SHA-256 неизменен)."),
        ],
        "Показать взаимодействие 5 компонентов и роль Quality Gate в Airflow DAG.",
        fig_on_right=False,
    )

    # Slide 11: Stage 4 MLflow & FastAPI Benchmark
    _add_figure_slide(
        prs,
        11,
        "КТ-4: MLflow Registry и сервис FastAPI",
        "6 залогированных запусков (Staging v1), Pydantic v2 валидация и бенчмарк нагрузки",
        "fig4_3_mlflow_and_api_benchmark.png",
        [
            ("MLflow Tracking & Registry", "6 запусков с тегами git_commit и data_version; чемпион зарегистрирован как secom_defect_classifier v1 [Staging]."),
            ("FastAPI сервис (7 эндпоинтов)", "lifespan, Pydantic v2 (590 признаков, запрет Inf → 422), BackgroundTasks аудит, /admin/update-model с бэкапом и откатом."),
            ("Тесты и нагрузка", "11/11 pytest пройдены; при 1 потоке p95 = 42.4 мс (29.0 RPS); при 8 потоках очередь RLock/GIL повышает p95 до 193.5 мс."),
        ],
        "Объяснить, почему в одном воркере uvicorn растёт задержка при параллельных запросах и как это решается (workers / ONNX).",
        fig_on_right=True,
    )

    # Slide 12: Summary & Demo
    s12 = prs.slides.add_slide(blank)
    _add_header_bar(
        s12,
        "Итоги работы, ограничения и живая демонстрация",
        "Сводка по всем 4 контрольным точкам и план демонстрации сервиса",
        12,
    )
    _add_bullets_box(
        s12,
        0.5,
        1.4,
        6.1,
        5.4,
        [
            ("Результат классификации", "Лучшая модель RandomForest (КТ-2): Test PR-AUC = 0.2257 (3.42× к базе 0.066), ROC-AUC = 0.8063, Precision = 0.2025 (✓), Recall = 0.6154 (16/26 браков)."),
            ("Честный научный вывод", "Нейросеть (PR-AUC 0.1439) уступила деревьям на малых табличных данных, но ONNX ускорил forward до 0.024 мс."),
            ("Ограничения", "Малое число браков (104), временной дрейф линии и однопроцессный режим локального API."),
        ],
        font_size=14,
    )
    _add_bullets_box(
        s12,
        6.85,
        1.4,
        6.0,
        5.4,
        [
            ("1. FastAPI Swagger + /predict", "uvicorn service.app:app --port 8000 → реальный прогноз по пластине + проверка HTTP 422 на Inf."),
            ("2. Горячее обновление", "POST /admin/update-model → переключение Sklearn ↔ ONNX с созданием бэкапа."),
            ("3. Apache Airflow UI", "http://localhost:8080 (admin/admin) → граф secom_ml_pipeline со статусом success."),
            ("4. MLflow UI & DVC", "mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000 + dvc status."),
        ],
        bg_color=RGBColor(0xF0, 0xF9, 0xF7),
        font_size=14,
    )
    s12.notes_slide.notes_text_frame.text = (
        "Подвести сквозной итог и перейти к живой демонстрации работающего сервиса FastAPI и Airflow UI."
    )

    out_pptx = REPORTS_DIR / "presentation_secom_rgr.pptx"
    prs.save(str(out_pptx))
    summary = {
        "pptx_path": str(out_pptx),
        "pptx_bytes": int(out_pptx.stat().st_size),
        "slides_count": len(prs.slides),
    }
    print("=== Presentation Build Complete ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    build_presentation()
