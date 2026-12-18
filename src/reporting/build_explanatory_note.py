"""Build unified explanatory note (DOCX + Markdown) combining Stages 1-4 and all 13 figures."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

from src.config import DOCS_DIR, FIGURES_DIR, REPORTS_DIR

FIGURE_CAPTIONS: dict[str, str] = {
    "fig1_1_target_and_features.png": "Рисунок 1.1 — Распределение целевой переменной и топ-4 информативных признаков (UCI SECOM)",
    "fig1_2_data_pipeline.png": "Рисунок 1.2 — Схема воспроизводимого конвейера подготовки данных UCI SECOM",
    "fig1_3_missing_and_outliers.png": "Рисунок 1.3 — Анализ пропусков (механизм MAR/MNAR) и выбросов (IQR и IsolationForest)",
    "fig1_4_correlations_and_benchmark.png": "Рисунок 1.4 — Корреляции, мультиколлинеарность (VIF) и бенчмарк параллельной обработки",
    "fig2_1_model_comparison.png": "Рисунок 2.1 — Сравнение базовых и классических моделей на 5-fold кросс-валидации",
    "fig2_2_pr_curve_and_threshold.png": "Рисунок 2.2 — Precision-Recall кривые и выбор порога классификации на OOF",
    "fig2_3_cm_and_permutation_importance.png": "Рисунок 2.3 — Матрица ошибок на тестовой выборке и топ-15 признаков по permutation_importance",
    "fig3_1_learning_curves.png": "Рисунок 3.1 — Кривые обучения нейросетевой модели (EarlyStopping и ReduceLROnPlateau)",
    "fig3_2_classical_vs_dl_comparison.png": "Рисунок 3.2 — Сравнение классического (КТ-2) и нейросетевого (КТ-3) решений на тесте",
    "fig3_3_experiments_and_onnx_benchmark.png": "Рисунок 3.3 — Серия нейросетевых экспериментов и бенчмарк инференса PyTorch vs ONNX vs Sklearn",
    "fig4_1_production_architecture.png": "Рисунок 4.1 — Архитектура промышленного ML-конвейера (DVC → PySpark → MLflow → Airflow → FastAPI)",
    "fig4_2_pyspark_benchmark.png": "Рисунок 4.2 — Производительность и потребление памяти PySpark при обработке ~1.644 ГБ данных",
    "fig4_3_mlflow_and_api_benchmark.png": "Рисунок 4.3 — Журнал экспериментов MLflow и нагрузочный бенчмарк FastAPI",
}


def _set_cell_shading(cell: Any, fill_hex: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tc_pr.append(shd)


def _set_table_borders(table: Any) -> None:
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="999999"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="999999"/>'
        '<w:left w:val="single" w:sz="6" w:space="0" w:color="999999"/>'
        '<w:right w:val="single" w:sz="6" w:space="0" w:color="999999"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
        "</w:tblBorders>"
    )
    tbl_pr.append(borders)


def _add_page_number_footer(section: Any) -> None:
    section.different_first_page_header_footer = True
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    fld_begin = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instr = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fld_sep = parse_xml(r'<w:fldChar %s w:fldCharType="separate"/>' % nsdecls("w"))
    fld_end = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    run._r.append(fld_begin)
    run._r.append(instr)
    run._r.append(fld_sep)
    run._r.append(fld_end)
    run.font.name = "Times New Roman"
    run.font.size = Pt(12)


def _configure_styles(doc: Document) -> None:
    section = doc.sections[0]
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(1.5)
    _add_page_number_footer(section)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    normal.font.size = Pt(14)
    normal.font.color.rgb = RGBColor(0x11, 0x11, 0x11)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.first_line_indent = Cm(1.25)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for lvl, sz, before, after in [(1, 16, 12, 8), (2, 14, 10, 6), (3, 14, 8, 4)]:
        st = doc.styles[f"Heading {lvl}"]
        st.font.name = "Times New Roman"
        st.font.size = Pt(sz)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0x1B, 0x36, 0x5D) if lvl <= 2 else RGBColor(0x22, 0x22, 0x22)
        st.paragraph_format.space_before = Pt(before)
        st.paragraph_format.space_after = Pt(after)
        st.paragraph_format.first_line_indent = Cm(0.0)
        st.paragraph_format.keep_with_next = True


def _clean_inline_md(text: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\(file:///[^)]+\)", r"`\1`", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r"\1 (\2)", text)
    text = text.replace("→", "->")
    return text.strip()


def _add_rich_runs(paragraph: Any, text: str, base_size: int = 14) -> None:
    """Parse simple **bold**, *italic*, and `code` spans into Word runs."""
    tokens = re.split(r"(\*\*[^*]+\*\*|`[^`]+`|\*[^*]+\*)", text)
    for tok in tokens:
        if not tok:
            continue
        if tok.startswith("**") and tok.endswith("**"):
            r = paragraph.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("`") and tok.endswith("`"):
            r = paragraph.add_run(tok[1:-1])
            r.font.name = "Consolas"
            r.font.size = Pt(max(base_size - 2, 10))
        elif tok.startswith("*") and tok.endswith("*"):
            r = paragraph.add_run(tok[1:-1])
            r.italic = True
        else:
            r = paragraph.add_run(tok)
        if not (tok.startswith("`") and tok.endswith("`")):
            r.font.name = "Times New Roman"
            r.font.size = Pt(base_size)


def _add_table(doc: Document, rows: list[list[str]]) -> None:
    if not rows:
        return
    n_cols = len(rows[0])
    table = doc.add_table(rows=len(rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(table)

    for r_idx, row_vals in enumerate(rows):
        row = table.rows[r_idx]
        # Prevent row split across pages
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if r_idx == 0:
            tr_pr.append(OxmlElement("w:tblHeader"))

        for c_idx in range(n_cols):
            cell_text = row_vals[c_idx] if c_idx < len(row_vals) else ""
            cell = row.cells[c_idx]
            p = cell.paragraphs[0]
            p.paragraph_format.first_line_indent = Cm(0.0)
            p.paragraph_format.line_spacing = 1.15
            p.paragraph_format.space_before = Pt(2)
            p.paragraph_format.space_after = Pt(2)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT
            clean = _clean_inline_md(cell_text)
            if r_idx == 0:
                _set_cell_shading(cell, "1B365D")
                run = p.add_run(clean.replace("**", "").replace("`", ""))
                run.bold = True
                run.font.name = "Times New Roman"
                run.font.size = Pt(11)
                run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
            else:
                if r_idx % 2 == 0:
                    _set_cell_shading(cell, "F5F7FA")
                _add_rich_runs(p, clean, base_size=11)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.first_line_indent = Cm(0.0)
    spacer.paragraph_format.space_after = Pt(4)


def _add_figure(doc: Document, fig_filename: str, inserted_set: set[str]) -> None:
    fig_path = FIGURES_DIR / fig_filename
    if not fig_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.first_line_indent = Cm(0.0)
    p_img.paragraph_format.keep_with_next = True
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.add_run().add_picture(str(fig_path), width=Cm(16.0))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.first_line_indent = Cm(0.0)
    p_cap.paragraph_format.space_after = Pt(8)
    cap_text = FIGURE_CAPTIONS.get(fig_filename, f"Рисунок — {fig_filename}")
    r = p_cap.add_run(cap_text)
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(12)
    inserted_set.add(fig_filename)


def _add_title_page(doc: Document) -> None:
    def _centered(text: str, size: int = 14, bold: bool = False, after: int = 4) -> None:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.first_line_indent = Cm(0.0)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(after)
        r = p.add_run(text)
        r.bold = bold
        r.font.name = "Times New Roman"
        r.font.size = Pt(size)

    _centered("МИНИСТЕРСТВО НАУКИ И ВЫСШЕГО ОБРАЗОВАНИЯ РОССИЙСКОЙ ФЕДЕРАЦИИ", 12, True, 2)
    _centered("ФГБОУ ВО «ПОВОЛЖСКИЙ ГОСУДАРСТВЕННЫЙ ТЕХНОЛОГИЧЕСКИЙ УНИВЕРСИТЕТ»", 12, True, 2)
    _centered("Кафедра радиотехники и связи", 13, False, 48)

    _centered("ПОЯСНИТЕЛЬНАЯ ЗАПИСКА", 18, True, 6)
    _centered("к расчётно-графической работе", 15, True, 4)
    _centered("по дисциплине «Б.1.2.2 Основы программирования систем искусственного интеллекта на языке Python»", 14, False, 20)
    _centered("Тема (Вариант №1): «Прогноз дефектности продукции по технологическим параметрам (на примере набора данных UCI SECOM)»", 14, True, 56)

    info_lines = [
        "Направленность: Интеллектуальные информационные системы и технологии (2 курс, 3 семестр)",
        "Обучающийся: ____________________________ / [ФИО обучающегося]",
        "Группа: ______________________   Вариант №: 1",
        "Руководитель: ____________________________ / [ФИО руководителя]",
    ]
    for line in info_lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.first_line_indent = Cm(4.0)
        p.paragraph_format.line_spacing = 1.3
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(line)
        r.font.name = "Times New Roman"
        r.font.size = Pt(13)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(40)
    _centered("Йошкар-Ола — 2026", 14, False, 0)
    doc.add_page_break()


def _add_blank_and_toc(doc: Document) -> None:
    doc.add_heading("Бланк исходных данных и критерий успеха", level=1)
    _add_table(
        doc,
        [
            ["Параметр", "Значение"],
            ["Тема работы (Вариант №1)", "Прогноз дефектности продукции по технологическим параметрам (бинарная классификация)"],
            ["Набор данных", "UCI SECOM (secom.data, secom_labels.data, secom.names)"],
            ["Источник (лицензия)", "https://archive.ics.uci.edu/dataset/179/secom (CC BY 4.0)"],
            ["Объём (записей × признаков)", "1 567 × 590 числовых параметров сенсоров + timestamp"],
            ["Целевая переменная", "-1 (годен, 1 463 / 93.36%) → 0; 1 (брак, 104 / 6.64%) → 1; дисбаланс 14.07 : 1"],
            ["Основная метрика качества", "PR-AUC (average_precision, базовый уровень = 0.066)"],
            ["Дополнительные метрики", "ROC-AUC (база 0.50), Precision, Recall, F1 для класса 1 (брак)"],
            ["Критерий успеха (до обучения)", "PR-AUC >= 0.25 и Recall >= 0.65 при Precision >= 0.20"],
        ],
    )

    doc.add_heading("Содержание", level=1)
    toc_items = [
        "Введение",
        "Раздел 1. Подготовка данных и разведочный анализ (КТ-1)",
        "Раздел 2. Классическое решение на scikit-learn (КТ-2)",
        "Раздел 3. Нейросетевое решение на PyTorch и экспорт в ONNX (КТ-3)",
        "Раздел 4. Промышленное оформление решения (КТ-4)",
        "Заключение",
        "Список использованных источников",
        "Приложение А. Шпаргалка для устной защиты (КТ-1 — КТ-4)",
    ]
    for item in toc_items:
        p = doc.add_paragraph(item)
        p.paragraph_format.first_line_indent = Cm(0.0)
        p.paragraph_format.space_after = Pt(2)

    # Word auto-TOC field (updatable via F9 / Update Field in MS Word)
    p_toc = doc.add_paragraph()
    p_toc.paragraph_format.first_line_indent = Cm(0.0)
    r_note = p_toc.add_run("(Для автоматического проставления номеров страниц в MS Word: Ссылки → Обновить таблицу)")
    r_note.italic = True
    r_note.font.size = Pt(11)
    r_note.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
    doc.add_page_break()


def _add_introduction(doc: Document) -> str:
    intro_md = """# Введение

Современное полупроводниковое производство представляет собой многоэтапный высокотехнологичный процесс, в котором контроль качества готовых кремниевых пластин (wafer testing) сопровождается непрерывным сбором сотен показаний с технологических датчиков. Раннее выявление потенциально дефектных пластин позволяет не допускать передачи брака на последующие дорогостоящие операции и своевременно выявлять дрейф производственной линии.

**Цель работы** — разработать, исследовать и довести до уровня промышленного прототипа сквозную систему машинного обучения для бинарного прогноза дефектности продукции на наборе данных **UCI SECOM** с использованием полного стека технологий Python-разработки (Модули 1–4).

Для достижения поставленной цели решаются следующие задачи по четырём контрольным точкам:
1. **Этап 1 (КТ-1):** настройка воспроизводимого окружения, детальный разведочный анализ (баланс классов, пропуски MCAR/MAR/MNAR, выбросы, корреляции, VIF), построение leak-free конвейера подготовки данных с оптимизацией памяти (`float64 -> float32`) и бенчмарк параллельности (`Sequential` / `ThreadPoolExecutor` / `ProcessPoolExecutor`).
2. **Этап 2 (КТ-2):** построение базовых моделей, реализация кастомных трансформеров `scikit-learn` без утечки данных, сравнение 5 алгоритмов на 5-fold `StratifiedKFold`, абляция препроцессинга, подбор гиперпараметров на `GridSearchCV`, выбор порога классификации на OOF и оценка `permutation_importance` на тесте.
3. **Этап 3 (КТ-3):** разработка табличных нейросетей `TabularMLP` и `TabularResNet` на `PyTorch` с `BatchNorm1d`, `Dropout`, `AdamW`, `EarlyStopping`, `ReduceLROnPlateau` и кастомной `FocalLoss`, честное сравнение с классическим чемпионом на отложенном тесте, экспорт в `ONNX` и бенчмарк задержек.
4. **Этап 4 (КТ-4):** out-of-core обработка масштабированного объёма `1.644 ГБ` на `PySpark` (`spark.driver.memory=512m`), версионирование данных через `DVC`, учёт экспериментов и регистрация модели в `MLflow`, разработка REST-сервиса `FastAPI` с `Pydantic v2`, автотестами `pytest` и оркестрация конвейера в `Apache Airflow 2.10.5` (`Docker Compose`) с защитой продакшна через `Quality Gate`."""

    doc.add_heading("Введение", level=1)
    for block in intro_md.split("\n\n")[1:]:
        clean = block.strip()
        if clean.startswith("1. ") or clean.startswith("2. "):
            for line in clean.splitlines():
                p = doc.add_paragraph(style="List Number")
                p.paragraph_format.first_line_indent = Cm(0.0)
                _add_rich_runs(p, re.sub(r"^\d+\.\s+", "", line))
        else:
            p = doc.add_paragraph()
            _add_rich_runs(p, clean)
    doc.add_page_break()
    return intro_md


def _append_markdown_stage(
    doc: Document,
    md_text: str,
    inserted_figures: set[str],
    cheatsheet_collector: list[str],
) -> str:
    """Parse stage markdown into Word headings, paragraphs, tables, and embedded figures."""
    lines = md_text.splitlines()
    # Extract cheatsheet section (e.g. "## 1.8. Краткая шпаргалка...") to Appendix A
    main_lines: list[str] = []
    cheat_lines: list[str] = []
    in_cheat = False
    for line in lines:
        if re.match(r"^##\s+\d+\.\d+\.\s+Краткая шпаргалка", line):
            in_cheat = True
        if in_cheat:
            cheat_lines.append(line)
        else:
            main_lines.append(line)
    if cheat_lines:
        cheatsheet_collector.append("\n".join(cheat_lines))

    i = 0
    n = len(main_lines)
    while i < n:
        raw = main_lines[i]
        s = raw.strip()
        if not s or s == "---":
            i += 1
            continue

        # Check figure reference line -> embed PNG figure directly
        fig_match = re.search(r"(fig\d+_\d+_[a-zA-Z0-9_]+\.png)", s)
        if s.startswith("Файл:") and fig_match:
            _add_figure(doc, fig_match.group(1), inserted_figures)
            i += 1
            continue

        # Headings
        if s.startswith("# "):
            doc.add_heading(_clean_inline_md(s[2:]), level=1)
            i += 1
            continue
        if s.startswith("## "):
            doc.add_heading(_clean_inline_md(s[3:]), level=2)
            i += 1
            continue
        if s.startswith("### "):
            doc.add_heading(_clean_inline_md(s[4:]), level=3)
            i += 1
            continue

        # Markdown table
        if s.startswith("|") and i + 1 < n and main_lines[i + 1].strip().startswith("|---"):
            tbl_rows: list[list[str]] = []
            while i < n and main_lines[i].strip().startswith("|"):
                row_s = main_lines[i].strip()
                if not re.match(r"^\|[\s\-:|]+\|$", row_s):
                    cells = [c.strip() for c in row_s.strip("|").split("|")]
                    tbl_rows.append(cells)
                i += 1
            _add_table(doc, tbl_rows)
            continue

        # Blockquote
        if s.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.8)
            p.paragraph_format.first_line_indent = Cm(0.0)
            _add_rich_runs(p, _clean_inline_md(s[2:]))
            i += 1
            continue

        # Bullet or numbered list
        if re.match(r"^[-*]\s+", s):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.first_line_indent = Cm(0.0)
            _add_rich_runs(p, _clean_inline_md(re.sub(r"^[-*]\s+", "", s)))
            i += 1
            continue
        if re.match(r"^\d+\.\s+", s):
            p = doc.add_paragraph(style="List Number")
            p.paragraph_format.first_line_indent = Cm(0.0)
            _add_rich_runs(p, _clean_inline_md(re.sub(r"^\d+\.\s+", "", s)))
            i += 1
            continue

        # Regular paragraph (merge consecutive plain lines)
        para_parts = [s]
        i += 1
        while i < n:
            nxt = main_lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("|")
                or nxt.startswith(">")
                or nxt.startswith("Файл:")
                or re.match(r"^([-*]|\d+\.)\s+", nxt)
            ):
                break
            para_parts.append(nxt)
            i += 1
        p = doc.add_paragraph()
        _add_rich_runs(p, _clean_inline_md(" ".join(para_parts)))

    doc.add_page_break()
    return "\n".join(main_lines)


def _add_conclusion_and_sources(doc: Document, s2: dict[str, Any], s3: dict[str, Any]) -> str:
    champ2 = s2["champion_summary"]
    t2 = champ2["test_metrics"]
    t2_c = t2["at_chosen_threshold"]
    dl_m = s3["dl_metadata"]
    t3 = dl_m["test_metrics"]
    t3_c = t3["at_chosen_threshold"]

    doc.add_heading("Заключение", level=1)
    p1 = doc.add_paragraph()
    _add_rich_runs(
        p1,
        "В ходе выполнения сквозной расчётно-графической работы по теме Варианта №1 "
        "«Прогноз дефектности продукции по технологическим параметрам» на наборе данных UCI SECOM "
        "пройдены все четыре контрольные точки от первичного аудита данных до контейнеризованной "
        "MLOps-оркестрации в Apache Airflow и REST-сервиса FastAPI.",
    )

    _add_table(
        doc,
        [
            ["Этап (КТ)", "Основной итог", "Ключевые численные показатели"],
            [
                "КТ-1. Подготовка данных",
                "Аудит, оптимизация памяти, воспроизводимый split без утечки",
                "1 567 × 590 (104 брака, 14.07:1); RAM -49.94%; 116 констант; пропуски MAR/MNAR (7 824 пары r>0.99)",
            ],
            [
                "КТ-2. Классический ML",
                f"Чемпион: {champ2['champion_model']}",
                f"CV PR-AUC = 0.2308; Test PR-AUC = {t2['pr_auc']}, ROC-AUC = {t2['roc_auc']}, P = {t2_c['precision']}, R = {t2_c['recall']} (16/26 браков @ t={champ2['chosen_threshold']})",
            ],
            [
                "КТ-3. Нейросети + ONNX",
                f"Лидер CV: {dl_m['best_experiment']}, экспорт в ONNX",
                f"CV PR-AUC = 0.2536; Test PR-AUC = {t3['pr_auc']}, ROC-AUC = {t3['roc_auc']}; ONNX allclose (max diff = 4.17e-07), forward 0.024 мс",
            ],
            [
                "КТ-4. Промышленный контур",
                "DVC + PySpark + MLflow + FastAPI + Airflow (Docker)",
                "PySpark 1.644 ГБ при 512m (пик RSS 338.7 МБ); 6 запусков MLflow (Staging v1); FastAPI p95=42.4 мс; 11/11 pytest; Airflow DAG success",
            ],
        ],
    )

    p2 = doc.add_paragraph()
    _add_rich_runs(
        p2,
        "**Оценка достижения зафиксированного критерия успеха:** целевой порог точности "
        "`Precision >= 0.20` выполнен (`0.2025`), а значения `PR-AUC = 0.2257` (в `3.42` раза выше базового уровня `0.066`) "
        "и `Recall = 0.6154` (`16` из `26` бракованных пластин) остановились вплотную к целевым границам `0.25` и `0.65` "
        "(не хватило перехвата 1 пластины). Согласно методическим требованиям, этот результат зафиксирован честно, без подгонки "
        "порога на тестовой выборке, и объяснён малым размером положительного класса (`78` браков в обучении), высокой размерностью "
        "и временным дрейфом технологического процесса.",
    )

    p3 = doc.add_paragraph()
    _add_rich_runs(
        p3,
        "**Применимость и дальнейшее развитие:** текущее решение готово к использованию в роли системы поддержки решений "
        "инженера-технолога (снижает объём сплошной ручной инспекции до `20.15%` потока при перехвате `61.5%` брака). "
        "Дальнейшее повышение качества возможно за счёт включения временной сегментации партий, дообучения на расширенной выборке "
        "дефектных пластин и горизонтального масштабирования FastAPI-воркеров с переключением на ONNX-рантайм при росте нагрузки.",
    )

    doc.add_heading("Список использованных источников", level=1)
    sources = [
        "McCann M., Johnston A. SECOM Data Set // UCI Machine Learning Repository, 2008. License: CC BY 4.0. URL: https://archive.ics.uci.edu/dataset/179/secom.",
        "Grinsztajn L., Oyallon E., Varoquaux G. Why do tree-based models still outperform deep learning on typical tabular data? // Advances in Neural Information Processing Systems (NeurIPS), 2022.",
        "Lin T.-Y. et al. Focal Loss for Dense Object Detection // Proceedings of the IEEE International Conference on Computer Vision (ICCV), 2017.",
        "Pedregosa F. et al. Scikit-learn: Machine Learning in Python // Journal of Machine Learning Research, 2011, vol. 12, pp. 2825–2830.",
        "Paszke A. et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library // NeurIPS, 2019.",
        "ONNX & ONNX Runtime Documentation. URL: https://onnxruntime.ai/docs/.",
        "Apache Spark & PySpark MLlib Documentation (v3.5). URL: https://spark.apache.org/docs/3.5.0/.",
        "MLflow & DVC Official Documentation. URL: https://mlflow.org/docs/latest/ ; https://dvc.org/doc.",
        "FastAPI & Pydantic v2 Documentation. URL: https://fastapi.tiangolo.com/.",
        "Apache Airflow Documentation (v2.10.5). URL: https://airflow.apache.org/docs/apache-airflow/2.10.5/.",
    ]
    for src in sources:
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.first_line_indent = Cm(0.0)
        _add_rich_runs(p, src)

    return "## Заключение\nИтоговая таблица и список источников сформированы в DOCX.\n"


def build_explanatory_note() -> dict[str, Any]:
    """Assemble all stage reports and 13 figures into DOCX and unified Markdown."""
    s2 = json.loads((REPORTS_DIR / "stage2_metrics.json").read_text(encoding="utf-8"))
    s3 = json.loads((REPORTS_DIR / "stage3_metrics.json").read_text(encoding="utf-8"))

    doc = Document()
    _configure_styles(doc)
    _add_title_page(doc)
    _add_blank_and_toc(doc)
    intro_md = _add_introduction(doc)

    inserted_figures: set[str] = set()
    cheatsheets: list[str] = []
    md_sections: list[str] = [intro_md]

    for stage_file in ["stage1.md", "stage2.md", "stage3.md", "stage4.md"]:
        txt = (DOCS_DIR / stage_file).read_text(encoding="utf-8")
        md_sections.append(_append_markdown_stage(doc, txt, inserted_figures, cheatsheets))

    concl_md = _add_conclusion_and_sources(doc, s2, s3)
    md_sections.append(concl_md)

    # Appendix A: unified oral defense cheatsheet
    doc.add_page_break()
    doc.add_heading("Приложение А. Шпаргалка для устной защиты (КТ-1 — КТ-4)", level=1)
    dummy_set: set[str] = set()
    for ch in cheatsheets:
        # Promote subheading inside Appendix A cleanly
        ch_clean = re.sub(r"^##\s+\d+\.\d+\.\s+Краткая шпаргалка для устной защиты\s*", "## Вопросы защиты ", ch)
        _append_markdown_stage(doc, ch_clean, dummy_set, [])

    out_docx = REPORTS_DIR / "explanatory_note_secom_rgr.docx"
    doc.save(str(out_docx))

    full_md = "\n\n---\n\n".join(md_sections + cheatsheets)
    out_md = DOCS_DIR / "full_report.md"
    out_md.write_text(full_md, encoding="utf-8")

    summary = {
        "docx_path": str(out_docx),
        "docx_bytes": int(out_docx.stat().st_size),
        "full_md_path": str(out_md),
        "paragraphs_count": len(doc.paragraphs),
        "tables_count": len(doc.tables),
        "embedded_figures_count": len(inserted_figures),
        "embedded_figures": sorted(inserted_figures),
    }
    print("=== Explanatory Note Build Complete ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


if __name__ == "__main__":
    build_explanatory_note()
