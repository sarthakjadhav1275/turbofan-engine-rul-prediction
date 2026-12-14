"""Generate Project6_Report.docx and Weekly_Report_Week02.docx with embedded figures."""

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

PROJECT_DIR = Path(__file__).resolve().parent
FIGURES_DIR = PROJECT_DIR / "outputs" / "figures"
METRICS_PATH = PROJECT_DIR / "outputs" / "metrics.json"


def _add_heading(doc: Document, text: str, size: float = 13.0) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(size)
    r.font.color.rgb = RGBColor(0x1F, 0x3A, 0x5F)


def _add_subheading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    r.bold = True
    r.font.size = Pt(11)


def _add_bullet(doc: Document, text: str, bold_prefix: str = "") -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    if bold_prefix:
        rb = p.add_run(bold_prefix)
        rb.bold = True
        rb.font.size = Pt(10.5)
    r = p.add_run(text)
    r.font.size = Pt(10.5)


def _add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.style = "Table Grid"
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(headers):
        cell = tbl.rows[0].cells[j]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        r.bold = True
        r.font.size = Pt(9.5)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = tbl.rows[i].cells[j]
            cell.text = ""
            r = cell.paragraphs[0].add_run(val)
            r.font.size = Pt(9.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def _add_figure(doc: Document, filename: str, caption: str, width_in: float = 5.8) -> None:
    img_path = FIGURES_DIR / filename
    if not img_path.exists():
        raise FileNotFoundError(f"Missing figure: {img_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.add_run().add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.size = Pt(9.5)
    rc.font.color.rgb = RGBColor(0x4A, 0x55, 0x68)


FIGURES = [
    ("01_lifetime_distributions.png", "Figure 1: Run-to-Failure Engine Lifetime Distributions across FD001-FD004."),
    ("02_fd001_sensor_degradation.png", "Figure 2: FD001 Sample Engine Sensor Degradation Trajectories (s2, s7, s11, s12)."),
    ("03_fd001_sensor_rul_correlations.png", "Figure 3: FD001 Active Sensor Pearson Correlations with Capped RUL."),
    ("04_fd002_operating_regimes.png", "Figure 4: FD002 Operating Regimes Clustered via KMeans (k=6) on op1 vs. op2."),
    ("05_test_rmse_comparison.png", "Figure 5: Official Test RUL RMSE Comparison across FD001-FD004."),
    ("06_fd001_actual_vs_pred_rul.png", "Figure 6: FD001 Official Test RUL — Actual vs. Predicted."),
    ("07_fd004_actual_vs_pred_rul.png", "Figure 7: FD004 Official Test RUL — Actual vs. Predicted."),
    ("08_rul_prediction_error_dist.png", "Figure 8: Test RUL Prediction Error Distributions (Pred - Actual) across FD001-FD004."),
]


def build_project_report_docx(metrics: dict) -> Path:
    """Build Project6_Report.docx with all UCT sections, tables, and embedded figures."""
    doc = Document()
    for s in doc.sections:
        s.top_margin = Inches(0.8)
        s.bottom_margin = Inches(0.8)
        s.left_margin = Inches(0.85)
        s.right_margin = Inches(0.85)

    tp = doc.add_paragraph()
    tr = tp.add_run("Project Report: Predict Remaining Useful Life (RUL) for Turbofan Engines")
    tr.bold = True
    tr.font.size = Pt(18)

    doc.add_paragraph(
        "Organization: UCT (Machine Learning Internship)  |  Project: Project 6 (Predictive Maintenance)  |  "
        "Data Source: NASA C-MAPSS (FD001-FD004)"
    )

    _add_heading(doc, "1. About the Company (UCT)")
    doc.add_paragraph(
        "UCT is a technology organization offering industry-aligned Machine Learning internship programs across "
        "Agriculture, Predictive Maintenance, Smart Cities, and Industrial Manufacturing & Production, "
        "emphasizing end-to-end engineering from raw sensor data auditing to reproducible GitHub deliverables."
    )

    _add_heading(doc, "2. Background of the Project")
    doc.add_paragraph(
        "Aircraft turbofan engines degrade over operational cycles due to High-Pressure Compressor (HPC) and "
        "Fan wear under varying altitudes and Mach numbers. NASA's C-MAPSS simulation provides multivariate "
        "run-to-failure sensor trajectories (21 sensors + 3 operational settings) across four subsets (FD001-FD004) "
        "with 1 to 6 operating conditions and 1 to 2 fault modes."
    )

    _add_heading(doc, "3. Problem Statement & Relevance")
    doc.add_paragraph(
        "Unplanned engine failures cause severe safety risks and costly downtime. Predicting Remaining Useful Life "
        "(RUL) before failure enables condition-based maintenance, optimizing inspection schedules and spare-part "
        "inventory while avoiding late-prediction safety hazards (captured by the asymmetric NASA PHM08 score)."
    )

    _add_heading(doc, "4. System Design & Implementation Details")
    _add_bullet(doc, "Piecewise-linear RUL capping at 125 cycles on training trajectories.", bold_prefix="Target Design: ")
    _add_bullet(
        doc,
        "KMeans (k=6) operating regime clustering on (op1, op2, op3) for FD002/FD004, followed by within-regime "
        "z-score sensor normalization fit strictly on training data.",
        bold_prefix="Regime Normalization: ",
    )
    _add_bullet(
        doc,
        "Per-unit rolling mean/std (windows 5 and 15) and cycle-over-cycle deltas, dropping near-constant sensors.",
        bold_prefix="Temporal Features: ",
    )
    _add_bullet(
        doc,
        "5-Fold GroupKFold CV grouped by engine unit (preventing trajectory leakage) + official last-cycle test evaluation.",
        bold_prefix="Validation Protocol: ",
    )

    _add_heading(doc, "5. Results & Visual Analysis")
    rows = []
    for fd in ("FD001", "FD002", "FD003", "FD004"):
        sub = metrics["subsets"][fd]
        best = sub["best_model"]
        m = sub["models"][best]["official_test"]
        dm = sub["models"]["DummyMean"]["official_test"]
        rows.append([
            fd,
            best,
            str(sub["test_units"]),
            str(dm["rmse"]),
            str(m["rmse"]),
            str(m["mae"]),
            str(m["r2"]),
            str(m["phm08_score"]),
        ])
    _add_table(
        doc,
        ["Subset", "Best Model", "Test Units", "Baseline RMSE", "Best RMSE", "MAE", "R2", "PHM08 Score"],
        rows,
    )

    for fname, cap in FIGURES:
        _add_figure(doc, fname, cap, width_in=5.8)

    _add_heading(doc, "6. Learnings")
    for item in [
        "Operating-regime normalization is critical in multi-condition subsets (FD002, FD004) so flight altitude/Mach shifts do not mask degradation.",
        "GroupKFold by engine unit is mandatory to prevent adjacent-cycle leakage in time-series RUL validation.",
        "Piecewise-linear RUL capping (125 cycles) stabilizes gradient-based and tree-based regressors.",
        "Asymmetric PHM08 scoring highlights the importance of conservative (slightly early) RUL predictions over late predictions.",
    ]:
        _add_bullet(doc, item)

    out_path = PROJECT_DIR / "Project6_Report.docx"
    doc.save(out_path)
    return out_path


if __name__ == "__main__":
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    out = build_project_report_docx(m)
    print("Generated:", out)
