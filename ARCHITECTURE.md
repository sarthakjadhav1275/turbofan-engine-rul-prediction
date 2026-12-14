# System Architecture
## Project 6: Turbofan Engine Predictive Maintenance (RUL Prediction)

---

## 1. Pipeline Architecture

```text
Raw C-MAPSS Data (w1/Project6_Turbofan/data/*.txt)  [Read-Only]
         │
         ▼
┌──────────────────────────────┐
│  1. Data Ingestion           │  src/data_loader.py
│  & RUL Target Construction   │  - Parse 26-col space-delimited files
└────────┬─────────────────────┘  - Compute piecewise-linear RUL (cap=125)
         │
         ▼
┌──────────────────────────────┐
│  2. Regime Normalization &   │  src/preprocessing.py
│  Temporal Feature Eng.       │  - KMeans (k=6) regime clustering (FD002/FD004)
│                              │  - Within-regime z-score sensor scaling
│                              │  - Per-unit rolling mean/std (w=5, 15) & deltas
└────────┬─────────────────────┘
         │
    ┌────┴──────────────────────────────────┐
    ▼                                       ▼
┌──────────────────────────────┐  ┌──────────────────────────────┐
│  3. EDA & Visualization      │  │  4. RUL Modeling & Eval      │
│  src/eda.py                  │  │  src/train_models.py         │
│  - Lifetime distributions    │  │  - GroupKFold CV by unit     │
│  - Sensor degradation curves │  │  - Official test last-cycle  │
│  - Regime clusters & corr    │  │    RMSE, MAE, R2, PHM08 Score│
└──────────────────────────────┘  └────────┬─────────────────────┘
                                           │
                                           ▼
                                  ┌──────────────────────────────┐
                                  │  5. Reporting & Artifacts    │
                                  │  - outputs/metrics.json      │
                                  │  - outputs/models/*.joblib   │
                                  │  - PROJECT_REPORT.md / .docx │
                                  └──────────────────────────────┘
```

---

## 2. Directory Structure

```text
project6/
├── PRD.md
├── ARCHITECTURE.md
├── IMPLEMENTATION_PLAN.md
├── README.md
├── PROJECT_REPORT.md
├── Project6_Report.docx
├── generate_reports.py
├── requirements.txt
├── main.py
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── eda.py
│   └── train_models.py
└── outputs/
    ├── figures/
    ├── models/
    └── metrics.json
```

---

## 3. Key Modeling & Leakage Decisions
1. **Unit-Level Grouping:** Splitting by row leaks future/adjacent cycles of the same engine into validation. All CV uses `GroupKFold(n_splits=5)` on `unit`.
2. **Regime-Aware Normalization:** For `FD002` and `FD004` (6 operating conditions), `KMeans(n_clusters=6)` is fit *only* on training `(op1, op2, op3)` and applied to test; sensor mean/std per regime are computed *only* on training data.
3. **Piecewise-Linear RUL Cap (`125` cycles):** Standard in C-MAPSS literature because engines exhibit negligible observable degradation early in life.
4. **Test Evaluation Protocol:** Official C-MAPSS test sets (`test_FD00X.txt`) are evaluated at the **final observed cycle of each test unit** against `RUL_FD00X.txt`.
5. **NASA PHM08 Asymmetric Score:**
   $$S = \sum_{i=1}^{N} \begin{cases} e^{-d_i / 13} - 1, & d_i < 0 \text{ (early)} \\ e^{d_i / 10} - 1, & d_i \ge 0 \text{ (late)} \end{cases}, \quad d_i = \hat{y}_i - y_i$$
   Lower score is better; late predictions ($\hat{y}_i > y_i$) are penalized more severely.
