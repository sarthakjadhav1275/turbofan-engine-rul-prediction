# Product Requirements Document (PRD)
## Project 6: Predict Remaining Useful Life (RUL) for Turbofan Engines

**Organization:** UCT (Machine Learning Internship)  
**Domain:** Predictive Maintenance (Industrial & Aviation)  
**Source Data:** NASA C-MAPSS Turbofan Engine Degradation Simulation (`FD001`–`FD004`)  
**Target Deliverables:** GitHub-ready Codebase, Trained RUL Models, Evaluation Visuals, and Project Report

---

## 1. Executive Summary
Unplanned aircraft engine failures cause severe safety risks and costly operational downtime. Using NASA's Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) multivariate time-series datasets (`FD001`–`FD004`), this project builds an end-to-end predictive maintenance pipeline to estimate each engine's **Remaining Useful Life (RUL)** in operational cycles before failure.

---

## 2. Dataset Inventory & Scope
Raw data resides in `w1/Project6_Turbofan/data/`:

| Subset | Train Rows (Units) | Test Rows (Units) | Test RUL Range | Operating Conditions | Fault Modes | Near-Constant Columns |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `FD001` | 20,631 (100) | 13,096 (100) | 7 – 145 | 1 (Sea Level) | 1 (HPC) | `op3, s1, s5, s10, s16, s18, s19` |
| `FD002` | 53,759 (260) | 33,991 (259) | 6 – 194 | 6 | 1 (HPC) | None (varies across regimes) |
| `FD003` | 24,720 (100) | 16,596 (100) | 6 – 145 | 1 (Sea Level) | 2 (HPC, Fan) | `op3, s1, s5, s16, s18, s19` |
| `FD004` | 61,249 (249) | 41,214 (248) | 6 – 195 | 6 | 2 (HPC, Fan) | None (varies across regimes) |

Each row has 26 space-separated numeric columns: `unit`, `cycle`, `op1`–`op3` (operational settings), and `s1`–`s21` (sensor measurements).

---

## 3. Functional Requirements
1. **FR-1 Data Ingestion & Target Construction:**
   - Load `train_FD00X.txt`, `test_FD00X.txt`, and `RUL_FD00X.txt` for all 4 subsets (`FD001`–`FD004`).
   - Compute training RUL per cycle as `RUL = max_cycle(unit) - cycle`, applying standard **piecewise-linear RUL capping** (`RUL_cap = 125`) to prevent early healthy cycles from dominating regression loss.
2. **FR-2 Regime Normalization & Temporal Feature Engineering:**
   - For multi-condition subsets (`FD002`, `FD004`), cluster operational settings `(op1, op2, op3)` into operating regimes (`KMeans(n_clusters=6)`) and z-score normalize each sensor *within* its operating regime so degradation signals are not masked by altitude/Mach shifts.
   - Compute per-unit rolling statistics (rolling mean & std over windows of 5 and 15 cycles) and cycle-over-cycle deltas without future leakage.
3. **FR-3 Exploratory Data Analysis (EDA):**
   - Visualize engine lifetime distributions, sensor degradation trajectories toward failure, operating regime clusters, and sensor-to-RUL correlations.
4. **FR-4 Predictive Modeling & Evaluation:**
   - Benchmark `DummyMean`, `Ridge`, `RandomForestRegressor`, and `HistGradientBoostingRegressor` on all 4 subsets (`FD001`–`FD004`) using `GroupKFold` (grouped by `unit` so no engine leaks across train/val folds) and evaluate on the official last-cycle `test_FD00X` + `RUL_FD00X` holdouts.
   - Report **RMSE**, **MAE**, **$R^2$**, and the **NASA PHM08 Asymmetric Scoring Function** (penalizes late predictions more heavily than early predictions).
5. **FR-5 Deliverables:**
   - Reproducible `main.py`, saved `.joblib` models, `metrics.json`, high-DPI PNG figures, `README.md`, `PROJECT_REPORT.md`, and `Project6_Report.docx`.

---

## 4. Success Criteria
- All 4 subsets (`FD001`–`FD004`) processed and evaluated end-to-end with zero engine-unit leakage.
- Models outperform the baseline on official test RUL predictions across all 4 subsets.
- Complete GitHub-ready codebase and UCT Project Report with embedded visualizations.
