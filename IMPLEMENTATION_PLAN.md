# Implementation Plan
## Project 6: Turbofan Engine Predictive Maintenance (RUL Prediction)

---

## Phase 1: Scaffolding & Configuration
- [x] Create `project6/` directory structure (`src/`, `outputs/figures/`, `outputs/models/`).
- [x] Create `project6/requirements.txt` and `src/config.py`.

## Phase 2: Data Ingestion & Feature Engineering (`src/data_loader.py`, `src/preprocessing.py`)
- [x] Load `train_FD00X.txt`, `test_FD00X.txt`, and `RUL_FD00X.txt` for `FD001`–`FD004`.
- [x] Compute piecewise-linear capped RUL (`cap=125`) on training trajectories.
- [x] Fit regime clustering (`KMeans`, `k=6` for `FD002`/`FD004`, `k=1` for `FD001`/`FD003`) and within-regime z-score normalization on training data only.
- [x] Drop near-constant sensors per subset and compute per-unit rolling features (`w=5`, `w=15`) + cycle deltas.

## Phase 3: Exploratory Data Analysis (`src/eda.py`)
- [x] Plot 1: Engine run-to-failure lifetime distributions across `FD001`–`FD004`.
- [x] Plot 2: Sensor degradation trajectories toward failure (`FD001` key sensors).
- [x] Plot 3: Sensor-to-RUL correlation ranking (`FD001`).
- [x] Plot 4: Operating condition regimes (`FD002` `op1` vs `op2` colored by regime).

## Phase 4: Modeling & Evaluation (`src/train_models.py`)
- [x] Benchmark `DummyMean`, `Ridge`, `RandomForestRegressor`, and `HistGradientBoostingRegressor` across all 4 subsets (`FD001`–`FD004`).
- [x] Compute 5-Fold `GroupKFold` CV metrics and official last-cycle test metrics (`RMSE`, `MAE`, `R2`, `PHM08 Score`).
- [x] Save best model per subset (`outputs/models/rul_FD00X_model.joblib`), `outputs/metrics.json`, and Actual vs. Predicted + Error Distribution plots.

## Phase 5: End-to-End Runner & Deliverables
- [x] Implement `main.py` and run full pipeline across `FD001`–`FD004`.
- [x] Write `README.md`, `PROJECT_REPORT.md` (with embedded figures), and `generate_reports.py` → `Project6_Report.docx`.
