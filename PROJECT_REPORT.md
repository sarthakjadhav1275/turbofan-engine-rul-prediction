# Project Report: Predict Remaining Useful Life (RUL) for Turbofan Engines

**Internship Program:** UCT Machine Learning Internship  
**Project:** Project 6 — Predictive Maintenance Domain  
**Data Source:** NASA C-MAPSS Turbofan Engine Degradation Simulation (`FD001`–`FD004`)  

---

## 1. About the Company (UCT)
**UCT** provides industry-aligned Machine Learning internship programs across Agriculture, Predictive Maintenance, Smart Cities, and Industrial Manufacturing & Production, emphasizing end-to-end engineering from raw sensor auditing to reproducible GitHub deliverables.

---

## 2. Background of the Project
Aircraft turbofan engines experience progressive degradation (HPC and Fan wear) over operational cycles across varying altitudes, Mach numbers, and throttle settings. NASA's C-MAPSS datasets simulate run-to-failure multivariate sensor trajectories (21 sensors + 3 operational settings) across four subsets (`FD001`–`FD004`).

---

## 3. Problem Statement & Relevance
Unplanned engine failures cause severe safety hazards and expensive maintenance downtime. Predicting **Remaining Useful Life (RUL)** before failure enables condition-based maintenance—scheduling inspections proactively while avoiding late-prediction safety risks (quantified by the NASA PHM08 asymmetric scoring function).

---

## 4. System Design & Implementation Details
- **Pipeline (`main.py`):** `src/data_loader.py` → `src/preprocessing.py` → `src/eda.py` → `src/train_models.py`.
- **Target Construction:** Piecewise-linear RUL capping at `125` cycles on training trajectories (`RUL = min(max_cycle - cycle, 125)`).
- **Regime Normalization:** `KMeans(n_clusters=6)` clustering on `(op1, op2, op3)` for `FD002` and `FD004`, followed by within-regime z-score normalization fit strictly on training data.
- **Temporal Features:** Near-constant sensors dropped per subset; per-unit rolling mean/std (`w=5`, `w=15`) and cycle-over-cycle deltas (`diff1`) added.
- **Validation Protocol:** 5-Fold `GroupKFold` by `unit` (zero trajectory leakage) + official last-cycle evaluation against `RUL_FD00X.txt`.

---

## 5. Results

| Subset | Best Model | Test Units | Baseline RMSE | Best RMSE | MAE | $R^2$ | PHM08 Score |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `FD001` | `RandomForest` | 100 | 43.07 | **18.57** | 13.47 | 0.8004 | 629.63 |
| `FD002` | `RandomForest` | 259 | 54.08 | **27.44** | 19.09 | 0.7397 | 9,043.18 |
| `FD003` | `HistGradientBoosting` | 100 | 45.07 | **18.32** | 13.64 | 0.8042 | 715.82 |
| `FD004` | `HistGradientBoosting` | 248 | 54.90 | **28.39** | 20.97 | 0.7289 | 5,867.91 |

### Generated Visualizations (`outputs/figures/`)

1. **Engine Lifetime Distributions (`FD001`–`FD004`)**  
   ![Lifetime Distributions](./outputs/figures/01_lifetime_distributions.png)
2. **FD001 Sensor Degradation Trajectories (`s2`, `s7`, `s11`, `s12`)**  
   ![FD001 Degradation](./outputs/figures/02_fd001_sensor_degradation.png)
3. **FD001 Sensor-to-RUL Correlations**  
   ![FD001 Correlations](./outputs/figures/03_fd001_sensor_rul_correlations.png)
4. **FD002 Operating Regimes (`KMeans`, $k=6$)**  
   ![FD002 Regimes](./outputs/figures/04_fd002_operating_regimes.png)
5. **Official Test RMSE Comparison Across Subsets**  
   ![Test RMSE Comparison](./outputs/figures/05_test_rmse_comparison.png)
6. **FD001 Official Test RUL: Actual vs. Predicted**  
   ![FD001 Actual vs Pred](./outputs/figures/06_fd001_actual_vs_pred_rul.png)
7. **FD004 Official Test RUL: Actual vs. Predicted**  
   ![FD004 Actual vs Pred](./outputs/figures/07_fd004_actual_vs_pred_rul.png)
8. **Test RUL Prediction Error Distributions (`FD001`–`FD004`)**  
   ![Error Distributions](./outputs/figures/08_rul_prediction_error_dist.png)

---

## 6. Learnings
1. **Regime-aware normalization is essential** for multi-condition subsets (`FD002`, `FD004`), where flight altitude/Mach shifts otherwise drown out degradation signals.
2. **Unit-level `GroupKFold`** prevents adjacent-cycle leakage that inflates naive random-split CV scores.
3. **Piecewise-linear RUL capping (`125` cycles)** aligns model capacity with the observable degradation phase.
4. **Asymmetric PHM08 scoring** highlights why conservative (slightly early) maintenance alerts are safer than late predictions.
