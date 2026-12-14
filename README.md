# Project 6: Turbofan Engine Predictive Maintenance (RUL Prediction)

End-to-end Remaining Useful Life (RUL) prediction pipeline on the **NASA C-MAPSS** (`FD001`–`FD004`) multivariate sensor datasets (UCT Machine Learning Internship).

## Quickstart

```bash
cd project6
pip install -r requirements.txt
python main.py
python generate_reports.py
```

## Official Test Results Summary

| Subset | Operating Conditions | Fault Modes | Best Model | Baseline RMSE | Best Test RMSE | MAE | $R^2$ | PHM08 Score |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `FD001` | 1 | 1 | `RandomForest` | 43.07 | **18.57** | 13.47 | 0.8004 | 629.63 |
| `FD002` | 6 | 1 | `RandomForest` | 54.08 | **27.44** | 19.09 | 0.7397 | 9,043.18 |
| `FD003` | 1 | 2 | `HistGradientBoosting` | 45.07 | **18.32** | 13.64 | 0.8042 | 715.82 |
| `FD004` | 6 | 2 | `HistGradientBoosting` | 54.90 | **28.39** | 20.97 | 0.7289 | 5,867.91 |

See [PROJECT_REPORT.md](./PROJECT_REPORT.md) and [Project6_Report.docx](./Project6_Report.docx) for full methodology, visualizations, and learnings.
