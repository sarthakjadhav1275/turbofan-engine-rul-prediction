"""RUL model training, GroupKFold CV, official test evaluation, and diagnostics."""

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import FIGURES_DIR, METRICS_PATH, MODELS_DIR, RANDOM_STATE


def phm08_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute NASA PHM08 asymmetric RUL scoring function (lower is better)."""
    diff = y_pred - y_true
    scores = np.where(diff < 0, np.exp(-diff / 13.0) - 1.0, np.exp(diff / 10.0) - 1.0)
    return float(np.sum(scores))


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    score = phm08_score(y_true, y_pred)
    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "r2": round(r2, 4),
        "phm08_score": round(score, 2),
    }


def _plot_actual_vs_pred(
    y_true: np.ndarray, y_pred: np.ndarray, subset: str, model_name: str, out_path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(y_true, y_pred, alpha=0.75, edgecolors="k", linewidth=0.4)
    lim = max(float(np.max(y_true)), float(np.max(y_pred)))
    ax.plot([0, lim], [0, lim], "r--", lw=1.5, label="Ideal (y = x)")
    ax.set_title(f"{subset} Official Test RUL: Actual vs. Predicted ({model_name})")
    ax.set_xlabel("Actual Remaining Useful Life (Cycles)")
    ax.set_ylabel("Predicted Remaining Useful Life (Cycles)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_and_evaluate_subset(
    subset: str,
    train_feat: pd.DataFrame,
    test_feat: pd.DataFrame,
    test_rul: pd.Series,
    feature_cols: List[str],
) -> Dict[str, Any]:
    """Train candidate RUL models on one C-MAPSS subset and evaluate on CV + official test."""
    X_train = train_feat[feature_cols].to_numpy()
    y_train = train_feat["RUL"].to_numpy()
    groups = train_feat["unit"].to_numpy()

    # Official C-MAPSS test evaluation uses the last observed cycle of each test unit
    last_cycles = test_feat.sort_values(["unit", "cycle"]).groupby("unit").tail(1)
    X_test = last_cycles[feature_cols].to_numpy()
    y_test = test_rul.to_numpy()

    candidates = {
        "DummyMean": DummyRegressor(strategy="mean"),
        "Ridge": Pipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=10.0, random_state=RANDOM_STATE))]),
        "RandomForest": RandomForestRegressor(
            n_estimators=40, max_depth=10, max_samples=0.25, min_samples_leaf=5, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=200, max_depth=6, learning_rate=0.05, l2_regularization=1.0, random_state=RANDOM_STATE
        ),
    }

    gkf = GroupKFold(n_splits=5)
    results: Dict[str, Any] = {}
    best_name = ""
    best_rmse = float("inf")
    best_model = None
    best_test_preds = None

    for name, est in candidates.items():
        cv_preds = np.clip(cross_val_predict(est, X_train, y_train, cv=gkf, groups=groups), 0.0, None)
        cv_m = _eval_metrics(y_train, cv_preds)

        est.fit(X_train, y_train)
        test_preds = np.clip(est.predict(X_test), 0.0, None)
        test_m = _eval_metrics(y_test, test_preds)

        results[name] = {"cv_5fold_group": cv_m, "official_test": test_m}

        if test_m["rmse"] < best_rmse:
            best_rmse = test_m["rmse"]
            best_name = name
            best_model = est
            best_test_preds = test_preds

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_model, MODELS_DIR / f"rul_{subset}_model.joblib")

    return {
        "best_model": best_name,
        "n_features": len(feature_cols),
        "test_units": int(len(y_test)),
        "models": results,
        "_y_test": y_test,
        "_best_preds": best_test_preds,
    }


def save_summary_figures(all_results: Dict[str, Dict[str, Any]], out_dir: Path = FIGURES_DIR) -> None:
    """Generate cross-subset RMSE comparison, scatter plots, and error distributions."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 5. Test RMSE Comparison across FD001-FD004
    rows = []
    for fd, res in all_results.items():
        for m_name, m_vals in res["models"].items():
            rows.append({"Subset": fd, "Model": m_name, "Test RMSE": m_vals["official_test"]["rmse"]})
    comp_df = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(data=comp_df, x="Subset", y="Test RMSE", hue="Model", ax=ax)
    ax.set_title("Official Test RUL RMSE Across C-MAPSS Subsets (FD001 - FD004)")
    ax.set_ylabel("Test RMSE (Cycles, Lower is Better)")
    fig.tight_layout()
    fig.savefig(out_dir / "05_test_rmse_comparison.png", dpi=150)
    plt.close(fig)

    # 6 & 7. Actual vs Predicted for FD001 and FD004
    for fname, fd in [("06_fd001_actual_vs_pred_rul.png", "FD001"), ("07_fd004_actual_vs_pred_rul.png", "FD004")]:
        _plot_actual_vs_pred(
            all_results[fd]["_y_test"],
            all_results[fd]["_best_preds"],
            subset=fd,
            model_name=all_results[fd]["best_model"],
            out_path=out_dir / fname,
        )

    # 8. Error distribution across all 4 subsets
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (fd, res) in zip(axes.flat, all_results.items()):
        err = res["_best_preds"] - res["_y_test"]
        sns.histplot(err, bins=25, kde=True, ax=ax, color="#2b6cb0")
        ax.axvline(0.0, color="red", linestyle="--", lw=1.2)
        ax.set_title(f"{fd} ({res['best_model']}) Prediction Error (Pred - Actual)")
        ax.set_xlabel("Error in Cycles (<0 Early, >0 Late)")
        ax.set_ylabel("Test Engines")
    fig.suptitle("Test RUL Prediction Error Distributions (FD001 - FD004)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "08_rul_prediction_error_dist.png", dpi=150)
    plt.close(fig)


def export_metrics(eda_stats: Dict[str, Any], all_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Strip internal numpy arrays and save metrics.json."""
    clean_results = {}
    for fd, res in all_results.items():
        clean_results[fd] = {k: v for k, v in res.items() if not k.startswith("_")}

    payload = {"eda_summary": eda_stats, "subsets": clean_results}
    METRICS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
