"""Regime-aware normalization and temporal feature engineering for C-MAPSS."""

from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .config import OP_COLS, RANDOM_STATE, SENSOR_COLS


def _add_regime_labels(
    train_df: pd.DataFrame, test_df: pd.DataFrame, n_regimes: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Assign operating regime IDs using KMeans fit strictly on training op settings."""
    train_out = train_df.copy()
    test_out = test_df.copy()

    if n_regimes <= 1:
        train_out["regime"] = 0
        test_out["regime"] = 0
        return train_out, test_out

    km = KMeans(n_clusters=n_regimes, random_state=RANDOM_STATE, n_init=10)
    train_out["regime"] = km.fit_predict(train_out[OP_COLS])
    test_out["regime"] = km.predict(test_out[OP_COLS])
    return train_out, test_out


def _normalize_by_regime(
    train_df: pd.DataFrame, test_df: pd.DataFrame, sensors: List[str]
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Z-score normalize sensors within each operating regime (stats fit on train only)."""
    train_out = train_df.copy()
    test_out = test_df.copy()
    for s in sensors:
        train_out[s] = train_out[s].astype("float64")
        test_out[s] = test_out[s].astype("float64")

    stats = train_out.groupby("regime")[sensors].agg(["mean", "std"])
    for reg in train_out["regime"].unique():
        tr_mask = train_out["regime"] == reg
        te_mask = test_out["regime"] == reg
        for s in sensors:
            mu = stats.loc[reg, (s, "mean")]
            sd = stats.loc[reg, (s, "std")]
            sd = sd if sd > 1e-6 else 1.0
            train_out.loc[tr_mask, s] = (train_out.loc[tr_mask, s] - mu) / sd
            if te_mask.any():
                test_out.loc[te_mask, s] = (test_out.loc[te_mask, s] - mu) / sd

    return train_out, test_out


def _add_temporal_features(df: pd.DataFrame, sensors: List[str]) -> pd.DataFrame:
    """Add per-unit rolling mean/std (w=5, w=15) and cycle-over-cycle deltas."""
    out = df.sort_values(["unit", "cycle"]).copy()
    grp = out.groupby("unit", group_keys=False)

    new_cols = {}
    for s in sensors:
        ser = out[s]
        new_cols[f"{s}_rm5"] = grp[s].transform(lambda x: x.rolling(5, min_periods=1).mean())
        new_cols[f"{s}_rs5"] = grp[s].transform(lambda x: x.rolling(5, min_periods=1).std()).fillna(0.0)
        new_cols[f"{s}_rm15"] = grp[s].transform(lambda x: x.rolling(15, min_periods=1).mean())
        new_cols[f"{s}_diff1"] = grp[s].diff().fillna(0.0)
        # Keep raw normalized sensor as-is
        _ = ser

    feat_df = pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)
    return feat_df


def prepare_subset_features(
    subset: str, train_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Preprocess one C-MAPSS subset: drop constant sensors, regime-normalize, add rolling features.

    Returns:
        (train_features_df, test_features_df, feature_column_names)
    """
    n_regimes = 6 if subset in ("FD002", "FD004") else 1
    tr_reg, te_reg = _add_regime_labels(train_df, test_df, n_regimes=n_regimes)

    # Drop sensors that are near-constant across the entire training set
    active_sensors = [s for s in SENSOR_COLS if tr_reg[s].std() > 1e-5]

    tr_norm, te_norm = _normalize_by_regime(tr_reg, te_reg, active_sensors)
    tr_feat = _add_temporal_features(tr_norm, active_sensors)
    te_feat = _add_temporal_features(te_norm, active_sensors)

    feature_cols = (
        ["cycle", "regime"]
        + active_sensors
        + [f"{s}_rm5" for s in active_sensors]
        + [f"{s}_rs5" for s in active_sensors]
        + [f"{s}_rm15" for s in active_sensors]
        + [f"{s}_diff1" for s in active_sensors]
    )
    return tr_feat, te_feat, feature_cols
