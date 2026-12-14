"""Exploratory Data Analysis and visualization generator for Project 6 (C-MAPSS)."""

from pathlib import Path
from typing import Any, Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .config import FIGURES_DIR, SENSOR_COLS

sns.set_theme(style="whitegrid", palette="viridis")


def run_eda(raw_trains: Dict[str, pd.DataFrame], fd002_regimes: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Dict[str, Any]:
    """Generate 4 EDA plots across FD001-FD004 and return summary statistics."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Lifetime distributions across FD001-FD004
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    summary_stats = {}
    for ax, (fd, df) in zip(axes.flat, raw_trains.items()):
        lifetimes = df.groupby("unit")["cycle"].max()
        sns.histplot(lifetimes, bins=20, kde=True, ax=ax, color="#2b6cb0")
        ax.set_title(f"{fd}: Run-to-Failure Lifetime ({len(lifetimes)} Engines)")
        ax.set_xlabel("Total Cycles to Failure")
        ax.set_ylabel("Engine Count")
        summary_stats[fd] = {
            "train_rows": int(len(df)),
            "train_units": int(len(lifetimes)),
            "min_life": int(lifetimes.min()),
            "median_life": float(lifetimes.median()),
            "max_life": int(lifetimes.max()),
        }
    fig.suptitle("C-MAPSS Engine Lifetime Distributions (FD001 - FD004)", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "01_lifetime_distributions.png", dpi=150)
    plt.close(fig)

    # 2. Sensor degradation trajectories in FD001 (5 sample units, 4 key sensors)
    fd1 = raw_trains["FD001"]
    sample_units = [1, 2, 3, 4, 5]
    key_sensors = ["s2", "s7", "s11", "s12"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, s in zip(axes.flat, key_sensors):
        for u in sample_units:
            sub = fd1[fd1["unit"] == u].sort_values("cycle")
            ax.plot(sub["cycle"], sub[s], alpha=0.75, label=f"Unit {u}")
        ax.set_title(f"FD001 Degradation Trajectory: Sensor {s}")
        ax.set_xlabel("Operational Cycle")
        ax.set_ylabel(f"Sensor {s} Value")
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("FD001 Sample Engine Sensor Degradation Toward Failure", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "02_fd001_sensor_degradation.png", dpi=150)
    plt.close(fig)

    # 3. Sensor-to-RUL correlation ranking in FD001
    active = [s for s in SENSOR_COLS if fd1[s].std() > 1e-5]
    corrs = fd1[active].corrwith(fd1["RUL"]).sort_values()
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#c53030" if v < 0 else "#2f855a" for v in corrs.values]
    corrs.plot(kind="barh", color=colors, ax=ax)
    ax.set_title("FD001 Active Sensor Correlation with Capped RUL")
    ax.set_xlabel("Pearson Correlation with RUL")
    ax.set_ylabel("Sensor")
    fig.tight_layout()
    fig.savefig(out_dir / "03_fd001_sensor_rul_correlations.png", dpi=150)
    plt.close(fig)

    # 4. FD002 Operating Regimes (op1 vs op2)
    sample_fd2 = fd002_regimes.sample(n=min(5000, len(fd002_regimes)), random_state=42)
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.scatterplot(
        data=sample_fd2,
        x="op1",
        y="op2",
        hue="regime",
        palette="tab10",
        s=35,
        alpha=0.8,
        ax=ax,
    )
    ax.set_title("FD002 Operating Regimes Clustered via KMeans (k=6)")
    ax.set_xlabel("Operational Setting 1 (Altitude)")
    ax.set_ylabel("Operational Setting 2 (Mach Number)")
    fig.tight_layout()
    fig.savefig(out_dir / "04_fd002_operating_regimes.png", dpi=150)
    plt.close(fig)

    return summary_stats
