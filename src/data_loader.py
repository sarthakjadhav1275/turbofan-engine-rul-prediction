"""Data loader for NASA C-MAPSS Turbofan Engine datasets (FD001-FD004)."""

from pathlib import Path
from typing import Tuple

import pandas as pd

from .config import ALL_COLS, RAW_DATA_DIR, RUL_CAP


def load_subset(
    subset: str, data_dir: Path = RAW_DATA_DIR, rul_cap: int = RUL_CAP
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """Load train, test, and RUL ground truth for a C-MAPSS subset.

    Returns:
        (train_df_with_rul, test_df, test_rul_series)
    """
    train_path = data_dir / f"train_{subset}.txt"
    test_path = data_dir / f"test_{subset}.txt"
    rul_path = data_dir / f"RUL_{subset}.txt"

    for p in (train_path, test_path, rul_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing C-MAPSS file: {p}")

    train_df = pd.read_csv(train_path, sep=r"\s+", header=None, names=ALL_COLS)
    test_df = pd.read_csv(test_path, sep=r"\s+", header=None, names=ALL_COLS)
    rul_df = pd.read_csv(rul_path, header=None, names=["RUL"])

    max_cycles = train_df.groupby("unit")["cycle"].transform("max")
    train_df["RUL"] = (max_cycles - train_df["cycle"]).clip(upper=rul_cap)
    return train_df, test_df, rul_df["RUL"]
