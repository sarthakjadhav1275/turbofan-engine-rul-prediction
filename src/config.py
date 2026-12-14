"""Configuration and path resolution for Project 6 (NASA C-MAPSS)."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = PROJECT_DIR.parent
RAW_DATA_DIR = WORKSPACE_DIR / "w1" / "Project6_Turbofan" / "data"

OUTPUT_DIR = PROJECT_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
MODELS_DIR = OUTPUT_DIR / "models"
METRICS_PATH = OUTPUT_DIR / "metrics.json"

SUBSETS = ("FD001", "FD002", "FD003", "FD004")
OP_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
ALL_COLS = ["unit", "cycle"] + OP_COLS + SENSOR_COLS

RUL_CAP = 125
RANDOM_STATE = 42


def ensure_output_dirs() -> None:
    """Create output directories if they do not exist."""
    for d in (OUTPUT_DIR, FIGURES_DIR, MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)
