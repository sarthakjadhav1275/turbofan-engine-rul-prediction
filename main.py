"""Main entry point for Project 6: Turbofan Engine RUL Prediction (FD001-FD004)."""

import json

from src.config import SUBSETS, ensure_output_dirs
from src.data_loader import load_subset
from src.eda import run_eda
from src.preprocessing import prepare_subset_features
from src.train_models import export_metrics, save_summary_figures, train_and_evaluate_subset


def main() -> None:
    """Execute ingestion, regime normalization, EDA, and RUL modeling end-to-end."""
    ensure_output_dirs()
    raw_trains = {}
    processed = {}

    print("[1/4] Loading and preprocessing FD001-FD004...")
    for fd in SUBSETS:
        tr, te, rul = load_subset(fd)
        raw_trains[fd] = tr
        tr_feat, te_feat, feat_cols = prepare_subset_features(fd, tr, te)
        processed[fd] = (tr_feat, te_feat, rul, feat_cols)
        print(f"  {fd}: {len(tr_feat)} train rows, {len(te_feat)} test rows, {len(feat_cols)} features")

    print("[2/4] Generating EDA figures...")
    eda_stats = run_eda(raw_trains, processed["FD002"][0])

    print("[3/4] Training and evaluating RUL models...")
    all_results = {}
    for fd in SUBSETS:
        tr_feat, te_feat, rul, feat_cols = processed[fd]
        print(f"  Training {fd}...")
        all_results[fd] = train_and_evaluate_subset(fd, tr_feat, te_feat, rul, feat_cols)

    print("[4/4] Saving diagnostic figures and metrics.json...")
    save_summary_figures(all_results)
    payload = export_metrics(eda_stats, all_results)
    print("\nPipeline complete! Summary:")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
