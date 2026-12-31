from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from run_mmadl_rf_baseline import (
    EXPERIMENT_ROOT,
    SPLIT_ASSIGNMENTS,
    calculate_metrics,
)
from run_mmadl_rf_geometry_delayed import load_delayed_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1" / "hgb_loso"
EVENT_SUMMARY = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
POST_EVENT_SECONDS = 2.0
SEED = 42


def fit_hgb(train_features, train_target, test_features):
    model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=250,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=False,
        random_state=SEED,
    )
    model.fit(train_features, train_target)
    return model.predict_proba(test_features)[:, 1]


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    dataset = load_delayed_dataset(
        "mm-ADL",
        events,
        post_event_seconds=POST_EVENT_SECONDS,
    )
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL")
        & (splits["split_protocol"] == "LOSO")
    ]
    scores = np.full(len(dataset["target"]), np.nan)
    rows = []
    for fold_id, fold in splits.groupby("fold_id", sort=True):
        train_ids = list(
            fold.loc[fold["assigned_split"] == "train", "recording_id"]
        )
        test_ids = list(
            fold.loc[fold["assigned_split"] == "test", "recording_id"]
        )
        train_mask = np.isin(dataset["recording_id"], train_ids)
        test_mask = np.isin(dataset["recording_id"], test_ids)
        score = fit_hgb(
            dataset["features"][train_mask],
            dataset["target"][train_mask],
            dataset["features"][test_mask],
        )
        scores[test_mask] = score
        metrics = calculate_metrics(dataset["target"][test_mask], score)
        rows.append(
            {
                "fold_id": fold_id,
                **metrics,
            }
        )
        print(
            f"{fold_id}: AUROC={metrics['auroc']:.4f} "
            f"AUPRC={metrics['auprc']:.4f}",
            flush=True,
        )
    if np.isnan(scores).any():
        raise ValueError("Missing OOF score")
    frame = pd.DataFrame(rows)
    pd.DataFrame(
        {
            "recording_id": dataset["recording_id"],
            "window_end_time": dataset["window_end_time"],
            "y_true": dataset["target"],
            "score": scores,
        }
    ).to_csv(
        OUTPUT_ROOT / "predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    report = {
        "method": "delayed geometry histogram gradient boosting",
        "post_event_seconds": POST_EVENT_SECONDS,
        "pooled": calculate_metrics(dataset["target"], scores),
        "fold_mean": {
            key: float(frame[key].mean())
            for key in ("auroc", "auprc", "recall", "precision", "fpr")
        },
        "fold_std": {
            key: float(frame[key].std(ddof=1))
            for key in ("auroc", "auprc", "recall", "precision", "fpr")
        },
    }
    (OUTPUT_ROOT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
