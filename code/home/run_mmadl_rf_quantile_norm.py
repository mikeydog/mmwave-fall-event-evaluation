from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import QuantileTransformer

from run_mmadl_rf_baseline import (
    SPLIT_ASSIGNMENTS,
    calculate_metrics,
    load_dataset,
)


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2"
OUTPUT_ROOT = EXPERIMENT_ROOT / "quantile_target_norm"
SEED = 42


def quantile_normalize(dataset):
    features = dataset["features"].copy()
    for recording_id in np.unique(dataset["recording_id"]):
        mask = dataset["recording_id"] == recording_id
        transformer = QuantileTransformer(
            n_quantiles=min(1000, int(mask.sum())),
            output_distribution="normal",
            subsample=min(100000, int(mask.sum())),
            random_state=SEED,
        )
        features[mask] = transformer.fit_transform(features[mask])
    return features.astype(np.float32)


def fit_rf(features, target, train_mask, test_mask):
    model = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=3,
        max_depth=24,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    )
    model.fit(features[train_mask], target[train_mask])
    return model.predict_proba(features[test_mask])[:, 1]


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    source = load_dataset("mm-ADL")
    target = load_dataset("mm-ADL-Home")
    source_features = quantile_normalize(source)
    target_features = quantile_normalize(target)

    source_mask = np.ones(len(source["target"]), dtype=bool)
    target_mask = np.ones(len(target["target"]), dtype=bool)
    cross_score = fit_rf(
        np.concatenate([source_features, target_features]),
        np.concatenate([source["target"], target["target"]]),
        np.r_[source_mask, np.zeros(len(target["target"]), dtype=bool)],
        np.r_[np.zeros(len(source["target"]), dtype=bool), target_mask],
    )
    cross_metrics = calculate_metrics(target["target"], cross_score)

    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    home_folds = []
    for fold_id, fold in splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ].groupby("fold_id"):
        train_ids = list(
            fold.loc[fold["assigned_split"] == "train", "recording_id"]
        )
        test_ids = list(
            fold.loc[fold["assigned_split"] == "test", "recording_id"]
        )
        train_mask = np.isin(target["recording_id"], train_ids)
        test_mask = np.isin(target["recording_id"], test_ids)
        score = fit_rf(
            target_features,
            target["target"],
            train_mask,
            test_mask,
        )
        home_folds.append(
            {
                "fold_id": fold_id,
                **calculate_metrics(target["target"][test_mask], score),
            }
        )
    home_frame = pd.DataFrame(home_folds)
    report = {
        "method": "per-recording marginal quantile normalization",
        "uses_target_features_without_labels": True,
        "uses_future_frames_in_same_recording": True,
        "cross_environment": cross_metrics,
        "home_loso": {
            "auroc_mean": float(home_frame["auroc"].mean()),
            "auroc_std": float(home_frame["auroc"].std(ddof=1)),
            "auprc_mean": float(home_frame["auprc"].mean()),
            "auprc_std": float(home_frame["auprc"].std(ddof=1)),
        },
    }
    (OUTPUT_ROOT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
