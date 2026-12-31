from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from run_mmadl_rf_baseline import (
    EXPERIMENT_ROOT,
    SPLIT_ASSIGNMENTS,
    WINDOW_FRAMES,
    calculate_metrics,
    summarize_windows,
)


ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_ROOT = ROOT / "02_Data" / "mmadl" / "geometry_sequences_backward"
MANIFEST = EXPERIMENT_ROOT / "mmadl_sequence_manifest.csv"
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1"
SEED = 42


def load_dataset(dataset):
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == dataset]
    features = []
    targets = []
    recording_ids = []
    window_end_times = []
    for item in manifest.itertuples(index=False):
        with np.load(
            SEQUENCE_ROOT / dataset / f"{item.recording_id}.npz"
        ) as data:
            frame_features = data["features"].astype(np.float32)
            observed = data["observed_mask"].astype(np.bool_)
            starts = data["window_start"].astype(np.int64)
            ends = data["window_end"].astype(np.int64)
            labels = data["window_label"].astype(np.int8)
            timestamps = data["timestamp"].astype(np.float64)
            features.append(
                summarize_windows(
                    frame_features,
                    observed,
                    starts,
                    ends,
                )
            )
            targets.append(labels)
            recording_ids.extend([item.recording_id] * len(labels))
            window_end_times.append(timestamps[ends])
    return {
        "manifest": manifest,
        "features": np.concatenate(features),
        "target": np.concatenate(targets),
        "recording_id": np.asarray(recording_ids, dtype=object),
        "window_end_time": np.concatenate(window_end_times),
    }


def fit_rf(train_features, train_target, test_features):
    model = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=3,
        max_depth=24,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    )
    model.fit(train_features, train_target)
    return model.predict_proba(test_features)[:, 1]


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    source = load_dataset("mm-ADL")
    target = load_dataset("mm-ADL-Home")
    cross_score = fit_rf(
        source["features"],
        source["target"],
        target["features"],
    )
    cross_metrics = calculate_metrics(target["target"], cross_score)
    pd.DataFrame(
        {
            "recording_id": target["recording_id"],
            "window_end_time": target["window_end_time"],
            "y_true": target["target"],
            "score": cross_score,
        }
    ).to_csv(
        OUTPUT_ROOT / "cross_environment_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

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
            target["features"][train_mask],
            target["target"][train_mask],
            target["features"][test_mask],
        )
        home_folds.append(
            {
                "fold_id": fold_id,
                **calculate_metrics(target["target"][test_mask], score),
            }
        )
    home_frame = pd.DataFrame(home_folds)
    report = {
        "feature_count": int(source["features"].shape[1]),
        "cross_environment": cross_metrics,
        "home_loso": {
            "auroc_mean": float(home_frame["auroc"].mean()),
            "auroc_std": float(home_frame["auroc"].std(ddof=1)),
            "auprc_mean": float(home_frame["auprc"].mean()),
            "auprc_std": float(home_frame["auprc"].std(ddof=1)),
        },
    }
    (OUTPUT_ROOT / "rf_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
