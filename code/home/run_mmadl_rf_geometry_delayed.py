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
EVENTS = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1" / "delayed_label"
STRIDE_FRAMES = 4
POST_EVENT_SECONDS = 1.0
SEED = 42


def load_delayed_dataset(
    dataset,
    events,
    post_event_seconds=POST_EVENT_SECONDS,
):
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
            base_binary = data["binary_label"].astype(np.int8)
            timestamps = data["timestamp"].astype(np.float64)
            frame_valid = data["frame_valid"].astype(np.bool_)
            starts = np.arange(
                0,
                len(timestamps) - WINDOW_FRAMES + 1,
                STRIDE_FRAMES,
                dtype=np.int64,
            )
            ends = starts + WINDOW_FRAMES - 1
            extended_positive = np.zeros(len(timestamps), dtype=np.bool_)
            recording_events = events.loc[
                events["recording_id"] == item.recording_id
            ]
            for event in recording_events.itertuples(index=False):
                extended_positive |= (
                    (timestamps >= event.start_time_s)
                    & (
                        timestamps
                        < event.end_time_s + post_event_seconds
                    )
                )
            extended_binary = np.full(len(timestamps), -1, dtype=np.int8)
            extended_binary[base_binary == 0] = 0
            extended_binary[extended_positive] = 1
            labels = extended_binary[ends]
            invalid_prefix = np.concatenate(
                ([0], np.cumsum(~frame_valid, dtype=np.int64))
            )
            window_invalid = invalid_prefix[ends + 1] - invalid_prefix[starts]
            keep = (labels >= 0) & (window_invalid == 0)
            window_features = summarize_windows(
                frame_features,
                observed,
                starts[keep],
                ends[keep],
            )
            features.append(window_features)
            targets.append(labels[keep])
            recording_ids.extend([item.recording_id] * int(keep.sum()))
            window_end_times.append(timestamps[ends[keep]])
    return {
        "manifest": manifest,
        "features": np.concatenate(features),
        "target": np.concatenate(targets),
        "recording_id": np.asarray(recording_ids, dtype=object),
        "window_end_time": np.concatenate(window_end_times),
    }


def fit_rf(train, test):
    model = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=3,
        max_depth=24,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    )
    model.fit(train["features"], train["target"])
    return model.predict_proba(test["features"])[:, 1]


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(EVENTS, encoding="utf-8-sig")
    source = load_delayed_dataset("mm-ADL", events)
    target = load_delayed_dataset("mm-ADL-Home", events)
    cross_score = fit_rf(source, target)
    cross_metrics = calculate_metrics(target["target"], cross_score)
    pd.DataFrame(
        {
            "recording_id": target["recording_id"],
            "window_end_time": target["window_end_time"],
            "y_true": target["target"],
            "score": cross_score,
        }
    ).to_csv(
        OUTPUT_ROOT / "predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    home_rows = []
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
            {
                "features": target["features"][train_mask],
                "target": target["target"][train_mask],
            },
            {
                "features": target["features"][test_mask],
                "target": target["target"][test_mask],
            },
        )
        home_rows.append(
            {
                "fold_id": fold_id,
                **calculate_metrics(target["target"][test_mask], score),
            }
        )
    home_frame = pd.DataFrame(home_rows)
    report = {
        "post_event_seconds": POST_EVENT_SECONDS,
        "source_positive_windows": int(source["target"].sum()),
        "target_positive_windows": int(target["target"].sum()),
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
