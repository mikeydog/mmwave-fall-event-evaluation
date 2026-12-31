from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from run_mmadl_rf_baseline import (
    EXPERIMENT_ROOT,
    SEQUENCE_MANIFEST,
    SEQUENCE_ROOT,
    WINDOW_FRAMES,
    calculate_metrics,
    summarize_windows,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = (
    ROOT / "04_Experiments" / "mmadl_geom_v1" / "oldfeatures_delayed"
)
EVENTS = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
POST_EVENT_SECONDS = 2.0
STRIDE_FRAMES = 4
SEED = 42


def load_dataset(dataset, events):
    manifest = pd.read_csv(SEQUENCE_MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == dataset]
    all_features = []
    all_targets = []
    all_recording_ids = []
    all_end_times = []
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
        positive = np.zeros(len(timestamps), dtype=np.bool_)
        for event in events.loc[
            events["recording_id"] == item.recording_id
        ].itertuples(index=False):
            positive |= (
                (timestamps >= event.start_time_s)
                & (
                    timestamps
                    < event.end_time_s + POST_EVENT_SECONDS
                )
            )
        labels = np.full(len(timestamps), -1, dtype=np.int8)
        labels[base_binary == 0] = 0
        labels[positive] = 1
        invalid_prefix = np.concatenate(
            ([0], np.cumsum(~frame_valid, dtype=np.int64))
        )
        window_invalid = invalid_prefix[ends + 1] - invalid_prefix[starts]
        keep = (labels[ends] >= 0) & (window_invalid == 0)
        starts = starts[keep]
        ends = ends[keep]
        all_features.append(
            summarize_windows(frame_features, observed, starts, ends)
        )
        all_targets.append(labels[ends])
        all_recording_ids.extend([item.recording_id] * len(ends))
        all_end_times.append(timestamps[ends])
    return {
        "features": np.concatenate(all_features),
        "target": np.concatenate(all_targets),
        "recording_id": np.asarray(all_recording_ids, dtype=object),
        "window_end_time": np.concatenate(all_end_times),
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
    source = load_dataset("mm-ADL", events)
    target = load_dataset("mm-ADL-Home", events)
    score = fit_rf(source, target)
    metrics = calculate_metrics(target["target"], score)
    pd.DataFrame(
        {
            "recording_id": target["recording_id"],
            "window_end_time": target["window_end_time"],
            "y_true": target["target"],
            "score": score,
        }
    ).to_csv(
        OUTPUT_ROOT / "predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    report = {
        "method": "14-stat RF with delayed detection labels",
        "post_event_seconds": POST_EVENT_SECONDS,
        "cross_environment": metrics,
    }
    (OUTPUT_ROOT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
