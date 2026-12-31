from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from run_mmadl_rf_baseline import (
    GRID_FPS,
    SEQUENCE_MANIFEST,
    SEQUENCE_ROOT,
    SPLIT_ASSIGNMENTS,
    WINDOW_FRAMES,
    calculate_metrics,
    summarize_windows,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "physics_aug"
WARMUP_SECONDS = 60
STRIDE_FRAMES = 4
SEED = 42


def baseline_end_index(observed, warmup_frames):
    observed_indices = np.flatnonzero(observed)
    if len(observed_indices) < 100:
        raise ValueError("Insufficient observed frames")
    if np.count_nonzero(observed[:warmup_frames]) >= 100:
        return warmup_frames
    return int(observed_indices[99]) + 1


def augment_frames(frame_features, observed):
    warmup_end = baseline_end_index(
        observed,
        WARMUP_SECONDS * GRID_FPS,
    )
    baseline = frame_features[:warmup_end][observed[:warmup_end]]
    height_baseline = float(np.median(baseline[:, 11]))
    count_baseline = float(np.median(baseline[:, 0]))
    point_count_log = np.log1p(np.maximum(frame_features[:, 0], 0.0))
    point_count_ratio = frame_features[:, 0] / max(count_baseline, 1.0)
    relative_height = frame_features[:, 11] - height_baseline
    downward_energy = (
        frame_features[:, 4] * frame_features[:, 2]
    )
    upward_energy = (
        frame_features[:, 3] * frame_features[:, 1]
    )
    augmented = np.column_stack(
        [
            frame_features,
            point_count_log,
            point_count_ratio,
            relative_height,
            downward_energy,
            upward_energy,
        ]
    ).astype(np.float32)
    return augmented, warmup_end


def load_augmented(dataset):
    manifest = pd.read_csv(SEQUENCE_MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == dataset]
    features = []
    targets = []
    recording_ids = []
    for item in manifest.itertuples(index=False):
        path = SEQUENCE_ROOT / dataset / f"{item.recording_id}.npz"
        with np.load(path) as data:
            frame_features = data["features"].astype(np.float32, copy=False)
            observed = data["observed_mask"].astype(np.bool_, copy=False)
            binary_label = data["binary_label"].astype(np.int8, copy=False)
            timestamps = data["timestamp"].astype(np.float64, copy=False)
            frame_valid = data["frame_valid"].astype(np.bool_, copy=False)
            augmented, warmup_end = augment_frames(
                frame_features,
                observed,
            )
            ends = np.arange(
                WINDOW_FRAMES - 1,
                len(augmented),
                STRIDE_FRAMES,
                dtype=np.int64,
            )
            labels = binary_label[ends]
            invalid_prefix = np.concatenate(
                ([0], np.cumsum(~frame_valid, dtype=np.int64))
            )
            window_invalid = (
                invalid_prefix[ends + 1]
                - invalid_prefix[ends - WINDOW_FRAMES + 1]
            )
            keep = (labels >= 0) & (
                timestamps[ends] >= timestamps[warmup_end - 1]
            ) & (window_invalid == 0)
            ends = ends[keep]
            starts = ends - WINDOW_FRAMES + 1
            features.append(
                summarize_windows(
                    augmented,
                    observed,
                    starts,
                    ends,
                )
            )
            targets.append(labels[keep])
            recording_ids.extend([item.recording_id] * len(ends))
    return {
        "features": np.concatenate(features).astype(np.float32),
        "target": np.concatenate(targets).astype(np.int8),
        "recording_id": np.asarray(recording_ids, dtype=object),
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
    source = load_augmented("mm-ADL")
    target = load_augmented("mm-ADL-Home")
    cross_score = fit_rf(
        source["features"],
        source["target"],
        target["features"],
    )
    cross_metrics = calculate_metrics(target["target"], cross_score)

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
            target["features"][train_mask],
            target["target"][train_mask],
            target["features"][test_mask],
        )
        home_rows.append(
            {
                "fold_id": fold_id,
                **calculate_metrics(target["target"][test_mask], score),
            }
        )
    home_frame = pd.DataFrame(home_rows)
    report = {
        "method": "relative-height and motion-energy feature augmentation",
        "warmup_seconds": WARMUP_SECONDS,
        "uses_target_labels": False,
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
