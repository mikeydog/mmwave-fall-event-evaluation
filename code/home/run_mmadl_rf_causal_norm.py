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
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2"
OUTPUT_ROOT = EXPERIMENT_ROOT / "causal_target_norm"
WARMUP_SECONDS = 60
STRIDE_FRAMES = 4
SEED = 42


def normalize_recording(frame_features, observed, warmup_frames):
    observed_indices = np.flatnonzero(observed)
    if len(observed_indices) < 100:
        raise ValueError("Insufficient observed frames in recording")
    if np.count_nonzero(observed[:warmup_frames]) >= 100:
        warmup_end = warmup_frames
    else:
        warmup_end = int(observed_indices[99]) + 1
    baseline = frame_features[:warmup_end][
        observed[:warmup_end]
    ]
    median = np.median(baseline, axis=0)
    q25 = np.quantile(baseline, 0.25, axis=0)
    q75 = np.quantile(baseline, 0.75, axis=0)
    scale = np.maximum(q75 - q25, 1e-3)
    normalized = np.clip(
        (frame_features - median[None, :]) / scale[None, :],
        -10.0,
        10.0,
    ).astype(np.float32)
    return normalized, median, scale, warmup_end


def load_normalized_dataset(dataset):
    manifest = pd.read_csv(SEQUENCE_MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == dataset]
    features = []
    targets = []
    recording_ids = []
    window_end_times = []
    observed_fractions = []
    for item in manifest.itertuples(index=False):
        path = SEQUENCE_ROOT / dataset / f"{item.recording_id}.npz"
        with np.load(path) as data:
            frame_features = data["features"].astype(np.float32, copy=False)
            observed = data["observed_mask"].astype(np.bool_, copy=False)
            binary_label = data["binary_label"].astype(np.int8, copy=False)
            timestamps = data["timestamp"].astype(np.float64, copy=False)
            frame_valid = data["frame_valid"].astype(np.bool_, copy=False)
            normalized, _, _, warmup_end = normalize_recording(
                frame_features,
                observed,
                WARMUP_SECONDS * GRID_FPS,
            )
            ends = np.arange(
                WINDOW_FRAMES - 1,
                len(normalized),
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
                timestamps[ends]
                >= timestamps[warmup_end - 1]
            ) & (window_invalid == 0)
            ends = ends[keep]
            starts = ends - WINDOW_FRAMES + 1
            features.append(
                summarize_windows(
                    normalized,
                    observed,
                    starts,
                    ends,
                )
            )
            targets.append(labels[keep])
            recording_ids.extend([item.recording_id] * len(ends))
            window_end_times.append(timestamps[ends])

            indices = starts[:, None] + np.arange(
                WINDOW_FRAMES,
                dtype=np.int64,
            )[None, :]
            observed_fractions.append(observed[indices].mean(axis=1))
    return {
        "features": np.concatenate(features).astype(np.float32),
        "target": np.concatenate(targets).astype(np.int8),
        "recording_id": np.asarray(recording_ids, dtype=object),
        "window_end_time": np.concatenate(window_end_times),
        "observed_fraction": np.concatenate(observed_fractions),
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
    score = model.predict_proba(test["features"])[:, 1]
    return score


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    source = load_normalized_dataset("mm-ADL")
    target = load_normalized_dataset("mm-ADL-Home")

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
        OUTPUT_ROOT / "cross_environment_predictions.csv",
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
        home_train = {
            "features": target["features"][train_mask],
            "target": target["target"][train_mask],
        }
        home_test = {
            "features": target["features"][test_mask],
            "target": target["target"][test_mask],
        }
        score = fit_rf(home_train, home_test)
        home_rows.append(
            {
                "fold_id": fold_id,
                **calculate_metrics(home_test["target"], score),
            }
        )

    home_frame = pd.DataFrame(home_rows)
    report = {
        "method": "causal per-recording robust normalization",
        "warmup_seconds": WARMUP_SECONDS,
        "normalization": "median and interquartile range from first 60 s only",
        "cross_environment": cross_metrics,
        "home_loso": {
            "auroc_mean": float(home_frame["auroc"].mean()),
            "auroc_std": float(home_frame["auroc"].std(ddof=1)),
            "auprc_mean": float(home_frame["auprc"].mean()),
            "auprc_std": float(home_frame["auprc"].std(ddof=1)),
            "fold_metrics": home_rows,
        },
    }
    (OUTPUT_ROOT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
