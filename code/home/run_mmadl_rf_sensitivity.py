from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from run_mmadl_rf_baseline import (
    GRID_FPS,
    SEQUENCE_ROOT,
    SEQUENCE_MANIFEST,
    SPLIT_ASSIGNMENTS,
    calculate_metrics,
    summarize_windows,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "rf_sensitivity"
WINDOW_LENGTHS = (20, 40, 60)
STRIDE_FRAMES = 4
SEED = 42


def load_windows(window_frames: int):
    manifest = pd.read_csv(SEQUENCE_MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == "mm-ADL"]
    features = []
    targets = []
    recording_ids = []
    for item in manifest.itertuples(index=False):
        path = SEQUENCE_ROOT / "mm-ADL" / f"{item.recording_id}.npz"
        with np.load(path) as data:
            frame_features = data["features"].astype(np.float32, copy=False)
            observed = data["observed_mask"].astype(np.bool_, copy=False)
            binary_label = data["binary_label"].astype(np.int8, copy=False)
            frame_valid = data["frame_valid"].astype(np.bool_, copy=False)
            ends = np.arange(
                window_frames - 1,
                len(frame_features),
                STRIDE_FRAMES,
                dtype=np.int64,
            )
            labels = binary_label[ends]
            invalid_prefix = np.concatenate(
                ([0], np.cumsum(~frame_valid, dtype=np.int64))
            )
            window_invalid = (
                invalid_prefix[ends + 1]
                - invalid_prefix[ends - window_frames + 1]
            )
            keep = (labels >= 0) & (window_invalid == 0)
            ends = ends[keep]
            starts = ends - window_frames + 1
            labels = labels[keep]
            features.append(
                summarize_windows(
                    frame_features,
                    observed,
                    starts,
                    ends,
                    window_frames=window_frames,
                )
            )
            targets.append(labels)
            recording_ids.extend([item.recording_id] * len(labels))
    return (
        np.concatenate(features),
        np.concatenate(targets),
        np.asarray(recording_ids, dtype=object),
    )


def evaluate_configuration(features, target, recording_id, splits):
    fold_metrics = []
    for fold_id, fold in splits.groupby("fold_id", sort=True):
        train_ids = list(
            fold.loc[fold["assigned_split"] == "train", "recording_id"]
        )
        test_ids = list(
            fold.loc[fold["assigned_split"] == "test", "recording_id"]
        )
        train_mask = np.isin(recording_id, train_ids)
        test_mask = np.isin(recording_id, test_ids)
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
        score = model.predict_proba(features[test_mask])[:, 1]
        fold_metrics.append(
            {
                "fold_id": fold_id,
                **calculate_metrics(target[test_mask], score),
            }
        )
    frame = pd.DataFrame(fold_metrics)
    return frame


def summarize(frame, name):
    return {
        "configuration": name,
        "folds": int(len(frame)),
        "auroc_mean": float(frame["auroc"].mean()),
        "auroc_std": float(frame["auroc"].std(ddof=1)),
        "auprc_mean": float(frame["auprc"].mean()),
        "auprc_std": float(frame["auprc"].std(ddof=1)),
        "recall_at_0_5_mean": float(frame["recall"].mean()),
        "fpr_at_0_5_mean": float(frame["fpr"].mean()),
    }


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL")
        & (splits["split_protocol"] == "LOSO")
    ]

    cache = {}
    results = []
    fold_rows = []
    for window_frames in WINDOW_LENGTHS:
        features, target, recording_id = load_windows(window_frames)
        cache[window_frames] = (features, target, recording_id)
        folds = evaluate_configuration(
            features,
            target,
            recording_id,
            splits,
        )
        folds["configuration"] = f"window_{window_frames / GRID_FPS:.1f}s"
        fold_rows.append(folds)
        results.append(
            summarize(
                folds,
                f"window_{window_frames / GRID_FPS:.1f}s",
            )
        )
        print(results[-1], flush=True)

    features, target, recording_id = cache[40]
    all_indices = np.arange(features.shape[1])
    snr_indices = np.concatenate(
        [np.arange(block * 14 + 13, block * 14 + 14) for block in range(7)]
    )
    height_indices = np.concatenate(
        [
            np.arange(block * 14 + 11, block * 14 + 13)
            for block in range(7)
        ]
    )
    observed_index = np.array([98])
    feature_sets = {
        "full_features": all_indices,
        "without_snr": np.setdiff1d(all_indices, snr_indices),
        "without_height": np.setdiff1d(all_indices, height_indices),
        "without_observed_fraction": np.setdiff1d(
            all_indices,
            observed_index,
        ),
    }
    for name, indices in feature_sets.items():
        if name == "full_features":
            continue
        folds = evaluate_configuration(
            features[:, indices],
            target,
            recording_id,
            splits,
        )
        folds["configuration"] = name
        fold_rows.append(folds)
        results.append(summarize(folds, name))
        print(results[-1], flush=True)

    pd.concat(fold_rows, ignore_index=True).to_csv(
        OUTPUT_ROOT / "fold_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (OUTPUT_ROOT / "summary.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
