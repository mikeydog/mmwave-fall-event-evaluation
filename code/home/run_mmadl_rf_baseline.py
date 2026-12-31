from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_ROOT = ROOT / "02_Data" / "mmadl" / "sequences_backward"
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "data_audit_backward"
SEQUENCE_MANIFEST = EXPERIMENT_ROOT / "mmadl_sequence_manifest.csv"
SPLIT_ASSIGNMENTS = EXPERIMENT_ROOT / "mmadl_split_assignments.csv"

OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "rf"

WINDOW_FRAMES = 40
GRID_FPS = 20
THRESHOLD = 0.5
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="mm-ADL")
    parser.add_argument("--protocol", default="LOSO")
    parser.add_argument("--trees", type=int, default=200)
    parser.add_argument("--jobs", type=int, default=-1)
    return parser.parse_args()


def summarize_windows(
    frame_features: np.ndarray,
    observed_mask: np.ndarray,
    starts: np.ndarray,
    ends: np.ndarray,
    window_frames: int = WINDOW_FRAMES,
):
    indices = starts[:, None] + np.arange(window_frames, dtype=np.int64)[None, :]
    windows = frame_features[indices]
    masks = observed_mask[indices].astype(np.float32)
    time_axis = np.arange(window_frames, dtype=np.float32) / GRID_FPS
    observed_count = masks.sum(axis=1, keepdims=True)
    safe_count = np.maximum(observed_count, 1.0)
    mean = (windows * masks[:, :, None]).sum(axis=1) / safe_count
    centered_values = (windows - mean[:, None, :]) * masks[:, :, None]
    variance = np.square(centered_values).sum(axis=1) / safe_count
    std = np.sqrt(np.maximum(variance, 0.0))
    masked_min = np.where(masks[:, :, None] > 0, windows, np.inf).min(axis=1)
    masked_max = np.where(masks[:, :, None] > 0, windows, -np.inf).max(axis=1)
    masked_min[observed_count[:, 0] == 0] = 0.0
    masked_max[observed_count[:, 0] == 0] = 0.0

    first_indices = np.argmax(masks, axis=1)
    last_indices = window_frames - 1 - np.argmax(masks[:, ::-1], axis=1)
    first_values = windows[np.arange(len(windows)), first_indices]
    last_values = windows[np.arange(len(windows)), last_indices]
    first_values[observed_count[:, 0] == 0] = 0.0
    last_values[observed_count[:, 0] == 0] = 0.0

    time_sum = (time_axis[None, :] * masks).sum(axis=1)
    time_mean = time_sum / safe_count[:, 0]
    centered_time = (time_axis[None, :] - time_mean[:, None]) * masks
    slope_numerator = (centered_values * centered_time[:, :, None]).sum(axis=1)
    slope_denominator = np.square(centered_time).sum(axis=1)
    slope = np.divide(
        slope_numerator,
        slope_denominator[:, None],
        out=np.zeros_like(slope_numerator),
        where=slope_denominator[:, None] > 0,
    )
    observed_fraction = observed_count / window_frames
    return np.concatenate(
        [
            mean,
            std,
            masked_min,
            masked_max,
            first_values,
            last_values,
            slope,
            observed_fraction,
        ],
        axis=1,
    ).astype(np.float32)


def load_dataset(dataset: str):
    manifest = pd.read_csv(SEQUENCE_MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == dataset].copy()
    features = []
    targets = []
    record_ids = []
    window_indices = []
    window_starts = []
    window_ends = []
    window_end_times = []
    window_observed_fraction = []

    for item in manifest.itertuples(index=False):
        path = SEQUENCE_ROOT / dataset / f"{item.recording_id}.npz"
        with np.load(path) as data:
            frame_features = data["features"].astype(np.float32, copy=False)
            observed = data["observed_mask"].astype(np.bool_, copy=False)
            starts = data["window_start"].astype(np.int64, copy=False)
            ends = data["window_end"].astype(np.int64, copy=False)
            labels = data["window_label"].astype(np.int8, copy=False)
            timestamps = data["timestamp"].astype(np.float64, copy=False)
            features.append(
                summarize_windows(frame_features, observed, starts, ends)
            )
            targets.append(labels)
            count = len(labels)
            record_ids.extend([item.recording_id] * count)
            window_indices.extend(np.arange(count, dtype=np.int32))
            window_starts.append(starts)
            window_ends.append(ends)
            window_end_times.append(timestamps[ends])
            indices = starts[:, None] + np.arange(
                WINDOW_FRAMES,
                dtype=np.int64,
            )[None, :]
            window_observed_fraction.append(
                observed[indices].mean(axis=1)
            )

    return {
        "manifest": manifest,
        "features": np.concatenate(features, axis=0),
        "target": np.concatenate(targets, axis=0),
        "recording_id": np.asarray(record_ids, dtype=object),
        "window_index": np.asarray(window_indices, dtype=np.int32),
        "window_start": np.concatenate(window_starts).astype(np.int32),
        "window_end": np.concatenate(window_ends).astype(np.int32),
        "window_end_time": np.concatenate(window_end_times),
        "window_observed_fraction": np.concatenate(window_observed_fraction),
    }


def calculate_metrics(target, score, threshold=THRESHOLD):
    prediction = (score >= threshold).astype(np.int8)
    tn, fp, fn, tp = confusion_matrix(target, prediction, labels=[0, 1]).ravel()
    return {
        "windows": int(len(target)),
        "positives": int(target.sum()),
        "negatives": int((target == 0).sum()),
        "accuracy": float(accuracy_score(target, prediction)),
        "precision": float(precision_score(target, prediction, zero_division=0)),
        "recall": float(recall_score(target, prediction, zero_division=0)),
        "f1": float(f1_score(target, prediction, zero_division=0)),
        "fpr": float(fp / (fp + tn)) if fp + tn else None,
        "auroc": float(roc_auc_score(target, score)),
        "auprc": float(average_precision_score(target, score)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def main() -> None:
    args = parse_args()
    run_root = OUTPUT_ROOT / f"{args.dataset}__{args.protocol}"
    prediction_csv = run_root / "oof_window_predictions.csv"
    fold_metrics_csv = run_root / "fold_metrics.csv"
    report_json = run_root / "metrics.json"
    run_root.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset(args.dataset)
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == args.dataset)
        & (splits["split_protocol"] == args.protocol)
    ]
    if splits.empty:
        raise ValueError(f"No split rows for {args.dataset}/{args.protocol}")

    recording_lookup = dataset["manifest"].set_index("recording_id")
    scores = np.full(len(dataset["target"]), np.nan, dtype=np.float64)
    fold_rows = []

    for fold_id, fold in splits.groupby("fold_id", sort=True):
        train_ids = set(fold.loc[fold["assigned_split"] == "train", "recording_id"])
        test_ids = set(fold.loc[fold["assigned_split"] == "test", "recording_id"])
        if train_ids & test_ids:
            raise ValueError(f"{fold_id}: recording leakage")
        train_mask = np.isin(dataset["recording_id"], list(train_ids))
        test_mask = np.isin(dataset["recording_id"], list(test_ids))
        if not np.any(scores[test_mask] != scores[test_mask]):
            raise ValueError(f"{fold_id}: test windows already assigned")

        started = time.perf_counter()
        model = RandomForestClassifier(
            n_estimators=args.trees,
            max_features="sqrt",
            min_samples_leaf=3,
            max_depth=24,
            class_weight="balanced_subsample",
            n_jobs=args.jobs,
            random_state=SEED,
        )
        model.fit(dataset["features"][train_mask], dataset["target"][train_mask])
        fold_score = model.predict_proba(dataset["features"][test_mask])[:, 1]
        scores[test_mask] = fold_score
        elapsed = time.perf_counter() - started
        metrics = calculate_metrics(dataset["target"][test_mask], fold_score)
        fold_rows.append(
            {
                "dataset": args.dataset,
                "split_protocol": args.protocol,
                "fold_id": fold_id,
                "heldout_group": fold["heldout_group"].iloc[0],
                **metrics,
                "fit_predict_seconds": elapsed,
                "nodes": int(sum(tree.tree_.node_count for tree in model.estimators_)),
            }
        )
        print(
            f"{fold_id}: AUROC={metrics['auroc']:.4f} "
            f"AUPRC={metrics['auprc']:.4f} "
            f"recall={metrics['recall']:.4f} "
            f"FPR={metrics['fpr']:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    if np.isnan(scores).any():
        raise ValueError("Some windows were not scored by their test fold")

    fold_frame = pd.DataFrame(fold_rows)
    fold_frame.to_csv(fold_metrics_csv, index=False, encoding="utf-8-sig")
    prediction_frame = pd.DataFrame(
        {
            "recording_id": dataset["recording_id"],
            "window_index": dataset["window_index"],
            "window_start": dataset["window_start"],
            "window_end": dataset["window_end"],
            "window_end_time": dataset["window_end_time"],
            "observed_fraction": dataset["window_observed_fraction"],
            "y_true": dataset["target"],
            "score": scores,
        }
    )
    prediction_frame["subject_id"] = prediction_frame["recording_id"].map(
        recording_lookup["subject_id"]
    )
    prediction_frame["room_id"] = prediction_frame["recording_id"].map(
        recording_lookup["room_id"]
    )
    prediction_frame["dataset"] = args.dataset
    prediction_frame["split_protocol"] = args.protocol
    test_fold_lookup = {
        row.recording_id: row.fold_id
        for row in splits.loc[splits["assigned_split"] == "test"].itertuples(
            index=False
        )
    }
    prediction_frame["fold_id"] = prediction_frame["recording_id"].map(
        test_fold_lookup
    )
    prediction_frame.to_csv(prediction_csv, index=False, encoding="utf-8-sig")

    pooled = calculate_metrics(dataset["target"], scores)
    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "fpr",
        "auroc",
        "auprc",
    ]
    report = {
        "dataset": args.dataset,
        "split_protocol": args.protocol,
        "threshold": THRESHOLD,
        "seed": SEED,
        "model": {
            "type": "RandomForestClassifier",
            "trees": args.trees,
            "min_samples_leaf": 3,
            "max_depth": 24,
            "max_features": "sqrt",
            "class_weight": "balanced_subsample",
        },
        "features": {
            "window_frames": WINDOW_FRAMES,
            "window_seconds": WINDOW_FRAMES / GRID_FPS,
            "frame_features": 14,
            "window_features": 99,
            "statistics": [
                "mean",
                "std",
                "min",
                "max",
                "first",
                "last",
                "slope",
                "observed_fraction",
            ],
            "mean_observed_fraction": float(
                dataset["window_observed_fraction"].mean()
            ),
        },
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
        "pooled": pooled,
        "fold_mean": {
            column: float(fold_frame[column].mean()) for column in metric_columns
        },
        "fold_std": {
            column: float(fold_frame[column].std(ddof=1))
            for column in metric_columns
        },
    }
    report_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"pooled": pooled, "fold_mean": report["fold_mean"],
                      "fold_std": report["fold_std"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
