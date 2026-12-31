from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

from run_mmadl_rf_baseline import calculate_metrics, load_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "cross_environment"
SEED = 42


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dataset", default="mm-ADL")
    parser.add_argument("--test-dataset", default="mm-ADL-Home")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = OUTPUT_ROOT / f"{args.train_dataset}_to_{args.test_dataset}"
    output_root.mkdir(parents=True, exist_ok=True)
    train = load_dataset(args.train_dataset)
    test = load_dataset(args.test_dataset)
    if set(train["recording_id"]) & set(test["recording_id"]):
        raise ValueError("Train and test recordings overlap")

    model = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=3,
        max_depth=24,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    )
    started = time.perf_counter()
    model.fit(train["features"], train["target"])
    scores = model.predict_proba(test["features"])[:, 1]
    elapsed = time.perf_counter() - started
    metrics = calculate_metrics(test["target"], scores)

    lookup = test["manifest"].set_index("recording_id")
    predictions = pd.DataFrame(
        {
            "recording_id": test["recording_id"],
            "window_index": test["window_index"],
            "window_start": test["window_start"],
            "window_end": test["window_end"],
            "window_end_time": test["window_end_time"],
            "observed_fraction": test["window_observed_fraction"],
            "y_true": test["target"],
            "score": scores,
        }
    )
    predictions["subject_id"] = predictions["recording_id"].map(
        lookup["subject_id"]
    )
    predictions["room_id"] = predictions["recording_id"].map(lookup["room_id"])
    predictions["split_protocol"] = "cross_environment"
    predictions["dataset"] = args.test_dataset
    predictions["fold_id"] = (
        f"train_{args.train_dataset}_test_{args.test_dataset}"
    )
    predictions.to_csv(
        output_root / "test_window_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    per_subject = {}
    for subject_id, group in predictions.groupby("subject_id", sort=True):
        per_subject[subject_id] = calculate_metrics(
            group["y_true"].to_numpy(),
            group["score"].to_numpy(),
        )
    report = {
        "train_dataset": args.train_dataset,
        "test_dataset": args.test_dataset,
        "protocol": "zero-shot cross-environment",
        "threshold": 0.5,
        "seed": SEED,
        "train_windows": int(len(train["target"])),
        "train_subjects": int(train["manifest"]["subject_id"].nunique()),
        "test_windows": int(len(test["target"])),
        "test_subjects": int(test["manifest"]["subject_id"].nunique()),
        "test_rooms": int(test["manifest"]["room_id"].nunique()),
        "mean_test_observed_fraction": float(
            test["window_observed_fraction"].mean()
        ),
        "fit_predict_seconds": elapsed,
        "parameters": {
            "n_estimators": 200,
            "min_samples_leaf": 3,
            "max_depth": 24,
            "max_features": "sqrt",
            "class_weight": "balanced_subsample",
        },
        "pooled": metrics,
        "per_subject": per_subject,
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
        },
    }
    (output_root / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
