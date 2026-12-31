from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from run_mmadl_rf_baseline import EXPERIMENT_ROOT, calculate_metrics, load_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "online_calibration"
EVENT_SUMMARY = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
SEED = 42
CALIBRATION_GAP_SECONDS = 30
CALIBRATION_WEIGHT = 10.0


def fit_rf(train_features, train_target, weights, test_features):
    model = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=3,
        max_depth=24,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    )
    model.fit(train_features, train_target, sample_weight=weights)
    return model.predict_proba(test_features)[:, 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=int, default=3)
    args = parser.parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    source = load_dataset("mm-ADL")
    target = load_dataset("mm-ADL-Home")
    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    events = events.loc[events["dataset"] == "mm-ADL-Home"]

    rows = []
    prediction_frames = []
    for recording_id, recording_events in events.groupby("recording_id"):
        recording_events = recording_events.sort_values("start_time_s")
        if len(recording_events) <= args.events:
            continue
        calibration_end = (
            recording_events.iloc[args.events - 1]["end_time_s"]
            + CALIBRATION_GAP_SECONDS
        )
        recording_mask = target["recording_id"] == recording_id
        calibration_mask = recording_mask & (
            target["window_end_time"] < calibration_end
        )
        test_mask = recording_mask & (
            target["window_end_time"] >= calibration_end
        )
        train_features = np.concatenate(
            [
                source["features"],
                target["features"][calibration_mask],
            ],
            axis=0,
        )
        train_target = np.concatenate(
            [
                source["target"],
                target["target"][calibration_mask],
            ],
            axis=0,
        )
        weights = np.ones(len(train_target), dtype=np.float32)
        weights[-int(calibration_mask.sum()) :] = CALIBRATION_WEIGHT
        score = fit_rf(
            train_features,
            train_target,
            weights,
            target["features"][test_mask],
        )
        metrics = calculate_metrics(target["target"][test_mask], score)
        rows.append(
            {
                "recording_id": recording_id,
                "calibration_events": args.events,
                "calibration_end_time": calibration_end,
                "calibration_windows": int(calibration_mask.sum()),
                "test_windows": int(test_mask.sum()),
                **metrics,
            }
        )
        prediction_frames.append(
            pd.DataFrame(
                {
                    "recording_id": recording_id,
                    "window_end_time": target["window_end_time"][test_mask],
                    "y_true": target["target"][test_mask],
                    "score": score,
                }
            )
        )
        print(rows[-1], flush=True)

    frame = pd.DataFrame(rows)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        OUTPUT_ROOT / f"predictions_{args.events}shot.csv",
        index=False,
        encoding="utf-8-sig",
    )
    report = {
        "protocol": (
            "chronological in-recording calibration; model trains on source "
            "subjects plus pre-cutoff target data, then tests future target data"
        ),
        "calibration_events": args.events,
        "calibration_gap_seconds": CALIBRATION_GAP_SECONDS,
        "recordings": int(len(frame)),
        "auroc_mean": float(frame["auroc"].mean()),
        "auroc_std": float(frame["auroc"].std(ddof=1)),
        "auprc_mean": float(frame["auprc"].mean()),
        "auprc_std": float(frame["auprc"].std(ddof=1)),
        "folds": rows,
    }
    (OUTPUT_ROOT / f"metrics_{args.events}shot.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
