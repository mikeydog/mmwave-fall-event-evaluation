from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import run_mmadl_hgb_geometry_nested as nested
from evaluate_mmadl_events import extract_alarms
from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    RECORDING_SUMMARY,
    SPLIT_ASSIGNMENTS,
    fit_hgb,
)
from run_mmadl_rf_geometry_delayed import load_delayed_dataset


ROOT = Path(__file__).resolve().parents[2]
GEOM_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1"
OUTPUT_ROOT = GEOM_ROOT / "v3_donor_ablation_1s_backward"
SOURCE_PREDICTIONS = GEOM_ROOT / "hgb_loso_1s_backward" / "predictions.csv"
POST_EVENT_SECONDS = 1.0
CALIBRATION_WEIGHT = 10.0
SOURCE_BUDGET = 2.0


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    nested.POST_EVENT_SECONDS = POST_EVENT_SECONDS
    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recordings = pd.read_csv(RECORDING_SUMMARY, encoding="utf-8-sig")
    source_events = events.loc[events["dataset"] == "mm-ADL"]
    source_recordings = recordings.loc[
        recordings["dataset"] == "mm-ADL"
    ]
    source_lookup = {
        rid: group.sort_values("start_time_s")
        for rid, group in source_events.groupby("recording_id")
    }
    source_hours = float(
        source_recordings["grid_duration_s"].sum() / 3600.0
    )
    source_grid = nested.evaluate_grid(
        pd.read_csv(SOURCE_PREDICTIONS, encoding="utf-8-sig"),
        source_lookup,
        source_hours,
    )
    rule = source_grid.loc[
        source_grid["false_alarms_per_hour"] <= SOURCE_BUDGET
    ].sort_values(
        ["event_recall", "false_alarms_per_hour"],
        ascending=[False, True],
    ).iloc[0]

    source = load_delayed_dataset(
        "mm-ADL",
        events,
        post_event_seconds=POST_EVENT_SECONDS,
    )
    target = load_delayed_dataset(
        "mm-ADL-Home",
        events,
        post_event_seconds=POST_EVENT_SECONDS,
    )
    home_events = events.loc[events["dataset"] == "mm-ADL-Home"]
    home_recordings = recordings.loc[
        recordings["dataset"] == "mm-ADL-Home"
    ]
    duration_lookup = home_recordings.set_index("recording_id")[
        "grid_duration_s"
    ].to_dict()
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]
    subjects = sorted(target["manifest"]["subject_id"].unique())
    rows = []

    for subject in subjects:
        donors = [value for value in subjects if value != subject]
        calibration_lookup = {}
        for donor in donors:
            ids = target["manifest"].loc[
                target["manifest"]["subject_id"] == donor,
                "recording_id",
            ].tolist()
            calibration_lookup[donor] = next(
                rid
                for rid in ids
                if len(
                    home_events.loc[
                        home_events["recording_id"] == rid
                    ]
                )
                >= 10
            )
        test_ids = list(
            splits.loc[
                (splits["heldout_group"] == subject)
                & (splits["assigned_split"] == "test"),
                "recording_id",
            ]
        )
        test_mask = np.isin(target["recording_id"], test_ids)
        test_events = home_events.loc[
            home_events["recording_id"].isin(test_ids)
        ]
        test_lookup = {
            rid: group.sort_values("start_time_s")
            for rid, group in test_events.groupby("recording_id")
        }
        test_hours = sum(
            duration_lookup[rid] for rid in test_ids
        ) / 3600.0

        for excluded in donors:
            included = [
                value for value in donors if value != excluded
            ]
            calibration_ids = [
                calibration_lookup[value] for value in included
            ]
            calibration_mask = np.isin(
                target["recording_id"],
                calibration_ids,
            )
            train_features = np.concatenate(
                [source["features"], target["features"][calibration_mask]]
            )
            train_target = np.concatenate(
                [source["target"], target["target"][calibration_mask]]
            )
            sample_weight = np.ones(
                len(train_target),
                dtype=np.float32,
            )
            sample_weight[-int(calibration_mask.sum()) :] = CALIBRATION_WEIGHT
            model = fit_hgb(train_features, train_target, sample_weight)
            predictions = pd.DataFrame(
                {
                    "recording_id": target["recording_id"][test_mask],
                    "window_end_time": target["window_end_time"][test_mask],
                    "score": model.predict_proba(
                        target["features"][test_mask]
                    )[:, 1],
                }
            )
            detected = set()
            false_alarms = 0
            delays = []
            for rid, group in predictions.groupby("recording_id"):
                group = group.sort_values("window_end_time")
                alarms = extract_alarms(
                    group["window_end_time"].to_numpy(float),
                    group["score"].to_numpy(float),
                    float(rule["threshold"]),
                    int(rule["smooth_windows"]),
                    int(rule["min_alarm_windows"]),
                    1.0,
                )
                truth = test_lookup.get(rid)
                if truth is None:
                    truth = home_events.iloc[0:0]
                for alarm in alarms:
                    overlap = truth.loc[
                        (
                            alarm["start_time"]
                            <= truth["end_time_s"] + POST_EVENT_SECONDS
                        )
                        & (
                            alarm["end_time"]
                            >= truth["start_time_s"]
                        )
                    ]
                    if overlap.empty:
                        false_alarms += 1
                    else:
                        for event_id, event in overlap.iterrows():
                            detected.add(event_id)
                            delays.append(
                                alarm["start_time"]
                                - event["start_time_s"]
                            )
            rows.append(
                {
                    "test_subject": subject,
                    "excluded_donor": excluded,
                    "included_donors": ";".join(included),
                    "events": len(test_events),
                    "detected_events": len(detected),
                    "event_recall": len(detected) / len(test_events),
                    "false_alarm_episodes": false_alarms,
                    "test_hours": test_hours,
                    "false_alarms_per_hour": false_alarms / test_hours,
                    "median_detection_delay_s": (
                        float(np.median(delays))
                        if delays
                        else np.nan
                    ),
                }
            )
        print(f"finished {subject}", flush=True)

    folds = pd.DataFrame(rows)
    folds.to_csv(
        OUTPUT_ROOT / "folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = pd.DataFrame(
        [
            {
                "runs": len(folds),
                "mean_event_recall": folds["event_recall"].mean(),
                "std_event_recall": folds["event_recall"].std(ddof=1),
                "min_event_recall": folds["event_recall"].min(),
                "max_event_recall": folds["event_recall"].max(),
                "mean_false_alarms_per_hour": folds[
                    "false_alarms_per_hour"
                ].mean(),
                "std_false_alarms_per_hour": folds[
                    "false_alarms_per_hour"
                ].std(ddof=1),
                "median_detection_delay_s": folds[
                    "median_detection_delay_s"
                ].median(),
            }
        ]
    )
    summary.to_csv(
        OUTPUT_ROOT / "summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
