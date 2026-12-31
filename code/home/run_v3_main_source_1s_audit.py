from __future__ import annotations

import json
import math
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
from run_v3_main_1s_audit import dominant_activity, wilson_interval


ROOT = Path(__file__).resolve().parents[2]
GEOM_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1"
OUTPUT_ROOT = GEOM_ROOT / "v3_main_source_1s"
SOURCE_PREDICTIONS = (
    GEOM_ROOT / "hgb_loso_1s" / "predictions.csv"
)
POST_EVENT_SECONDS = 1.0
CALIBRATION_WEIGHT = 10.0
SHOTS_PER_DONOR = 10
BUDGETS = (2.0, 5.0)


def select_rule(grid, budget):
    eligible = grid.loc[
        grid["false_alarms_per_hour"] <= budget
    ]
    if eligible.empty:
        raise ValueError(f"No source rule for budget {budget}")
    return eligible.sort_values(
        ["event_recall", "false_alarms_per_hour"],
        ascending=[False, True],
    ).iloc[0]


def evaluate_rule(
    predictions,
    event_lookup,
    rule,
    subject,
    budget,
    hours,
):
    detected = set()
    false_alarms = []
    delays = []
    for recording_id, group in predictions.groupby("recording_id"):
        group = group.sort_values("window_end_time")
        alarms = extract_alarms(
            group["window_end_time"].to_numpy(float),
            group["score"].to_numpy(float),
            float(rule["threshold"]),
            int(rule["smooth_windows"]),
            int(rule["min_alarm_windows"]),
            1.0,
        )
        ground_truth = event_lookup.get(recording_id)
        if ground_truth is None:
            ground_truth = pd.DataFrame()
        for alarm in alarms:
            overlapping = ground_truth.loc[
                (
                    alarm["start_time"]
                    <= ground_truth["end_time_s"] + POST_EVENT_SECONDS
                )
                & (alarm["end_time"] >= ground_truth["start_time_s"])
            ] if not ground_truth.empty else ground_truth
            if overlapping.empty:
                false_alarms.append(
                    {
                        "test_subject": subject,
                        "budget": budget,
                        "recording_id": recording_id,
                        "alarm_start_time": alarm["start_time"],
                        "alarm_end_time": alarm["end_time"],
                        "alarm_duration_s": (
                            alarm["end_time"] - alarm["start_time"]
                        ),
                        "dominant_activity": dominant_activity(
                            recording_id,
                            alarm["start_time"],
                            alarm["end_time"],
                        ),
                    }
                )
            else:
                for event_id, event in overlapping.iterrows():
                    detected.add(event_id)
                    delays.append(
                        alarm["start_time"] - event["start_time_s"]
                    )
    return {
        "detected_events": len(detected),
        "event_recall": len(detected) / sum(
            len(group) for group in event_lookup.values()
        ),
        "false_alarm_episodes": len(false_alarms),
        "false_alarms_per_hour": len(false_alarms) / hours,
        "median_detection_delay_s": (
            float(np.median(delays)) if delays else math.nan
        ),
    }, false_alarms


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    nested.POST_EVENT_SECONDS = POST_EVENT_SECONDS
    event_frame = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recording_frame = pd.read_csv(
        RECORDING_SUMMARY,
        encoding="utf-8-sig",
    )
    source_events = event_frame.loc[
        event_frame["dataset"] == "mm-ADL"
    ]
    source_recordings = recording_frame.loc[
        recording_frame["dataset"] == "mm-ADL"
    ]
    source_lookup = {
        recording_id: group.sort_values("start_time_s")
        for recording_id, group in source_events.groupby("recording_id")
    }
    source_hours = float(
        source_recordings["grid_duration_s"].sum() / 3600.0
    )
    source_grid = nested.evaluate_grid(
        pd.read_csv(SOURCE_PREDICTIONS, encoding="utf-8-sig"),
        source_lookup,
        source_hours,
    )
    source_rules = {
        budget: select_rule(source_grid, budget)
        for budget in BUDGETS
    }

    source = load_delayed_dataset(
        "mm-ADL",
        event_frame,
        post_event_seconds=POST_EVENT_SECONDS,
    )
    target = load_delayed_dataset(
        "mm-ADL-Home",
        event_frame,
        post_event_seconds=POST_EVENT_SECONDS,
    )
    home_events = event_frame.loc[
        event_frame["dataset"] == "mm-ADL-Home"
    ]
    home_recordings = recording_frame.loc[
        recording_frame["dataset"] == "mm-ADL-Home"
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

    fold_rows = []
    false_alarm_rows = []
    event_rows = []
    for subject in subjects:
        donors = [value for value in subjects if value != subject]
        calibration_recordings = []
        for donor in donors:
            donor_recordings = (
                target["manifest"]
                .loc[target["manifest"]["subject_id"] == donor, "recording_id"]
                .tolist()
            )
            calibration_recordings.append(
                next(
                    recording_id
                    for recording_id in donor_recordings
                    if len(
                        home_events.loc[
                            home_events["recording_id"] == recording_id
                        ]
                    )
                    >= SHOTS_PER_DONOR
                )
            )
        calibration_mask = np.isin(
            target["recording_id"],
            calibration_recordings,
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
            recording_id: group.sort_values("start_time_s")
            for recording_id, group in test_events.groupby("recording_id")
        }
        test_hours = sum(
            duration_lookup[recording_id] for recording_id in test_ids
        ) / 3600.0

        train_features = np.concatenate(
            [source["features"], target["features"][calibration_mask]],
        )
        train_target = np.concatenate(
            [source["target"], target["target"][calibration_mask]],
        )
        sample_weight = np.ones(len(train_target), dtype=np.float32)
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
        predictions.to_csv(
            OUTPUT_ROOT / f"predictions_{subject}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        for budget in BUDGETS:
            rule = source_rules[budget]
            metrics, false_alarms = evaluate_rule(
                predictions,
                test_lookup,
                rule,
                subject,
                budget,
                test_hours,
            )
            fold_rows.append(
                {
                    "test_subject": subject,
                    "budget": budget,
                    "events": int(len(test_events)),
                    "test_hours": test_hours,
                    "threshold": float(rule["threshold"]),
                    "smooth_windows": int(rule["smooth_windows"]),
                    "min_alarm_windows": int(rule["min_alarm_windows"]),
                    **metrics,
                }
            )
            false_alarm_rows.extend(false_alarms)
            for event_id, event in test_events.iterrows():
                recording_predictions = predictions.loc[
                    predictions["recording_id"] == event["recording_id"]
                ].sort_values("window_end_time")
                matching = []
                for alarm in extract_alarms(
                    recording_predictions["window_end_time"].to_numpy(float),
                    recording_predictions["score"].to_numpy(float),
                    float(rule["threshold"]),
                    int(rule["smooth_windows"]),
                    int(rule["min_alarm_windows"]),
                    1.0,
                ):
                    if (
                        alarm["start_time"]
                        <= event["end_time_s"] + POST_EVENT_SECONDS
                        and alarm["end_time"] >= event["start_time_s"]
                    ):
                        matching.append(alarm)
                event_rows.append(
                    {
                        "test_subject": subject,
                        "budget": budget,
                        "recording_id": event["recording_id"],
                        "event_id": event_id,
                        "detected": bool(matching),
                        "detection_delay_s": (
                            min(a["start_time"] for a in matching)
                            - event["start_time_s"]
                            if matching
                            else np.nan
                        ),
                        "pre_fall_activity": dominant_activity(
                            event["recording_id"],
                            event["start_time_s"] - 3.0,
                            event["start_time_s"] - 0.01,
                        ),
                    }
                )
        print(f"finished {subject}", flush=True)

    folds = pd.DataFrame(fold_rows)
    false_alarms = pd.DataFrame(false_alarm_rows)
    event_details = pd.DataFrame(event_rows)
    folds.to_csv(
        OUTPUT_ROOT / "folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    false_alarms.to_csv(
        OUTPUT_ROOT / "false_alarms.csv",
        index=False,
        encoding="utf-8-sig",
    )
    event_details.to_csv(
        OUTPUT_ROOT / "events.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pooled_rows = []
    for budget, group in folds.groupby("budget"):
        detected = int(group["detected_events"].sum())
        events_count = int(group["events"].sum())
        episodes = int(group["false_alarm_episodes"].sum())
        hours = float(group["test_hours"].sum())
        pooled_rows.append(
            {
                "budget": budget,
                "subjects": int(group["test_subject"].nunique()),
                "events": events_count,
                "detected_events": detected,
                "event_recall": detected / events_count,
                "event_recall_95ci_wilson":
                    wilson_interval(detected, events_count),
                "false_alarm_episodes": episodes,
                "test_hours": hours,
                "false_alarms_per_hour": episodes / hours,
                "event_precision": detected / (detected + episodes),
                "median_detection_delay_s": float(
                    group["median_detection_delay_s"].median()
                ),
            }
        )
    pooled = pd.DataFrame(pooled_rows)
    pooled.to_csv(
        OUTPUT_ROOT / "pooled.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print("\nPOOLED")
    print(pooled.to_string(index=False))
    print("\nSOURCE RULES")
    print(pd.DataFrame(
        [
            {"budget": budget, **rule.to_dict()}
            for budget, rule in source_rules.items()
        ]
    ).to_string(index=False))


if __name__ == "__main__":
    main()
