from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_mmadl_events as events


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "data_audit_backward"
RESULT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "event_comparison"
PREDICTION_ROOTS = {
    "RF": ROOT
    / "04_Experiments"
    / "mmadl_fall_v2"
    / "rf"
    / "mm-ADL__LOSO",
    "1D-CNN": ROOT
    / "04_Experiments"
    / "mmadl_fall_v2"
    / "cnn"
    / "mm-ADL__LOSO",
}
THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)
TARGET_FALSE_ALARMS_PER_HOUR = [0.5, 1.0, 2.0, 5.0]


def evaluate_threshold(
    threshold: float,
    recording_groups,
    event_lookup,
    total_events: int,
    total_hours: float,
    post_tolerance: float = 0.0,
):
    false_alarms = 0
    detected_events = 0
    delays = []
    for recording_id, predictions in recording_groups.items():
        alarms = events.extract_alarms(
            predictions["window_end_time"].to_numpy(float),
            predictions["score"].to_numpy(float),
            threshold,
            1,
            2,
            1.0,
        )
        ground_truth = event_lookup.get(recording_id)
        if ground_truth is None:
            false_alarms += len(alarms)
            continue
        matched = set()
        for alarm in alarms:
            overlapping = ground_truth[
                (
                    alarm["start_time"]
                    <= ground_truth["end_time_s"] + post_tolerance
                )
                & (alarm["end_time"] >= ground_truth["start_time_s"])
            ]
            if overlapping.empty:
                false_alarms += 1
            else:
                matched.update(overlapping.index)
                for event_index in overlapping.index:
                    event = ground_truth.loc[event_index]
                    delays.append(alarm["start_time"] - event["start_time_s"])
        detected_events += len(matched)
    return {
        "threshold": float(threshold),
        "events": total_events,
        "detected_events": detected_events,
        "event_recall": detected_events / total_events,
        "false_alarm_episodes": false_alarms,
        "false_alarms_per_hour": false_alarms / total_hours,
        "median_detection_delay_s": float(np.median(delays)) if delays else np.nan,
    }


def main() -> None:
    RESULT_ROOT.mkdir(parents=True, exist_ok=True)
    event_frame = pd.read_csv(
        EXPERIMENT_ROOT / "mmadl_event_summary.csv",
        encoding="utf-8-sig",
    )
    recordings = pd.read_csv(
        EXPERIMENT_ROOT / "mmadl_recording_summary.csv",
        encoding="utf-8-sig",
    )
    event_frame = event_frame.loc[event_frame["dataset"] == "mm-ADL"]
    recordings = recordings.loc[recordings["dataset"] == "mm-ADL"]
    event_lookup = {
        recording_id: group.sort_values("start_time_s")
        for recording_id, group in event_frame.groupby("recording_id", sort=False)
    }
    total_events = int(len(event_frame))
    total_hours = float(recordings["grid_duration_s"].sum() / 3600.0)

    curves = []
    operating_points = []
    for method, root in PREDICTION_ROOTS.items():
        predictions = pd.read_csv(
            root / "oof_window_predictions.csv",
            encoding="utf-8-sig",
        )
        recording_groups = {
            recording_id: group.sort_values("window_end_time")
            for recording_id, group in predictions.groupby(
                "recording_id",
                sort=False,
            )
        }
        method_rows = []
        for threshold in THRESHOLDS:
            row = evaluate_threshold(
                float(threshold),
                recording_groups,
                event_lookup,
                total_events,
                total_hours,
            )
            row["method"] = method
            method_rows.append(row)
            curves.append(row)

        method_curve = pd.DataFrame(method_rows)
        for target in TARGET_FALSE_ALARMS_PER_HOUR:
            eligible = method_curve.loc[
                method_curve["false_alarms_per_hour"] <= target
            ]
            if eligible.empty:
                continue
            best = eligible.sort_values(
                ["event_recall", "false_alarms_per_hour"],
                ascending=[False, True],
            ).iloc[0]
            operating_points.append(
                {
                    "method": method,
                    "target_false_alarms_per_hour": target,
                    "actual_false_alarms_per_hour": best[
                        "false_alarms_per_hour"
                    ],
                    "threshold": best["threshold"],
                    "event_recall": best["event_recall"],
                    "median_detection_delay_s": best[
                        "median_detection_delay_s"
                    ],
                }
            )

    curve_frame = pd.DataFrame(curves)
    operating_frame = pd.DataFrame(operating_points)
    curve_frame.to_csv(
        RESULT_ROOT / "event_recall_false_alarm_curve.csv",
        index=False,
        encoding="utf-8-sig",
    )
    operating_frame.to_csv(
        RESULT_ROOT / "event_operating_points.csv",
        index=False,
        encoding="utf-8-sig",
    )
    report = {
        "scope": "descriptive OOF event operating curve",
        "postprocessing": {
            "smooth_windows": 1,
            "min_alarm_windows": 2,
            "min_alarm_seconds": 0.4,
            "merge_gap_seconds": 1.0,
        },
        "test_hours": total_hours,
        "events": total_events,
        "operating_points": operating_points,
    }
    (RESULT_ROOT / "event_comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
