from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_mmadl_events as events


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "data_audit_backward"
RUN_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_fall_v2"
    / "rf"
    / "mm-ADL__LOSO"
)
PREDICTIONS = RUN_ROOT / "oof_window_predictions.csv"
OUTPUT_CSV = RUN_ROOT / "postprocessing_sensitivity.csv"
OUTPUT_JSON = RUN_ROOT / "postprocessing_sensitivity.json"

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
SMOOTH_WINDOWS = [1, 3, 5]
MIN_ALARM_WINDOWS = [1, 2, 3]


def main() -> None:
    predictions = pd.read_csv(PREDICTIONS, encoding="utf-8-sig")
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
    recording_groups = {
        recording_id: group.sort_values("window_end_time")
        for recording_id, group in predictions.groupby("recording_id", sort=False)
    }
    total_hours = float(recordings["grid_duration_s"].sum() / 3600.0)
    total_events = int(len(event_frame))

    rows = []
    for threshold, smooth, minimum in itertools.product(
        THRESHOLDS,
        SMOOTH_WINDOWS,
        MIN_ALARM_WINDOWS,
    ):
        total_alarms = 0
        total_false_alarms = 0
        detected_events = 0
        delays = []
        for recording_id, recording_predictions in recording_groups.items():
            alarms = events.extract_alarms(
                recording_predictions["window_end_time"].to_numpy(float),
                recording_predictions["score"].to_numpy(float),
                threshold,
                smooth,
                minimum,
                1.0,
            )
            total_alarms += len(alarms)
            ground_truth = event_lookup.get(recording_id)
            if ground_truth is None:
                total_false_alarms += len(alarms)
                continue
            matched_events = set()
            for alarm in alarms:
                overlapping = ground_truth[
                    (alarm["start_time"] <= ground_truth["end_time_s"])
                    & (alarm["end_time"] >= ground_truth["start_time_s"])
                ]
                if overlapping.empty:
                    total_false_alarms += 1
                else:
                    matched_events.update(overlapping.index)
            detected_events += len(matched_events)
            for event_index in matched_events:
                event = ground_truth.loc[event_index]
                onset = min(
                    alarm["start_time"]
                    for alarm in alarms
                    if alarm["start_time"] <= event["end_time_s"]
                    and alarm["end_time"] >= event["start_time_s"]
                )
                delays.append(onset - float(event["start_time_s"]))

        rows.append(
            {
                "threshold": threshold,
                "smooth_windows": smooth,
                "min_alarm_windows": minimum,
                "smooth_seconds": smooth * 0.2,
                "min_alarm_seconds": minimum * 0.2,
                "events": total_events,
                "detected_events": detected_events,
                "event_recall": detected_events / total_events,
                "alarm_episodes": total_alarms,
                "false_alarm_episodes": total_false_alarms,
                "false_alarms_per_hour": total_false_alarms / total_hours,
                "median_detection_delay_s": float(np.median(delays)),
            }
        )

    frame = pd.DataFrame(rows)
    frame["false_alarms_per_hour"] = frame["false_alarms_per_hour"].round(6)
    frame["event_recall"] = frame["event_recall"].round(6)
    frame = frame.sort_values(
        ["event_recall", "false_alarms_per_hour"],
        ascending=[False, True],
    )
    frame.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    useful = frame.loc[frame["false_alarms_per_hour"] <= 2.0].head(12)
    pareto = []
    best_far = float("inf")
    for row in frame.sort_values(
        ["false_alarms_per_hour", "event_recall"],
        ascending=[True, False],
    ).itertuples(index=False):
        if row.event_recall > 0:
            if row.false_alarms_per_hour < best_far:
                pareto.append(row._asdict())
                best_far = row.false_alarms_per_hour
            if row.event_recall >= 0.999:
                break

    report = {
        "scope": "exploratory test-set sensitivity; not final parameter selection",
        "test_hours": total_hours,
        "top_with_far_at_most_2_per_hour": useful.to_dict(orient="records"),
        "pareto_frontier": pareto,
    }
    OUTPUT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "top_with_far_at_most_2_per_hour": report[
                    "top_with_far_at_most_2_per_hour"
                ]
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
