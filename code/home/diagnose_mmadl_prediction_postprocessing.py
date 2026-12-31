from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_mmadl_events import extract_alarms


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2"
EVENT_SUMMARY = EXPERIMENT_ROOT / "data_audit_backward" / "mmadl_event_summary.csv"
RECORDING_SUMMARY = (
    EXPERIMENT_ROOT / "data_audit_backward" / "mmadl_recording_summary.csv"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--dataset", default="mm-ADL-Home")
    parser.add_argument("--output", required=True)
    parser.add_argument("--post-tolerance", type=float, default=1.0)
    parser.add_argument("--shots", type=int)
    args = parser.parse_args()

    predictions = pd.read_csv(args.predictions, encoding="utf-8-sig")
    if args.shots is not None:
        if "shots" not in predictions.columns:
            raise ValueError("Prediction file has no shots column")
        predictions = predictions.loc[predictions["shots"] == args.shots]
    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recordings = pd.read_csv(RECORDING_SUMMARY, encoding="utf-8-sig")
    events = events.loc[events["dataset"] == args.dataset]
    recordings = recordings.loc[recordings["dataset"] == args.dataset]
    event_lookup = {
        recording_id: group.sort_values("start_time_s")
        for recording_id, group in events.groupby("recording_id")
    }
    recording_groups = {
        recording_id: group.sort_values("window_end_time")
        for recording_id, group in predictions.groupby("recording_id")
    }
    total_events = int(len(events))
    total_hours = float(recordings["grid_duration_s"].sum() / 3600.0)
    rows = []
    for threshold, smooth, minimum in itertools.product(
        np.round(np.arange(0.10, 0.96, 0.05), 2),
        [1, 3, 5],
        [1, 2, 3],
    ):
        detected = 0
        false_alarms = 0
        delays = []
        for recording_id, group in recording_groups.items():
            alarms = extract_alarms(
                group["window_end_time"].to_numpy(float),
                group["score"].to_numpy(float),
                float(threshold),
                smooth,
                minimum,
                1.0,
            )
            ground_truth = event_lookup.get(recording_id)
            if ground_truth is None:
                false_alarms += len(alarms)
                continue
            matched = set()
            matched_alarms = set()
            for alarm_index, alarm in enumerate(alarms):
                overlapping = ground_truth[
                    (
                        alarm["start_time"]
                        <= ground_truth["end_time_s"]
                        + args.post_tolerance
                    )
                    & (alarm["end_time"] >= ground_truth["start_time_s"])
                ]
                if overlapping.empty:
                    continue
                matched.update(overlapping.index)
                matched_alarms.add(alarm_index)
                for event_index in overlapping.index:
                    event = ground_truth.loc[event_index]
                    delays.append(
                        alarm["start_time"]
                        - float(event["start_time_s"])
                    )
            false_alarms += len(alarms) - len(matched_alarms)
            detected += len(matched)
        rows.append(
            {
                "threshold": float(threshold),
                "smooth_windows": smooth,
                "min_alarm_windows": minimum,
                "detected_events": detected,
                "event_recall": detected / total_events,
                "false_alarm_episodes": false_alarms,
                "false_alarms_per_hour": false_alarms / total_hours,
                "median_detection_delay_s": float(np.median(delays))
                if delays
                else np.nan,
            }
        )
    frame = pd.DataFrame(rows)
    frame = frame.sort_values(
        ["false_alarms_per_hour", "event_recall"],
        ascending=[True, False],
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    report = {}
    for budget in (0.5, 1.0, 2.0, 5.0):
        eligible = frame.loc[frame["false_alarms_per_hour"] <= budget]
        report[str(budget)] = (
            eligible.sort_values(
                ["event_recall", "false_alarms_per_hour"],
                ascending=[False, True],
            ).head(5).to_dict(orient="records")
        )
    output.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
