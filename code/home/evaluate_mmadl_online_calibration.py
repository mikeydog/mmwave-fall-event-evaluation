from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_mmadl_events import extract_alarms


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2"
EVENT_SUMMARY = EXPERIMENT_ROOT / "data_audit_backward" / "mmadl_event_summary.csv"
THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--events", type=int, default=5)
    parser.add_argument("--post-tolerance", type=float, default=0.0)
    return parser.parse_args()


def main():
    args = parse_args()
    run_root = EXPERIMENT_ROOT / "online_calibration"
    predictions = pd.read_csv(
        run_root / f"predictions_{args.events}shot.csv",
        encoding="utf-8-sig",
    )
    fold_metrics = json.loads(
        (run_root / f"metrics_{args.events}shot.json").read_text(
            encoding="utf-8"
        )
    )
    cutoffs = {
        row["recording_id"]: row["calibration_end_time"]
        for row in fold_metrics["folds"]
    }
    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    events = events.loc[events["dataset"] == "mm-ADL-Home"]
    event_lookup = {}
    for recording_id, group in events.groupby("recording_id"):
        cutoff = cutoffs.get(recording_id)
        if cutoff is None:
            continue
        selected = group.loc[group["start_time_s"] >= cutoff].copy()
        if len(selected):
            event_lookup[recording_id] = selected

    total_events = sum(len(group) for group in event_lookup.values())
    total_hours = 0.0
    recording_groups = {}
    for recording_id, group in predictions.groupby("recording_id"):
        group = group.sort_values("window_end_time")
        recording_groups[recording_id] = group
        total_hours += (
            float(group["window_end_time"].max())
            - float(group["window_end_time"].min())
            + 0.2
        ) / 3600.0

    curve = []
    for threshold in THRESHOLDS:
        detected = 0
        false_alarms = 0
        delays = []
        for recording_id, group in recording_groups.items():
            alarms = extract_alarms(
                group["window_end_time"].to_numpy(float),
                group["score"].to_numpy(float),
                float(threshold),
                1,
                2,
                1.0,
            )
            ground_truth = event_lookup.get(recording_id)
            if ground_truth is None or ground_truth.empty:
                false_alarms += len(alarms)
                continue
            for event_index, event in ground_truth.iterrows():
                overlapping = [
                    alarm
                    for alarm in alarms
                    if (
                        alarm["start_time"]
                        <= event["end_time_s"] + args.post_tolerance
                    )
                    and alarm["end_time"] >= event["start_time_s"]
                ]
                if overlapping:
                    detected += 1
                    delays.append(
                        min(alarm["start_time"] for alarm in overlapping)
                        - float(event["start_time_s"])
                    )
            matched_alarm_indices = {
                alarm_index
                for alarm_index, alarm in enumerate(alarms)
                if any(
                    alarm["start_time"]
                    <= event["end_time_s"] + args.post_tolerance
                    and alarm["end_time"] >= event["start_time_s"]
                    for _, event in ground_truth.iterrows()
                )
            }
            false_alarms += len(alarms) - len(matched_alarm_indices)
        curve.append(
            {
                "threshold": float(threshold),
                "events": total_events,
                "detected_events": detected,
                "event_recall": detected / total_events,
                "false_alarm_episodes": false_alarms,
                "test_hours": total_hours,
                "false_alarms_per_hour": false_alarms / total_hours,
                "median_detection_delay_s": float(np.median(delays))
                if delays
                else np.nan,
            }
        )
    frame = pd.DataFrame(curve)
    frame.to_csv(
        run_root / f"event_curve_{args.events}shot.csv",
        index=False,
        encoding="utf-8-sig",
    )
    operating = []
    for budget in (0.5, 1.0, 2.0, 5.0):
        eligible = frame.loc[frame["false_alarms_per_hour"] <= budget]
        if eligible.empty:
            continue
        best = eligible.sort_values(
            ["event_recall", "false_alarms_per_hour"],
            ascending=[False, True],
        ).iloc[0]
        operating.append(
            {
                "target": budget,
                **best.to_dict(),
            }
        )
    report = {
        "calibration_events": args.events,
        "events_after_cutoff": int(total_events),
        "test_hours": total_hours,
        "operating_points": operating,
    }
    (run_root / f"event_metrics_{args.events}shot.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
