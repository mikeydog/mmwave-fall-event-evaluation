from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

import run_v3_classifier_benchmark_1s as benchmark
from run_mmadl_hgb_geometry_nested import EVENT_SUMMARY, RECORDING_SUMMARY
from run_v3_classifier_benchmark_1s import decode_test_predictions


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="hgb")
    parser.add_argument("--budget", type=float, default=2.0)
    parser.add_argument(
        "--frame-shifts",
        default="-4,-2,0,2,4",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    event_frame = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recording_frame = pd.read_csv(
        RECORDING_SUMMARY,
        encoding="utf-8-sig",
    )
    recipes = pd.read_csv(
        args.benchmark / "recipes.csv",
        encoding="utf-8-sig",
    )
    recipes = recipes.loc[
        (recipes["model"] == args.model)
        & (recipes["budget"] == args.budget)
    ].copy()
    if len(recipes) != 4:
        raise ValueError("Expected four selected HGB subject recipes")
    splits = pd.read_csv(
        benchmark.SPLIT_ASSIGNMENTS,
        encoding="utf-8-sig",
    )
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]
    home_recordings = recording_frame.loc[
        recording_frame["dataset"] == "mm-ADL-Home"
    ]
    duration_lookup = home_recordings.set_index("recording_id")[
        "grid_duration_s"
    ].to_dict()
    summary_rows = []
    event_rows = []
    false_alarm_rows = []
    frame_shifts = tuple(
        int(value)
        for value in args.frame_shifts.split(",")
        if value.strip()
    )
    for frame_shift in frame_shifts:
        shifted_events = event_frame.copy()
        home_mask = shifted_events["dataset"] == "mm-ADL-Home"
        seconds = frame_shift * 0.05
        shifted_events.loc[home_mask, "start_time_s"] += seconds
        shifted_events.loc[home_mask, "end_time_s"] += seconds
        home_events = shifted_events.loc[home_mask]
        subject_metrics = []
        for recipe in recipes.itertuples(index=False):
            subject = recipe.test_subject
            test_ids = splits.loc[
                (splits["heldout_group"] == subject)
                & (splits["assigned_split"] == "test"),
                "recording_id",
            ].tolist()
            test_events = home_events.loc[
                home_events["recording_id"].isin(test_ids)
            ].sort_values(["recording_id", "start_time_s"])
            predictions = pd.read_csv(
                args.benchmark
                / "predictions"
                / args.model
                / subject
                / f"weight_{float(recipe.calibration_weight):g}_test.csv",
                encoding="utf-8-sig",
            )
            selected = pd.Series(
                {
                    "threshold": float(recipe.threshold),
                    "smooth_windows": int(recipe.smooth_windows),
                    "min_alarm_windows": int(recipe.min_alarm_windows),
                    "calibration_weight": float(recipe.calibration_weight),
                }
            )
            test_hours = sum(
                duration_lookup[recording] for recording in test_ids
            ) / 3600.0
            metrics, decoded_events, decoded_false = decode_test_predictions(
                predictions,
                test_events,
                test_hours,
                selected,
                args.model,
                subject,
                args.budget,
                float(recipe.calibration_weight),
            )
            subject_metrics.append(
                {
                    "frame_shift": frame_shift,
                    "seconds_shift": seconds,
                    "test_subject": subject,
                    "events": int(len(test_events)),
                    "test_hours": test_hours,
                    **metrics,
                }
            )
            for row in decoded_events:
                event_rows.append(
                    {
                        "frame_shift": frame_shift,
                        "seconds_shift": seconds,
                        **row,
                    }
                )
            for row in decoded_false:
                false_alarm_rows.append(
                    {
                        "frame_shift": frame_shift,
                        "seconds_shift": seconds,
                        **row,
                    }
                )
        group = pd.DataFrame(subject_metrics)
        detected = int(group["detected_events"].sum())
        total = int(group["events"].sum())
        false_count = int(group["false_alarm_episodes"].sum())
        hours = float(group["test_hours"].sum())
        summary_rows.append(
            {
                "frame_shift": frame_shift,
                "seconds_shift": seconds,
                "detected_events": detected,
                "events": total,
                "event_recall": detected / total,
                "false_alarm_episodes": false_count,
                "false_alarms_per_hour": false_count / hours,
                "test_hours": hours,
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        args.output / "shift_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(event_rows).to_csv(
        args.output / "events.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(false_alarm_rows).to_csv(
        args.output / "false_alarms.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (args.output / "metadata.json").write_text(
        json.dumps(
            {
                "model": args.model,
                "budget": args.budget,
                "frame_shifts": list(frame_shifts),
                "seconds_shift": [
                    frame_shift * 0.05 for frame_shift in frame_shifts
                ],
                "post_event_seconds": 1.0,
                "rules_frozen": True,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
