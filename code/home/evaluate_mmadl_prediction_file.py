from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_mmadl_event_curves import evaluate_threshold


ROOT = Path(__file__).resolve().parents[2]
AUDIT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "data_audit_backward"
THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--dataset", default="mm-ADL-Home")
    parser.add_argument("--output", required=True)
    parser.add_argument("--shots", type=int)
    parser.add_argument("--post-tolerance", type=float, default=0.0)
    args = parser.parse_args()

    predictions = pd.read_csv(args.predictions, encoding="utf-8-sig")
    if args.shots is not None:
        if "shots" not in predictions.columns:
            raise ValueError("Prediction file has no shots column")
        predictions = predictions.loc[predictions["shots"] == args.shots]
    events = pd.read_csv(
        AUDIT_ROOT / "mmadl_event_summary.csv",
        encoding="utf-8-sig",
    )
    recordings = pd.read_csv(
        AUDIT_ROOT / "mmadl_recording_summary.csv",
        encoding="utf-8-sig",
    )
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
    total_hours = float(recordings["grid_duration_s"].sum() / 3600.0)
    curve = []
    for threshold in THRESHOLDS:
        curve.append(
            {
                "threshold": float(threshold),
                **evaluate_threshold(
                    float(threshold),
                    recording_groups,
                    event_lookup,
                    int(len(events)),
                    total_hours,
                    post_tolerance=args.post_tolerance,
                ),
            }
        )
    frame = pd.DataFrame(curve)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output.with_suffix(".csv"), index=False, encoding="utf-8-sig")
    operating = []
    for budget in (0.5, 1.0, 2.0, 5.0):
        eligible = frame.loc[frame["false_alarms_per_hour"] <= budget]
        if eligible.empty:
            continue
        best = eligible.sort_values(
            ["event_recall", "false_alarms_per_hour"],
            ascending=[False, True],
        ).iloc[0]
        operating.append({"target": budget, **best.to_dict()})
    report = {"dataset": args.dataset, "operating_points": operating}
    output.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
