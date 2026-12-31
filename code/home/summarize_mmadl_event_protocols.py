from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_mmadl_event_curves import evaluate_threshold


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2"
OUTPUT_ROOT = EXPERIMENT_ROOT / "event_protocols"

CONFIGS = [
    {
        "name": "mm-ADL / LOSO / RF",
        "dataset": "mm-ADL",
        "protocol": "LOSO",
        "prediction": EXPERIMENT_ROOT
        / "rf_nested"
        / "mm-ADL__LOSO"
        / "oof_window_predictions.csv",
    },
    {
        "name": "mm-ADL / LOSO / 1D-CNN",
        "dataset": "mm-ADL",
        "protocol": "LOSO",
        "prediction": EXPERIMENT_ROOT
        / "cnn"
        / "mm-ADL__LOSO"
        / "oof_window_predictions.csv",
    },
    {
        "name": "mm-ADL-Home / LOSO / RF",
        "dataset": "mm-ADL-Home",
        "protocol": "LOSO",
        "prediction": EXPERIMENT_ROOT
        / "rf"
        / "mm-ADL-Home__LOSO"
        / "oof_window_predictions.csv",
    },
    {
        "name": "mm-ADL-Home / LOSO / 1D-CNN",
        "dataset": "mm-ADL-Home",
        "protocol": "LOSO",
        "prediction": EXPERIMENT_ROOT
        / "cnn"
        / "mm-ADL-Home__LOSO"
        / "oof_window_predictions.csv",
    },
    {
        "name": "mm-ADL-Home / LORO",
        "dataset": "mm-ADL-Home",
        "protocol": "LORO",
        "prediction": EXPERIMENT_ROOT
        / "rf"
        / "mm-ADL-Home__LORO"
        / "oof_window_predictions.csv",
    },
    {
        "name": "mm-ADL-Home / leave-one-record",
        "dataset": "mm-ADL-Home",
        "protocol": "leave-one-record",
        "prediction": EXPERIMENT_ROOT
        / "rf"
        / "mm-ADL-Home__leave_one_recording"
        / "oof_window_predictions.csv",
    },
    {
        "name": "mm-ADL to mm-ADL-Home / zero-shot",
        "dataset": "mm-ADL-Home",
        "protocol": "cross-environment",
        "prediction": EXPERIMENT_ROOT
        / "cross_environment"
        / "mm-ADL_to_mm-ADL-Home"
        / "test_window_predictions.csv",
    },
    {
        "name": "mm-ADL-Home to mm-ADL / zero-shot",
        "dataset": "mm-ADL",
        "protocol": "cross-environment",
        "prediction": EXPERIMENT_ROOT
        / "cross_environment"
        / "mm-ADL-Home_to_mm-ADL"
        / "test_window_predictions.csv",
    },
]
THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)
FALSE_ALARM_BUDGETS = [0.5, 1.0, 2.0, 5.0]


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    event_table = pd.read_csv(
        EXPERIMENT_ROOT / "data_audit_backward" / "mmadl_event_summary.csv",
        encoding="utf-8-sig",
    )
    recording_table = pd.read_csv(
        EXPERIMENT_ROOT / "data_audit_backward" / "mmadl_recording_summary.csv",
        encoding="utf-8-sig",
    )

    curve_rows = []
    operating_rows = []
    for config in CONFIGS:
        dataset = config["dataset"]
        dataset_events = event_table.loc[event_table["dataset"] == dataset]
        dataset_recordings = recording_table.loc[
            recording_table["dataset"] == dataset
        ]
        event_lookup = {
            recording_id: group.sort_values("start_time_s")
            for recording_id, group in dataset_events.groupby(
                "recording_id",
                sort=False,
            )
        }
        total_hours = float(
            dataset_recordings["grid_duration_s"].sum() / 3600.0
        )
        predictions = pd.read_csv(
            config["prediction"],
            encoding="utf-8-sig",
        )
        recording_groups = {
            recording_id: group.sort_values("window_end_time")
            for recording_id, group in predictions.groupby(
                "recording_id",
                sort=False,
            )
        }

        method_curve = []
        for threshold in THRESHOLDS:
            metrics = evaluate_threshold(
                float(threshold),
                recording_groups,
                event_lookup,
                int(len(dataset_events)),
                total_hours,
            )
            row = {
                "setup": config["name"],
                "dataset": dataset,
                "protocol": config["protocol"],
                **metrics,
            }
            curve_rows.append(row)
            method_curve.append(row)
        curve = pd.DataFrame(method_curve)

        for budget in FALSE_ALARM_BUDGETS:
            eligible = curve.loc[
                curve["false_alarms_per_hour"] <= budget
            ]
            if eligible.empty:
                continue
            best = eligible.sort_values(
                ["event_recall", "false_alarms_per_hour"],
                ascending=[False, True],
            ).iloc[0]
            operating_rows.append(
                {
                    "setup": config["name"],
                    "dataset": dataset,
                    "protocol": config["protocol"],
                    "false_alarm_budget_per_hour": budget,
                    "actual_false_alarms_per_hour": best[
                        "false_alarms_per_hour"
                    ],
                    "threshold": best["threshold"],
                    "detected_events": best["detected_events"],
                    "events": best["events"],
                    "event_recall": best["event_recall"],
                    "median_detection_delay_s": best[
                        "median_detection_delay_s"
                    ],
                }
            )

    curve_frame = pd.DataFrame(curve_rows)
    operating_frame = pd.DataFrame(operating_rows)
    curve_frame.to_csv(
        OUTPUT_ROOT / "event_curves.csv",
        index=False,
        encoding="utf-8-sig",
    )
    operating_frame.to_csv(
        OUTPUT_ROOT / "event_operating_points.csv",
        index=False,
        encoding="utf-8-sig",
    )
    report = {
        "description": (
            "RF event-level curves under a fixed causal alarm rule: "
            "no score smoothing, two consecutive windows (0.4 s), "
            "and a 1.0 s merge gap."
        ),
        "operating_points": operating_frame.to_dict(orient="records"),
    }
    (OUTPUT_ROOT / "event_protocol_summary.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
