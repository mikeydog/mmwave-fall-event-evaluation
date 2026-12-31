from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import run_mmadl_hgb_geometry_nested as nested
from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    RECORDING_SUMMARY,
    SPLIT_ASSIGNMENTS,
    fit_hgb,
)
from run_mmadl_rf_geometry_delayed import load_delayed_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = (
    ROOT / "04_Experiments" / "mmadl_geom_v1" / "v3_nested_weight_1s"
)
POST_EVENT_SECONDS = 1.0
WEIGHTS = (1.0, 3.0, 10.0, 30.0)
BUDGETS = (2.0, 5.0)
SHOTS_PER_DONOR = 10


def select_rule(grid, budget):
    eligible = grid.loc[
        grid["false_alarms_per_hour"] <= budget
    ]
    if eligible.empty:
        return None
    return eligible.sort_values(
        ["event_recall", "false_alarms_per_hour"],
        ascending=[False, True],
    ).iloc[0]


def exact_result(grid, rule):
    return grid.loc[
        np.isclose(grid["threshold"], rule["threshold"])
        & (
            grid["smooth_windows"]
            == rule["smooth_windows"]
        )
        & (
            grid["min_alarm_windows"]
            == rule["min_alarm_windows"]
        )
    ].iloc[0]


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    nested.POST_EVENT_SECONDS = POST_EVENT_SECONDS
    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recordings = pd.read_csv(RECORDING_SUMMARY, encoding="utf-8-sig")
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
        calibration_ids = []
        validation_ids = []
        for donor in donors:
            donor_ids = target["manifest"].loc[
                target["manifest"]["subject_id"] == donor,
                "recording_id",
            ].tolist()
            calibration_id = next(
                recording_id
                for recording_id in donor_ids
                if len(
                    home_events.loc[
                        home_events["recording_id"] == recording_id
                    ]
                )
                >= SHOTS_PER_DONOR
            )
            calibration_ids.append(calibration_id)
            validation_ids.extend(
                recording_id
                for recording_id in donor_ids
                if recording_id != calibration_id
            )
        calibration_mask = np.isin(
            target["recording_id"],
            calibration_ids,
        )
        validation_mask = np.isin(
            target["recording_id"],
            validation_ids,
        )
        test_ids = list(
            splits.loc[
                (splits["heldout_group"] == subject)
                & (splits["assigned_split"] == "test"),
                "recording_id",
            ]
        )
        test_mask = np.isin(target["recording_id"], test_ids)
        validation_events = home_events.loc[
            home_events["recording_id"].isin(validation_ids)
        ]
        test_events = home_events.loc[
            home_events["recording_id"].isin(test_ids)
        ]
        validation_lookup = {
            recording_id: group.sort_values("start_time_s")
            for recording_id, group in validation_events.groupby("recording_id")
        }
        test_lookup = {
            recording_id: group.sort_values("start_time_s")
            for recording_id, group in test_events.groupby("recording_id")
        }
        validation_hours = sum(
            duration_lookup[recording_id]
            for recording_id in validation_ids
        ) / 3600.0
        test_hours = sum(
            duration_lookup[recording_id] for recording_id in test_ids
        ) / 3600.0
        candidates = []
        for weight in WEIGHTS:
            train_features = np.concatenate(
                [source["features"], target["features"][calibration_mask]]
            )
            train_target = np.concatenate(
                [source["target"], target["target"][calibration_mask]]
            )
            sample_weight = np.ones(len(train_target), dtype=np.float32)
            sample_weight[-int(calibration_mask.sum()) :] = weight
            model = fit_hgb(train_features, train_target, sample_weight)
            validation_predictions = pd.DataFrame(
                {
                    "recording_id": target["recording_id"][validation_mask],
                    "window_end_time": target["window_end_time"][validation_mask],
                    "score": model.predict_proba(
                        target["features"][validation_mask]
                    )[:, 1],
                }
            )
            test_predictions = pd.DataFrame(
                {
                    "recording_id": target["recording_id"][test_mask],
                    "window_end_time": target["window_end_time"][test_mask],
                    "score": model.predict_proba(
                        target["features"][test_mask]
                    )[:, 1],
                }
            )
            validation_grid = nested.evaluate_grid(
                validation_predictions,
                validation_lookup,
                validation_hours,
            )
            test_grid = nested.evaluate_grid(
                test_predictions,
                test_lookup,
                test_hours,
            )
            candidates.append(
                {
                    "weight": weight,
                    "validation_grid": validation_grid,
                    "test_grid": test_grid,
                }
            )

        for budget in BUDGETS:
            options = []
            for candidate in candidates:
                rule = select_rule(candidate["validation_grid"], budget)
                if rule is not None:
                    options.append((candidate, rule))
            if not options:
                continue
            selected, rule = min(
                options,
                key=lambda item: (
                    -float(item[1]["event_recall"]),
                    float(item[1]["false_alarms_per_hour"]),
                    float(item[0]["weight"]),
                ),
            )
            result = exact_result(selected["test_grid"], rule)
            rows.append(
                {
                    "test_subject": subject,
                    "budget": budget,
                    "selected_weight": selected["weight"],
                    "events": int(len(test_events)),
                    "test_hours": test_hours,
                    "validation_event_recall": float(rule["event_recall"]),
                    "validation_false_alarms_per_hour": float(
                        rule["false_alarms_per_hour"]
                    ),
                    "threshold": float(rule["threshold"]),
                    "smooth_windows": int(rule["smooth_windows"]),
                    "min_alarm_windows": int(rule["min_alarm_windows"]),
                    **result.to_dict(),
                }
            )
        print(f"finished {subject}", flush=True)

    folds = pd.DataFrame(rows)
    folds.to_csv(
        OUTPUT_ROOT / "folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pooled_rows = []
    for budget, group in folds.groupby("budget"):
        detected = int(group["detected_events"].sum())
        events_count = int(group["events"].sum())
        false_alarms = int(group["false_alarm_episodes"].sum())
        hours = float(group["test_hours"].sum())
        pooled_rows.append(
            {
                "budget": budget,
                "subjects": int(group["test_subject"].nunique()),
                "selected_weights": ";".join(
                    map(str, group["selected_weight"].tolist())
                ),
                "events": events_count,
                "detected_events": detected,
                "event_recall": detected / events_count,
                "false_alarm_episodes": false_alarms,
                "test_hours": hours,
                "false_alarms_per_hour": false_alarms / hours,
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
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    main()
