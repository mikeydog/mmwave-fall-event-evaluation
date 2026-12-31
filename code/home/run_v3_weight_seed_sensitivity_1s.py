from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import run_mmadl_hgb_geometry_nested as nested
from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    RECORDING_SUMMARY,
    SPLIT_ASSIGNMENTS,
)
from run_mmadl_rf_geometry_delayed import load_delayed_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = (
    ROOT / "04_Experiments" / "mmadl_geom_v1" / "v3_sensitivity_backward"
)
POST_EVENT_SECONDS = 1.0
SHOTS_PER_DONOR = 10
WEIGHTS = (1.0, 3.0, 10.0, 30.0)
SEEDS = (42, 52, 62, 72, 82)
TARGET_FALSE_ALARMS = (0.5, 1.0, 2.0, 5.0)


def fit_weighted_hgb(
    train_features,
    train_target,
    weights,
    seed,
):
    model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=250,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=False,
        random_state=seed,
    )
    model.fit(
        train_features,
        train_target,
        sample_weight=weights,
    )
    return model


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
    event_frame = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recording_frame = pd.read_csv(
        RECORDING_SUMMARY,
        encoding="utf-8-sig",
    )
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
    rows = []

    for subject in subjects:
        donors = [value for value in subjects if value != subject]
        calibration_recordings = []
        validation_recordings = []
        for donor in donors:
            donor_recordings = (
                target["manifest"]
                .loc[target["manifest"]["subject_id"] == donor, "recording_id"]
                .tolist()
            )
            calibration_recording = next(
                recording_id
                for recording_id in donor_recordings
                if len(
                    home_events.loc[
                        home_events["recording_id"] == recording_id
                    ]
                )
                >= SHOTS_PER_DONOR
            )
            calibration_recordings.append(calibration_recording)
            validation_recordings.extend(
                recording_id
                for recording_id in donor_recordings
                if recording_id != calibration_recording
            )
        calibration_mask = np.isin(
            target["recording_id"],
            calibration_recordings,
        )
        validation_mask = np.isin(
            target["recording_id"],
            validation_recordings,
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
            home_events["recording_id"].isin(validation_recordings)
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
            for recording_id in validation_recordings
        ) / 3600.0
        test_hours = sum(
            duration_lookup[recording_id] for recording_id in test_ids
        ) / 3600.0

        runs = [
            ("weight", weight, weight, 42)
            for weight in WEIGHTS
        ]
        runs.extend(
            ("seed", seed, 10.0, seed)
            for seed in SEEDS
            if seed != 42
        )
        for sensitivity, setting, weight, seed in runs:
            train_features = np.concatenate(
                [source["features"], target["features"][calibration_mask]],
            )
            train_target = np.concatenate(
                [source["target"], target["target"][calibration_mask]],
            )
            sample_weight = np.ones(
                len(train_target),
                dtype=np.float32,
            )
            sample_weight[-int(calibration_mask.sum()) :] = weight
            model = fit_weighted_hgb(
                train_features,
                train_target,
                sample_weight,
                seed,
            )
            validation_predictions = pd.DataFrame(
                {
                    "recording_id": target["recording_id"][validation_mask],
                    "window_end_time": target["window_end_time"][
                        validation_mask
                    ],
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
            for budget in TARGET_FALSE_ALARMS:
                selected = select_rule(validation_grid, budget)
                if selected is None:
                    continue
                result = exact_result(test_grid, selected)
                rows.append(
                    {
                        "sensitivity": sensitivity,
                        "setting": setting,
                        "seed": seed,
                        "calibration_weight": weight,
                        "test_subject": subject,
                        "target_false_alarms_per_hour": budget,
                        "events": int(len(test_events)),
                        "test_hours": test_hours,
                        "threshold": float(selected["threshold"]),
                        "smooth_windows": int(selected["smooth_windows"]),
                        "min_alarm_windows": int(
                            selected["min_alarm_windows"]
                        ),
                        "validation_false_alarms_per_hour": float(
                            selected["false_alarms_per_hour"]
                        ),
                        "validation_event_recall": float(
                            selected["event_recall"]
                        ),
                        **result.to_dict(),
                    }
                )
        print(f"finished {subject}", flush=True)

    folds = pd.DataFrame(rows)
    folds.to_csv(
        OUTPUT_ROOT / "weight_seed_1s_folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary_rows = []
    for (
        sensitivity,
        setting,
        budget,
    ), group in folds.groupby(
        [
            "sensitivity",
            "setting",
            "target_false_alarms_per_hour",
        ]
    ):
        summary_rows.append(
            {
                "sensitivity": sensitivity,
                "setting": setting,
                "target_false_alarms_per_hour": budget,
                "subjects": int(group["test_subject"].nunique()),
                "events": int(group["events"].sum()),
                "detected_events": int(group["detected_events"].sum()),
                "event_recall": float(
                    group["detected_events"].sum()
                    / group["events"].sum()
                ),
                "false_alarm_episodes": int(
                    group["false_alarm_episodes"].sum()
                ),
                "test_hours": float(group["test_hours"].sum()),
                "false_alarms_per_hour": float(
                    group["false_alarm_episodes"].sum()
                    / group["test_hours"].sum()
                ),
                "median_detection_delay_s": float(
                    group["median_detection_delay_s"].median()
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        OUTPUT_ROOT / "weight_seed_1s_pooled.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
