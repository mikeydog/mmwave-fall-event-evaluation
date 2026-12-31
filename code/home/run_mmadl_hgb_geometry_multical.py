from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_mmadl_hgb_geometry_nested import (
    CALIBRATION_WEIGHT,
    EVENT_SUMMARY,
    POST_EVENT_SECONDS,
    RECORDING_SUMMARY,
    SPLIT_ASSIGNMENTS,
    TARGET_FALSE_ALARMS,
    evaluate_grid,
    fit_hgb,
)
from run_mmadl_rf_geometry_delayed import load_delayed_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = (
    ROOT / "04_Experiments" / "mmadl_geom_v1" / "hgb_multical"
)
SHOTS_PER_DONOR = 10


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    event_frame = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recording_frame = pd.read_csv(RECORDING_SUMMARY, encoding="utf-8-sig")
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
    events = event_frame.loc[event_frame["dataset"] == "mm-ADL-Home"]
    recordings = recording_frame.loc[
        recording_frame["dataset"] == "mm-ADL-Home"
    ]
    duration_lookup = recordings.set_index("recording_id")[
        "grid_duration_s"
    ].to_dict()
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]
    subjects = sorted(target["manifest"]["subject_id"].unique())
    fold_rows = []
    recipe_rows = []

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
                    events.loc[
                        events["recording_id"] == recording_id
                    ]
                )
                >= SHOTS_PER_DONOR
            )
            calibration_recordings.append(calibration_recording)
            validation_recordings.extend(
                [
                    recording_id
                    for recording_id in donor_recordings
                    if recording_id != calibration_recording
                ]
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
        train_features = np.concatenate(
            [source["features"], target["features"][calibration_mask]],
        )
        train_target = np.concatenate(
            [source["target"], target["target"][calibration_mask]],
        )
        weights = np.ones(len(train_target), dtype=np.float32)
        weights[-int(calibration_mask.sum()) :] = CALIBRATION_WEIGHT
        model = fit_hgb(train_features, train_target, weights)
        validation_score = model.predict_proba(
            target["features"][validation_mask]
        )[:, 1]
        test_score = model.predict_proba(
            target["features"][test_mask]
        )[:, 1]
        validation_predictions = pd.DataFrame(
            {
                "recording_id": target["recording_id"][validation_mask],
                "window_end_time": target["window_end_time"][validation_mask],
                "score": validation_score,
            }
        )
        validation_events = events.loc[
            events["recording_id"].isin(validation_recordings)
        ]
        validation_lookup = {
            recording_id: group.sort_values("start_time_s")
            for recording_id, group in validation_events.groupby("recording_id")
        }
        validation_hours = sum(
            duration_lookup[recording_id]
            for recording_id in validation_recordings
        ) / 3600.0
        grid = evaluate_grid(
            validation_predictions,
            validation_lookup,
            validation_hours,
        )
        test_predictions = pd.DataFrame(
            {
                "recording_id": target["recording_id"][test_mask],
                "window_end_time": target["window_end_time"][test_mask],
                "score": test_score,
            }
        )
        test_events = events.loc[
            events["recording_id"].isin(test_ids)
        ]
        test_lookup = {
            recording_id: group.sort_values("start_time_s")
            for recording_id, group in test_events.groupby("recording_id")
        }
        test_hours = sum(
            duration_lookup[recording_id] for recording_id in test_ids
        ) / 3600.0
        test_grid = evaluate_grid(
            test_predictions,
            test_lookup,
            test_hours,
        )
        for target_far in TARGET_FALSE_ALARMS:
            eligible = grid.loc[
                grid["false_alarms_per_hour"] <= target_far
            ]
            if eligible.empty:
                continue
            selected = eligible.sort_values(
                ["event_recall", "false_alarms_per_hour"],
                ascending=[False, True],
            ).iloc[0]
            exact = test_grid.loc[
                np.isclose(
                    test_grid["threshold"],
                    selected["threshold"],
                )
                & (
                    test_grid["smooth_windows"]
                    == selected["smooth_windows"]
                )
                & (
                    test_grid["min_alarm_windows"]
                    == selected["min_alarm_windows"]
                )
            ].iloc[0]
            recipe_rows.append(
                {
                    "test_subject": subject,
                    "target_false_alarms_per_hour": target_far,
                    "threshold": float(selected["threshold"]),
                    "smooth_windows": int(selected["smooth_windows"]),
                    "min_alarm_windows": int(selected["min_alarm_windows"]),
                    "validation_false_alarms_per_hour": float(
                        selected["false_alarms_per_hour"]
                    ),
                    "validation_event_recall": float(
                        selected["event_recall"]
                    ),
                }
            )
            fold_rows.append(
                {
                    "test_subject": subject,
                    "target_false_alarms_per_hour": target_far,
                    "events": int(len(test_events)),
                    **exact.to_dict(),
                    "test_hours": test_hours,
                }
            )
        print(f"finished {subject}", flush=True)

    folds = pd.DataFrame(fold_rows)
    pooled = {}
    for target_far, group in folds.groupby(
        "target_false_alarms_per_hour"
    ):
        pooled[str(target_far)] = {
            "events": int(group["events"].sum()),
            "detected_events": int(group["detected_events"].sum()),
            "event_recall": float(
                group["detected_events"].sum() / group["events"].sum()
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
    report = {
        "protocol": (
            "three-donor calibration; each donor contributes its first "
            "recording, other donor recordings select the alarm rule"
        ),
        "recipes": recipe_rows,
        "pooled": pooled,
    }
    (OUTPUT_ROOT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
