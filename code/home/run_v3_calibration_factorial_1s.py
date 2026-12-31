from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import run_mmadl_hgb_geometry_loso as source_loso
import run_mmadl_hgb_geometry_nested as nested
from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    RECORDING_SUMMARY,
    SPLIT_ASSIGNMENTS,
    fit_hgb,
)
from run_mmadl_rf_geometry_delayed import load_delayed_dataset


ROOT = Path(__file__).resolve().parents[2]
GEOM_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1"
SOURCE_ROOT = GEOM_ROOT / "hgb_loso_1s_backward"
OUTPUT_ROOT = GEOM_ROOT / "v3_calibration_factorial_1s_backward"
POST_EVENT_SECONDS = 1.0
CALIBRATION_WEIGHT = 10.0
SHOTS_PER_DONOR = 10
BUDGETS = (0.5, 1.0, 2.0, 5.0)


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


def ensure_source_predictions():
    prediction_path = SOURCE_ROOT / "predictions.csv"
    if prediction_path.exists():
        return prediction_path
    source_loso.POST_EVENT_SECONDS = POST_EVENT_SECONDS
    source_loso.OUTPUT_ROOT = SOURCE_ROOT
    source_loso.main()
    return prediction_path


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    nested.POST_EVENT_SECONDS = POST_EVENT_SECONDS
    source_prediction_path = ensure_source_predictions()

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
    source_events = event_frame.loc[
        event_frame["dataset"] == "mm-ADL"
    ]
    source_recordings = recording_frame.loc[
        recording_frame["dataset"] == "mm-ADL"
    ]
    source_lookup = {
        recording_id: group.sort_values("start_time_s")
        for recording_id, group in source_events.groupby("recording_id")
    }
    source_hours = float(
        source_recordings["grid_duration_s"].sum() / 3600.0
    )
    source_grid = nested.evaluate_grid(
        pd.read_csv(source_prediction_path, encoding="utf-8-sig"),
        source_lookup,
        source_hours,
    )
    source_rules = {
        budget: select_rule(source_grid, budget)
        for budget in BUDGETS
    }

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
    source_only_model = fit_hgb(
        source["features"],
        source["target"],
        np.ones(len(source["target"]), dtype=np.float32),
    )
    source_only_predictions = pd.DataFrame(
        {
            "recording_id": target["recording_id"],
            "window_end_time": target["window_end_time"],
            "score": source_only_model.predict_proba(
                target["features"]
            )[:, 1],
        }
    )
    source_only_root = GEOM_ROOT / "hgb_source_only_1s"
    source_only_root.mkdir(parents=True, exist_ok=True)
    source_only_predictions.to_csv(
        source_only_root / "predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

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
        train_features = np.concatenate(
            [source["features"], target["features"][calibration_mask]],
        )
        train_target = np.concatenate(
            [source["target"], target["target"][calibration_mask]],
        )
        sample_weight = np.ones(len(train_target), dtype=np.float32)
        sample_weight[-int(calibration_mask.sum()) :] = CALIBRATION_WEIGHT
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
        calibrated_test_predictions = pd.DataFrame(
            {
                "recording_id": target["recording_id"][test_mask],
                "window_end_time": target["window_end_time"][test_mask],
                "score": model.predict_proba(
                    target["features"][test_mask]
                )[:, 1],
            }
        )
        source_test_predictions = source_only_predictions.loc[
            source_only_predictions["recording_id"].isin(test_ids)
        ].copy()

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
        validation_grid = nested.evaluate_grid(
            validation_predictions,
            validation_lookup,
            validation_hours,
        )
        source_test_grid = nested.evaluate_grid(
            source_test_predictions,
            test_lookup,
            test_hours,
        )
        calibrated_test_grid = nested.evaluate_grid(
            calibrated_test_predictions,
            test_lookup,
            test_hours,
        )

        for budget in BUDGETS:
            source_rule = source_rules[budget]
            target_rule = select_rule(validation_grid, budget)
            recipe_rows.append(
                {
                    "test_subject": subject,
                    "budget": budget,
                    "source_available": source_rule is not None,
                    "target_available": target_rule is not None,
                    "source_threshold": (
                        np.nan if source_rule is None else source_rule["threshold"]
                    ),
                    "target_threshold": (
                        np.nan if target_rule is None else target_rule["threshold"]
                    ),
                }
            )
            combinations = []
            if source_rule is not None:
                combinations.extend(
                    [
                        (
                            "source_train_source_rule",
                            source_test_grid,
                            source_rule,
                        ),
                        (
                            "calibrated_train_source_rule",
                            calibrated_test_grid,
                            source_rule,
                        ),
                    ]
                )
            if target_rule is not None:
                combinations.extend(
                    [
                        (
                            "source_train_target_rule",
                            source_test_grid,
                            target_rule,
                        ),
                        (
                            "calibrated_train_target_rule",
                            calibrated_test_grid,
                            target_rule,
                        ),
                    ]
                )
            for method, grid, rule in combinations:
                result = exact_result(grid, rule)
                fold_rows.append(
                    {
                        "test_subject": subject,
                        "budget": budget,
                        "method": method,
                        "events": int(len(test_events)),
                        "test_hours": test_hours,
                        "threshold": float(rule["threshold"]),
                        "smooth_windows": int(rule["smooth_windows"]),
                        "min_alarm_windows": int(
                            rule["min_alarm_windows"]
                        ),
                        **result.to_dict(),
                    }
                )
        print(f"finished {subject}", flush=True)

    folds = pd.DataFrame(fold_rows)
    recipes = pd.DataFrame(recipe_rows)
    folds.to_csv(
        OUTPUT_ROOT / "folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    recipes.to_csv(
        OUTPUT_ROOT / "recipes.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary_rows = []
    for (method, budget), group in folds.groupby(["method", "budget"]):
        summary_rows.append(
            {
                "method": method,
                "budget": budget,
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
        OUTPUT_ROOT / "pooled.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
