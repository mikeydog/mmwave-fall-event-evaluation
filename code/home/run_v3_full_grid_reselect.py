"""Re-select full-grid donor rules from saved predictions with an extended
high-threshold grid, without retraining.

The original full-grid benchmark maxed the threshold grid at 0.95.  For some
held-out subjects no rule then met the 2/h budget once all unlabeled candidate
windows were decoded.  This script evaluates the saved validation/test
predictions with thresholds through 0.99 and writes a separate result root.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_mmadl_hgb_geometry_nested as nested
from run_mmadl_hgb_geometry_nested import EVENT_SUMMARY
from run_mmadl_rf_geometry_delayed import (
    MANIFEST,
    SEQUENCE_ROOT,
    STRIDE_FRAMES,
    WINDOW_FRAMES,
)
from run_v3_classifier_benchmark_1s import (
    SHOTS_PER_DONOR,
    decode_test_predictions,
    select_rule,
)
from run_v3_full_grid_benchmark_1s import annotate_false_alarms


ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_full_grid_benchmark_1s_backward"
)
OUTPUT_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_full_grid_benchmark_1s_backward_extended"
)
MODELS = ("rf", "lr", "hgb", "xgb")
WEIGHTS = (1.0, 3.0, 10.0, 30.0)
BUDGETS = (0.1, 0.25, 0.5, 1.0, 2.0)
EXTENDED_THRESHOLDS = tuple(
    np.round(np.arange(0.10, 0.96, 0.05), 2)
) + (0.96, 0.97, 0.98, 0.99)


def home_labels() -> tuple[pd.DataFrame, dict[str, object]]:
    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    home_events = events.loc[events["dataset"] == "mm-ADL-Home"]
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == "mm-ADL-Home"]
    frames = []
    for item in manifest.itertuples(index=False):
        with np.load(
            SEQUENCE_ROOT / "mm-ADL-Home" / f"{item.recording_id}.npz"
        ) as data:
            base_binary = data["binary_label"].astype(np.int8)
            timestamps = data["timestamp"].astype(np.float64)
        starts = np.arange(
            0,
            len(timestamps) - WINDOW_FRAMES + 1,
            STRIDE_FRAMES,
            dtype=np.int64,
        )
        ends = starts + WINDOW_FRAMES - 1
        extended = np.zeros(len(timestamps), dtype=np.bool_)
        for event in home_events.loc[
            home_events["recording_id"] == item.recording_id
        ].itertuples(index=False):
            extended |= (
                (timestamps >= event.start_time_s)
                & (timestamps < event.end_time_s + 1.0)
            )
        labels = np.full(len(timestamps), -1, dtype=np.int8)
        labels[base_binary == 0] = 0
        labels[extended] = 1
        frames.append(
            pd.DataFrame(
                {
                    "recording_id": item.recording_id,
                    "window_end_time": timestamps[ends],
                    "label": labels[ends],
                }
            )
        )
    return pd.concat(frames, ignore_index=True), {
        "manifest": manifest,
        "home_events": home_events,
        "events": events,
    }


def fold_ids(
    manifest: pd.DataFrame,
    home_events: pd.DataFrame,
    subject: str,
) -> tuple[list[str], list[str], list[str]]:
    subjects = sorted(manifest["subject_id"].unique())
    donors = [value for value in subjects if value != subject]
    calibration_ids = []
    validation_ids = []
    for donor in donors:
        donor_ids = manifest.loc[
            manifest["subject_id"] == donor, "recording_id"
        ].tolist()
        calibration_id = next(
            recording
            for recording in donor_ids
            if len(
                home_events.loc[
                    home_events["recording_id"] == recording
                ]
            )
            >= SHOTS_PER_DONOR
        )
        calibration_ids.append(calibration_id)
        validation_ids.extend(
            recording
            for recording in donor_ids
            if recording != calibration_id
        )
    splits = pd.read_csv(
        ROOT
        / "04_Experiments"
        / "mmadl_fall_v2"
        / "data_audit_backward"
        / "mmadl_split_assignments.csv",
        encoding="utf-8-sig",
    )
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]
    test_ids = list(
        splits.loc[
            (splits["heldout_group"] == subject)
            & (splits["assigned_split"] == "test"),
            "recording_id",
        ]
    )
    return calibration_ids, validation_ids, test_ids


def aggregate(rows: pd.DataFrame) -> dict[str, object]:
    detected = int(rows["detected_events"].sum())
    events = int(rows["events"].sum())
    false_alarms = int(rows["false_alarm_episodes"].sum())
    hours = float(rows["test_hours"].sum())
    return {
        "events": events,
        "detected_events": detected,
        "event_recall": detected / events,
        "false_alarm_episodes": false_alarms,
        "test_hours": hours,
        "false_alarms_per_hour": false_alarms / hours,
        "median_subject_delay_s": float(
            rows["median_detection_delay_s"].median()
        ),
        "median_subject_decision_delay_s": float(
            rows["median_decision_delay_s"].median()
        ),
    }


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    nested.GRID_THRESHOLDS = np.asarray(EXTENDED_THRESHOLDS, dtype=float)
    labels, info = home_labels()
    manifest = info["manifest"]
    home_events = info["home_events"]
    subjects = sorted(manifest["subject_id"].unique())
    duration_lookup = (
        manifest.set_index("recording_id")["grid_frames"] / 20.0
    ).to_dict()
    full_recording = labels["recording_id"].to_numpy(object)

    fold_rows = []
    event_rows = []
    false_rows = []
    recipe_rows = []
    for subject in subjects:
        calibration_ids, validation_ids, test_ids = fold_ids(
            manifest, home_events, subject
        )
        validation_events = home_events.loc[
            home_events["recording_id"].isin(validation_ids)
        ]
        test_events = home_events.loc[
            home_events["recording_id"].isin(test_ids)
        ]
        validation_lookup = {
            recording: group.sort_values("start_time_s")
            for recording, group in validation_events.groupby("recording_id")
        }
        validation_hours = sum(
            duration_lookup[recording] for recording in validation_ids
        ) / 3600.0
        test_hours = sum(
            duration_lookup[recording] for recording in test_ids
        ) / 3600.0
        for model in MODELS:
            candidates = []
            for weight in WEIGHTS:
                path = (
                    SOURCE_ROOT
                    / "predictions"
                    / model
                    / subject
                    / f"weight_{weight:g}_validation.csv"
                )
                predictions = pd.read_csv(path, encoding="utf-8-sig")
                grid = nested.evaluate_grid(
                    predictions,
                    validation_lookup,
                    validation_hours,
                )
                grid["calibration_weight"] = weight
                candidates.append(
                    {
                        "calibration_weight": weight,
                        "validation_grid": grid,
                    }
                )
            combined = pd.concat(
                [item["validation_grid"] for item in candidates],
                ignore_index=True,
            )
            for budget in BUDGETS:
                selected = select_rule(
                    combined,
                    budget,
                    "point",
                    int(len(validation_events)),
                )
                if selected is None:
                    print(
                        f"{model} {subject}: no rule at {budget:g}/hour",
                        flush=True,
                    )
                    continue
                weight = float(selected["calibration_weight"])
                test_path = (
                    SOURCE_ROOT
                    / "predictions"
                    / model
                    / subject
                    / f"weight_{weight:g}_test.csv"
                )
                test_predictions = pd.read_csv(
                    test_path, encoding="utf-8-sig"
                )
                metrics, fold_events, fold_false = decode_test_predictions(
                    test_predictions,
                    test_events,
                    test_hours,
                    selected,
                    model,
                    subject,
                    budget,
                    weight,
                )
                annotate_false_alarms(
                    fold_false,
                    labels["label"].to_numpy(),
                    labels["window_end_time"].to_numpy(float),
                    full_recording,
                )
                fold_rows.append(
                    {
                        "model": model,
                        "test_subject": subject,
                        "budget": budget,
                        "setting": "full_grid",
                        **metrics,
                    }
                )
                event_rows.extend(fold_events)
                false_rows.extend(fold_false)
                recipe_rows.append(
                    {
                        "model": model,
                        "test_subject": subject,
                        "budget": budget,
                        "calibration_weight": weight,
                        "threshold": float(selected["threshold"]),
                        "smooth_windows": int(selected["smooth_windows"]),
                        "min_alarm_windows": int(
                            selected["min_alarm_windows"]
                        ),
                        "validation_event_recall": float(
                            selected["event_recall"]
                        ),
                        "validation_false_alarms_per_hour": float(
                            selected["false_alarms_per_hour"]
                        ),
                    }
                )
        print(f"reselect finished {subject}", flush=True)

    folds = pd.DataFrame(fold_rows)
    events = pd.DataFrame(event_rows)
    false_alarms = pd.DataFrame(false_rows)
    folds.to_csv(OUTPUT_ROOT / "folds.csv", index=False, encoding="utf-8-sig")
    events.to_csv(OUTPUT_ROOT / "events.csv", index=False, encoding="utf-8-sig")
    false_alarms.to_csv(
        OUTPUT_ROOT / "false_alarms.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(recipe_rows).to_csv(
        OUTPUT_ROOT / "recipes.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary_rows = []
    for (model, budget), group in folds.groupby(
        ["model", "budget"], sort=True
    ):
        row = aggregate(group)
        row["model"] = model
        row["budget"] = budget
        summary_rows.append(row)
    pd.DataFrame(summary_rows).sort_values(
        ["model", "budget"]
    ).to_csv(
        OUTPUT_ROOT / "summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metadata = {
        "protocol": "full-grid continuous decoding with extended threshold grid",
        "thresholds": [float(value) for value in EXTENDED_THRESHOLDS],
        "source_root": str(SOURCE_ROOT),
        "false_alarm_policy": (
            "All alarms outside annotated fall intervals count as false alarms; "
            "false_alarm rows also record whether the alarm had known-negative "
            "windows and how many windows were unknown."
        ),
        "selection_policy": "point",
        "budgets": list(BUDGETS),
    }
    (OUTPUT_ROOT / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        pd.read_csv(OUTPUT_ROOT / "summary.csv").to_string(index=False)
    )


if __name__ == "__main__":
    main()
