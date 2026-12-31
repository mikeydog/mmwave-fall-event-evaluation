from __future__ import annotations

"""Audit continuous decoding on the complete 20 FPS candidate-window grid.

The normal protocol loads only windows whose terminal frame has a known
binary label.  This audit keeps the same training, calibration weights and
alarm rules, then compares:

  retained  - only labelled test windows, as in the main benchmark
  full_grid - every 40-frame/4-frame-stride candidate window in the test
              recordings, including windows whose terminal frame is unlabelled

Unlabelled windows are used for TEST DECODING ONLY.  Training and validation
still use labelled windows from load_delayed_dataset.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from run_mmadl_hgb_geometry_nested import SPLIT_ASSIGNMENTS
from run_mmadl_rf_baseline import WINDOW_FRAMES, summarize_windows
from run_mmadl_rf_geometry_delayed import (
    EVENTS,
    MANIFEST,
    POST_EVENT_SECONDS,
    ROOT,
    SEQUENCE_ROOT,
    STRIDE_FRAMES,
    load_delayed_dataset,
)
from run_v3_classifier_benchmark_1s import (
    SHOTS_PER_DONOR,
    decode_test_predictions,
    fit_predict_many,
)


BUDGET = 2.0
SEED = 42
MODELS = ["rf", "lr", "hgb", "xgb"]
DEFAULT_OUTPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_full_grid_audit_1s_backward"
)
DEFAULT_BENCHMARK = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_protocol_benchmark_1s_backward"
)


def load_all_windows(dataset: str, events: pd.DataFrame) -> dict[str, object]:
    """Load every candidate window, retaining windows with label -1."""
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == dataset]
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    recording_ids: list[str] = []
    window_end_times: list[np.ndarray] = []

    for item in manifest.itertuples(index=False):
        with np.load(
            SEQUENCE_ROOT / dataset / f"{item.recording_id}.npz"
        ) as data:
            frame_features = data["features"].astype(np.float32)
            observed = data["observed_mask"].astype(np.bool_)
            base_binary = data["binary_label"].astype(np.int8)
            timestamps = data["timestamp"].astype(np.float64)

            starts = np.arange(
                0,
                len(timestamps) - WINDOW_FRAMES + 1,
                STRIDE_FRAMES,
                dtype=np.int64,
            )
            ends = starts + WINDOW_FRAMES - 1
            extended_positive = np.zeros(len(timestamps), dtype=np.bool_)
            recording_events = events.loc[
                events["recording_id"] == item.recording_id
            ]
            for event in recording_events.itertuples(index=False):
                extended_positive |= (
                    (timestamps >= event.start_time_s)
                    & (timestamps < event.end_time_s + POST_EVENT_SECONDS)
                )
            extended_binary = np.full(len(timestamps), -1, dtype=np.int8)
            extended_binary[base_binary == 0] = 0
            extended_binary[extended_positive] = 1
            window_labels = extended_binary[ends]

            window_features = summarize_windows(
                frame_features,
                observed,
                starts,
                ends,
            )
            features.append(window_features)
            labels.append(window_labels)
            recording_ids.extend([item.recording_id] * len(starts))
            window_end_times.append(timestamps[ends])

    return {
        "manifest": manifest,
        "features": np.concatenate(features),
        "target": np.concatenate(labels),
        "recording_id": np.asarray(recording_ids, dtype=object),
        "window_end_time": np.concatenate(window_end_times),
    }


def build_folds(
    target: dict[str, object],
    target_events: pd.DataFrame,
) -> list[dict[str, object]]:
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]
    subjects = sorted(target["manifest"]["subject_id"].unique())
    folds: list[dict[str, object]] = []

    for subject in subjects:
        donors = [value for value in subjects if value != subject]
        calibration_ids: list[str] = []
        validation_ids: list[str] = []
        for donor in donors:
            donor_ids = (
                target["manifest"]
                .loc[
                    target["manifest"]["subject_id"] == donor,
                    "recording_id",
                ]
                .tolist()
            )
            calibration_id = next(
                recording
                for recording in donor_ids
                if len(
                    target_events.loc[
                        target_events["recording_id"] == recording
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

        test_ids = list(
            splits.loc[
                (splits["heldout_group"] == subject)
                & (splits["assigned_split"] == "test"),
                "recording_id",
            ]
        )
        folds.append(
            {
                "subject": subject,
                "calibration_ids": calibration_ids,
                "validation_ids": validation_ids,
                "test_ids": test_ids,
            }
        )
    return folds


def aggregate(
    folds: pd.DataFrame,
    events: pd.DataFrame,
    setting: str,
) -> pd.DataFrame:
    rows = []
    setting_folds = folds.loc[folds["setting"] == setting]
    for model, group in setting_folds.groupby("model"):
        detected = int(group["detected_events"].sum())
        total = int(group["events"].sum())
        false_alarms = int(group["false_alarm_episodes"].sum())
        hours = float(group["test_hours"].sum())
        rows.append(
            {
                "setting": setting,
                "model": model,
                "budget": BUDGET,
                "events": total,
                "detected_events": detected,
                "event_recall": detected / total if total else math.nan,
                "false_alarm_episodes": false_alarms,
                "test_hours": hours,
                "false_alarms_per_hour": false_alarms / hours if hours else math.nan,
                "median_detection_delay_s": float(
                    group["median_detection_delay_s"].median()
                ),
                "median_decision_delay_s": float(
                    group["median_decision_delay_s"].median()
                ),
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Audit output directory.",
    )
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK,
        help="Benchmark directory containing recipes.csv and folds.csv.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=MODELS,
        choices=MODELS,
        help="Models to audit at budget 2.0.",
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="Rebuild summary_audit.csv from existing folds/events CSVs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    prediction_root = args.output / "full_grid_predictions"
    prediction_root.mkdir(parents=True, exist_ok=True)

    if args.summarize_only:
        folds_df = pd.read_csv(
            args.output / "folds_audit.csv",
            encoding="utf-8-sig",
        )
        events_df = pd.read_csv(
            args.output / "events_audit.csv",
            encoding="utf-8-sig",
        )
        summary_df = pd.concat(
            [
                aggregate(folds_df, events_df, "retained"),
                aggregate(folds_df, events_df, "full_grid"),
            ],
            ignore_index=True,
        )
        summary_df.to_csv(
            args.output / "summary_audit.csv",
            index=False,
            encoding="utf-8-sig",
        )
        print(summary_df.to_string(index=False))
        return

    all_events = pd.read_csv(EVENTS, encoding="utf-8-sig")
    source_events = all_events.loc[all_events["dataset"] == "mm-ADL"].copy()
    target_events = all_events.loc[all_events["dataset"] == "mm-ADL-Home"].copy()

    source = load_delayed_dataset("mm-ADL", source_events)
    target = load_delayed_dataset("mm-ADL-Home", target_events)
    target_all = load_all_windows("mm-ADL-Home", target_events)

    recipes = pd.read_csv(args.benchmark / "recipes.csv", encoding="utf-8-sig")
    recipes = recipes.loc[
        np.isclose(recipes["budget"].to_numpy(float), BUDGET)
        & (recipes["selection_policy"] == "point")
    ]
    reference_folds = pd.read_csv(
        args.benchmark / "folds.csv",
        encoding="utf-8-sig",
    )
    reference_folds = reference_folds.loc[
        np.isclose(reference_folds["budget"].to_numpy(float), BUDGET)
    ]

    recording_id = np.asarray(target["recording_id"], dtype=object)
    target_features = np.asarray(target["features"], dtype=np.float32)
    target_labels = np.asarray(target["target"])
    target_window_end = np.asarray(target["window_end_time"], dtype=float)
    all_recording_id = np.asarray(target_all["recording_id"], dtype=object)
    all_features = np.asarray(target_all["features"], dtype=np.float32)
    all_window_end = np.asarray(target_all["window_end_time"], dtype=float)

    fold_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    false_alarm_rows: list[dict[str, object]] = []
    metadata: dict[str, object] = {
        "audit": "full 20 FPS candidate-window continuous decoding",
        "budget": BUDGET,
        "comparison": ["retained_labelled_windows", "full_candidate_grid"],
        "training": "same source+donor calibration training as main benchmark",
        "train_validation": "labelled windows only",
        "test": "retained vs all candidate windows",
        "models": args.models,
    }

    folds = build_folds(target, target_events)
    duration_lookup = (
        target["manifest"].set_index("recording_id")["grid_frames"] / 20.0
    ).to_dict()

    for fold in folds:
        subject = str(fold["subject"])
        calibration_mask = np.isin(recording_id, fold["calibration_ids"])
        validation_mask = np.isin(recording_id, fold["validation_ids"])
        test_mask = np.isin(recording_id, fold["test_ids"])
        all_test_mask = np.isin(all_recording_id, fold["test_ids"])
        test_hours = (
            sum(duration_lookup[recording] for recording in fold["test_ids"])
            / 3600.0
        )
        test_events = target_events.loc[
            target_events["recording_id"].isin(fold["test_ids"])
        ].copy()

        train_features = np.concatenate(
            [
                np.asarray(source["features"]),
                target_features[calibration_mask],
            ]
        )
        train_target = np.concatenate(
            [
                np.asarray(source["target"]),
                target_labels[calibration_mask],
            ]
        )

        for model in args.models:
            recipe_rows = recipes.loc[
                (recipes["model"] == model)
                & (recipes["test_subject"] == subject)
            ]
            if len(recipe_rows) != 1:
                raise RuntimeError(
                    f"Expected one budget-2.0 point recipe for {model}/{subject}, "
                    f"got {len(recipe_rows)}"
                )
            rule = recipe_rows.iloc[0]
            calibration_weight = float(rule["calibration_weight"])
            sample_weight = np.ones(len(train_target), dtype=np.float32)
            sample_weight[-int(calibration_mask.sum()) :] = calibration_weight

            (baseline_scores, full_scores), _ = fit_predict_many(
                model,
                train_features,
                train_target,
                sample_weight,
                (
                    target_features[test_mask],
                    all_features[all_test_mask],
                ),
                seed=args.seed,
            )

            baseline_predictions = pd.DataFrame(
                {
                    "recording_id": recording_id[test_mask],
                    "window_end_time": target_window_end[test_mask],
                    "score": baseline_scores,
                }
            )
            full_predictions = pd.DataFrame(
                {
                    "recording_id": all_recording_id[all_test_mask],
                    "window_end_time": all_window_end[all_test_mask],
                    "score": full_scores,
                }
            )
            full_predictions.to_csv(
                prediction_root / f"{model}_{subject}_full_test.csv",
                index=False,
                encoding="utf-8-sig",
            )

            for setting, predictions in (
                ("retained", baseline_predictions),
                ("full_grid", full_predictions),
            ):
                metrics, rows, alarms = decode_test_predictions(
                    predictions,
                    test_events,
                    test_hours,
                    rule,
                    model,
                    subject,
                    BUDGET,
                    calibration_weight,
                )
                metrics.update(
                    {
                        "setting": setting,
                        "model": model,
                        "test_subject": subject,
                        "budget": BUDGET,
                        "selection_policy": "point",
                        "calibration_weight": calibration_weight,
                        "threshold": float(rule["threshold"]),
                        "smooth_windows": int(rule["smooth_windows"]),
                        "min_alarm_windows": int(rule["min_alarm_windows"]),
                        "test_windows": int(len(predictions)),
                        "unlabelled_test_windows": int(
                            len(predictions)
                            - len(baseline_predictions)
                        )
                        if setting == "full_grid"
                        else 0,
                    }
                )
                fold_rows.append(metrics)
                for row in rows:
                    row["setting"] = setting
                    event_rows.append(row)
                for row in alarms:
                    row["setting"] = setting
                    false_alarm_rows.append(row)
            print(
                f"{model}/{subject}: "
                f"retained={fold_rows[-2]['detected_events']}/"
                f"{fold_rows[-2]['events']}, "
                f"full={fold_rows[-1]['detected_events']}/"
                f"{fold_rows[-1]['events']}"
            )

    folds_df = pd.DataFrame(fold_rows)
    events_df = pd.DataFrame(event_rows)
    false_alarms_df = pd.DataFrame(false_alarm_rows)

    reference_columns = reference_folds.loc[
        :,
        [
            "model",
            "test_subject",
            "detected_events",
            "event_recall",
            "false_alarm_episodes",
            "false_alarms_per_hour",
        ],
    ].rename(
        columns={
            "detected_events": "reference_detected_events",
            "event_recall": "reference_event_recall",
            "false_alarm_episodes": "reference_false_alarm_episodes",
            "false_alarms_per_hour": "reference_false_alarms_per_hour",
        }
    )
    folds_df = folds_df.merge(
        reference_columns,
        on=["model", "test_subject"],
        how="left",
    )

    summary_parts = [
        aggregate(folds_df, events_df, "retained"),
        aggregate(folds_df, events_df, "full_grid"),
    ]
    summary_df = pd.concat(summary_parts, ignore_index=True)

    folds_df.to_csv(
        args.output / "folds_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    events_df.to_csv(
        args.output / "events_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    false_alarms_df.to_csv(
        args.output / "false_alarms_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary_df.to_csv(
        args.output / "summary_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
