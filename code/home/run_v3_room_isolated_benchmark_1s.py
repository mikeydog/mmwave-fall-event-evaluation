from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import run_mmadl_hgb_geometry_nested as nested
from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    RECORDING_SUMMARY,
)
from run_mmadl_rf_geometry_delayed import load_delayed_dataset
from run_v3_classifier_benchmark_1s import (
    enumerated_cluster_interval,
    decode_test_predictions,
    exact_result,
    fit_predict_many,
    select_rule,
    wilson_interval,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_room_isolated_nested_1s"
)
POST_EVENT_SECONDS = 1.0
MIN_EVENTS = 10


def poisson_cdf(count: int, rate: float) -> float:
    term = math.exp(-rate)
    total = term
    for index in range(1, count + 1):
        term *= rate / index
        total += term
    return total


def poisson_exact_interval(
    count: int,
    alpha: float = 0.05,
) -> tuple[float, float]:
    tail = alpha / 2.0
    lower = 0.0
    if count > 0:
        left = 0.0
        right = float(count + 20)
        for _ in range(100):
            middle = (left + right) / 2.0
            if 1.0 - poisson_cdf(count - 1, middle) < tail:
                left = middle
            else:
                right = middle
        lower = (left + right) / 2.0
    left = 0.0
    right = float(count + 20)
    for _ in range(100):
        middle = (left + right) / 2.0
        if poisson_cdf(count, middle) > tail:
            left = middle
        else:
            right = middle
    return lower, (left + right) / 2.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=("rf", "lr", "hgb", "xgb"),
        default="hgb",
    )
    parser.add_argument(
        "--calibration-weights",
        default="1,3,10,30",
    )
    parser.add_argument("--donor-budget", type=float, default=2.0)
    parser.add_argument("--selection-policy", default="point")
    parser.add_argument(
        "--donor-room-policy",
        choices=("disjoint", "shared"),
        default="disjoint",
        help=(
            "disjoint excludes the test room from donor training and "
            "validation; shared uses the same per-recording protocol while "
            "allowing donor records from the test room."
        ),
    )
    parser.add_argument(
        "--donor-room",
        default=None,
        help=(
            "Restrict donor calibration recordings to this room. Validation "
            "uses donor recordings from rooms other than the test room."
        ),
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = tuple(
        float(value)
        for value in args.calibration_weights.split(",")
        if value.strip()
    )
    args.output.mkdir(parents=True, exist_ok=True)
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
    duration_lookup = (
        target["manifest"].set_index("recording_id")["grid_frames"] / 20.0
    ).to_dict()
    manifest = target["manifest"].copy()
    recording_id = np.asarray(target["recording_id"])
    target_features = np.asarray(target["features"])
    target_labels = np.asarray(target["target"])
    target_window_end = np.asarray(target["window_end_time"])
    fold_rows = []
    event_rows = []
    false_alarm_rows = []
    recipe_rows = []

    for test_row in manifest.itertuples(index=False):
        test_id = test_row.recording_id
        subject = test_row.subject_id
        test_room = test_row.room_id
        donors = [
            value
            for value in sorted(manifest["subject_id"].unique())
            if value != subject
        ]
        calibration_ids = []
        validation_ids = []
        for donor in donors:
            donor_rows = manifest.loc[manifest["subject_id"] == donor]
            if args.donor_room_policy == "disjoint":
                donor_rows = donor_rows.loc[
                    donor_rows["room_id"] != test_room
                ]
            calibration_rows = donor_rows
            validation_rows = donor_rows
            if args.donor_room:
                calibration_rows = donor_rows.loc[
                    donor_rows["room_id"] == args.donor_room
                ]
                validation_rows = donor_rows.loc[
                    (donor_rows["room_id"] != test_room)
                    & (donor_rows["room_id"] != args.donor_room)
                ]
            calibration_eligible = [
                row.recording_id
                for row in calibration_rows.itertuples(index=False)
                if len(
                    home_events.loc[
                        home_events["recording_id"] == row.recording_id
                    ]
                )
                >= MIN_EVENTS
            ]
            if not calibration_eligible:
                if args.donor_room:
                    continue
                raise ValueError(
                    f"{test_id}: donor {donor} has no eligible "
                    f"recording under {args.donor_room_policy}"
                    + (
                        f" / donor room {args.donor_room}"
                        if args.donor_room
                        else ""
                    )
                )
            calibration_id = calibration_eligible[0]
            calibration_ids.append(calibration_id)
            validation_ids.extend(
                row.recording_id
                for row in validation_rows.itertuples(index=False)
                if row.recording_id != calibration_id
                and len(
                    home_events.loc[
                        home_events["recording_id"] == row.recording_id
                    ]
                )
                >= MIN_EVENTS
            )
        if not calibration_ids:
            raise ValueError(
                f"{test_id}: no eligible donor recording under "
                f"{args.donor_room_policy}"
                + (f" / donor room {args.donor_room}" if args.donor_room else "")
            )
        calibration_mask = np.isin(recording_id, calibration_ids)
        validation_mask = np.isin(recording_id, validation_ids)
        test_mask = recording_id == test_id
        validation_events = home_events.loc[
            home_events["recording_id"].isin(validation_ids)
        ]
        test_events = home_events.loc[
            home_events["recording_id"] == test_id
        ].sort_values("start_time_s")
        validation_lookup = {
            recording: group.sort_values("start_time_s")
            for recording, group in validation_events.groupby("recording_id")
        }
        validation_hours = sum(
            duration_lookup[recording] for recording in validation_ids
        ) / 3600.0
        test_hours = duration_lookup[test_id] / 3600.0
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
        candidates = []
        for weight in weights:
            sample_weight = np.ones(len(train_target), dtype=np.float32)
            sample_weight[-int(calibration_mask.sum()) :] = weight
            (
                validation_scores,
                test_scores,
            ), model_spec = fit_predict_many(
                args.model,
                train_features,
                train_target,
                sample_weight,
                (
                    target_features[validation_mask],
                    target_features[test_mask],
                ),
            )
            validation_predictions = pd.DataFrame(
                {
                    "recording_id": recording_id[validation_mask],
                    "window_end_time": target_window_end[validation_mask],
                    "score": validation_scores,
                }
            )
            test_predictions = pd.DataFrame(
                {
                    "recording_id": recording_id[test_mask],
                    "window_end_time": target_window_end[test_mask],
                    "score": test_scores,
                }
            )
            validation_grid = nested.evaluate_grid(
                validation_predictions,
                validation_lookup,
                validation_hours,
            )
            test_grid = nested.evaluate_grid(
                test_predictions,
                {test_id: test_events},
                test_hours,
            )
            validation_grid["calibration_weight"] = weight
            candidates.append(
                {
                    "weight": weight,
                    "validation_grid": validation_grid,
                    "test_grid": test_grid,
                    "test_predictions": test_predictions,
                }
            )
        combined_grid = pd.concat(
            [
                candidate["validation_grid"]
                for candidate in candidates
            ],
            ignore_index=True,
        )
        selected = select_rule(
            combined_grid,
            args.donor_budget,
            args.selection_policy,
            int(len(validation_events)),
        )
        if selected is None:
            raise ValueError(
                f"{test_id}: no room-isolated donor rule at "
                f"{args.donor_budget:g}/hour"
            )
        weight = float(selected["calibration_weight"])
        candidate = next(
            value for value in candidates if value["weight"] == weight
        )
        prediction_dir = args.output / "predictions" / test_id
        prediction_dir.mkdir(parents=True, exist_ok=True)
        test_predictions = candidate["test_predictions"]
        test_predictions.to_csv(
            prediction_dir / "test.csv",
            index=False,
            encoding="utf-8-sig",
        )
        exact = exact_result(candidate["test_grid"], selected)
        metrics, decoded_events, decoded_false = decode_test_predictions(
            test_predictions,
            test_events,
            test_hours,
            selected,
            args.model,
            subject,
            args.donor_budget,
            weight,
        )
        if (
            metrics["detected_events"] != int(exact["detected_events"])
            or metrics["false_alarm_episodes"]
            != int(exact["false_alarm_episodes"])
        ):
            raise ValueError(f"{test_id}: detailed decoding mismatch")
        fold_rows.append(
            {
                "model": args.model,
                "test_subject": subject,
                "test_recording": test_id,
                "test_room": test_room,
                "donor_budget": args.donor_budget,
                "calibration_weight": weight,
                "threshold": float(selected["threshold"]),
                "smooth_windows": int(selected["smooth_windows"]),
                "min_alarm_windows": int(selected["min_alarm_windows"]),
                "calibration_recordings": ";".join(calibration_ids),
                "validation_recordings": ";".join(validation_ids),
                **metrics,
            }
        )
        recipe_rows.append(
            {
                "test_subject": subject,
                "test_recording": test_id,
                "test_room": test_room,
                "calibration_weight": weight,
                **selected.to_dict(),
            }
        )
        event_rows.extend(decoded_events)
        false_alarm_rows.extend(decoded_false)
        print(f"finished {test_id}", flush=True)

    folds = pd.DataFrame(fold_rows)
    events = pd.DataFrame(event_rows)
    false_alarms = pd.DataFrame(false_alarm_rows)
    recipes = pd.DataFrame(recipe_rows)
    folds.to_csv(
        args.output / "folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    events.to_csv(
        args.output / "events.csv",
        index=False,
        encoding="utf-8-sig",
    )
    false_alarms.to_csv(
        args.output / "false_alarms.csv",
        index=False,
        encoding="utf-8-sig",
    )
    recipes.to_csv(
        args.output / "recipes.csv",
        index=False,
        encoding="utf-8-sig",
    )
    subject_folds = (
        folds.groupby("test_subject", as_index=False)
        .agg(
            events=("events", "sum"),
            detected_events=("detected_events", "sum"),
            false_alarm_episodes=("false_alarm_episodes", "sum"),
            test_hours=("test_hours", "sum"),
        )
    )
    cluster_recall = enumerated_cluster_interval(
        subject_folds,
        "event_recall",
    )
    cluster_false = enumerated_cluster_interval(
        subject_folds,
        "false_alarms_per_hour",
    )
    detected = int(folds["detected_events"].sum())
    total_events = int(folds["events"].sum())
    false_count = int(folds["false_alarm_episodes"].sum())
    total_hours = float(folds["test_hours"].sum())
    poisson_low, poisson_high = poisson_exact_interval(false_count)
    reported_events = events.loc[events["detected"]]
    summary = pd.DataFrame(
        [
            {
                "protocol": (
                    f"{args.donor_room_policy} donor-room policy; "
                    "per-recording nested weight and rule selection"
                ),
                "model": args.model,
                "test_subjects": int(folds["test_subject"].nunique()),
                "test_recordings": int(folds["test_recording"].nunique()),
                "events": total_events,
                "detected_events": detected,
                "event_recall": detected / total_events,
                "event_recall_wilson_95ci_low": wilson_interval(
                    detected,
                    total_events,
                )[0],
                "event_recall_wilson_95ci_high": wilson_interval(
                    detected,
                    total_events,
                )[1],
                "event_recall_subject_cluster_pct_low": cluster_recall[0],
                "event_recall_subject_cluster_pct_high": cluster_recall[1],
                "false_alarm_episodes": false_count,
                "test_hours": total_hours,
                "false_alarms_per_hour": false_count / total_hours,
                "false_alarms_per_hour_subject_cluster_pct_low": (
                    cluster_false[0]
                ),
                "false_alarms_per_hour_subject_cluster_pct_high": (
                    cluster_false[1]
                ),
                "false_alarm_poisson_95ci_low": poisson_low / total_hours,
                "false_alarm_poisson_95ci_high": poisson_high / total_hours,
                "median_candidate_delay_s": float(
                    reported_events["detection_delay_s"].median()
                ),
                "median_decision_delay_s": float(
                    reported_events["decision_delay_s"].median()
                ),
            }
        ]
    )
    summary.to_csv(
        args.output / "pooled.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metadata = {
        "model": args.model,
        "post_event_seconds": POST_EVENT_SECONDS,
        "donor_budget": args.donor_budget,
        "calibration_weights": list(weights),
        "selection_policy": args.selection_policy,
        "donor_room_policy": args.donor_room_policy,
        "room_isolation": args.donor_room_policy == "disjoint",
        "donor_room": args.donor_room,
        "validation_excludes_calibration_room": bool(args.donor_room),
        "warning": (
            "Compare shared and disjoint policies only when both use the "
            "same 14-record folds and per-recording rule selection. The "
            "source domain remains mm-ADL."
        ),
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
