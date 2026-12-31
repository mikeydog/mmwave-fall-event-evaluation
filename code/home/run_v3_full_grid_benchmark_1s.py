"""Full-grid continuous benchmark.

The full-grid protocol keeps the existing training/calibration data and
retained labels, but uses every 40-frame/4-frame-stride Home candidate
window for validation and test.  Calibration weight and alarm rules are
re-selected on the full-grid validation recordings; the test recordings
are decoded on the full-grid sequence.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import run_mmadl_hgb_geometry_nested as nested
from run_mmadl_hgb_geometry_nested import EVENT_SUMMARY, SPLIT_ASSIGNMENTS
from run_mmadl_rf_baseline import summarize_windows
from run_mmadl_rf_geometry_delayed import (
    MANIFEST,
    POST_EVENT_SECONDS,
    SEQUENCE_ROOT,
    STRIDE_FRAMES,
    load_delayed_dataset,
)
from run_v3_classifier_benchmark_1s import (
    EXPECTED_FEATURES,
    SHOTS_PER_DONOR,
    decode_test_predictions,
    exact_result,
    fit_predict_many,
    parse_csv_numbers,
    select_rule,
    summarize,
)
from run_v3_full_grid_audit_1s import load_all_windows


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_full_grid_benchmark_1s_backward"
)
DEFAULT_BENCHMARK = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_protocol_benchmark_1s_backward"
)
WINDOW_FRAMES = 40
GRID_FPS = 20.0


def annotate_false_alarms(
    rows: list[dict[str, object]],
    full_labels: np.ndarray,
    full_ends: np.ndarray,
    full_recordings: np.ndarray,
) -> None:
    lookup: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for recording in np.unique(full_recordings):
        mask = full_recordings == recording
        lookup[str(recording)] = (
            full_ends[mask].astype(float),
            full_labels[mask].astype(int),
        )
    for row in rows:
        recording = str(row["recording_id"])
        ends, labels = lookup[recording]
        start = float(row["alarm_start_time"])
        end = float(row["alarm_end_time"])
        mask = (ends >= start - 1e-6) & (ends <= end + 1e-6)
        selected = labels[mask]
        row["alarm_window_count"] = int(mask.sum())
        row["unknown_window_count"] = int((selected == -1).sum())
        row["negative_window_count"] = int((selected == 0).sum())
        row["positive_window_count"] = int((selected == 1).sum())
        row["alarm_only_unknown_windows"] = bool(
            mask.sum() > 0 and (selected == -1).all()
        )
        row["alarm_has_known_negative_windows"] = bool(
            (selected == 0).any()
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=DEFAULT_BENCHMARK,
        help="Retained benchmark supplying source LOSO reports.",
    )
    parser.add_argument("--models", default="rf,lr,hgb,xgb")
    parser.add_argument("--calibration-weights", default="1,3,10,30")
    parser.add_argument("--budgets", default="0.1,0.25,0.5,1,2")
    parser.add_argument("--source-budget", type=float, default=2.0)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument(
        "--selection-policy",
        choices=("point", "one_se"),
        default="point",
    )
    parser.add_argument(
        "--require-all-rules",
        action="store_true",
        help="Fail if any model/subject lacks a rule at any budget.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    methods = list(parse_csv_numbers(args.models, str))
    unknown = set(methods) - {"rf", "lr", "hgb", "xgb"}
    if unknown:
        raise ValueError(f"Unknown models: {sorted(unknown)}")
    calibration_weights = parse_csv_numbers(
        args.calibration_weights,
        float,
    )
    budgets = parse_csv_numbers(args.budgets, float)
    args.output.mkdir(parents=True, exist_ok=True)

    nested.POST_EVENT_SECONDS = POST_EVENT_SECONDS
    event_frame = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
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
    target_all = load_all_windows("mm-ADL-Home", event_frame.loc[
        event_frame["dataset"] == "mm-ADL-Home"
    ])

    if int(np.asarray(source["features"]).shape[1]) != EXPECTED_FEATURES:
        raise ValueError("Source feature dimension mismatch")
    if int(np.asarray(target_all["features"]).shape[1]) != EXPECTED_FEATURES:
        raise ValueError("Full-grid target feature dimension mismatch")
    if len(target_all["features"]) != 71_300:
        raise ValueError(
            f"Expected 71,300 Home candidate windows, got "
            f"{len(target_all['features'])}"
        )

    source_metadata = json.loads(
        (args.benchmark / "metadata.json").read_text(encoding="utf-8")
    )
    source_reports = {}
    for model in methods:
        source_reports[model] = {
            "metrics": source_metadata["source_loso"][model],
            "rule": (
                pd.Series(source_metadata["source_selected_rules"][model])
                if source_metadata["source_selected_rules"][model] is not None
                else None
            ),
        }

    home_events = event_frame.loc[
        event_frame["dataset"] == "mm-ADL-Home"
    ]
    recording_id = np.asarray(target["recording_id"], dtype=object)
    target_features = np.asarray(target["features"], dtype=np.float32)
    target_labels = np.asarray(target["target"])
    target_window_end = np.asarray(target["window_end_time"], dtype=float)

    full_recording_id = np.asarray(target_all["recording_id"], dtype=object)
    full_features = np.asarray(target_all["features"], dtype=np.float32)
    full_labels = np.asarray(target_all["target"], dtype=int)
    full_window_end = np.asarray(target_all["window_end_time"], dtype=float)
    duration_lookup = (
        target["manifest"].set_index("recording_id")["grid_frames"] / GRID_FPS
    ).to_dict()

    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]
    subjects = sorted(target["manifest"]["subject_id"].unique())

    fold_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    false_alarm_rows: list[dict[str, object]] = []
    recipe_rows: list[dict[str, object]] = []
    selection_rows: list[dict[str, object]] = []

    for subject in subjects:
        donors = [value for value in subjects if value != subject]
        calibration_ids: list[str] = []
        validation_ids: list[str] = []
        for donor in donors:
            donor_ids = (
                target["manifest"]
                .loc[target["manifest"]["subject_id"] == donor, "recording_id"]
                .tolist()
            )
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

        calibration_mask = np.isin(recording_id, calibration_ids)
        validation_mask = np.isin(full_recording_id, validation_ids)
        test_ids = list(
            splits.loc[
                (splits["heldout_group"] == subject)
                & (splits["assigned_split"] == "test"),
                "recording_id",
            ]
        )
        test_mask = np.isin(full_recording_id, test_ids)
        validation_hours = sum(
            duration_lookup[recording] for recording in validation_ids
        ) / 3600.0
        test_hours = sum(
            duration_lookup[recording] for recording in test_ids
        ) / 3600.0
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
        test_lookup = {
            recording: group.sort_values("start_time_s")
            for recording, group in test_events.groupby("recording_id")
        }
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

        for model in methods:
            candidates: list[dict[str, object]] = []
            for calibration_weight in calibration_weights:
                sample_weight = np.ones(len(train_target), dtype=np.float32)
                sample_weight[-int(calibration_mask.sum()) :] = (
                    calibration_weight
                )
                (
                    validation_scores,
                    test_scores,
                ), model_spec = fit_predict_many(
                    model,
                    train_features,
                    train_target,
                    sample_weight,
                    (
                        full_features[validation_mask],
                        full_features[test_mask],
                    ),
                    seed=args.model_seed,
                )
                validation_predictions = pd.DataFrame(
                    {
                        "recording_id": full_recording_id[validation_mask],
                        "window_end_time": full_window_end[validation_mask],
                        "score": validation_scores,
                    }
                )
                test_predictions = pd.DataFrame(
                    {
                        "recording_id": full_recording_id[test_mask],
                        "window_end_time": full_window_end[test_mask],
                        "score": test_scores,
                    }
                )
                prediction_dir = args.output / "predictions" / model / subject
                prediction_dir.mkdir(parents=True, exist_ok=True)
                validation_predictions.to_csv(
                    prediction_dir
                    / f"weight_{calibration_weight:g}_validation.csv",
                    index=False,
                    encoding="utf-8-sig",
                )
                test_predictions.to_csv(
                    prediction_dir
                    / f"weight_{calibration_weight:g}_test.csv",
                    index=False,
                    encoding="utf-8-sig",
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
                validation_grid["calibration_weight"] = calibration_weight
                candidates.append(
                    {
                        "calibration_weight": calibration_weight,
                        "validation_grid": validation_grid,
                        "test_grid": test_grid,
                        "model_spec": model_spec,
                    }
                )

            combined_grid = pd.concat(
                [
                    candidate["validation_grid"]
                    for candidate in candidates
                ],
                ignore_index=True,
            )
            for budget in budgets:
                selected = select_rule(
                    combined_grid,
                    budget,
                    args.selection_policy,
                    int(len(validation_events)),
                )
                if selected is None:
                    if not args.require_all_rules:
                        print(
                            f"{model} {subject}: no full-grid donor rule at "
                            f"{budget:g}/hour",
                            flush=True,
                        )
                        continue
                    raise ValueError(
                        f"{model} {subject}: no full-grid donor rule at "
                        f"{budget:g}/hour"
                    )
                calibration_weight = float(
                    selected["calibration_weight"]
                )
                candidate = next(
                    item
                    for item in candidates
                    if item["calibration_weight"] == calibration_weight
                )
                rule = selected
                test_predictions = pd.read_csv(
                    args.output
                    / "predictions"
                    / model
                    / subject
                    / f"weight_{calibration_weight:g}_test.csv",
                    encoding="utf-8-sig",
                )
                exact = exact_result(candidate["test_grid"], rule)
                metrics, fold_event_rows, fold_false_alarms = (
                    decode_test_predictions(
                        test_predictions,
                        test_events,
                        test_hours,
                        rule,
                        model,
                        subject,
                        budget,
                        calibration_weight,
                    )
                )
                if (
                    metrics["detected_events"]
                    != int(exact["detected_events"])
                    or metrics["false_alarm_episodes"]
                    != int(exact["false_alarm_episodes"])
                ):
                    raise ValueError(
                        f"{model} {subject}: detailed decoding disagrees "
                        "with the full-grid aggregate"
                    )
                annotate_false_alarms(
                    fold_false_alarms,
                    full_labels,
                    full_window_end,
                    full_recording_id,
                )
                fold_rows.append(
                    {
                        "model": model,
                        "test_subject": subject,
                        "budget": budget,
                        "calibration_weight": calibration_weight,
                        "threshold": float(rule["threshold"]),
                        "smooth_windows": int(rule["smooth_windows"]),
                        "min_alarm_windows": int(rule["min_alarm_windows"]),
                        "validation_event_recall": float(
                            rule["event_recall"]
                        ),
                        "validation_false_alarms_per_hour": float(
                            rule["false_alarms_per_hour"]
                        ),
                        "setting": "full_grid",
                        "test_windows": int(len(test_predictions)),
                        "unlabelled_test_windows": int(
                            len(test_predictions)
                            - int(
                                (
                                    full_labels[test_mask] >= 0
                                ).sum()
                            )
                        ),
                        **metrics,
                    }
                )
                recipe_rows.append(
                    {
                        "model": model,
                        "test_subject": subject,
                        "budget": budget,
                        "selection_policy": args.selection_policy,
                        "setting": "full_grid",
                        "calibration_weight": calibration_weight,
                        **rule.to_dict(),
                    }
                )
                selection_rows.append(
                    {
                        "model": model,
                        "test_subject": subject,
                        "budget": budget,
                        "calibration_weight": calibration_weight,
                        "threshold": float(rule["threshold"]),
                        "smooth_windows": int(rule["smooth_windows"]),
                        "min_alarm_windows": int(rule["min_alarm_windows"]),
                        "validation_event_recall": float(
                            rule["event_recall"]
                        ),
                        "validation_false_alarms_per_hour": float(
                            rule["false_alarms_per_hour"]
                        ),
                        "validation_windows": int(validation_mask.sum()),
                        "validation_hours": validation_hours,
                    }
                )
                event_rows.extend(fold_event_rows)
                false_alarm_rows.extend(fold_false_alarms)
            print(
                f"finished full-grid {subject} / {model} at "
                f"{','.join(f'{budget:g}' for budget in budgets)}/hour",
                flush=True,
            )

    folds = pd.DataFrame(fold_rows)
    recipes = pd.DataFrame(recipe_rows)
    events = pd.DataFrame(event_rows)
    false_alarms = pd.DataFrame(false_alarm_rows)
    folds.to_csv(args.output / "folds.csv", index=False, encoding="utf-8-sig")
    recipes.to_csv(
        args.output / "recipes.csv", index=False, encoding="utf-8-sig"
    )
    events.to_csv(
        args.output / "events.csv", index=False, encoding="utf-8-sig"
    )
    false_alarms.to_csv(
        args.output / "false_alarms.csv", index=False, encoding="utf-8-sig"
    )
    selection_rows_df = pd.DataFrame(selection_rows)
    selection_rows_df.to_csv(
        args.output / "selection.csv", index=False, encoding="utf-8-sig"
    )
    summary = summarize(
        folds,
        methods,
        budgets,
        source_reports,
        require_complete=args.require_all_rules,
    )
    summary.to_csv(
        args.output / "summary.csv", index=False, encoding="utf-8-sig"
    )
    metadata = {
        "protocol": (
            "1 s delayed-event labels; identical 211-dimensional observed "
            "geometry representation; source LOSO and three-donor "
            "calibration records; full 71,300-window Home candidate grid "
            "used for donor validation and held-out test; donor validation "
            "selects weight and alarm rule; all alarms outside labelled "
            "events count as false alarms"
        ),
        "post_event_seconds": POST_EVENT_SECONDS,
        "source_budget": args.source_budget,
        "model_seed": args.model_seed,
        "donor_budgets": list(budgets),
        "selection_policy": args.selection_policy,
        "calibration_weights": list(calibration_weights),
        "models": methods,
        "features": EXPECTED_FEATURES,
        "home_candidate_windows": int(len(target_all["features"])),
        "home_labelled_windows": int(len(target["features"])),
        "source_loso": {
            model: source_reports[model]["metrics"] for model in methods
        },
        "source_selected_rules": {
            model: (
                source_reports[model]["rule"].to_dict()
                if source_reports[model]["rule"] is not None
                else None
            )
            for model in methods
        },
        "unlabelled_window_policy": (
            "Full-grid validation and test windows are decoded. An alarm is "
            "a false alarm when it overlaps no annotated fall interval; "
            "window terminal labels are used only for training and for the "
            "unlabelled-window attribution audit."
        ),
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
