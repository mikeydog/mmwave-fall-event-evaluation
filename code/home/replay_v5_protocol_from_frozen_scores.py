"""Re-evaluate the frozen 128 prediction files with evaluation protocol v5.

This program performs NO model fitting.  It reads saved validation/test scores,
re-selects the calibration weight and alarm rule on donor validation records,
then reports once-held-out subject test results.  The legacy benchmark and all
of its prediction files are read-only inputs.  Results go to a new directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import mmadl_evaluation_protocol_v5 as protocol_v5
import run_v3_classifier_benchmark_1s as benchmark
import run_mmadl_hgb_geometry_nested as nested
from run_mmadl_rf_baseline import EXPERIMENT_ROOT, SPLIT_ASSIGNMENTS
from run_mmadl_rf_geometry_delayed import MANIFEST, SEQUENCE_ROOT


ROOT = Path(__file__).resolve().parents[2]
LEGACY_INPUT = benchmark.LEGACY_OUTPUT
DEFAULT_OUTPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v5_protocol_evaluation_1s_backward"
    / "replay_from_frozen_predictions"
)
POST_EVENT_SECONDS = protocol_v5.POST_EVENT_SECONDS
GRID_THRESHOLDS = nested.GRID_THRESHOLDS
SMOOTH_WINDOWS = (1, 3, 5)
MIN_ALARM_WINDOWS = (1, 2, 3)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--legacy-input", type=Path, default=LEGACY_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read_prediction_file(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen prediction file: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    required = ["recording_id", "window_end_time", "score"]
    if list(frame.columns) != required:
        raise ValueError(f"{path}: unexpected columns {list(frame.columns)}")
    if frame.empty:
        raise ValueError(f"{path}: empty prediction file")
    frame = frame.copy()
    frame["window_end_time"] = pd.to_numeric(
        frame["window_end_time"], errors="raise"
    ).astype(float)
    frame["score"] = pd.to_numeric(frame["score"], errors="raise").astype(float)
    if not np.all(np.isfinite(frame["window_end_time"])):
        raise ValueError(f"{path}: non-finite window time")
    if not np.all(np.isfinite(frame["score"])):
        raise ValueError(f"{path}: non-finite score")
    return frame


def _same_keys(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    return (
        len(left) == len(right)
        and np.array_equal(
            left["recording_id"].astype(str).to_numpy(),
            right["recording_id"].astype(str).to_numpy(),
        )
        and np.array_equal(
            left["window_end_time"].to_numpy(float),
            right["window_end_time"].to_numpy(float),
        )
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_grid_coverage(event_frame: pd.DataFrame) -> pd.DataFrame:
    """Audit annotation-invalid omissions separately from radar unavailability."""

    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == "mm-ADL-Home"].reset_index(
        drop=True
    )
    rows: list[dict[str, object]] = []
    for item in manifest.itertuples(index=False):
        path = SEQUENCE_ROOT / "mm-ADL-Home" / f"{item.recording_id}.npz"
        with np.load(path) as data:
            timestamps = np.asarray(data["timestamp"], dtype=np.float64)
            observed = np.asarray(data["observed_mask"], dtype=np.bool_)
            base_binary = np.asarray(data["binary_label"], dtype=np.int8)
            frame_valid = np.asarray(data["frame_valid"], dtype=np.bool_)
        starts = np.arange(
            0,
            len(timestamps) - protocol_v5.WINDOW_FRAMES + 1,
            protocol_v5.STRIDE_FRAMES,
            dtype=np.int64,
        )
        ends = starts + protocol_v5.WINDOW_FRAMES - 1
        extended_positive = np.zeros(len(timestamps), dtype=np.bool_)
        recording_events = event_frame.loc[
            event_frame["recording_id"] == item.recording_id
        ]
        for event in recording_events.itertuples(index=False):
            extended_positive |= (
                (timestamps >= float(event.start_time_s))
                & (
                    timestamps
                    < float(event.end_time_s) + POST_EVENT_SECONDS
                )
            )
        extended_binary = np.full(len(timestamps), -1, dtype=np.int8)
        extended_binary[base_binary == 0] = 0
        extended_binary[extended_positive] = 1
        labels = extended_binary[ends]
        invalid_prefix = np.r_[0, np.cumsum(~frame_valid, dtype=np.int64)]
        window_invalid = invalid_prefix[ends + 1] - invalid_prefix[starts]
        frame_observed = (
            np.any(observed, axis=1) if observed.ndim > 1 else observed
        )
        observed_prefix = np.r_[
            0, np.cumsum(~frame_observed, dtype=np.int64)
        ]
        observed_frames = (
            protocol_v5.WINDOW_FRAMES
            - (observed_prefix[ends + 1] - observed_prefix[starts])
        )
        annotation_valid = (labels >= 0) & (window_invalid == 0)
        radar_available = observed_frames > 0
        rows.append(
            {
                "recording_id": str(item.recording_id),
                "subject_id": str(item.subject_id),
                "raw_grid_windows": int(len(starts)),
                "annotation_valid_windows": int(annotation_valid.sum()),
                "annotation_invalid_windows": int((~annotation_valid).sum()),
                "dropped_label_negative_windows": int((labels < 0).sum()),
                "dropped_invalid_frame_windows": int((window_invalid > 0).sum()),
                "dropped_both_reasons_windows": int(
                    ((labels < 0) & (window_invalid > 0)).sum()
                ),
                "radar_unavailable_with_valid_annotation_windows": int(
                    (annotation_valid & ~radar_available).sum()
                ),
                "effective_windows": int(
                    (annotation_valid & radar_available).sum()
                ),
                "effective_monitoring_seconds": float(
                    (annotation_valid & radar_available).sum()
                    * protocol_v5.STEP_SECONDS
                ),
            }
        )
    coverage = pd.DataFrame(rows)
    coverage["effective_monitoring_hours"] = (
        coverage["effective_monitoring_seconds"] / 3600.0
    )
    return coverage.sort_values("recording_id").reset_index(drop=True)


def run_replay(legacy_input: Path, output: Path) -> None:
    legacy_input = legacy_input.resolve()
    output = output.resolve()
    legacy_frozen = benchmark.LEGACY_OUTPUT.resolve()
    if output == legacy_frozen or legacy_frozen in output.parents:
        raise ValueError("Refusing to write inside the frozen legacy output")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(
            f"Output directory is not empty; preserve it and choose a new "
            f"version directory: {output}"
        )
    if not (legacy_input / "metadata.json").is_file():
        raise FileNotFoundError(
            f"No legacy benchmark metadata.json under {legacy_input}"
        )
    legacy_meta = json.loads(
        (legacy_input / "metadata.json").read_text(encoding="utf-8")
    )
    methods = list(legacy_meta["models"])
    budgets = [float(value) for value in legacy_meta["donor_budgets"]]
    weights = [float(value) for value in legacy_meta["calibration_weights"]]
    selection_policy = str(legacy_meta["selection_policy"])
    if float(legacy_meta["post_event_seconds"]) != POST_EVENT_SECONDS:
        raise ValueError("The frozen predictions are not for the 1 s label rule")
    if selection_policy not in {"point", "one_se"}:
        raise ValueError(f"Unsupported selection policy: {selection_policy}")
    if not {"rf", "lr", "hgb", "xgb"}.issuperset(methods):
        raise ValueError(f"Unexpected legacy model list: {methods}")
    prediction_root = legacy_input / "predictions"
    event_frame = pd.read_csv(
        EXPERIMENT_ROOT / "mmadl_event_summary.csv", encoding="utf-8-sig"
    )
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    home_manifest = manifest.loc[
        manifest["dataset"] == "mm-ADL-Home"
    ].reset_index(drop=True)
    home_events = event_frame.loc[
        event_frame["dataset"] == "mm-ADL-Home"
    ].copy()
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]
    subjects = sorted(splits["heldout_group"].unique())
    expected_files: set[Path] = set()
    for model in methods:
        for subject in subjects:
            for weight in weights:
                for split in ("validation", "test"):
                    expected_files.add(
                        prediction_root
                        / model
                        / subject
                        / f"weight_{weight:g}_{split}.csv"
                    )
    observed_files = set(prediction_root.rglob("*.csv"))
    if observed_files != expected_files:
        missing = sorted(str(p) for p in expected_files - observed_files)
        extra = sorted(str(p) for p in observed_files - expected_files)
        raise ValueError(
            f"Frozen prediction inventory mismatch; missing={missing[:5]}, "
            f"unexpected={extra[:5]}"
        )
    coverage = source_grid_coverage(event_frame)
    outside = coverage.loc[coverage["subject_id"].isin(subjects) == False]
    if not outside.empty:
        raise ValueError("Home manifest contains subjects outside LOSO splits")

    fold_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    false_alarm_rows: list[dict[str, object]] = []
    recipe_rows: list[dict[str, object]] = []

    for subject in subjects:
        donors = [value for value in subjects if value != subject]
        calibration_ids: list[str] = []
        validation_ids: list[str] = []
        for donor in donors:
            donor_ids = (
                home_manifest.loc[
                    home_manifest["subject_id"] == donor, "recording_id"
                ]
                .astype(str)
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
                >= benchmark.SHOTS_PER_DONOR
            )
            calibration_ids.append(calibration_id)
            validation_ids.extend(
                recording
                for recording in donor_ids
                if recording != calibration_id
            )
        test_ids = (
            splits.loc[
                (splits["heldout_group"] == subject)
                & (splits["assigned_split"] == "test"),
                "recording_id",
            ]
            .astype(str)
            .tolist()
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
        test_lookup = {
            recording: group.sort_values("start_time_s")
            for recording, group in test_events.groupby("recording_id")
        }
        key_frames: dict[str, pd.DataFrame] = {}
        radar_by_split: dict[str, np.ndarray] = {}
        for split, expected_recordings in (
            ("validation", validation_ids),
            ("test", test_ids),
        ):
            reference_path = (
                prediction_root
                / methods[0]
                / subject
                / f"weight_{weights[0]:g}_{split}.csv"
            )
            reference = read_prediction_file(reference_path)
            if set(reference["recording_id"].astype(str)) != set(
                expected_recordings
            ):
                raise ValueError(
                    f"{reference_path}: recording IDs do not match the "
                    f"{subject} donor/held-out split definition"
                )
            key_frames[split] = reference
            radar_by_split[split] = (
                protocol_v5.load_window_radar_availability(
                    SEQUENCE_ROOT,
                    "mm-ADL-Home",
                    reference["recording_id"],
                    reference["window_end_time"],
                    post_event_seconds=POST_EVENT_SECONDS,
                )
            )

        for model in methods:
            candidates: list[dict[str, object]] = []
            for weight in weights:
                path_base = prediction_root / model / subject
                validation_predictions = read_prediction_file(
                    path_base / f"weight_{weight:g}_validation.csv"
                )
                test_predictions = read_prediction_file(
                    path_base / f"weight_{weight:g}_test.csv"
                )
                if not _same_keys(
                    validation_predictions, key_frames["validation"]
                ):
                    raise ValueError(
                        f"{model} {subject} weight {weight:g}: validation "
                        "prediction keys differ across calibration weights"
                    )
                if not _same_keys(test_predictions, key_frames["test"]):
                    raise ValueError(
                        f"{model} {subject} weight {weight:g}: test prediction "
                        "keys differ across calibration weights"
                    )
                validation_grid = protocol_v5.evaluate_grid_v5(
                    validation_predictions,
                    validation_lookup,
                    radar_available=radar_by_split["validation"],
                    thresholds=GRID_THRESHOLDS,
                    smooth_windows=SMOOTH_WINDOWS,
                    min_alarm_windows=MIN_ALARM_WINDOWS,
                )
                validation_grid["calibration_weight"] = weight
                candidates.append(
                    {
                        "calibration_weight": weight,
                        "test_predictions": test_predictions,
                        "validation_grid": validation_grid,
                        # Computed lazily only for a weight selected on donors.
                        "test_grid": None,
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
                selected = benchmark.select_rule(
                    combined_grid,
                    budget,
                    selection_policy,
                    int(len(validation_events)),
                )
                if selected is None:
                    print(
                        f"{model} {subject}: no donor rule at {budget:g}/hour",
                        flush=True,
                    )
                    continue
                weight = float(selected["calibration_weight"])
                candidate = next(
                    item
                    for item in candidates
                    if item["calibration_weight"] == weight
                )
                if candidate["test_grid"] is None:
                    candidate["test_grid"] = protocol_v5.evaluate_grid_v5(
                        candidate["test_predictions"],
                        test_lookup,
                        radar_available=radar_by_split["test"],
                        thresholds=GRID_THRESHOLDS,
                        smooth_windows=SMOOTH_WINDOWS,
                        min_alarm_windows=MIN_ALARM_WINDOWS,
                    )
                exact = benchmark.exact_result(candidate["test_grid"], selected)
                metrics, fold_event_rows, fold_false_alarms = (
                    benchmark.decode_test_predictions_v5(
                        candidate["test_predictions"],
                        test_events,
                        radar_by_split["test"],
                        selected,
                        model,
                        subject,
                        budget,
                        weight,
                    )
                )
                if (
                    metrics["detected_events"]
                    != int(exact["detected_events"])
                    or metrics["timely_detected_events"]
                    != int(exact["timely_detected_events"])
                    or metrics["false_alarm_episodes"]
                    != int(exact["false_alarm_episodes"])
                ):
                    raise ValueError(
                        f"{model} {subject} budget {budget:g}: detailed "
                        "decoding disagrees with the v5 aggregate grid"
                    )
                fold_rows.append(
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
                        "validation_timely_event_recall": float(
                            selected["timely_event_recall"]
                        ),
                        "validation_false_alarms_per_hour": float(
                            selected["false_alarms_per_hour"]
                        ),
                        "validation_effective_monitoring_hours": float(
                            selected["effective_monitoring_hours"]
                        ),
                        **metrics,
                    }
                )
                recipe_rows.append(
                    {
                        "model": model,
                        "test_subject": subject,
                        "budget": budget,
                        "selection_policy": selection_policy,
                        "calibration_weight": weight,
                        **selected.to_dict(),
                    }
                )
                event_rows.extend(fold_event_rows)
                false_alarm_rows.extend(fold_false_alarms)
            print(
                f"replayed {subject} / {model} at "
                f"{','.join(f'{budget:g}' for budget in budgets)}/hour",
                flush=True,
            )

    folds = pd.DataFrame(fold_rows)
    recipes = pd.DataFrame(recipe_rows)
    events = pd.DataFrame(event_rows)
    false_alarms = pd.DataFrame(false_alarm_rows)
    source_reports = {
        model: {"metrics": legacy_meta["source_loso"][model]}
        for model in methods
    }
    summary = benchmark.summarize(
        folds,
        methods,
        budgets,
        source_reports,
        require_complete=False,
    )
    input_hashes = {
        str(path.relative_to(prediction_root)): _sha256(path)
        for path in sorted(expected_files)
    }
    input_rows = {
        str(path.relative_to(prediction_root)): int(
            len(read_prediction_file(path))
        )
        for path in sorted(expected_files)
    }
    metadata = {
        "evaluation_protocol_id": protocol_v5.PROTOCOL_ID,
        "mode": "replayed frozen scores; no model fitting or calibration",
        "legacy_input": str(legacy_input),
        "prediction_files_read": len(expected_files),
        "prediction_sha256": input_hashes,
        "prediction_rows": input_rows,
        "post_event_seconds": POST_EVENT_SECONDS,
        "causal_step_seconds": protocol_v5.STEP_SECONDS,
        "merge_gap_seconds": protocol_v5.DEFAULT_MERGE_GAP_SECONDS,
        "smoothing": "trailing causal mean; reset clears complete history",
        "persistence": "decision only after min_alarm_windows full-smoothed points",
        "donor_budgets": budgets,
        "calibration_weights": weights,
        "selection_policy": selection_policy,
        "models": methods,
        "model_seed_in_legacy_run": legacy_meta.get("model_seed"),
        "source_window_metrics_legacy_aux_only": legacy_meta["source_loso"],
        "model_specs_legacy_unchanged": legacy_meta.get("model_specs"),
        "warning": (
            "The held-out test scores were re-decoded, not retrained. Donor "
            "validation determines the weight and rule; the nominal donor "
            "budget is not a guarantee on held-out subjects. Source AUROC/"
            "AUPRC in summary.csv are legacy auxiliary window metrics, not "
            "v5 event metrics."
        ),
    }

    output.mkdir(parents=True, exist_ok=True)
    for name, frame in (
        ("folds.csv", folds),
        ("recipes.csv", recipes),
        ("events.csv", events),
        ("false_alarms.csv", false_alarms),
        ("summary.csv", summary),
        ("source_coverage_audit.csv", coverage),
    ):
        frame.to_csv(output / name, index=False, encoding="utf-8-sig")
    (output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(f"v5 replay written to {output}")


def main() -> None:
    args = parse_args()
    run_replay(args.legacy_input, args.output)


if __name__ == "__main__":
    main()
