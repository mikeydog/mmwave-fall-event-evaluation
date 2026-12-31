"""Fit the four tabular models and save *all* held-out candidate raw scores.

Stage 2 needs raw scores on all 71,300 Home windows, including windows that the
old protocol excluded.  The existing full-grid archive is incomplete.  The
Home LOSO design has four held-out subjects (``sub-A`` through ``sub-D``).
This program therefore creates a new, complete score archive; it never
overwrites an old benchmark or paper artifact.

This program only fits models and saves scores.  It does not choose a rule,
evaluate test performance, write a paper number, or run automatically.  Run it
yourself in the environment that already fits the v3 tabular benchmark.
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
import run_mmadl_rf_geometry_delayed as delayed


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v5_three_tier_evaluation_1s_backward"
    / "score_archive_fit_v5"
)
MODELS = ("rf", "lr", "hgb", "xgb")
WEIGHTS = (1.0, 3.0, 10.0, 30.0)
SEED = 42


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse complete score files from an interrupted run in this archive.",
    )
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )


def _score_file(path: Path, expected: pd.DataFrame) -> bool:
    if not path.is_file():
        return False
    # Verify the same exact float64 representation used by the evaluator.
    # This also avoids needlessly refitting files that already passed this
    # check when --resume is used on a completed archive.
    saved = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    if list(saved.columns) != ["recording_id", "window_end_time", "score"]:
        return False
    if len(saved) != len(expected):
        return False
    return (
        np.array_equal(saved["recording_id"].astype(str), expected["recording_id"].astype(str))
        and np.allclose(
            saved["window_end_time"].to_numpy(float),
            expected["window_end_time"].to_numpy(float),
            rtol=0,
            atol=0,
        )
        and np.all(np.isfinite(saved["score"].to_numpy(float)))
    )


def load_home_all_candidate_grid(manifest: pd.DataFrame) -> dict[str, np.ndarray]:
    """Build score inputs for every candidate, without label filtering.

    ``load_delayed_dataset`` deliberately keeps only labelled, frame-valid
    windows for training.  This read-only helper uses the same frozen window
    summarization on every start of the fixed frame grid.  It does not change
    labels, fit a model, or write any source artifact.
    """

    feature_parts: list[np.ndarray] = []
    recording_parts: list[np.ndarray] = []
    time_parts: list[np.ndarray] = []
    for item in manifest.itertuples(index=False):
        path = delayed.SEQUENCE_ROOT / "mm-ADL-Home" / f"{item.recording_id}.npz"
        with np.load(path) as data:
            timestamps = data["timestamp"].astype(np.float64, copy=False)
            frame_features = data["features"].astype(np.float32, copy=False)
            observed = data["observed_mask"].astype(np.bool_, copy=False)
            starts = np.arange(
                0,
                len(timestamps) - delayed.WINDOW_FRAMES + 1,
                delayed.STRIDE_FRAMES,
                dtype=np.int64,
            )
            ends = starts + delayed.WINDOW_FRAMES - 1
            feature_parts.append(
                delayed.summarize_windows(frame_features, observed, starts, ends)
            )
            recording_parts.append(
                np.full(len(starts), str(item.recording_id), dtype=object)
            )
            time_parts.append(timestamps[ends])
    return {
        "features": np.concatenate(feature_parts, axis=0),
        "recording_id": np.concatenate(recording_parts, axis=0),
        "window_end_time": np.concatenate(time_parts, axis=0),
    }


def main() -> None:
    args = parse_args()
    output = args.output.resolve()
    protected = benchmark.LEGACY_OUTPUT.resolve()
    if output == protected or protected in output.parents:
        raise ValueError("Refusing to write inside the frozen legacy output")
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(
            "Output is non-empty. Preserve it and choose a new directory, or "
            f"pass --resume to reuse verified score files: {output}"
        )
    output.mkdir(parents=True, exist_ok=True)

    event_frame = pd.read_csv(benchmark.EVENT_SUMMARY, encoding="utf-8-sig")
    splits = pd.read_csv(benchmark.SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]
    home_events = event_frame.loc[event_frame["dataset"] == "mm-ADL-Home"]
    target = benchmark.load_delayed_dataset(
        "mm-ADL-Home",
        event_frame,
        post_event_seconds=benchmark.POST_EVENT_SECONDS,
    )
    scoring_grid = load_home_all_candidate_grid(target["manifest"])
    source = benchmark.load_delayed_dataset(
        "mm-ADL", event_frame, post_event_seconds=benchmark.POST_EVENT_SECONDS
    )
    feature_count = int(np.asarray(scoring_grid["features"]).shape[1])
    if feature_count != benchmark.EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {benchmark.EXPECTED_FEATURES} features, got {feature_count}"
        )
    recording_id = np.asarray(target["recording_id"])
    if int(np.asarray(target["features"]).shape[1]) != feature_count:
        raise ValueError("Training and all-candidate feature dimensions differ")
    calibration_recording_id = recording_id
    calibration_features = np.asarray(target["features"])
    recording_id = np.asarray(scoring_grid["recording_id"])
    window_end = np.asarray(scoring_grid["window_end_time"])
    features = np.asarray(scoring_grid["features"])
    # Labels remain exactly those of the frozen benchmark loader (label-valid
    # and all-frame-valid windows only).  Only score outputs cover every
    # candidate; no invalid/unlabelled row enters model fitting.
    labels = np.asarray(target["target"])
    if len(recording_id) != 71300:
        raise ValueError(
            "This archive must cover all 71,300 Home candidate windows; "
            f"the loader returned {len(recording_id)}"
        )
    # One LOSO fold per Home participant.  The split table repeats each
    # recording once per fold, so its heldout_group is still only a four-value
    # fold label, not an eight-participant design.  Use the same participant
    # source as the original benchmark loop.
    subjects = sorted(target["manifest"]["subject_id"].astype(str).unique())
    split_subjects = sorted(splits["heldout_group"].astype(str).unique())
    if len(subjects) != 4 or set(subjects) != set(split_subjects):
        raise ValueError(
            "Expected the four Home LOSO held-out subjects to match the split "
            f"table; manifest={subjects}, heldout_group={split_subjects}"
        )

    metadata = {
        "archive_version": "v5_three_tier.raw_scores.1",
        "evaluation_protocol_id": protocol_v5.PROTOCOL_ID,
        "models": list(MODELS),
        "calibration_weights": list(WEIGHTS),
        "model_seed": SEED,
        "training_post_event_seconds": benchmark.POST_EVENT_SECONDS,
        "feature_count": feature_count,
        "candidate_windows": int(len(recording_id)),
        "subjects": [str(value) for value in subjects],
        "input_sha256": {
            "event_summary": _sha256(Path(benchmark.EVENT_SUMMARY)),
            "split_assignments": _sha256(Path(benchmark.SPLIT_ASSIGNMENTS)),
        },
        "scope_definitions_only": True,
        "test_metrics_computed": False,
        "selection_policy": "point",
        "primary_budget_per_hour": 2.0,
    }
    _write_json(output / "metadata.json", metadata)
    rows: list[dict[str, object]] = []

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
                if len(home_events.loc[home_events["recording_id"] == recording])
                >= benchmark.SHOTS_PER_DONOR
            )
            calibration_ids.append(calibration_id)
            validation_ids.extend(
                recording for recording in donor_ids if recording != calibration_id
            )
        calibration_mask = np.isin(calibration_recording_id, calibration_ids)
        validation_mask = np.isin(recording_id, validation_ids)
        test_ids = list(
            splits.loc[
                (splits["heldout_group"] == subject)
                & (splits["assigned_split"] == "test"),
                "recording_id",
            ]
        )
        test_mask = np.isin(recording_id, test_ids)
        train_features = np.concatenate(
            [np.asarray(source["features"]), calibration_features[calibration_mask]]
        )
        train_target = np.concatenate(
            [np.asarray(source["target"]), labels[calibration_mask]]
        )
        for model in MODELS:
            for weight in WEIGHTS:
                sample_weight = np.ones(len(train_target), dtype=np.float32)
                sample_weight[-int(calibration_mask.sum()) :] = weight
                validation_path = (
                    output / "predictions" / model / subject
                    / f"weight_{weight:g}_validation.csv"
                )
                test_path = validation_path.with_name(
                    f"weight_{weight:g}_test.csv"
                )
                expected_validation = pd.DataFrame(
                    {
                        "recording_id": recording_id[validation_mask],
                        "window_end_time": window_end[validation_mask],
                    }
                )
                expected_test = pd.DataFrame(
                    {
                        "recording_id": recording_id[test_mask],
                        "window_end_time": window_end[test_mask],
                    }
                )
                if args.resume and _score_file(validation_path, expected_validation) and _score_file(test_path, expected_test):
                    rows.append({"model": model, "test_subject": subject, "weight": weight, "status": "resumed_verified"})
                    print(f"verified existing {subject} / {model} / {weight:g}", flush=True)
                    continue
                (validation_scores, test_scores), spec = benchmark.fit_predict_many(
                    model,
                    train_features,
                    train_target,
                    sample_weight,
                    (features[validation_mask], features[test_mask]),
                    seed=SEED,
                )
                validation_path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(
                    {
                        "recording_id": recording_id[validation_mask],
                        "window_end_time": window_end[validation_mask],
                        "score": validation_scores,
                    }
                ).to_csv(validation_path, index=False, encoding="utf-8-sig")
                pd.DataFrame(
                    {
                        "recording_id": recording_id[test_mask],
                        "window_end_time": window_end[test_mask],
                        "score": test_scores,
                    }
                ).to_csv(test_path, index=False, encoding="utf-8-sig")
                rows.append(
                    {
                        "model": model,
                        "test_subject": subject,
                        "weight": weight,
                        "status": "fitted",
                        "model_spec": json.dumps(spec, ensure_ascii=False),
                        "validation_rows": int(validation_mask.sum()),
                        "test_rows": int(test_mask.sum()),
                    }
                )
                print(
                    f"finished score fit {subject} / {model} / {weight:g}",
                    flush=True,
                )

    pd.DataFrame(rows).to_csv(
        output / "fit_inventory.csv", index=False, encoding="utf-8-sig"
    )
    metadata["fit_inventory_complete"] = True
    _write_json(output / "metadata.json", metadata)
    print(f"Complete raw score archive: {output}", flush=True)


if __name__ == "__main__":
    main()
