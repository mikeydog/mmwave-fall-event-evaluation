from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import mmadl_evaluation_protocol_v5 as protocol_v5


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "data_audit_backward"
EVENT_SUMMARY = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
RECORDING_SUMMARY = EXPERIMENT_ROOT / "mmadl_recording_summary.csv"
BASELINE_ROOTS = {
    "rf": ROOT / "04_Experiments" / "mmadl_fall_v2" / "rf",
    "cnn": ROOT / "04_Experiments" / "mmadl_fall_v2" / "cnn",
}
CROSS_ENVIRONMENT_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_fall_v2"
    / "cross_environment"
    / "mm-ADL_to_mm-ADL-Home"
)
V5_RESULT_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v5_protocol_evaluation_1s_backward"
    / "event_evaluator_v5"
)
SEQUENCE_ROOT = ROOT / "02_Data" / "mmadl" / "sequences_backward"

GRID_FPS = 20
STRIDE_FRAMES = 4


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="mm-ADL")
    parser.add_argument("--protocol", default="LOSO")
    parser.add_argument("--method", default="rf")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--smooth-windows", type=int, default=5)
    parser.add_argument("--min-alarm-windows", type=int, default=3)
    parser.add_argument("--merge-gap", type=float, default=1.0)
    parser.add_argument(
        "--evaluation-protocol",
        choices=("v5", "legacy"),
        default="v5",
        help=(
            "v5 (default) uses the shared reset-aware protocol and writes only "
            "below V5_RESULT_ROOT; legacy reproduces the old helper/output."
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "For v5, optionally write this run to a new or empty directory. "
            "The default is a rule-specific directory below V5_RESULT_ROOT; "
            "existing non-empty result directories are never overwritten."
        ),
    )
    return parser.parse_args()


def runs_of_true(values: np.ndarray):
    padded = np.r_[False, values, False].astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    return list(zip(starts, ends))


def extract_alarms_legacy(
    timestamps: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    smooth_windows: int,
    min_alarm_windows: int,
    merge_gap: float,
):
    """Frozen pre-v5 helper, kept only to reproduce historical evaluations.

    It intentionally retains its old behaviour (including carrying smoothing
    across missing timestamps).  New evaluations must not call this helper;
    they use :mod:`mmadl_evaluation_protocol_v5`.
    """
    score_series = pd.Series(scores, dtype=float)
    smoothed = (
        score_series.rolling(smooth_windows, min_periods=smooth_windows)
        .mean()
        .fillna(0.0)
        .to_numpy()
    )
    above = smoothed >= threshold
    alarms = []
    for start_index, end_index in runs_of_true(above):
        if end_index - start_index + 1 < min_alarm_windows:
            continue
        decision_index = start_index + min_alarm_windows - 1
        alarms.append(
            {
                "start_index": int(start_index),
                "end_index": int(end_index),
                "start_time": float(timestamps[start_index]),
                "end_time": float(timestamps[end_index] + 1.0 / GRID_FPS),
                "decision_index": int(decision_index),
                "decision_time": float(
                    timestamps[decision_index] + 1.0 / GRID_FPS
                ),
                "max_score": float(smoothed[start_index : end_index + 1].max()),
            }
        )

    if not alarms:
        return alarms
    merged = [alarms[0]]
    for alarm in alarms[1:]:
        if alarm["start_time"] - merged[-1]["end_time"] <= merge_gap:
            merged[-1]["end_index"] = alarm["end_index"]
            merged[-1]["end_time"] = alarm["end_time"]
            merged[-1]["max_score"] = max(
                merged[-1]["max_score"], alarm["max_score"]
            )
        else:
            merged.append(alarm)
    return merged


# Compatibility name for untouched historical modules that still import it.
# It deliberately refers to the frozen old implementation, NOT to v5.
extract_alarms = extract_alarms_legacy


def _prediction_inputs(args: argparse.Namespace) -> tuple[Path, Path]:
    if args.method == "cross":
        run_root = CROSS_ENVIRONMENT_ROOT
        prediction_path = run_root / "test_window_predictions.csv"
    elif args.method in BASELINE_ROOTS:
        run_name = f"{args.dataset}__{args.protocol}"
        run_root = BASELINE_ROOTS[args.method] / run_name
        prediction_path = run_root / "oof_window_predictions.csv"
    else:
        raise ValueError(f"Unsupported method: {args.method}")
    return run_root, prediction_path


def _event_lookup_for_recordings(
    events: pd.DataFrame,
    recording_ids: set[str],
) -> dict[str, pd.DataFrame]:
    selected = events.loc[events["recording_id"].astype(str).isin(recording_ids)]
    return {
        str(recording_id): group.sort_values("start_time_s")
        for recording_id, group in selected.groupby("recording_id", sort=False)
    }


def _v5_output_root(args: argparse.Namespace) -> Path:
    """Return a run-specific directory so one saved rule cannot overwrite another."""
    if getattr(args, "output_root", None) is not None:
        return Path(args.output_root)
    rule_name = (
        f"threshold_{args.threshold:.2f}"
        f"__smooth_{args.smooth_windows}"
        f"__persist_{args.min_alarm_windows}"
        f"__merge_{args.merge_gap:g}s"
    )
    return (
        V5_RESULT_ROOT
        / args.method
        / f"{args.dataset}__{args.protocol}"
        / rule_name
    )


def run_v5(args: argparse.Namespace) -> dict:
    """Evaluate saved scores with the shared protocol; never train or rescore."""

    _run_root, prediction_path = _prediction_inputs(args)
    if not prediction_path.is_file():
        raise FileNotFoundError(f"Saved prediction file not found: {prediction_path}")
    output_root = _v5_output_root(args)
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite an existing v5 run: {output_root}. "
            "Preserve it and use a new, empty --output-root."
        )
    predictions = pd.read_csv(prediction_path, encoding="utf-8-sig")
    required = {"fold_id", "recording_id", "window_end_time", "score"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"Missing saved-prediction columns: {missing}")
    if predictions.empty:
        raise ValueError("Saved prediction file is empty")

    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    events = events.loc[events["dataset"] == args.dataset].copy()
    # Radar availability is recovered read-only from the frozen source windows.
    # The saved score itself is passed through unchanged; missing radar windows
    # are never silently treated as valid continuation or as missing labels.
    radar_available = protocol_v5.load_window_radar_availability(
        SEQUENCE_ROOT,
        args.dataset,
        predictions["recording_id"],
        predictions["window_end_time"],
        post_event_seconds=protocol_v5.POST_EVENT_SECONDS,
    )
    predictions["_v5_radar_available"] = radar_available

    fold_frames: list[pd.DataFrame] = []
    episode_frames: list[pd.DataFrame] = []
    event_frames: list[pd.DataFrame] = []
    audit_rows: list[dict] = []
    for fold_id, fold_predictions in predictions.groupby("fold_id", sort=True):
        recording_ids = set(fold_predictions["recording_id"].astype(str))
        fold_lookup = _event_lookup_for_recordings(events, recording_ids)
        result = protocol_v5.evaluate_predictions_v5(
            fold_predictions,
            fold_lookup,
            radar_available=fold_predictions["_v5_radar_available"].to_numpy(bool),
            threshold=args.threshold,
            smooth_windows=args.smooth_windows,
            min_alarm_windows=args.min_alarm_windows,
            merge_gap_seconds=args.merge_gap,
        )
        fold_frames.append({"fold_id": fold_id, **result["summary"]})
        audit_rows.append({"fold_id": fold_id, **result["audit"]})
        fold_events = result["events"].copy()
        if not fold_events.empty:
            fold_events.insert(0, "fold_id", fold_id)
        event_frames.append(fold_events)
        fold_episodes = result["episodes"].copy()
        if not fold_episodes.empty:
            fold_episodes.insert(0, "fold_id", fold_id)
        episode_frames.append(fold_episodes)

    if not fold_frames:
        raise ValueError("No folds were evaluated")
    fold_frame = pd.DataFrame(fold_frames)
    audit_frame = pd.DataFrame(audit_rows)
    event_frame = pd.concat(
        [frame for frame in event_frames if not frame.empty],
        ignore_index=True,
    ) if any(not frame.empty for frame in event_frames) else pd.DataFrame()
    episode_frame = pd.concat(
        [frame for frame in episode_frames if not frame.empty],
        ignore_index=True,
    ) if any(not frame.empty for frame in episode_frames) else pd.DataFrame()

    total_seconds = float(fold_frame["effective_monitoring_seconds"].sum())
    pooled = protocol_v5.summarize_detection(
        event_frame,
        episode_frame,
        total_seconds,
    )
    metric_columns = list(protocol_v5.METRIC_COLUMNS)
    output_root.mkdir(parents=True, exist_ok=True)
    episode_frame.to_csv(
        output_root / "alarm_episodes.csv", index=False, encoding="utf-8-sig"
    )
    event_frame.to_csv(
        output_root / "event_matches.csv", index=False, encoding="utf-8-sig"
    )
    fold_frame.to_csv(
        output_root / "fold_event_metrics.csv", index=False, encoding="utf-8-sig"
    )
    audit_frame.to_csv(
        output_root / "audit_by_fold.csv", index=False, encoding="utf-8-sig"
    )
    audit_columns = [
        column
        for column in audit_frame.columns
        if column not in {"fold_id", "protocol_id"}
    ]
    audit_totals = {
        "protocol_id": protocol_v5.PROTOCOL_ID,
        **{
            column: float(audit_frame[column].sum())
            for column in audit_columns
            if column in audit_frame.columns
        },
    }
    report = {
        "dataset": args.dataset,
        "split_protocol": args.protocol,
        "method": args.method,
        "evaluator": "evaluate_mmadl_events.py",
        "evaluation_protocol": "v5",
        "protocol_id": protocol_v5.PROTOCOL_ID,
        "source_predictions": str(prediction_path),
        "radar_source_root": str(SEQUENCE_ROOT),
        "postprocessing": {
            "threshold": args.threshold,
            "smooth_windows": args.smooth_windows,
            "smooth_seconds": (
                args.smooth_windows * STRIDE_FRAMES / GRID_FPS
            ),
            "min_alarm_windows": args.min_alarm_windows,
            "min_alarm_seconds": (
                args.min_alarm_windows * STRIDE_FRAMES / GRID_FPS
            ),
            "merge_gap_seconds": args.merge_gap,
            "normal_step_seconds": protocol_v5.STEP_SECONDS,
            "post_event_seconds": protocol_v5.POST_EVENT_SECONDS,
        },
        "pooled": pooled,
        "fold_mean": {
            column: float(fold_frame[column].mean())
            for column in metric_columns
            if column in fold_frame.columns
        },
        "fold_std": {
            column: float(fold_frame[column].std(ddof=1))
            for column in metric_columns
            if column in fold_frame.columns
        },
        "audit": audit_totals,
    }
    (output_root / "event_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def run_legacy(args: argparse.Namespace) -> None:
    """Pre-v5 CLI path, retained for reproducing its historical outputs only."""

    if args.method == "cross":
        run_root = CROSS_ENVIRONMENT_ROOT
        prediction_path = run_root / "test_window_predictions.csv"
    elif args.method in BASELINE_ROOTS:
        run_name = f"{args.dataset}__{args.protocol}"
        run_root = BASELINE_ROOTS[args.method] / run_name
        prediction_path = run_root / "oof_window_predictions.csv"
    else:
        raise ValueError(f"Unsupported method: {args.method}")
    output_root = run_root / f"event_threshold_{args.threshold:.2f}"
    output_root.mkdir(parents=True, exist_ok=True)

    predictions = pd.read_csv(prediction_path, encoding="utf-8-sig")
    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recordings = pd.read_csv(RECORDING_SUMMARY, encoding="utf-8-sig")
    events = events.loc[events["dataset"] == args.dataset].copy()
    recordings = recordings.loc[recordings["dataset"] == args.dataset].copy()
    event_lookup = {
        recording_id: group.sort_values("start_time_s")
        for recording_id, group in events.groupby("recording_id", sort=False)
    }
    duration_lookup = recordings.set_index("recording_id")["grid_duration_s"].to_dict()

    episode_rows = []
    match_rows = []
    fold_rows = []
    for fold_id, fold_predictions in predictions.groupby("fold_id", sort=True):
        fold_test_hours = 0.0
        fold_event_rows = []
        fold_episode_rows = []
        for recording_id, recording_predictions in fold_predictions.groupby(
            "recording_id",
            sort=True,
        ):
            recording_predictions = recording_predictions.sort_values(
                "window_end_time"
            )
            timestamps = recording_predictions["window_end_time"].to_numpy(float)
            scores = recording_predictions["score"].to_numpy(float)
            if np.any(np.diff(timestamps) <= 0):
                raise ValueError(f"{recording_id}: non-increasing window times")

            alarms = extract_alarms_legacy(
                timestamps,
                scores,
                args.threshold,
                args.smooth_windows,
                args.min_alarm_windows,
                args.merge_gap,
            )
            ground_truth = event_lookup.get(recording_id)
            if ground_truth is None:
                ground_truth = events.iloc[0:0]

            matched_event_indices = set()
            episode_event_indices = set()
            for episode_index, alarm in enumerate(alarms):
                overlapping = ground_truth[
                    (alarm["start_time"] <= ground_truth["end_time_s"])
                    & (alarm["end_time"] >= ground_truth["start_time_s"])
                ]
                matching_indices = list(overlapping.index)
                matched_event_indices.update(matching_indices)
                episode_event_indices.update(matching_indices)
                episode_row = {
                    "fold_id": fold_id,
                    "recording_id": recording_id,
                    "episode_id": episode_index,
                    **alarm,
                    "is_false_alarm": not bool(matching_indices),
                    "matched_event_ids": ";".join(
                        str(value) for value in matching_indices
                    ),
                }
                episode_rows.append(episode_row)
                fold_episode_rows.append(episode_row)

            for event_index, event in ground_truth.iterrows():
                overlapping = [
                    alarm
                    for alarm in alarms
                    if alarm["start_time"] <= event["end_time_s"]
                    and alarm["end_time"] >= event["start_time_s"]
                ]
                detected = bool(overlapping)
                earliest = min(
                    (alarm["start_time"] for alarm in overlapping),
                    default=np.nan,
                )
                match_row = {
                    "fold_id": fold_id,
                    "recording_id": recording_id,
                    "event_id": event_index,
                    "event_start_time": float(event["start_time_s"]),
                    "event_end_time": float(event["end_time_s"]),
                    "event_duration_s": float(event["duration_s"]),
                    "detected": detected,
                    "alarm_start_time": earliest,
                    "detection_delay_s": (
                        float(earliest - event["start_time_s"])
                        if detected
                        else np.nan
                    ),
                }
                match_rows.append(match_row)
                fold_event_rows.append(match_row)

            fold_test_hours += float(duration_lookup[recording_id]) / 3600.0

        test_events = pd.DataFrame(fold_event_rows)
        test_episodes = pd.DataFrame(fold_episode_rows)
        false_alarms = (
            int(test_episodes["is_false_alarm"].sum())
            if not test_episodes.empty
            else 0
        )
        detected = int(test_events["detected"].sum())
        fold_rows.append(
            {
                "fold_id": fold_id,
                "events": int(len(test_events)),
                "detected_events": detected,
                "event_recall": detected / len(test_events) if len(test_events) else np.nan,
                "false_alarm_episodes": false_alarms,
                "test_hours": fold_test_hours,
                "false_alarms_per_hour": (
                    false_alarms / fold_test_hours if fold_test_hours else np.nan
                ),
                "median_detection_delay_s": (
                    float(test_events.loc[test_events["detected"], "detection_delay_s"].median())
                    if detected
                    else np.nan
                ),
            }
        )

    episode_frame = pd.DataFrame(episode_rows)
    match_frame = pd.DataFrame(match_rows)
    fold_frame = pd.DataFrame(fold_rows)
    episode_frame.to_csv(output_root / "alarm_episodes.csv", index=False, encoding="utf-8-sig")
    match_frame.to_csv(output_root / "event_matches.csv", index=False, encoding="utf-8-sig")
    fold_frame.to_csv(output_root / "fold_event_metrics.csv", index=False, encoding="utf-8-sig")

    total_events = int(len(match_frame))
    total_detected = int(match_frame["detected"].sum())
    total_false_alarms = (
        int(episode_frame["is_false_alarm"].sum()) if not episode_frame.empty else 0
    )
    total_hours = float(fold_frame["test_hours"].sum())
    pooled = {
        "events": total_events,
        "detected_events": total_detected,
        "event_recall": total_detected / total_events,
        "false_alarm_episodes": total_false_alarms,
        "test_hours": total_hours,
        "false_alarms_per_hour": total_false_alarms / total_hours,
        "median_detection_delay_s": float(
            match_frame.loc[match_frame["detected"], "detection_delay_s"].median()
        ),
    }
    report = {
        "dataset": args.dataset,
        "split_protocol": args.protocol,
        "method": args.method,
        "postprocessing": {
            "threshold": args.threshold,
            "smooth_windows": args.smooth_windows,
            "smooth_seconds": (
                args.smooth_windows * STRIDE_FRAMES / GRID_FPS
            ),
            "min_alarm_windows": args.min_alarm_windows,
            "min_alarm_seconds": (
                args.min_alarm_windows * STRIDE_FRAMES / GRID_FPS
            ),
            "merge_gap_seconds": args.merge_gap,
        },
        "pooled": pooled,
        "fold_mean": {
            column: float(fold_frame[column].mean())
            for column in (
                "event_recall",
                "false_alarms_per_hour",
                "median_detection_delay_s",
            )
        },
        "fold_std": {
            column: float(fold_frame[column].std(ddof=1))
            for column in (
                "event_recall",
                "false_alarms_per_hour",
                "median_detection_delay_s",
            )
        },
    }
    (output_root / "event_metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


def main() -> None:
    args = parse_args()
    if args.evaluation_protocol == "v5":
        run_v5(args)
    else:
        run_legacy(args)


if __name__ == "__main__":
    main()
