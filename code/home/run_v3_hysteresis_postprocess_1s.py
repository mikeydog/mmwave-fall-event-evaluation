from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_mmadl_events import GRID_FPS
from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    RECORDING_SUMMARY,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_risk_controlled_donor_ensemble_1s"
)
DEFAULT_OUTPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_hysteresis_postprocess_1s"
)
POST_EVENT_SECONDS = 1.0
BUDGET = 0.5
MODEL_VARIANT = "pooled"
HARD_NEGATIVE_WEIGHT = 1.0
SELECTION_POLICY = "point"
EXIT_MARGINS = (0.0, 0.02, 0.05, 0.10)
REFRACTORY_SECONDS = (0.0, 10.0, 20.0, 30.0, 60.0)
MAX_VALIDATION_RECALL_LOSS_EVENTS = 1


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def cluster_bootstrap(
    clusters: list[dict[str, float | str]],
    *,
    seed: int = 20261206,
    repetitions: int = 20_000,
) -> dict[str, list[float]]:
    rng = random.Random(seed)
    recall_values: list[float] = []
    false_alarm_rate_values: list[float] = []
    for _ in range(repetitions):
        sample = rng.choices(clusters, k=len(clusters))
        events = sum(int(row["events"]) for row in sample)
        detected = sum(int(row["detected_events"]) for row in sample)
        false_alarms = sum(
            int(row["false_alarm_episodes"]) for row in sample
        )
        hours = sum(float(row["test_hours"]) for row in sample)
        recall_values.append(detected / events)
        false_alarm_rate_values.append(false_alarms / hours)
    return {
        "recall": [
            percentile(recall_values, 0.025),
            percentile(recall_values, 0.975),
        ],
        "false_alarms_per_hour": [
            percentile(false_alarm_rate_values, 0.025),
            percentile(false_alarm_rate_values, 0.975),
        ],
    }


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


def extract_alarms_hysteresis(
    timestamps: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    smooth_windows: int,
    min_alarm_windows: int,
    exit_margin: float,
    refractory_seconds: float,
    merge_gap: float = 1.0,
) -> list[dict[str, float | int]]:
    smoothed = (
        pd.Series(scores, dtype=float)
        .rolling(smooth_windows, min_periods=smooth_windows)
        .mean()
        .fillna(0.0)
        .to_numpy()
    )
    exit_threshold = max(0.0, threshold - exit_margin)
    runs: list[tuple[int, int]] = []
    inside = False
    start_index = 0
    for index, score in enumerate(smoothed):
        if not inside and score >= threshold:
            inside = True
            start_index = index
        elif inside and score < exit_threshold:
            runs.append((start_index, index - 1))
            inside = False
    if inside:
        runs.append((start_index, len(smoothed) - 1))

    alarms = []
    for start_index, end_index in runs:
        if end_index - start_index + 1 < min_alarm_windows:
            continue
        alarms.append(
            {
                "start_index": int(start_index),
                "end_index": int(end_index),
                "start_time": float(timestamps[start_index]),
                "end_time": float(
                    timestamps[end_index] + 1.0 / GRID_FPS
                ),
                "max_score": float(
                    smoothed[start_index : end_index + 1].max()
                ),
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
                merged[-1]["max_score"],
                alarm["max_score"],
            )
        else:
            merged.append(alarm)

    if refractory_seconds <= 0:
        return merged
    kept = []
    for alarm in merged:
        if (
            not kept
            or alarm["start_time"] - kept[-1]["end_time"]
            >= refractory_seconds
        ):
            kept.append(alarm)
    return kept


def evaluate_postprocess(
    predictions: pd.DataFrame,
    event_lookup: dict[str, pd.DataFrame],
    total_hours: float,
    threshold: float,
    smooth_windows: int,
    min_alarm_windows: int,
    exit_margin: float,
    refractory_seconds: float,
) -> dict[str, float]:
    detected_events: set[tuple[str, int]] = set()
    false_alarms = 0
    delays = []
    for recording_id, group in predictions.groupby("recording_id"):
        group = group.sort_values("window_end_time")
        alarms = extract_alarms_hysteresis(
            group["window_end_time"].to_numpy(float),
            group["score"].to_numpy(float),
            threshold,
            smooth_windows,
            min_alarm_windows,
            exit_margin,
            refractory_seconds,
        )
        truth = event_lookup.get(recording_id)
        if truth is None or truth.empty:
            false_alarms += len(alarms)
            continue
        matched_alarms = set()
        for alarm_index, alarm in enumerate(alarms):
            overlap = truth.loc[
                (
                    alarm["start_time"]
                    <= truth["end_time_s"] + POST_EVENT_SECONDS
                )
                & (alarm["end_time"] >= truth["start_time_s"])
            ]
            if overlap.empty:
                continue
            matched_alarms.add(alarm_index)
            for event_index, event in overlap.iterrows():
                detected_events.add((recording_id, int(event_index)))
                delays.append(
                    alarm["start_time"] - float(event["start_time_s"])
                )
        false_alarms += len(alarms) - len(matched_alarms)
    return {
        "detected_events": int(len(detected_events)),
        "event_recall": (
            len(detected_events)
            / sum(len(group) for group in event_lookup.values())
        ),
        "false_alarm_episodes": int(false_alarms),
        "false_alarms_per_hour": (
            false_alarms / total_hours
        ),
        "median_detection_delay_s": (
            float(np.median(delays)) if delays else np.nan
        ),
    }


def select_postprocess(
    candidates: pd.DataFrame,
    baseline_detected_events: int,
    budget: float,
) -> pd.Series:
    allowed_loss = MAX_VALIDATION_RECALL_LOSS_EVENTS
    feasible = candidates.loc[
        candidates["validation_detected_events"]
        >= baseline_detected_events - allowed_loss
    ].copy()
    if feasible.empty:
        feasible = candidates.copy()
    within_budget = feasible.loc[
        feasible["validation_false_alarms_per_hour"] <= budget
    ]
    if not within_budget.empty:
        feasible = within_budget
    return feasible.sort_values(
        [
            "validation_false_alarms_per_hour",
            "validation_detected_events",
            "exit_margin",
            "refractory_seconds",
        ],
        ascending=[True, False, True, True],
    ).iloc[0]


def summarize_pooled(folds: pd.DataFrame) -> pd.DataFrame:
    clusters = [
        {
            "subject": row.test_subject,
            "events": int(row.events),
            "detected_events": int(row.test_detected_events),
            "false_alarm_episodes": int(
                row.test_false_alarm_episodes
            ),
            "test_hours": float(row.test_hours),
        }
        for row in folds.itertuples(index=False)
    ]
    bootstrap = cluster_bootstrap(clusters)
    false_alarm_count = int(
        folds["test_false_alarm_episodes"].sum()
    )
    test_hours = float(folds["test_hours"].sum())
    poisson_low, poisson_high = poisson_exact_interval(
        false_alarm_count
    )
    return pd.DataFrame(
        [
            {
                "subjects": int(folds["test_subject"].nunique()),
                "events": int(folds["events"].sum()),
                "detected_events": int(
                    folds["test_detected_events"].sum()
                ),
                "event_recall": float(
                    folds["test_detected_events"].sum()
                    / folds["events"].sum()
                ),
                "event_recall_subject_bootstrap_95ci_low": bootstrap[
                    "recall"
                ][0],
                "event_recall_subject_bootstrap_95ci_high": bootstrap[
                    "recall"
                ][1],
                "false_alarm_episodes": false_alarm_count,
                "test_hours": test_hours,
                "false_alarms_per_hour": false_alarm_count / test_hours,
                "false_alarm_poisson_95ci_low": poisson_low / test_hours,
                "false_alarm_poisson_95ci_high": poisson_high / test_hours,
                "median_detection_delay_s": float(
                    folds["test_median_detection_delay_s"].median()
                ),
            }
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(args.input / "folds.csv", encoding="utf-8-sig")
    selected = folds.loc[
        (folds["model_variant"] == MODEL_VARIANT)
        & np.isclose(
            folds["hard_negative_weight"].astype(float),
            HARD_NEGATIVE_WEIGHT,
        )
        & np.isclose(folds["budget"].astype(float), BUDGET)
        & (folds["selection_policy"] == SELECTION_POLICY)
    ].copy()
    if selected.empty:
        raise ValueError("No selected best configuration in folds.csv")

    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recordings = pd.read_csv(RECORDING_SUMMARY, encoding="utf-8-sig")
    home_events = events.loc[events["dataset"] == "mm-ADL-Home"]
    home_recordings = recordings.loc[
        recordings["dataset"] == "mm-ADL-Home"
    ]
    duration_lookup = home_recordings.set_index("recording_id")[
        "grid_duration_s"
    ].to_dict()

    candidate_rows = []
    selected_rows = []
    for fold in selected.itertuples(index=False):
        prediction_dir = (
            args.input
            / "predictions"
            / fold.test_subject
            / MODEL_VARIANT
            / f"hard_{HARD_NEGATIVE_WEIGHT:g}"
        )
        weight = f"{float(fold.calibration_weight):g}"
        validation = pd.read_csv(
            prediction_dir / f"weight_{weight}_validation.csv",
            encoding="utf-8-sig",
        )
        test = pd.read_csv(
            prediction_dir / f"weight_{weight}_test.csv",
            encoding="utf-8-sig",
        )
        validation_ids = validation["recording_id"].unique().tolist()
        test_ids = test["recording_id"].unique().tolist()
        validation_events = home_events.loc[
            home_events["recording_id"].isin(validation_ids)
        ]
        test_events = home_events.loc[
            home_events["recording_id"].isin(test_ids)
        ]
        validation_lookup = {
            recording_id: group.sort_values("start_time_s")
            for recording_id, group in validation_events.groupby(
                "recording_id"
            )
        }
        test_lookup = {
            recording_id: group.sort_values("start_time_s")
            for recording_id, group in test_events.groupby(
                "recording_id"
            )
        }
        validation_hours = sum(
            duration_lookup[recording_id]
            for recording_id in validation_ids
        ) / 3600.0
        test_hours = sum(
            duration_lookup[recording_id] for recording_id in test_ids
        ) / 3600.0

        subject_candidates = []
        for exit_margin, refractory_seconds in (
            (exit_margin, refractory_seconds)
            for exit_margin in EXIT_MARGINS
            for refractory_seconds in REFRACTORY_SECONDS
        ):
            validation_result = evaluate_postprocess(
                validation,
                validation_lookup,
                validation_hours,
                float(fold.threshold),
                int(fold.smooth_windows),
                int(fold.min_alarm_windows),
                exit_margin,
                refractory_seconds,
            )
            test_result = evaluate_postprocess(
                test,
                test_lookup,
                test_hours,
                float(fold.threshold),
                int(fold.smooth_windows),
                int(fold.min_alarm_windows),
                exit_margin,
                refractory_seconds,
            )
            candidate_rows.append(
                {
                    "test_subject": fold.test_subject,
                    "exit_margin": exit_margin,
                    "refractory_seconds": refractory_seconds,
                    **{
                        f"validation_{key}": value
                        for key, value in validation_result.items()
                    },
                    **{
                        f"test_{key}": value
                        for key, value in test_result.items()
                    },
                }
            )
            subject_candidates.append(
                {
                    "exit_margin": exit_margin,
                    "refractory_seconds": refractory_seconds,
                    **{
                        f"validation_{key}": value
                        for key, value in validation_result.items()
                    },
                    **{
                        f"test_{key}": value
                        for key, value in test_result.items()
                    },
                }
            )

        baseline = next(
            row
            for row in subject_candidates
            if row["exit_margin"] == 0
            and row["refractory_seconds"] == 0
        )
        chosen = select_postprocess(
            pd.DataFrame(subject_candidates),
            int(baseline["validation_detected_events"]),
            BUDGET,
        )
        selected_rows.append(
            {
                "test_subject": fold.test_subject,
                "calibration_weight": float(fold.calibration_weight),
                "threshold": float(fold.threshold),
                "smooth_windows": int(fold.smooth_windows),
                "min_alarm_windows": int(fold.min_alarm_windows),
                "events": int(len(test_events)),
                "test_hours": test_hours,
                "exit_margin": float(chosen["exit_margin"]),
                "refractory_seconds": float(
                    chosen["refractory_seconds"]
                ),
                "validation_detected_events": int(
                    chosen["validation_detected_events"]
                ),
                "validation_event_recall": float(
                    chosen["validation_event_recall"]
                ),
                "validation_false_alarm_episodes": int(
                    chosen["validation_false_alarm_episodes"]
                ),
                "validation_false_alarms_per_hour": float(
                    chosen["validation_false_alarms_per_hour"]
                ),
                "test_detected_events": int(
                    chosen["test_detected_events"]
                ),
                "test_event_recall": float(
                    chosen["test_event_recall"]
                ),
                "test_false_alarm_episodes": int(
                    chosen["test_false_alarm_episodes"]
                ),
                "test_false_alarms_per_hour": float(
                    chosen["test_false_alarms_per_hour"]
                ),
                "test_median_detection_delay_s": float(
                    chosen["test_median_detection_delay_s"]
                ),
            }
        )
        print(
            f"finished {fold.test_subject}: margin="
            f"{chosen['exit_margin']}, refractory="
            f"{chosen['refractory_seconds']}",
            flush=True,
        )

    candidates = pd.DataFrame(candidate_rows)
    folds_out = pd.DataFrame(selected_rows)
    pooled = summarize_pooled(folds_out)
    candidates.to_csv(
        args.output / "candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )
    folds_out.to_csv(
        args.output / "folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pooled.to_csv(
        args.output / "pooled.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metadata = {
        "input": str(args.input),
        "model_variant": MODEL_VARIANT,
        "hard_negative_weight": HARD_NEGATIVE_WEIGHT,
        "budget": BUDGET,
        "selection_policy": SELECTION_POLICY,
        "exit_margins": list(EXIT_MARGINS),
        "refractory_seconds": list(REFRACTORY_SECONDS),
        "max_validation_recall_loss_events": (
            MAX_VALIDATION_RECALL_LOSS_EVENTS
        ),
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    main()
