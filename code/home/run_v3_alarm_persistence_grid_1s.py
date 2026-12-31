from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

import run_mmadl_hgb_geometry_nested as nested
from evaluate_mmadl_events import extract_alarms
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
    / "v3_alarm_persistence_grid_1s"
)
POST_EVENT_SECONDS = 1.0
BUDGET = 0.5
MODEL_VARIANT = "pooled"
HARD_NEGATIVE_WEIGHT = 1.0
CALIBRATION_WEIGHTS = (1.0, 3.0, 10.0, 30.0)
THRESHOLDS = np.round(np.arange(0.10, 0.96, 0.05), 2)
SMOOTH_WINDOWS = (1, 3, 5)
MIN_ALARM_WINDOWS = (1, 2, 3, 5, 7, 10)


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def cluster_bootstrap(
    clusters: list[dict[str, float | str]],
) -> dict[str, list[float]]:
    rng = random.Random(20261206)
    recalls = []
    false_alarm_rates = []
    for _ in range(20_000):
        sample = rng.choices(clusters, k=len(clusters))
        recalls.append(
            sum(int(row["detected_events"]) for row in sample)
            / sum(int(row["events"]) for row in sample)
        )
        false_alarm_rates.append(
            sum(
                int(row["false_alarm_episodes"])
                for row in sample
            )
            / sum(float(row["test_hours"]) for row in sample)
        )
    return {
        "recall": [
            percentile(recalls, 0.025),
            percentile(recalls, 0.975),
        ],
        "false_alarms_per_hour": [
            percentile(false_alarm_rates, 0.025),
            percentile(false_alarm_rates, 0.975),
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


def evaluate_grid(
    predictions: pd.DataFrame,
    event_lookup: dict[str, pd.DataFrame],
    total_hours: float,
) -> pd.DataFrame:
    recording_groups = {
        recording_id: group.sort_values("window_end_time")
        for recording_id, group in predictions.groupby("recording_id")
    }
    rows = []
    for threshold, smooth, minimum in itertools.product(
        THRESHOLDS,
        SMOOTH_WINDOWS,
        MIN_ALARM_WINDOWS,
    ):
        detected_events: set[tuple[str, int]] = set()
        false_alarms = 0
        delays = []
        alarm_lengths = []
        for recording_id, group in recording_groups.items():
            alarms = extract_alarms(
                group["window_end_time"].to_numpy(float),
                group["score"].to_numpy(float),
                float(threshold),
                smooth,
                minimum,
                1.0,
            )
            truth = event_lookup.get(recording_id)
            if truth is None or truth.empty:
                false_alarms += len(alarms)
                alarm_lengths.extend(
                    alarm["end_time"] - alarm["start_time"]
                    for alarm in alarms
                )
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
                    alarm_lengths.append(
                        alarm["end_time"] - alarm["start_time"]
                    )
                    continue
                matched_alarms.add(alarm_index)
                for event_index, event in overlap.iterrows():
                    detected_events.add(
                        (recording_id, int(event_index))
                    )
                    delays.append(
                        alarm["start_time"]
                        - float(event["start_time_s"])
                    )
            false_alarms += len(alarms) - len(matched_alarms)
        rows.append(
            {
                "threshold": float(threshold),
                "smooth_windows": int(smooth),
                "min_alarm_windows": int(minimum),
                "detected_events": int(len(detected_events)),
                "event_recall": len(detected_events)
                / sum(len(group) for group in event_lookup.values()),
                "false_alarm_episodes": int(false_alarms),
                "false_alarms_per_hour": false_alarms / total_hours,
                "median_false_alarm_duration_s": (
                    float(np.median(alarm_lengths))
                    if alarm_lengths
                    else np.nan
                ),
                "median_detection_delay_s": (
                    float(np.median(delays)) if delays else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_pooled(folds: pd.DataFrame) -> pd.DataFrame:
    clusters = [
        {
            "subject": row.test_subject,
            "events": int(row.events),
            "detected_events": int(row.detected_events),
            "false_alarm_episodes": int(row.false_alarm_episodes),
            "test_hours": float(row.test_hours),
        }
        for row in folds.itertuples(index=False)
    ]
    bootstrap = cluster_bootstrap(clusters)
    false_alarm_count = int(folds["false_alarm_episodes"].sum())
    hours = float(folds["test_hours"].sum())
    poisson_low, poisson_high = poisson_exact_interval(
        false_alarm_count
    )
    return pd.DataFrame(
        [
            {
                "subjects": int(folds["test_subject"].nunique()),
                "events": int(folds["events"].sum()),
                "detected_events": int(folds["detected_events"].sum()),
                "event_recall": folds["detected_events"].sum()
                / folds["events"].sum(),
                "event_recall_subject_bootstrap_95ci_low": bootstrap[
                    "recall"
                ][0],
                "event_recall_subject_bootstrap_95ci_high": bootstrap[
                    "recall"
                ][1],
                "false_alarm_episodes": false_alarm_count,
                "test_hours": hours,
                "false_alarms_per_hour": false_alarm_count / hours,
                "false_alarm_poisson_95ci_low": poisson_low / hours,
                "false_alarm_poisson_95ci_high": poisson_high / hours,
                "median_detection_delay_s": folds[
                    "median_detection_delay_s"
                ].median(),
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
    source_folds = pd.read_csv(
        args.input / "folds.csv",
        encoding="utf-8-sig",
    )
    subjects = sorted(
        source_folds.loc[
            (source_folds["model_variant"] == MODEL_VARIANT)
            & np.isclose(
                source_folds["hard_negative_weight"].astype(float),
                HARD_NEGATIVE_WEIGHT,
            )
            & np.isclose(source_folds["budget"].astype(float), BUDGET)
            & (source_folds["selection_policy"] == "point"),
            "test_subject",
        ].unique()
    )
    if not subjects:
        raise ValueError("No matching configuration in source folds")

    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recordings = pd.read_csv(RECORDING_SUMMARY, encoding="utf-8-sig")
    home_events = events.loc[events["dataset"] == "mm-ADL-Home"]
    home_recordings = recordings.loc[
        recordings["dataset"] == "mm-ADL-Home"
    ]
    duration_lookup = home_recordings.set_index("recording_id")[
        "grid_duration_s"
    ].to_dict()

    fold_rows = []
    recipe_rows = []
    for subject in subjects:
        candidates = []
        for weight in CALIBRATION_WEIGHTS:
            prediction_dir = (
                args.input
                / "predictions"
                / subject
                / MODEL_VARIANT
                / f"hard_{HARD_NEGATIVE_WEIGHT:g}"
            )
            validation = pd.read_csv(
                prediction_dir
                / f"weight_{weight:g}_validation.csv",
                encoding="utf-8-sig",
            )
            test = pd.read_csv(
                prediction_dir
                / f"weight_{weight:g}_test.csv",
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
                duration_lookup[recording_id]
                for recording_id in test_ids
            ) / 3600.0
            validation_grid = evaluate_grid(
                validation,
                validation_lookup,
                validation_hours,
            )
            test_grid = evaluate_grid(
                test,
                test_lookup,
                test_hours,
            )
            validation_grid["calibration_weight"] = weight
            candidates.append(
                {
                    "weight": weight,
                    "validation_grid": validation_grid,
                    "test_grid": test_grid,
                    "events": int(len(test_events)),
                    "test_hours": test_hours,
                }
            )
        combined = pd.concat(
            [candidate["validation_grid"] for candidate in candidates],
            ignore_index=True,
        )
        eligible = combined.loc[
            combined["false_alarms_per_hour"] <= BUDGET
        ]
        if eligible.empty:
            continue
        selected = eligible.sort_values(
            [
                "event_recall",
                "false_alarms_per_hour",
                "min_alarm_windows",
                "calibration_weight",
            ],
            ascending=[False, True, False, True],
        ).iloc[0]
        candidate = next(
            value
            for value in candidates
            if value["weight"] == float(selected["calibration_weight"])
        )
        test_result = candidate["test_grid"].loc[
            np.isclose(
                candidate["test_grid"]["threshold"],
                selected["threshold"],
            )
            & (
                candidate["test_grid"]["smooth_windows"]
                == int(selected["smooth_windows"])
            )
            & (
                candidate["test_grid"]["min_alarm_windows"]
                == int(selected["min_alarm_windows"])
            )
        ].iloc[0]
        recipe_rows.append(
            {
                "test_subject": subject,
                "calibration_weight": float(selected["calibration_weight"]),
                **selected.to_dict(),
            }
        )
        fold_rows.append(
            {
                "test_subject": subject,
                "calibration_weight": float(selected["calibration_weight"]),
                "events": candidate["events"],
                "test_hours": candidate["test_hours"],
                "validation_event_recall": float(
                    selected["event_recall"]
                ),
                "validation_false_alarms_per_hour": float(
                    selected["false_alarms_per_hour"]
                ),
                "threshold": float(selected["threshold"]),
                "smooth_windows": int(selected["smooth_windows"]),
                "min_alarm_windows": int(selected["min_alarm_windows"]),
                "detected_events": int(test_result["detected_events"]),
                "event_recall": float(test_result["event_recall"]),
                "false_alarm_episodes": int(
                    test_result["false_alarm_episodes"]
                ),
                "false_alarms_per_hour": float(
                    test_result["false_alarms_per_hour"]
                ),
                "median_false_alarm_duration_s": float(
                    test_result["median_false_alarm_duration_s"]
                ),
                "median_detection_delay_s": float(
                    test_result["median_detection_delay_s"]
                ),
            }
        )
        print(f"finished {subject}", flush=True)

    folds = pd.DataFrame(fold_rows)
    recipes = pd.DataFrame(recipe_rows)
    pooled = summarize_pooled(folds)
    folds.to_csv(
        args.output / "folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    recipes.to_csv(
        args.output / "recipes.csv",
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
        "budget": BUDGET,
        "model_variant": MODEL_VARIANT,
        "hard_negative_weight": HARD_NEGATIVE_WEIGHT,
        "thresholds": THRESHOLDS.tolist(),
        "smooth_windows": list(SMOOTH_WINDOWS),
        "min_alarm_windows": list(MIN_ALARM_WINDOWS),
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    main()
