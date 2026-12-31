from __future__ import annotations

import argparse
import itertools
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_mmadl_events import GRID_FPS, extract_alarms
from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    RECORDING_SUMMARY,
)
from run_mmadl_rf_geometry_delayed import SEQUENCE_ROOT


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
    / "v3_motion_gate_1s"
)
POST_EVENT_SECONDS = 1.0
BUDGET = 0.5
MODEL_VARIANT = "pooled"
HARD_NEGATIVE_WEIGHT = 1.0
SELECTION_POLICY = "point"
PRE_SECONDS = 1.5
POST_EXTRA_SECONDS = 0.25

# Feature indices follow build_mmadl_geometry_sequences.py.
NEGATIVE_VELOCITY_MEAN_ABS = 4
Z_MEAN = 19
Z_MIN = 21
Z_MAX = 22
Z_Q10 = 23
Z_Q50 = 25
Z_Q90 = 27

HEIGHT_DROP_THRESHOLDS = (0.0, 0.10, 0.20, 0.30, 0.40, 0.50)
NEGATIVE_VELOCITY_THRESHOLDS = (0.0, 0.10, 0.20, 0.30, 0.50)
SPREAD_INCREASE_THRESHOLDS = (-10.0, -0.10, 0.0, 0.10, 0.20)
VERTICAL_EXCURSION_THRESHOLDS = (0.0, 0.40, 0.80, 1.20)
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


def load_sequence(
    recording_id: str,
) -> dict[str, np.ndarray]:
    path = (
        SEQUENCE_ROOT
        / "mm-ADL-Home"
        / f"{recording_id}.npz"
    )
    with np.load(path) as data:
        return {
            "timestamp": data["timestamp"].astype(np.float64),
            "features": data["features"].astype(np.float32),
            "observed": data["observed_mask"].astype(bool),
        }


def motion_features(
    sequence: dict[str, np.ndarray],
    start_time: float,
    end_time: float,
) -> dict[str, float]:
    timestamps = sequence["timestamp"]
    features = sequence["features"]
    observed = sequence["observed"]
    pre_mask = (
        (timestamps >= start_time - PRE_SECONDS)
        & (timestamps < start_time)
        & observed
    )
    event_mask = (
        (timestamps >= start_time)
        & (timestamps <= end_time + POST_EXTRA_SECONDS)
        & observed
    )
    if not pre_mask.any() or not event_mask.any():
        return {
            "height_drop_m": 0.0,
            "negative_velocity_peak": 0.0,
            "spread_increase_m": -10.0,
            "vertical_excursion_m": 0.0,
            "pre_observed_frames": int(pre_mask.sum()),
            "event_observed_frames": int(event_mask.sum()),
        }
    pre = features[pre_mask]
    event = features[event_mask]
    pre_height = float(np.mean(pre[:, Z_Q50]))
    event_height_min = float(np.min(event[:, Z_Q50]))
    pre_spread = float(
        np.mean(pre[:, Z_Q90] - pre[:, Z_Q10])
    )
    event_spread = float(
        np.max(event[:, Z_Q90] - event[:, Z_Q10])
    )
    combined = np.concatenate([pre, event], axis=0)
    return {
        "height_drop_m": max(0.0, pre_height - event_height_min),
        "negative_velocity_peak": float(
            np.max(
                np.concatenate(
                    [
                        pre[:, NEGATIVE_VELOCITY_MEAN_ABS],
                        event[:, NEGATIVE_VELOCITY_MEAN_ABS],
                    ]
                )
            )
        ),
        "spread_increase_m": event_spread - pre_spread,
        "vertical_excursion_m": float(
            np.max(combined[:, Z_MAX])
            - np.min(combined[:, Z_MIN])
        ),
        "pre_observed_frames": int(pre_mask.sum()),
        "event_observed_frames": int(event_mask.sum()),
    }


def alarm_records(
    subject: str,
    predictions: pd.DataFrame,
    event_lookup: dict[str, pd.DataFrame],
    total_hours: float,
    rule: dict[str, float],
) -> pd.DataFrame:
    sequence_cache: dict[str, dict[str, np.ndarray]] = {}
    rows = []
    for recording_id, group in predictions.groupby("recording_id"):
        group = group.sort_values("window_end_time")
        sequence = sequence_cache.setdefault(
            recording_id,
            load_sequence(recording_id),
        )
        alarms = extract_alarms(
            group["window_end_time"].to_numpy(float),
            group["score"].to_numpy(float),
            float(rule["threshold"]),
            int(rule["smooth_windows"]),
            int(rule["min_alarm_windows"]),
            1.0,
        )
        truth = event_lookup.get(recording_id)
        if truth is None:
            truth = pd.DataFrame(columns=["start_time_s", "end_time_s"])
        for alarm in alarms:
            overlap = truth.loc[
                (
                    alarm["start_time"]
                    <= truth["end_time_s"] + POST_EVENT_SECONDS
                )
                & (alarm["end_time"] >= truth["start_time_s"])
            ]
            matched = [
                (recording_id, int(index)) for index in overlap.index
            ]
            delay = (
                alarm["start_time"]
                - min(float(truth.loc[index, "start_time_s"]) for index in overlap.index)
                if len(overlap)
                else np.nan
            )
            decision_delay = (
                alarm["end_time"]
                + POST_EXTRA_SECONDS
                - min(
                    float(truth.loc[index, "start_time_s"])
                    for index in overlap.index
                )
                if len(overlap)
                else np.nan
            )
            rows.append(
                {
                    "test_subject": subject,
                    "recording_id": recording_id,
                    "start_time": alarm["start_time"],
                    "end_time": alarm["end_time"],
                    "duration_s": (
                        alarm["end_time"] - alarm["start_time"]
                    ),
                    "max_score": alarm["max_score"],
                    "matched_events": matched,
                    "delay_s": delay,
                    "decision_delay_s": decision_delay,
                    **motion_features(
                        sequence,
                        alarm["start_time"],
                        alarm["end_time"],
                    ),
                }
            )
    frame = pd.DataFrame(rows)
    frame.attrs["total_hours"] = total_hours
    frame.attrs["total_events"] = sum(
        len(group) for group in event_lookup.values()
    )
    return frame


def apply_gate(
    alarms: pd.DataFrame,
    height_drop: float,
    negative_velocity: float,
    spread_increase: float,
    vertical_excursion: float,
) -> dict[str, float]:
    if alarms.empty:
        return {
            "detected_events": 0,
            "event_recall": 0.0,
            "false_alarm_episodes": 0,
            "false_alarms_per_hour": 0.0,
            "median_detection_delay_s": np.nan,
            "median_decision_delay_s": np.nan,
        }
    kept = alarms.loc[
        (alarms["height_drop_m"] >= height_drop)
        & (
            alarms["negative_velocity_peak"]
            >= negative_velocity
        )
        & (alarms["spread_increase_m"] >= spread_increase)
        & (alarms["vertical_excursion_m"] >= vertical_excursion)
    ]
    detected_events = {
        event
        for events in kept["matched_events"]
        for event in events
    }
    false_alarms = int(kept["matched_events"].map(len).eq(0).sum())
    delays = kept.loc[
        kept["matched_events"].map(len) > 0,
        "delay_s",
    ].dropna()
    decision_delays = kept.loc[
        kept["matched_events"].map(len) > 0,
        "decision_delay_s",
    ].dropna()
    total_hours = float(alarms.attrs["total_hours"])
    total_events = int(alarms.attrs["total_events"])
    return {
        "detected_events": int(len(detected_events)),
        "event_recall": len(detected_events) / total_events,
        "false_alarm_episodes": false_alarms,
        "false_alarms_per_hour": false_alarms / total_hours,
        "median_detection_delay_s": (
            float(delays.median()) if len(delays) else np.nan
        ),
        "median_decision_delay_s": (
            float(decision_delays.median())
            if len(decision_delays)
            else np.nan
        ),
    }


def gate_grid(alarms: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (
        height_drop,
        negative_velocity,
        spread_increase,
        vertical_excursion,
    ) in itertools.product(
        HEIGHT_DROP_THRESHOLDS,
        NEGATIVE_VELOCITY_THRESHOLDS,
        SPREAD_INCREASE_THRESHOLDS,
        VERTICAL_EXCURSION_THRESHOLDS,
    ):
        rows.append(
            {
                "min_height_drop_m": height_drop,
                "min_negative_velocity": negative_velocity,
                "min_spread_increase_m": spread_increase,
                "min_vertical_excursion_m": vertical_excursion,
                **apply_gate(
                    alarms,
                    height_drop,
                    negative_velocity,
                    spread_increase,
                    vertical_excursion,
                ),
            }
        )
    return pd.DataFrame(rows)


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
    hours = float(folds["test_hours"].sum())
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
                "event_recall": folds["test_detected_events"].sum()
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
                    "test_median_detection_delay_s"
                ].median(),
                "median_decision_delay_s": folds[
                    "test_median_decision_delay_s"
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
    selected_rows = []
    all_validation_rows = []
    all_test_rows = []
    candidate_rows = []

    for fold in selected.itertuples(index=False):
        prediction_dir = (
            args.input
            / "predictions"
            / fold.test_subject
            / MODEL_VARIANT
            / f"hard_{HARD_NEGATIVE_WEIGHT:g}"
        )
        weight = f"{float(fold.calibration_weight):g}"
        validation_predictions = pd.read_csv(
            prediction_dir / f"weight_{weight}_validation.csv",
            encoding="utf-8-sig",
        )
        test_predictions = pd.read_csv(
            prediction_dir / f"weight_{weight}_test.csv",
            encoding="utf-8-sig",
        )
        validation_ids = (
            validation_predictions["recording_id"].unique().tolist()
        )
        test_ids = test_predictions["recording_id"].unique().tolist()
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
        rule = {
            "threshold": float(fold.threshold),
            "smooth_windows": int(fold.smooth_windows),
            "min_alarm_windows": int(fold.min_alarm_windows),
        }
        validation_alarms = alarm_records(
            fold.test_subject,
            validation_predictions,
            validation_lookup,
            validation_hours,
            rule,
        )
        test_alarms = alarm_records(
            fold.test_subject,
            test_predictions,
            test_lookup,
            test_hours,
            rule,
        )
        validation_grid = gate_grid(validation_alarms)
        baseline = validation_grid.loc[
            np.isclose(validation_grid["min_height_drop_m"], 0.0)
            & np.isclose(
                validation_grid["min_negative_velocity"],
                0.0,
            )
            & np.isclose(
                validation_grid["min_spread_increase_m"],
                -10.0,
            )
            & np.isclose(
                validation_grid["min_vertical_excursion_m"],
                0.0,
            )
        ].iloc[0]
        feasible = validation_grid.loc[
            validation_grid["detected_events"]
            >= int(baseline["detected_events"])
            - MAX_VALIDATION_RECALL_LOSS_EVENTS
        ].copy()
        if feasible.empty:
            feasible = validation_grid.copy()
        chosen = feasible.sort_values(
            [
                "false_alarm_episodes",
                "detected_events",
                "min_height_drop_m",
                "min_negative_velocity",
                "min_spread_increase_m",
                "min_vertical_excursion_m",
            ],
            ascending=[True, False, True, True, True, True],
        ).iloc[0]
        test_result = apply_gate(
            test_alarms,
            float(chosen["min_height_drop_m"]),
            float(chosen["min_negative_velocity"]),
            float(chosen["min_spread_increase_m"]),
            float(chosen["min_vertical_excursion_m"]),
        )
        selected_rows.append(
            {
                "test_subject": fold.test_subject,
                "calibration_weight": float(fold.calibration_weight),
                "threshold": rule["threshold"],
                "smooth_windows": rule["smooth_windows"],
                "min_alarm_windows": rule["min_alarm_windows"],
                "events": int(len(test_events)),
                "test_hours": test_hours,
                **chosen.to_dict(),
                **{
                    f"test_{key}": value
                    for key, value in test_result.items()
                },
            }
        )
        validation_alarms = validation_alarms.copy()
        validation_alarms["split"] = "validation"
        test_alarms = test_alarms.copy()
        test_alarms["split"] = "test"
        all_validation_rows.append(validation_alarms)
        all_test_rows.append(test_alarms)
        for row in validation_grid.to_dict(orient="records"):
            candidate_rows.append(
                {
                    "test_subject": fold.test_subject,
                    **row,
                }
            )
        print(f"finished {fold.test_subject}", flush=True)

    folds_out = pd.DataFrame(selected_rows)
    pooled = summarize_pooled(folds_out)
    folds_out.to_csv(
        args.output / "folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(candidate_rows).to_csv(
        args.output / "validation_candidates.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat(all_validation_rows, ignore_index=True).to_csv(
        args.output / "validation_alarm_features.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat(all_test_rows, ignore_index=True).to_csv(
        args.output / "test_alarm_features.csv",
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
        "max_validation_recall_loss_events": (
            MAX_VALIDATION_RECALL_LOSS_EVENTS
        ),
        "height_drop_thresholds": list(HEIGHT_DROP_THRESHOLDS),
        "negative_velocity_thresholds": list(
            NEGATIVE_VELOCITY_THRESHOLDS
        ),
        "spread_increase_thresholds": list(
            SPREAD_INCREASE_THRESHOLDS
        ),
        "vertical_excursion_thresholds": list(
            VERTICAL_EXCURSION_THRESHOLDS
        ),
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    main()
