from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

import run_mmadl_hgb_geometry_nested as nested
from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    RECORDING_SUMMARY,
    SPLIT_ASSIGNMENTS,
    fit_hgb,
)
from run_mmadl_rf_baseline import WINDOW_FRAMES
from run_mmadl_rf_geometry_delayed import (
    MANIFEST,
    SEQUENCE_ROOT,
    STRIDE_FRAMES,
    load_delayed_dataset,
)


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_risk_controlled_donor_ensemble_1s"
)
POST_EVENT_SECONDS = 1.0
MIN_EVENTS = 10
WEIGHTS = (1.0, 3.0, 10.0, 30.0)
BUDGETS = (0.25, 0.5, 1.0, 2.0, 5.0)
SELECTION_POLICIES = ("point", "one_se")
MODEL_VARIANTS = ("pooled", "donor_ensemble")
HARD_NEGATIVE_WEIGHTS = (1.0, 5.0)
HARD_NEGATIVE_ACTIVITIES = {
    "LayBed-Stationary",
    "Sit-Stationary",
    "Transition-LayBed-to-Sit",
    "Transition-Sit-to-LayBed",
}
HARD_NEGATIVE_PROFILES = {
    "broad": HARD_NEGATIVE_ACTIVITIES,
    "laybed": {"LayBed-Stationary"},
    "transitions": {
        "Transition-LayBed-to-Sit",
        "Transition-Sit-to-LayBed",
    },
}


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
    seed: int,
    repetitions: int,
) -> dict[str, object]:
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


def load_dataset_with_activity(
    dataset: str,
    events: pd.DataFrame,
) -> dict[str, object]:
    base = load_delayed_dataset(
        dataset,
        events,
        post_event_seconds=POST_EVENT_SECONDS,
    )
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == dataset]
    activities: list[np.ndarray] = []
    for item in manifest.itertuples(index=False):
        with np.load(
            SEQUENCE_ROOT / dataset / f"{item.recording_id}.npz"
        ) as data:
            timestamps = data["timestamp"].astype(np.float64)
            base_binary = data["binary_label"].astype(np.int8)
            label_name = data["label_name"].astype(str)
            frame_valid = data["frame_valid"].astype(np.bool_)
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
                    & (
                        timestamps
                        < event.end_time_s + POST_EVENT_SECONDS
                    )
                )
            extended_binary = np.full(len(timestamps), -1, dtype=np.int8)
            extended_binary[base_binary == 0] = 0
            extended_binary[extended_positive] = 1
            labels = extended_binary[ends]
            invalid_prefix = np.concatenate(
                ([0], np.cumsum(~frame_valid, dtype=np.int64))
            )
            window_invalid = invalid_prefix[ends + 1] - invalid_prefix[starts]
            keep = (labels >= 0) & (window_invalid == 0)
            activities.append(label_name[ends[keep]])
    base["activity_name"] = np.concatenate(activities)
    return base


def build_sample_weights(
    target: dict[str, object],
    calibration_mask: np.ndarray,
    calibration_weight: float,
    hard_negative_weight: float,
    hard_negative_activities: set[str],
) -> np.ndarray:
    target_labels = np.asarray(target["target"])
    activity_names = np.asarray(target["activity_name"])
    calibration_weights = np.ones(
        int(calibration_mask.sum()),
        dtype=np.float32,
    ) * calibration_weight
    hard_negative_mask = (
        target_labels[calibration_mask] == 0
    ) & np.isin(
        activity_names[calibration_mask],
        list(hard_negative_activities),
    )
    calibration_weights[hard_negative_mask] *= hard_negative_weight
    return calibration_weights


def fit_weighted_model(
    source: dict[str, object],
    target: dict[str, object],
    calibration_mask: np.ndarray,
    calibration_weight: float,
    hard_negative_weight: float,
    hard_negative_activities: set[str],
):
    source_features = np.asarray(source["features"])
    source_target = np.asarray(source["target"])
    target_features = np.asarray(target["features"])
    target_target = np.asarray(target["target"])
    calibration_weights = build_sample_weights(
        target,
        calibration_mask,
        calibration_weight,
        hard_negative_weight,
        hard_negative_activities,
    )
    train_features = np.concatenate(
        [source_features, target_features[calibration_mask]]
    )
    train_target = np.concatenate(
        [source_target, target_target[calibration_mask]]
    )
    sample_weight = np.concatenate(
        [
            np.ones(len(source_target), dtype=np.float32),
            calibration_weights,
        ]
    )
    return fit_hgb(train_features, train_target, sample_weight)


def score_model_bundle(
    source: dict[str, object],
    target: dict[str, object],
    calibration_ids: list[str],
    validation_mask: np.ndarray,
    test_mask: np.ndarray,
    calibration_weight: float,
    hard_negative_weight: float,
    model_variant: str,
    hard_negative_activities: set[str],
) -> tuple[np.ndarray, np.ndarray]:
    recording_id = np.asarray(target["recording_id"])
    model_masks: list[np.ndarray]
    if model_variant == "pooled":
        model_masks = [np.isin(recording_id, calibration_ids)]
    elif model_variant == "donor_ensemble":
        model_masks = [
            recording_id == calibration_id
            for calibration_id in calibration_ids
        ]
    else:
        raise ValueError(f"Unsupported model variant: {model_variant}")

    validation_scores = []
    test_scores = []
    target_features = np.asarray(target["features"])
    for calibration_mask in model_masks:
        model = fit_weighted_model(
            source,
            target,
            calibration_mask,
            calibration_weight,
            hard_negative_weight,
            hard_negative_activities,
        )
        validation_scores.append(
            model.predict_proba(target_features[validation_mask])[:, 1]
        )
        test_scores.append(
            model.predict_proba(target_features[test_mask])[:, 1]
        )
    return (
        np.mean(validation_scores, axis=0),
        np.mean(test_scores, axis=0),
    )


def select_rule(
    validation_candidates: pd.DataFrame,
    budget: float,
    policy: str,
    validation_event_count: int,
) -> pd.Series | None:
    eligible = validation_candidates.loc[
        validation_candidates["false_alarms_per_hour"] <= budget
    ].copy()
    if eligible.empty:
        return None
    if policy == "point":
        selected = eligible.sort_values(
            [
                "event_recall",
                "false_alarms_per_hour",
                "calibration_weight",
            ],
            ascending=[False, True, True],
        ).iloc[0]
        return selected
    if policy != "one_se":
        raise ValueError(f"Unsupported selection policy: {policy}")

    best_recall = float(eligible["event_recall"].max())
    standard_error = math.sqrt(
        max(best_recall * (1.0 - best_recall), 1e-12)
        / max(validation_event_count, 1)
    )
    lower_bound = max(0.0, best_recall - standard_error)
    near_best = eligible.loc[
        eligible["event_recall"] >= lower_bound
    ]
    return near_best.sort_values(
        [
            "false_alarms_per_hour",
            "event_recall",
            "calibration_weight",
        ],
        ascending=[True, False, True],
    ).iloc[0]


def exact_result(grid: pd.DataFrame, rule: pd.Series) -> pd.Series:
    selected = grid.loc[
        np.isclose(grid["threshold"], rule["threshold"])
        & (
            grid["smooth_windows"]
            == int(rule["smooth_windows"])
        )
        & (
            grid["min_alarm_windows"]
            == int(rule["min_alarm_windows"])
        )
    ]
    if len(selected) != 1:
        raise ValueError("Could not resolve exactly one test result")
    return selected.iloc[0]


def summarize_pooled(folds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    group_columns = [
        "model_variant",
        "hard_negative_weight",
        "budget",
        "selection_policy",
    ]
    for keys, group in folds.groupby(group_columns, sort=True):
        model_variant, hard_weight, budget, policy = keys
        clusters = [
            {
                "subject": row.test_subject,
                "events": int(row.events),
                "detected_events": int(row.detected_events),
                "false_alarm_episodes": int(
                    row.false_alarm_episodes
                ),
                "test_hours": float(row.test_hours),
            }
            for row in group.itertuples(index=False)
        ]
        bootstrap = cluster_bootstrap(
            clusters,
            seed=20261206,
            repetitions=20_000,
        )
        false_alarm_count = int(
            group["false_alarm_episodes"].sum()
        )
        test_hours = float(group["test_hours"].sum())
        poisson_low, poisson_high = poisson_exact_interval(
            false_alarm_count
        )
        rows.append(
            {
                "model_variant": model_variant,
                "hard_negative_weight": float(hard_weight),
                "budget": float(budget),
                "selection_policy": policy,
                "subjects": int(group["test_subject"].nunique()),
                "selected_weights": ";".join(
                    map(
                        lambda value: f"{float(value):g}",
                        group["calibration_weight"].tolist(),
                    )
                ),
                "events": int(group["events"].sum()),
                "detected_events": int(
                    group["detected_events"].sum()
                ),
                "event_recall": float(
                    group["detected_events"].sum()
                    / group["events"].sum()
                ),
                "event_recall_subject_bootstrap_95ci_low": (
                    bootstrap["recall"][0]
                ),
                "event_recall_subject_bootstrap_95ci_high": (
                    bootstrap["recall"][1]
                ),
                "false_alarm_episodes": int(
                    group["false_alarm_episodes"].sum()
                ),
                "test_hours": float(group["test_hours"].sum()),
                "false_alarms_per_hour": float(
                    group["false_alarm_episodes"].sum()
                    / group["test_hours"].sum()
                ),
                "false_alarm_poisson_95ci_low": (
                    poisson_low / test_hours
                ),
                "false_alarm_poisson_95ci_high": (
                    poisson_high / test_hours
                ),
                "median_detection_delay_s": float(
                    group["median_detection_delay_s"].median()
                ),
            }
        )
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--hard-negative-weights",
        default="1,5",
        help="Comma-separated multipliers, for example 1,2,5.",
    )
    parser.add_argument(
        "--hard-negative-profile",
        choices=sorted(HARD_NEGATIVE_PROFILES),
        default="broad",
    )
    parser.add_argument(
        "--model-variants",
        default="pooled,donor_ensemble",
    )
    parser.add_argument(
        "--selection-policies",
        default="point,one_se",
    )
    parser.add_argument(
        "--budgets",
        default="0.25,0.5,1,2,5",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hard_negative_weights = tuple(
        float(value)
        for value in args.hard_negative_weights.split(",")
        if value.strip()
    )
    model_variants = tuple(
        value.strip()
        for value in args.model_variants.split(",")
        if value.strip()
    )
    selection_policies = tuple(
        value.strip()
        for value in args.selection_policies.split(",")
        if value.strip()
    )
    budgets = tuple(
        float(value)
        for value in args.budgets.split(",")
        if value.strip()
    )
    hard_negative_activities = set(
        HARD_NEGATIVE_PROFILES[args.hard_negative_profile]
    )
    unknown_variants = set(model_variants) - set(MODEL_VARIANTS)
    unknown_policies = set(selection_policies) - set(
        SELECTION_POLICIES
    )
    if unknown_variants:
        raise ValueError(f"Unknown model variants: {unknown_variants}")
    if unknown_policies:
        raise ValueError(f"Unknown selection policies: {unknown_policies}")
    args.output.mkdir(parents=True, exist_ok=True)
    nested.POST_EVENT_SECONDS = POST_EVENT_SECONDS
    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recordings = pd.read_csv(RECORDING_SUMMARY, encoding="utf-8-sig")
    source = load_dataset_with_activity("mm-ADL", events)
    target = load_dataset_with_activity("mm-ADL-Home", events)
    home_events = events.loc[events["dataset"] == "mm-ADL-Home"]
    home_recordings = recordings.loc[
        recordings["dataset"] == "mm-ADL-Home"
    ]
    duration_lookup = home_recordings.set_index("recording_id")[
        "grid_duration_s"
    ].to_dict()
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]
    subjects = sorted(target["manifest"]["subject_id"].unique())
    recording_id = np.asarray(target["recording_id"])
    fold_rows = []
    recipe_rows = []

    for subject in subjects:
        donors = [value for value in subjects if value != subject]
        calibration_ids = []
        validation_ids = []
        for donor in donors:
            donor_ids = target["manifest"].loc[
                target["manifest"]["subject_id"] == donor,
                "recording_id",
            ].tolist()
            calibration_id = next(
                recording_id_value
                for recording_id_value in donor_ids
                if len(
                    home_events.loc[
                        home_events["recording_id"]
                        == recording_id_value
                    ]
                )
                >= MIN_EVENTS
            )
            calibration_ids.append(calibration_id)
            validation_ids.extend(
                recording_id_value
                for recording_id_value in donor_ids
                if recording_id_value != calibration_id
            )
        validation_mask = np.isin(recording_id, validation_ids)
        test_ids = list(
            splits.loc[
                (splits["heldout_group"] == subject)
                & (splits["assigned_split"] == "test"),
                "recording_id",
            ]
        )
        test_mask = np.isin(recording_id, test_ids)
        validation_events = home_events.loc[
            home_events["recording_id"].isin(validation_ids)
        ]
        test_events = home_events.loc[
            home_events["recording_id"].isin(test_ids)
        ]
        validation_lookup = {
            recording_id_value: group.sort_values("start_time_s")
            for recording_id_value, group in validation_events.groupby(
                "recording_id"
            )
        }
        test_lookup = {
            recording_id_value: group.sort_values("start_time_s")
            for recording_id_value, group in test_events.groupby(
                "recording_id"
            )
        }
        validation_event_count = sum(
            len(group) for group in validation_lookup.values()
        )
        validation_hours = sum(
            duration_lookup[recording_id_value]
            for recording_id_value in validation_ids
        ) / 3600.0
        test_hours = sum(
            duration_lookup[recording_id_value]
            for recording_id_value in test_ids
        ) / 3600.0

        for model_variant in model_variants:
            for hard_weight in hard_negative_weights:
                candidates = []
                for calibration_weight in WEIGHTS:
                    validation_score, test_score = score_model_bundle(
                        source,
                        target,
                        calibration_ids,
                        validation_mask,
                        test_mask,
                        calibration_weight,
                        hard_weight,
                        model_variant,
                        hard_negative_activities,
                    )
                    validation_predictions = pd.DataFrame(
                        {
                            "recording_id": recording_id[validation_mask],
                            "window_end_time": np.asarray(
                                target["window_end_time"]
                            )[validation_mask],
                            "score": validation_score,
                        }
                    )
                    test_predictions = pd.DataFrame(
                        {
                            "recording_id": recording_id[test_mask],
                            "window_end_time": np.asarray(
                                target["window_end_time"]
                            )[test_mask],
                            "score": test_score,
                        }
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
                    validation_grid["calibration_weight"] = (
                        calibration_weight
                    )
                    candidates.append(
                        {
                            "calibration_weight": calibration_weight,
                            "validation_grid": validation_grid,
                            "test_grid": test_grid,
                        }
                    )
                    prediction_dir = (
                        args.output
                        / "predictions"
                        / subject
                        / model_variant
                        / f"hard_{hard_weight:g}"
                    )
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

                combined_grid = pd.concat(
                    [
                        candidate["validation_grid"]
                        for candidate in candidates
                    ],
                    ignore_index=True,
                )
                for budget in budgets:
                    for policy in selection_policies:
                        selected = select_rule(
                            combined_grid,
                            budget,
                            policy,
                            validation_event_count,
                        )
                        if selected is None:
                            continue
                        calibration_weight = float(
                            selected["calibration_weight"]
                        )
                        candidate = next(
                            value
                            for value in candidates
                            if value["calibration_weight"]
                            == calibration_weight
                        )
                        result = exact_result(
                            candidate["test_grid"],
                            selected,
                        )
                        recipe_rows.append(
                            {
                                "test_subject": subject,
                                "model_variant": model_variant,
                                "hard_negative_weight": hard_weight,
                                "budget": budget,
                                "selection_policy": policy,
                                "calibration_weight": calibration_weight,
                                **selected.to_dict(),
                            }
                        )
                        fold_rows.append(
                            {
                                "test_subject": subject,
                                "model_variant": model_variant,
                                "hard_negative_weight": hard_weight,
                                "budget": budget,
                                "selection_policy": policy,
                                "calibration_weight": calibration_weight,
                                "events": int(len(test_events)),
                                "test_hours": test_hours,
                                "threshold": float(
                                    selected["threshold"]
                                ),
                                "smooth_windows": int(
                                    selected["smooth_windows"]
                                ),
                                "min_alarm_windows": int(
                                    selected["min_alarm_windows"]
                                ),
                                "validation_event_recall": float(
                                    selected["event_recall"]
                                ),
                                "validation_false_alarms_per_hour": float(
                                    selected["false_alarms_per_hour"]
                                ),
                                **result.to_dict(),
                            }
                        )
                print(
                    f"finished {subject} / {model_variant} / "
                    f"hard={hard_weight:g}",
                    flush=True,
                )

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
        "protocol": "nested donor validation for weight and alarm rule",
        "post_event_seconds": POST_EVENT_SECONDS,
        "calibration_weights": list(WEIGHTS),
        "hard_negative_weights": list(hard_negative_weights),
        "hard_negative_profile": args.hard_negative_profile,
        "hard_negative_activities": sorted(
            hard_negative_activities
        ),
        "model_variants": list(model_variants),
        "budgets": list(budgets),
        "selection_policies": list(selection_policies),
        "bootstrap_repetitions": 20_000,
        "bootstrap_seed": 20261206,
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    main()
