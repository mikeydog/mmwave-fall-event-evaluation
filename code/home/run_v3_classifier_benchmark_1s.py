from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import mmadl_evaluation_protocol_v5 as protocol_v5
import run_mmadl_hgb_geometry_nested as nested
from evaluate_mmadl_events import extract_alarms
from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    SPLIT_ASSIGNMENTS,
)
from run_mmadl_rf_baseline import calculate_metrics
from run_mmadl_rf_geometry_delayed import SEQUENCE_ROOT, load_delayed_dataset
from run_v3_main_1s_audit import dominant_activity, wilson_interval


ROOT = Path(__file__).resolve().parents[2]
LEGACY_OUTPUT = (
    ROOT / "04_Experiments" / "mmadl_geom_v1" / "v3_protocol_benchmark_1s_backward"
)
DEFAULT_OUTPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v5_protocol_evaluation_1s_backward"
    / "classifier_benchmark_1s"
)
POST_EVENT_SECONDS = protocol_v5.POST_EVENT_SECONDS
SEED = 42
SHOTS_PER_DONOR = 10
EXPECTED_FEATURES = 211


def fit_predict_many(
    model_name: str,
    train_features: np.ndarray,
    train_target: np.ndarray,
    weights: np.ndarray,
    test_feature_sets: tuple[np.ndarray, ...],
    seed: int = SEED,
) -> tuple[tuple[np.ndarray, ...], dict[str, object]]:
    if model_name == "lr":
        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(
            train_features,
            sample_weight=weights,
        )
        model = LogisticRegression(
            C=1.0,
            penalty="l2",
            solver="lbfgs",
            max_iter=3000,
            class_weight="balanced",
            random_state=seed,
        )
        model.fit(train_scaled, train_target, sample_weight=weights)
        score_sets = tuple(
            np.asarray(
                model.predict_proba(scaler.transform(features))[:, 1],
                dtype=float,
            )
            for features in test_feature_sets
        )
        spec = {
            "family": "logistic regression",
            "C": 1.0,
            "penalty": "l2",
            "solver": "lbfgs",
            "class_weight": "balanced",
            "scaler": "StandardScaler fitted on the training partition only",
        }
        return score_sets, spec

    if model_name == "rf":
        model = RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            min_samples_leaf=3,
            max_depth=24,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
        model.fit(
            train_features,
            train_target,
            sample_weight=weights,
        )
        score_sets = tuple(
            np.asarray(model.predict_proba(features)[:, 1], dtype=float)
            for features in test_feature_sets
        )
        spec = {
            "family": "random forest",
            "n_estimators": 200,
            "max_features": "sqrt",
            "min_samples_leaf": 3,
            "max_depth": 24,
            "class_weight": "balanced_subsample",
        }
        return score_sets, spec

    if model_name == "hgb":
        model = HistGradientBoostingClassifier(
            learning_rate=0.06,
            max_iter=250,
            max_leaf_nodes=31,
            l2_regularization=1.0,
            class_weight="balanced",
            early_stopping=False,
            random_state=seed,
        )
        model.fit(train_features, train_target, sample_weight=weights)
        score_sets = tuple(
            np.asarray(model.predict_proba(features)[:, 1], dtype=float)
            for features in test_feature_sets
        )
        spec = {
            "family": "histogram gradient boosting",
            "learning_rate": 0.06,
            "max_iter": 250,
            "max_leaf_nodes": 31,
            "l2_regularization": 1.0,
            "class_weight": "balanced",
            "early_stopping": False,
        }
        return score_sets, spec

    if model_name == "xgb":
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise ImportError(
                "The xgb model requires xgboost. Install xgboost in the "
                "active conda environment before running this benchmark."
            ) from exc

        positives = float(np.sum(train_target == 1))
        negatives = float(np.sum(train_target == 0))
        if positives <= 0 or negatives <= 0:
            raise ValueError("Both classes are required to fit XGBoost")
        model = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            min_child_weight=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            scale_pos_weight=negatives / positives,
            n_jobs=-1,
            random_state=seed,
        )
        model.fit(
            train_features,
            train_target,
            sample_weight=weights,
            verbose=False,
        )
        score_sets = tuple(
            np.asarray(model.predict_proba(features)[:, 1], dtype=float)
            for features in test_feature_sets
        )
        spec = {
            "family": "extreme gradient boosting",
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 6,
            "min_child_weight": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,
            "reg_lambda": 1.0,
            "tree_method": "hist",
            "class_balance": "scale_pos_weight = negative/positive",
        }
        return score_sets, spec

    raise ValueError(f"Unsupported model: {model_name}")


def fit_predict(
    model_name: str,
    train_features: np.ndarray,
    train_target: np.ndarray,
    weights: np.ndarray,
    test_features: np.ndarray,
    seed: int = SEED,
) -> tuple[np.ndarray, dict[str, object]]:
    score_sets, spec = fit_predict_many(
        model_name,
        train_features,
        train_target,
        weights,
        (test_features,),
        seed,
    )
    return score_sets[0], spec


def select_rule(
    grid: pd.DataFrame,
    budget: float,
    policy: str,
    validation_event_count: int,
) -> pd.Series | None:
    eligible = grid.loc[
        grid["false_alarms_per_hour"] <= budget
    ].copy()
    if eligible.empty:
        return None
    if policy == "point":
        return eligible.sort_values(
            ["event_recall", "false_alarms_per_hour"],
            ascending=[False, True],
        ).iloc[0]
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
        ["false_alarms_per_hour", "event_recall"],
        ascending=[True, False],
    ).iloc[0]


def exact_result(grid: pd.DataFrame, rule: pd.Series) -> pd.Series:
    selected = grid.loc[
        np.isclose(grid["threshold"], rule["threshold"])
        & (grid["smooth_windows"] == int(rule["smooth_windows"]))
        & (
            grid["min_alarm_windows"]
            == int(rule["min_alarm_windows"])
        )
    ]
    if len(selected) != 1:
        raise ValueError("The selected alarm rule did not resolve uniquely")
    return selected.iloc[0]


def event_key(recording_id: str, start_time_s: float) -> str:
    return f"{recording_id}@{float(start_time_s):.6f}"


def enumerated_cluster_interval(
    groups: pd.DataFrame,
    column: str,
) -> tuple[float, float]:
    labels = sorted(groups["test_subject"].unique())
    values = []
    for combination in itertools.product(labels, repeat=len(labels)):
        sample = pd.concat(
            [
                groups.loc[groups["test_subject"] == label]
                for label in combination
            ],
            ignore_index=True,
        )
        if column == "event_recall":
            denominator = float(sample["evaluable_events"].sum())
            value = (
                float(sample["detected_events"].sum()) / denominator
                if denominator
                else math.nan
            )
        elif column == "false_alarms_per_hour":
            denominator = float(sample["effective_monitoring_hours"].sum())
            value = (
                float(sample["false_alarm_episodes"].sum()) / denominator
                if denominator
                else math.nan
            )
        else:
            raise ValueError(f"Unsupported cluster metric: {column}")
        if np.isfinite(value):
            values.append(value)
    return (
        float(np.quantile(values, 0.025)),
        float(np.quantile(values, 0.975)),
    )


def source_loso(
    model_name: str,
    source: dict[str, object],
    source_events: pd.DataFrame,
    radar_available: np.ndarray,
    output_root: Path,
    source_budget: float,
    selection_policy: str,
    reuse: bool,
) -> dict[str, object]:
    prediction_path = output_root / "source_loso" / f"{model_name}.csv"
    rule_path = output_root / "source_loso" / f"{model_name}_rule.json"
    metrics_path = output_root / "source_loso" / f"{model_name}_metrics.json"
    source_root = output_root / "source_loso"
    source_root.mkdir(parents=True, exist_ok=True)

    if reuse and prediction_path.exists() and metrics_path.exists():
        predictions = pd.read_csv(prediction_path, encoding="utf-8-sig")
        report = json.loads(metrics_path.read_text(encoding="utf-8"))
        if (
            report.get("evaluation_protocol_id") != protocol_v5.PROTOCOL_ID
            or report.get("post_event_seconds") != POST_EVENT_SECONDS
        ):
            raise ValueError(
                f"{model_name}: refusing to reuse source LOSO output without "
                f"the {protocol_v5.PROTOCOL_ID} evaluation protocol; choose a "
                "fresh v5 output directory or --source-loso run"
            )
        grid = pd.DataFrame(report["grid"])
        source_rule = (
            pd.Series(report["selected_rule"])
            if report["selected_rule"] is not None
            else None
        )
        return {
            "predictions": predictions,
            "metrics": report["window_metrics"],
            "grid": grid,
            "rule": source_rule,
            "model_spec": report["model_spec"],
        }

    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL")
        & (splits["split_protocol"] == "LOSO")
    ]
    recording_id = np.asarray(source["recording_id"])
    target = np.asarray(source["target"])
    features = np.asarray(source["features"])
    scores = np.full(len(target), np.nan, dtype=float)
    fold_rows = []
    model_spec: dict[str, object] | None = None
    for fold_id, fold in splits.groupby("fold_id", sort=True):
        train_ids = set(
            fold.loc[fold["assigned_split"] == "train", "recording_id"]
        )
        test_ids = set(
            fold.loc[fold["assigned_split"] == "test", "recording_id"]
        )
        train_mask = np.isin(recording_id, list(train_ids))
        test_mask = np.isin(recording_id, list(test_ids))
        fold_scores, model_spec = fit_predict(
            model_name,
            features[train_mask],
            target[train_mask],
            np.ones(int(train_mask.sum()), dtype=np.float32),
            features[test_mask],
        )
        scores[test_mask] = fold_scores
        fold_rows.append(
            {
                "model": model_name,
                "fold_id": fold_id,
                "train_recordings": len(train_ids),
                "test_recordings": len(test_ids),
                **calculate_metrics(target[test_mask], fold_scores),
            }
        )
        print(
            f"source LOSO {model_name} {fold_id}: "
            f"AUROC={fold_rows[-1]['auroc']:.4f} "
            f"AUPRC={fold_rows[-1]['auprc']:.4f}",
            flush=True,
        )

    if np.isnan(scores).any():
        raise ValueError(f"{model_name}: missing source LOSO scores")
    predictions = pd.DataFrame(
        {
            "model": model_name,
            "recording_id": recording_id,
            "window_end_time": source["window_end_time"],
            "y_true": target,
            "score": scores,
        }
    )
    predictions.to_csv(
        prediction_path,
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(fold_rows).to_csv(
        source_root / f"{model_name}_folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    event_lookup = {
        recording: group.sort_values("start_time_s")
        for recording, group in source_events.groupby("recording_id")
    }
    grid = protocol_v5.evaluate_grid_v5(
        predictions,
        event_lookup,
        radar_available=radar_available,
        thresholds=nested.GRID_THRESHOLDS,
        smooth_windows=[1, 3, 5],
        min_alarm_windows=[1, 2, 3],
    )
    validation_event_count = int(len(source_events))
    source_rule = select_rule(
        grid,
        source_budget,
        selection_policy,
        validation_event_count,
    )
    if source_rule is None:
        print(
            f"{model_name}: no source rule satisfies "
            f"{source_budget:g}/hour",
            flush=True,
        )
    report = {
        "model": model_name,
        "evaluation_protocol_id": protocol_v5.PROTOCOL_ID,
        "post_event_seconds": POST_EVENT_SECONDS,
        "source_budget": source_budget,
        "selection_policy": selection_policy,
        "window_metrics": calculate_metrics(target, scores),
        "model_spec": model_spec,
        "grid": grid.to_dict(orient="records"),
        "selected_rule": (
            source_rule.to_dict() if source_rule is not None else None
        ),
    }
    metrics_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )
    rule_path.write_text(
        json.dumps(
            {
                "model": model_name,
                "source_budget": source_budget,
                "selection_policy": selection_policy,
                "selected_rule": (
                    source_rule.to_dict()
                    if source_rule is not None
                    else None
                ),
            },
            ensure_ascii=False,
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )
    return {
        "predictions": predictions,
        "metrics": report["window_metrics"],
        "grid": grid,
        "rule": source_rule,
        "model_spec": model_spec,
    }


def decode_test_predictions(
    predictions: pd.DataFrame,
    test_events: pd.DataFrame,
    test_hours: float,
    rule: pd.Series,
    model_name: str,
    subject: str,
    donor_budget: float,
    calibration_weight: float,
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    event_lookup = {
        recording: group.sort_values("start_time_s")
        for recording, group in test_events.groupby("recording_id")
    }
    alarm_lookup: dict[str, list[dict[str, float]]] = {}
    for recording, group in predictions.groupby("recording_id"):
        ordered = group.sort_values("window_end_time")
        alarm_lookup[recording] = extract_alarms(
            ordered["window_end_time"].to_numpy(float),
            ordered["score"].to_numpy(float),
            float(rule["threshold"]),
            int(rule["smooth_windows"]),
            int(rule["min_alarm_windows"]),
            1.0,
        )

    detected_event_keys: set[str] = set()
    candidate_delays: list[float] = []
    decision_delays: list[float] = []
    false_alarm_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    for recording, group in test_events.groupby("recording_id"):
        alarms = alarm_lookup.get(recording, [])
        matched_alarm_indices: set[int] = set()
        for alarm_index, alarm in enumerate(alarms):
            overlapping = group.loc[
                (
                    alarm["start_time"]
                    <= group["end_time_s"] + POST_EVENT_SECONDS
                )
                & (alarm["end_time"] >= group["start_time_s"])
            ]
            if not overlapping.empty:
                matched_alarm_indices.add(alarm_index)
                for event_index, event in overlapping.iterrows():
                    key = event_key(recording, event["start_time_s"])
                    detected_event_keys.add(key)
                    candidate_delays.append(
                        alarm["start_time"] - float(event["start_time_s"])
                    )
                    decision_delays.append(
                        alarm["decision_time"]
                        - float(event["start_time_s"])
                    )
            else:
                false_alarm_rows.append(
                    {
                        "model": model_name,
                        "test_subject": subject,
                        "donor_budget": donor_budget,
                        "calibration_weight": calibration_weight,
                        "recording_id": recording,
                        "alarm_start_time": alarm["start_time"],
                        "alarm_end_time": alarm["end_time"],
                        "alarm_duration_s": (
                            alarm["end_time"] - alarm["start_time"]
                        ),
                        "dominant_activity": dominant_activity(
                            recording,
                            alarm["start_time"],
                            alarm["end_time"],
                        ),
                    }
                )
        for event_index, event in group.iterrows():
            key = event_key(recording, event["start_time_s"])
            matching_delays = [
                alarm["start_time"] - float(event["start_time_s"])
                for alarm in alarms
                if (
                    alarm["start_time"]
                    <= float(event["end_time_s"]) + POST_EVENT_SECONDS
                    and alarm["end_time"] >= float(event["start_time_s"])
                )
            ]
            matching_decision_delays = [
                alarm["decision_time"] - float(event["start_time_s"])
                for alarm in alarms
                if (
                    alarm["start_time"]
                    <= float(event["end_time_s"]) + POST_EVENT_SECONDS
                    and alarm["end_time"] >= float(event["start_time_s"])
                )
            ]
            event_rows.append(
                {
                    "model": model_name,
                    "test_subject": subject,
                    "donor_budget": donor_budget,
                    "event_key": key,
                    "event_index": int(event_index),
                    "recording_id": recording,
                    "event_start_time": float(event["start_time_s"]),
                    "event_end_time": float(event["end_time_s"]),
                    "detected": key in detected_event_keys,
                    "detection_delay_s": (
                        min(matching_delays)
                        if matching_delays
                        else np.nan
                    ),
                    "decision_delay_s": (
                        min(matching_decision_delays)
                        if matching_decision_delays
                        else np.nan
                    ),
                    "pre_fall_activity": dominant_activity(
                        recording,
                        float(event["start_time_s"]) - 3.0,
                        float(event["start_time_s"]) - 0.01,
                    ),
                }
            )

    detected = len(detected_event_keys)
    total_events = len(test_events)
    false_alarm_count = len(false_alarm_rows)
    metrics = {
        "events": total_events,
        "detected_events": detected,
        "event_recall": detected / total_events,
        "false_alarm_episodes": false_alarm_count,
        "test_hours": test_hours,
        "false_alarms_per_hour": false_alarm_count / test_hours,
        "event_precision": (
            detected / (detected + false_alarm_count)
            if detected + false_alarm_count
            else math.nan
        ),
        "median_detection_delay_s": (
            float(np.median(candidate_delays))
            if candidate_delays
            else math.nan
        ),
        "median_decision_delay_s": (
            float(np.median(decision_delays))
            if decision_delays
            else math.nan
        ),
    }
    return metrics, event_rows, false_alarm_rows


def decode_test_predictions_v5(
    predictions: pd.DataFrame,
    test_events: pd.DataFrame,
    radar_available: np.ndarray,
    rule: pd.Series,
    model_name: str,
    subject: str,
    donor_budget: float,
    calibration_weight: float,
) -> tuple[dict[str, object], list[dict[str, object]], list[dict[str, object]]]:
    """Decode held-out test scores only with the frozen v5 protocol."""

    event_lookup = {
        recording: group.sort_values("start_time_s")
        for recording, group in test_events.groupby("recording_id")
    }
    result = protocol_v5.evaluate_predictions_v5(
        predictions,
        event_lookup,
        radar_available=radar_available,
        threshold=float(rule["threshold"]),
        smooth_windows=int(rule["smooth_windows"]),
        min_alarm_windows=int(rule["min_alarm_windows"]),
        merge_gap_seconds=1.0,
    )
    identity = {
        "model": model_name,
        "test_subject": subject,
        "donor_budget": donor_budget,
        "calibration_weight": calibration_weight,
    }
    event_frame = result["events"].copy()
    event_frame["detection_delay_s"] = event_frame["candidate_delay_s"]
    for position, (column, value) in enumerate(identity.items()):
        event_frame.insert(position, column, value)

    episodes = result["episodes"]
    if episodes.empty:
        false_alarms = pd.DataFrame()
    else:
        false_alarms = episodes.loc[
            episodes["is_false_alarm"].astype(bool)
        ].copy()
        if not false_alarms.empty:
            for position, (column, value) in enumerate(identity.items()):
                false_alarms.insert(position, column, value)

    return (
        result["summary"],
        event_frame.to_dict("records"),
        false_alarms.to_dict("records"),
    )


def summarize(
    folds: pd.DataFrame,
    methods: list[str],
    budgets: list[float],
    source_reports: dict[str, dict[str, object]],
    require_complete: bool,
) -> pd.DataFrame:
    rows = []
    for (model, budget), group in folds.groupby(["model", "budget"]):
        detected = int(group["detected_events"].sum())
        timely = int(group["timely_detected_events"].sum())
        events = int(group["events"].sum())
        evaluable_events = int(group["evaluable_events"].sum())
        episodes = int(group["false_alarm_episodes"].sum())
        seconds = float(group["effective_monitoring_seconds"].sum())
        hours = seconds / 3600.0
        cluster_recall = enumerated_cluster_interval(
            group,
            "event_recall",
        )
        cluster_false_alarms = enumerated_cluster_interval(
            group,
            "false_alarms_per_hour",
        )
        source_metrics = source_reports[model]["metrics"]
        rows.append(
            {
                "model": model,
                "donor_budget": budget,
                "subjects": int(group["test_subject"].nunique()),
                "selected_weights": ";".join(
                    f"{float(value):g}"
                    for value in group["calibration_weight"]
                ),
                "events": events,
                "evaluable_events": evaluable_events,
                "not_evaluable_events": events - evaluable_events,
                "detected_events": detected,
                "event_recall": detected / evaluable_events,
                "event_recall_wilson_95ci_low": wilson_interval(
                    detected, evaluable_events
                )[0],
                "event_recall_wilson_95ci_high": wilson_interval(
                    detected, evaluable_events
                )[1],
                "event_recall_subject_cluster_pct_low": cluster_recall[0],
                "event_recall_subject_cluster_pct_high": cluster_recall[1],
                "timely_detected_events": timely,
                "timely_event_recall": timely / evaluable_events,
                "timely_event_recall_wilson_95ci_low": wilson_interval(
                    timely, evaluable_events
                )[0],
                "timely_event_recall_wilson_95ci_high": wilson_interval(
                    timely, evaluable_events
                )[1],
                "false_alarm_episodes": episodes,
                "effective_monitoring_seconds": seconds,
                "effective_monitoring_hours": hours,
                "false_alarms_per_hour": episodes / hours,
                "false_alarms_per_hour_subject_cluster_pct_low": (
                    cluster_false_alarms[0]
                ),
                "false_alarms_per_hour_subject_cluster_pct_high": (
                    cluster_false_alarms[1]
                ),
                "event_precision": detected / (detected + episodes),
                "median_subject_candidate_delay_s": float(
                    group["median_candidate_delay_s"].median()
                ),
                "median_subject_decision_delay_s": float(
                    group["median_decision_delay_s"].median()
                ),
                "median_subject_timely_decision_delay_s": float(
                    group["median_timely_decision_delay_s"].median()
                ),
                "source_auroc": float(source_metrics["auroc"]),
                "source_auprc": float(source_metrics["auprc"]),
            }
        )
    expected = {
        (model, budget)
        for model in methods
        for budget in budgets
    }
    observed = set(zip(folds["model"], folds["budget"]))
    if require_complete and expected != observed:
        missing = sorted(expected - observed)
        raise ValueError(f"Missing model/budget results: {missing}")
    return pd.DataFrame(rows).sort_values(["donor_budget", "model"])


def parse_csv_numbers(value: str, cast: Callable[[str], float]):
    return tuple(cast(item.strip()) for item in value.split(",") if item.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--models",
        default="rf,lr,hgb,xgb",
        help="Comma-separated models selected from rf,lr,hgb,xgb.",
    )
    parser.add_argument(
        "--calibration-weights",
        default="1,3,10,30",
    )
    parser.add_argument(
        "--budgets",
        default="0.1,0.25,0.5,1,2",
        help="Donor-side false-alarm budgets in episodes/hour.",
    )
    parser.add_argument("--source-budget", type=float, default=2.0)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument(
        "--selection-policy",
        choices=("point", "one_se"),
        default="point",
    )
    parser.add_argument(
        "--source-loso",
        choices=("auto", "reuse", "run"),
        default="auto",
    )
    parser.add_argument(
        "--require-all-rules",
        action="store_true",
        help="Fail if any model/subject lacks a rule at any budget.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.resolve() == LEGACY_OUTPUT.resolve():
        raise ValueError(
            "Refusing to overwrite the frozen v3 benchmark output; use the "
            "default v5 output directory or a new explicit --output"
        )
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
    source_feature_count = int(np.asarray(source["features"]).shape[1])
    target_feature_count = int(np.asarray(target["features"]).shape[1])
    if source_feature_count != target_feature_count:
        raise ValueError("Source and target feature dimensions differ")
    if source_feature_count != EXPECTED_FEATURES:
        raise ValueError(
            f"Expected {EXPECTED_FEATURES} features, got "
            f"{source_feature_count}. Verify the geometry sequence version."
        )

    source_events = event_frame.loc[event_frame["dataset"] == "mm-ADL"]
    source_radar_available = protocol_v5.load_window_radar_availability(
        SEQUENCE_ROOT,
        "mm-ADL",
        source["recording_id"],
        source["window_end_time"],
        post_event_seconds=POST_EVENT_SECONDS,
    )
    source_reports = {}
    for model in methods:
        reuse = args.source_loso in {"auto", "reuse"}
        source_reports[model] = source_loso(
            model,
            source,
            source_events,
            source_radar_available,
            args.output,
            args.source_budget,
            args.selection_policy,
            reuse=reuse,
        )

    home_events = event_frame.loc[
        event_frame["dataset"] == "mm-ADL-Home"
    ]
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]
    subjects = sorted(target["manifest"]["subject_id"].unique())
    recording_id = np.asarray(target["recording_id"])
    target_features = np.asarray(target["features"])
    target_labels = np.asarray(target["target"])
    target_window_end = np.asarray(target["window_end_time"])
    target_radar_available = protocol_v5.load_window_radar_availability(
        SEQUENCE_ROOT,
        "mm-ADL-Home",
        recording_id,
        target_window_end,
        post_event_seconds=POST_EVENT_SECONDS,
    )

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
            recording: group.sort_values("start_time_s")
            for recording, group in validation_events.groupby("recording_id")
        }
        test_lookup = {
            recording: group.sort_values("start_time_s")
            for recording, group in test_events.groupby("recording_id")
        }
        validation_radar_available = target_radar_available[validation_mask]
        test_radar_available = target_radar_available[test_mask]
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
                sample_weight = np.ones(
                    len(train_target),
                    dtype=np.float32,
                )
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
                        target_features[validation_mask],
                        target_features[test_mask],
                    ),
                    seed=args.model_seed,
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
                validation_grid = protocol_v5.evaluate_grid_v5(
                    validation_predictions,
                    validation_lookup,
                    radar_available=validation_radar_available,
                    thresholds=nested.GRID_THRESHOLDS,
                    smooth_windows=[1, 3, 5],
                    min_alarm_windows=[1, 2, 3],
                )
                test_grid = protocol_v5.evaluate_grid_v5(
                    test_predictions,
                    test_lookup,
                    radar_available=test_radar_available,
                    thresholds=nested.GRID_THRESHOLDS,
                    smooth_windows=[1, 3, 5],
                    min_alarm_windows=[1, 2, 3],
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
                            f"{model} {subject}: no donor rule at "
                            f"{budget:g}/hour",
                            flush=True,
                        )
                        continue
                    raise ValueError(
                        f"{model} {subject}: no donor rule at "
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
                exact = exact_result(
                    candidate["test_grid"],
                    rule,
                )
                metrics, fold_event_rows, fold_false_alarms = (
                    decode_test_predictions_v5(
                        test_predictions,
                        test_events,
                        test_radar_available,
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
                    or metrics["timely_detected_events"]
                    != int(exact["timely_detected_events"])
                    or metrics["false_alarm_episodes"]
                    != int(exact["false_alarm_episodes"])
                ):
                    raise ValueError(
                        f"{model} {subject}: detailed decoding disagrees "
                        "with the aggregate grid"
                    )
                fold_rows.append(
                    {
                        "model": model,
                        "test_subject": subject,
                        "budget": budget,
                        "calibration_weight": calibration_weight,
                        "threshold": float(rule["threshold"]),
                        "smooth_windows": int(rule["smooth_windows"]),
                        "min_alarm_windows": int(
                            rule["min_alarm_windows"]
                        ),
                        "validation_event_recall": float(
                            rule["event_recall"]
                        ),
                        "validation_false_alarms_per_hour": float(
                            rule["false_alarms_per_hour"]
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
                        "calibration_weight": calibration_weight,
                        **rule.to_dict(),
                    }
                )
                event_rows.extend(fold_event_rows)
                false_alarm_rows.extend(fold_false_alarms)
            print(
                f"finished {subject} / {model} at "
                f"{','.join(f'{budget:g}' for budget in budgets)}/hour",
                flush=True,
            )

    folds = pd.DataFrame(fold_rows)
    recipes = pd.DataFrame(recipe_rows)
    events = pd.DataFrame(event_rows)
    false_alarms = pd.DataFrame(false_alarm_rows)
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
    summary = summarize(
        folds,
        methods,
        budgets,
        source_reports,
        require_complete=args.require_all_rules,
    )
    summary.to_csv(
        args.output / "summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metadata = {
        "protocol": (
            f"{protocol_v5.PROTOCOL_ID}: 1 s delayed-event labels; identical "
            "211-dimensional observed "
            "geometry representation; identical source LOSO and three-donor "
            "calibration records; donor validation selects weight and alarm "
            "rule; held-out subject test; both validation and test use "
            "reset-aware causal decoding and the same event association"
        ),
        "evaluation_protocol_id": protocol_v5.PROTOCOL_ID,
        "post_event_seconds": POST_EVENT_SECONDS,
        "causal_step_seconds": protocol_v5.STEP_SECONDS,
        "merge_gap_seconds": protocol_v5.DEFAULT_MERGE_GAP_SECONDS,
        "source_budget": args.source_budget,
        "model_seed": args.model_seed,
        "donor_budgets": list(budgets),
        "selection_policy": args.selection_policy,
        "require_all_rules": args.require_all_rules,
        "calibration_weights": list(calibration_weights),
        "models": methods,
        "features": source_feature_count,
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
        "model_specs": {
            model: source_reports[model]["model_spec"] for model in methods
        },
        "warning": (
            "The selected donor budget is enforced on donor validation "
            "records and does not guarantee the same false-alarm rate on "
            "the held-out test subject."
        ),
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, default=float),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
