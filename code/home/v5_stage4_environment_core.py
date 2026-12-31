"""Pure scheduling, rule-selection and table helpers for the v5 stage-4 study.

This module does not fit models or evaluate a real cohort.  Real runners call
the unchanged v5 evaluator.  Keeping rule selection here also makes the exact
selection order testable without importing scikit-learn.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pandas as pd

import mmadl_three_tier_evaluation_v5 as tier
import mmadl_evaluation_protocol_v5 as protocol


ROOT = Path(__file__).resolve().parents[2]
GEOM = ROOT / "04_Experiments" / "mmadl_geom_v1"
STAGE2 = (
    GEOM
    / "v5_three_tier_evaluation_1s_backward"
    / "score_archive_fit_v5"
)
OUTPUT = GEOM / "v5_stage4_environment_calibration_1s_backward"
SOURCE_RULES = (
    GEOM
    / "v3_protocol_benchmark_1s_backward"
    / "source_loso"
    / "hgb_rule.json"
)
SCOPE = "continuously_valid"
MODEL = "hgb"
WEIGHTS = (1.0, 3.0, 10.0, 30.0)
FIXED_WEIGHT = 10.0
BUDGET = 2.0
POLICY = "point"
# All stage-4 HGB models use the benchmark/delayed-loader training labels.
# The frozen donor archive metadata confirms training_post_event_seconds=1.0.
TRAINING_LABEL_POST_EVENT_SECONDS = 1.0
THRESHOLDS = tuple(float(x) for x in np.round(np.arange(0.10, 0.96, 0.05), 2))
SMOOTH_WINDOWS = (1, 3, 5)
MIN_ALARM_WINDOWS = (1, 2, 3)
SCOPE_DEFINITION = (
    "continuously_valid: all 40 frames of the v5 frozen 0.2 s candidate "
    "window have valid annotation; radar availability and finite score are "
    "checked separately by mmadl_three_tier_evaluation_v5"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=float) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def event_lookup(events: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The same recording lookup shape used by the frozen v5 evaluator."""
    required = {"recording_id", "start_time_s"}
    if not required.issubset(events.columns):
        raise ValueError(f"Event table lacks {sorted(required - set(events.columns))}")
    return {
        str(recording): group.sort_values("start_time_s").copy()
        for recording, group in events.groupby("recording_id", sort=True)
    }


def subset_evidence(
    evidence: Mapping[str, pd.DataFrame], recording_ids: Iterable[str]
) -> dict[str, pd.DataFrame]:
    ids = list(dict.fromkeys(str(x) for x in recording_ids))
    missing = sorted(set(ids) - set(evidence))
    if missing:
        raise ValueError(f"Missing window evidence for recordings: {missing}")
    return {rid: evidence[rid] for rid in ids}


def select_rule(
    grid: pd.DataFrame,
    budget: float = BUDGET,
    policy: str = POLICY,
    validation_event_count: int = 0,
) -> pd.Series | None:
    """Select a v5 rule with the frozen benchmark's original point/one-se order.

    FAR is the conservative v5 non-event alarm rate under the continuously
    valid scope.  Keep the original two sort keys and pandas' ordering: adding
    a new tie-break would silently change which frozen rule is reproduced.
    """
    required = {
        "event_recall",
        "false_alarms_per_hour",
        "threshold",
        "smooth_windows",
        "min_alarm_windows",
    }
    if not required.issubset(grid.columns):
        raise ValueError(f"Rule grid lacks {sorted(required - set(grid.columns))}")
    rates = grid["false_alarms_per_hour"].to_numpy(dtype=float)
    eligible = grid.loc[np.isfinite(rates) & (rates <= float(budget))].copy()
    if eligible.empty:
        return None
    if policy == "point":
        subset = eligible.sort_values(
            ["event_recall", "false_alarms_per_hour"],
            ascending=[False, True],
        )
        return subset.iloc[0]
    if policy != "one_se":
        raise ValueError(f"Unsupported selection policy: {policy}")
    best_recall = float(eligible["event_recall"].max())
    se = math.sqrt(
        max(best_recall * (1.0 - best_recall), 1e-12)
        / max(int(validation_event_count), 1)
    )
    near_best = eligible.loc[eligible["event_recall"] >= max(0.0, best_recall - se)]
    subset = near_best.sort_values(
        ["false_alarms_per_hour", "event_recall"],
        ascending=[True, False],
    )
    return subset.iloc[0]


def infeasible_selection_diagnostics(
    grid: pd.DataFrame,
    budget: float = BUDGET,
    policy: str = POLICY,
) -> dict[str, Any]:
    """Describe an empty budget-constrained selection without choosing a fallback.

    Returning ``None`` from :func:`select_rule` is a possible validation
    outcome, not permission to relax the prespecified false-alarm budget or
    inspect held-out labels.  This helper only summarizes candidates that
    were already evaluated on validation.  Its minimum-FAR candidate is a
    diagnostic, never a selected rule.
    """
    required = {"event_recall", "false_alarms_per_hour", "threshold", "smooth_windows", "min_alarm_windows"}
    if not required.issubset(grid.columns):
        raise ValueError(f"Rule grid lacks {sorted(required - set(grid.columns))}")
    if policy not in {"point", "one_se"}:
        raise ValueError(f"Unsupported selection policy: {policy}")
    rates = pd.to_numeric(grid["false_alarms_per_hour"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(rates)
    if (finite & (rates <= float(budget))).any():
        raise ValueError("Selection is feasible; no infeasibility diagnostic is applicable")
    record: dict[str, Any] = {
        "selection_policy": policy,
        "budget_per_hour": float(budget),
        "scheduled_rule_candidates": int(len(grid)),
        "finite_far_rule_candidates": int(finite.sum()),
        "eligible_rule_candidates": 0,
        "reason": (
            "no_rule_within_budget"
            if finite.any()
            else "no_finite_validation_false_alarm_rate"
        ),
        "minimum_validation_far_per_hour": np.nan,
        "diagnostic_event_recall_at_minimum_far": np.nan,
        "diagnostic_threshold_at_minimum_far": np.nan,
        "diagnostic_smooth_windows_at_minimum_far": np.nan,
        "diagnostic_min_alarm_windows_at_minimum_far": np.nan,
    }
    if finite.any():
        candidates = grid.loc[finite].copy()
        candidates["_validation_far"] = rates[finite]
        # Deliberately deterministic and diagnostic-only: smallest validation
        # FAR, then highest event recall, then the original grid order.
        candidates = candidates.reset_index(drop=True)
        order = sorted(
            range(len(candidates)),
            key=lambda i: (
                float(candidates.at[i, "_validation_far"]),
                -float(candidates.at[i, "event_recall"]),
                i,
            ),
        )
        diagnostic = candidates.iloc[order[0]]
        record.update(
            {
                "minimum_validation_far_per_hour": float(diagnostic["_validation_far"]),
                "diagnostic_event_recall_at_minimum_far": float(diagnostic["event_recall"]),
                "diagnostic_threshold_at_minimum_far": float(diagnostic["threshold"]),
                "diagnostic_smooth_windows_at_minimum_far": int(diagnostic["smooth_windows"]),
                "diagnostic_min_alarm_windows_at_minimum_far": int(diagnostic["min_alarm_windows"]),
            }
        )
    return record


def rule_fields(rule: Mapping[str, Any] | pd.Series) -> dict[str, Any]:
    """Normalize only the five fields used by the evaluator."""
    if not all(k in rule for k in ("threshold", "smooth_windows", "min_alarm_windows")):
        raise ValueError("Rule needs threshold, smooth_windows and min_alarm_windows")
    return {
        "threshold": float(rule["threshold"]),
        "smooth_windows": int(rule["smooth_windows"]),
        "min_alarm_windows": int(rule["min_alarm_windows"]),
    }


def load_source_reference_rule(path: Path = SOURCE_RULES) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if str(payload.get("model", "")).lower() != MODEL:
        raise ValueError("Source reference must be the frozen HGB source-domain rule")
    selected = payload["selected_rule"]
    if float(payload.get("source_budget", -1)) != BUDGET:
        raise ValueError("Source rule reference is not the 2/hour budget")
    return {
        **rule_fields(selected),
        "source_budget_per_hour": float(payload["source_budget"]),
        "source_selection_policy": str(payload["selection_policy"]),
        "source_rule_provenance": str(Path(path)),
        "source_rule_sha256": sha256(path),
        "source_reference_legacy_metrics_not_reused_for_home": True,
    }


def nested_weight_select(
    grids: Mapping[float, pd.DataFrame],
    *,
    budget: float = BUDGET,
    policy: str = POLICY,
) -> tuple[float, dict[str, Any], pd.DataFrame] | None:
    """First select a rule per weight, then recall/FAR/weight lexicographically.

    This retains the old nested-weight study's decision order.  Validation is
    evaluated once per weight on all donor-validation windows; test is never
    passed to this function by the runner.
    """
    records: list[dict[str, Any]] = []
    winners: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for weight in sorted(float(x) for x in grids):
        chosen = select_rule(grids[weight], budget=budget, policy=policy)
        if chosen is None:
            records.append(
                {
                    "calibration_weight": weight,
                    "feasible": False,
                    "budget_per_hour": float(budget),
                    "selection_policy": policy,
                }
            )
            continue
        rule = rule_fields(chosen)
        record = {
            "calibration_weight": weight,
            "feasible": True,
            "budget_per_hour": float(budget),
            "selection_policy": policy,
            "validation_event_recall": float(chosen["event_recall"]),
            "validation_timely_event_recall": float(chosen.get("timely_event_recall", np.nan)),
            "validation_false_alarms_per_hour": float(chosen["false_alarms_per_hour"]),
            **rule,
        }
        records.append(record)
        winners.append((weight, rule, record))
    table = pd.DataFrame(records)
    if not winners:
        return None
    winners.sort(
        key=lambda item: (
            -float(item[2]["validation_event_recall"]),
            float(item[2]["validation_false_alarms_per_hour"]),
            item[0],
        )
    )
    weight, chosen_rule, _ = winners[0]
    return weight, chosen_rule, table


def validate_predictions(
    frame: pd.DataFrame,
    *,
    label: str = "predictions",
    expected_rows: int | None = None,
) -> pd.DataFrame:
    columns = ["recording_id", "window_end_time", "score"]
    if list(frame.columns) != columns:
        raise ValueError(f"{label}: expected columns {columns}, got {list(frame.columns)}")
    if expected_rows is not None and len(frame) != int(expected_rows):
        raise ValueError(f"{label}: expected {expected_rows} rows, got {len(frame)}")
    result = frame.loc[:, columns].copy()
    result["recording_id"] = result["recording_id"].astype(str)
    result["window_end_time"] = pd.to_numeric(result["window_end_time"], errors="raise").astype(float)
    result["score"] = pd.to_numeric(result["score"], errors="raise").astype(float)
    if not np.isfinite(result["score"].to_numpy()).all():
        raise ValueError(f"{label}: scores must be finite")
    if not np.isfinite(result["window_end_time"].to_numpy()).all():
        raise ValueError(f"{label}: window times must be finite")
    if result.duplicated(["recording_id", "window_end_time"]).any():
        raise ValueError(f"{label}: duplicate recording/window_end_time keys")
    return result


def read_predictions(path: Path, *, expected_rows: int | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    return validate_predictions(frame, label=str(path), expected_rows=expected_rows)


def evaluation_grid(
    predictions: pd.DataFrame,
    lookup: Mapping[str, pd.DataFrame],
    evidence: Mapping[str, pd.DataFrame],
) -> pd.DataFrame:
    """Real evaluation entry point used by the user-run script only."""
    return tier.evaluate_grid_scoped_v5(
        predictions,
        lookup,
        evidence,
        scope=SCOPE,
        thresholds=THRESHOLDS,
        smooth_windows=SMOOTH_WINDOWS,
        min_alarm_windows=MIN_ALARM_WINDOWS,
    )


def evaluate_rule(
    predictions: pd.DataFrame,
    lookup: Mapping[str, pd.DataFrame],
    evidence: Mapping[str, pd.DataFrame],
    rule: Mapping[str, Any],
) -> dict[str, Any]:
    return tier.evaluate_scope_v5(
        predictions,
        lookup,
        evidence,
        scope=SCOPE,
        **rule_fields(rule),
    )


def annotate_result(
    result: Mapping[str, pd.DataFrame | dict[str, Any]],
    **fields: Any,
) -> dict[str, pd.DataFrame | dict[str, Any]]:
    """Add experimental labels to result tables without touching measurements."""
    annotated: dict[str, pd.DataFrame | dict[str, Any]] = {}
    for key in ("summary", "events", "episodes", "recording_audit"):
        value = result[key]
        if key == "summary":
            # evaluate_scope_v5 returns a scalar mapping here, not a row of a
            # DataFrame.  Preserve that API: the runners wrap this mapping as
            # one fold record and also read fields directly from it.
            if not isinstance(value, Mapping):
                raise TypeError("summary result must be a scalar mapping")
            record = dict(value)
            duplicate_fields = set(fields) & set(record)
            if duplicate_fields:
                raise ValueError(
                    f"Annotation would overwrite summary fields: {sorted(duplicate_fields)}"
                )
            record.update(fields)
            annotated[key] = record
            continue
        frame = pd.DataFrame(value).copy()
        duplicate_fields = set(fields) & set(frame.columns)
        if duplicate_fields:
            raise ValueError(
                f"Annotation would overwrite measurement columns: {sorted(duplicate_fields)}"
            )
        for column, item in fields.items():
            frame[column] = item
        annotated[key] = frame
    return annotated


def pool_subject_results(subjects: pd.DataFrame) -> pd.DataFrame:
    """Pool held-out subjects by summed counts, never by averaging rates."""
    if subjects.empty:
        return subjects.copy()
    labels = [
        c
        for c in (
            "method", "calibration_weight", "budget", "selection_policy",
            "threshold", "smooth_windows", "min_alarm_windows", "scope",
        )
        if c in subjects.columns
    ]
    records: list[dict[str, Any]] = []
    for key, group in subjects.groupby(labels, dropna=False, sort=True) if labels else [((), subjects)]:
        key_tuple = key if isinstance(key, tuple) else (key,)
        record = dict(zip(labels, key_tuple))
        events = float(group["evaluable_events"].sum())
        detected = float(group["detected_events"].sum())
        timely = float(group["timely_detected_events"].sum()) if "timely_detected_events" in group else np.nan
        hours = float(group["effective_monitoring_hours"].sum())
        false_alarms = float(group["false_alarm_episodes"].sum())
        record.update(
            {
                "held_out_subjects": int(group["test_subject"].nunique()) if "test_subject" in group else len(group),
                "events": events,
                "detected_events": detected,
                "event_recall": detected / events if events else np.nan,
                "timely_detected_events": timely,
                "timely_event_recall": timely / events if events else np.nan,
                "false_alarm_episodes": false_alarms,
                "effective_monitoring_hours": hours,
                "false_alarms_per_hour": false_alarms / hours if hours else np.nan,
            }
        )
        records.append(record)
    return pd.DataFrame(records)


def archive_weight_file(subject: str, weight: float, split: str) -> Path:
    """Resolve one frozen stage-2 prediction shard without guessing names."""
    if split not in {"validation", "test"}:
        raise ValueError("split must be validation or test")
    directory = STAGE2 / "predictions" / MODEL / str(subject)
    matches = sorted(directory.glob(f"weight_{float(weight):g}_{split}.csv"))
    if len(matches) != 1 or not matches[0].is_file():
        raise FileNotFoundError(
            f"Expected exactly one frozen {MODEL}/{subject}/weight_{weight:g}_{split}.csv "
            f"under {directory}; found {len(matches)}"
        )
    return matches[0]
