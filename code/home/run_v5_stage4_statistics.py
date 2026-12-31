#!/usr/bin/env python3
"""Recompute stage-4 inference from completed user-run result tables.

This script performs NO model fitting, scoring, alarm-rule selection, or
threshold tuning.  It reads the v5 result tables produced by the user-run
environment experiments and writes a separate statistics directory.  It never
edits the paper.  A clear "not ready" error is raised when a required table is
absent or a held-out participant has not been evaluated.

Statistical conventions:
  * each paired recall contrast resamples whole Home participants;
  * with four participants all 4**4 ordered cluster resamples are enumerated,
    so no Monte Carlo seed affects the interval;
  * McNemar is an exact two-sided event-level test and is not cluster-adjusted;
  * FAR uncertainty has a subject-cluster bootstrap interval and a separate
    Garwood exact Poisson interval conditional on observed exposure;
  * delay is one median over actually detected events, never a mean of rates
    and never an imputed delay for an undetected event.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

import v5_statistics_inference as stats


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
GEOM = ROOT / "04_Experiments" / "mmadl_geom_v1"
STAGE4 = GEOM / "v5_stage4_environment_calibration_1s_backward"
DEFAULT_HOME = STAGE4 / "hgb_run" / "tables_home"
DEFAULT_ROOMS = STAGE4 / "hgb_run" / "tables_rooms"
DEFAULT_TCN = GEOM / "v5_stage3_missing_frames_backward" / "tcn_v5_fit" / "evaluation"
DEFAULT_STAGE2 = (
    GEOM
    / "v5_three_tier_evaluation_1s_backward"
    / "evaluation_from_complete_score_archive_label1s"
    / "formal_main"
)
DEFAULT_STAGE3 = GEOM / "v5_stage3_missing_frames_backward" / "evaluation_tabular_v5"
DEFAULT_OUTPUT = STAGE4 / "statistics_from_complete_tables"

HOME_METHODS = (
    "source_only_source_rule",
    "source_only_donor_rule",
    "calibrated_fixed10_source_rule",
    "calibrated_fixed10_donor_rule",
    "calibrated_nested_weight_donor_rule",
)
PRIMARY_HGB = "calibrated_nested_weight_donor_rule"
PRIMARY_HGB_LABEL = "hgb_nested_weight_donor_rule"
PRIMARY_TCN_LABEL = "tcn_clean_baseline"
EXPECTED_HOME_PARTICIPANTS = 4
SHARED = "room_shared_fixed10"
DISJOINT = "room_disjoint_fixed10"
ROTATION = "rotation_matrix_fixed10"
MATCHED = "matched_room_nested_weight"
ROOM_DESIGNS = (SHARED, DISJOINT, ROTATION, MATCHED)
INFEASIBLE_REQUIRED = {
    "design", "fold_id", "test_subject", "test_recording",
    "test_room", "donor_room_designated", "primary_cycle", "condition",
    "validation_recordings", "selection_status", "budget_per_hour",
    "scheduled_rule_candidates", "finite_far_rule_candidates",
    "eligible_rule_candidates", "reason",
    "minimum_validation_far_per_hour",
}


class StatisticsNotReady(ValueError):
    """The user-run inputs are absent or incomplete; no result was computed."""


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(
    path: Path, required: Sequence[str], label: str, *, allow_empty: bool = False,
) -> pd.DataFrame:
    if not Path(path).is_file():
        raise StatisticsNotReady(f"{label}: missing completed result file {path}")
    try:
        frame = pd.read_csv(path, encoding="utf-8-sig")
    except pd.errors.EmptyDataError as exc:
        raise StatisticsNotReady(f"{label}: result file is empty ({path})") from exc
    absent = [column for column in required if column not in frame.columns]
    if absent:
        raise StatisticsNotReady(f"{label}: missing columns {absent} in {path}")
    if frame.empty and not allow_empty:
        raise StatisticsNotReady(f"{label}: no evaluated rows in {path}")
    return frame


def _numeric(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"{label}.{column}: missing or nonfinite value")
        frame.loc[:, column] = values


def _counts(frame: pd.DataFrame, columns: Sequence[str], label: str) -> None:
    _numeric(frame, columns, label)
    for column in columns:
        values = frame[column].to_numpy(dtype=float)
        if (values < 0).any() or not np.allclose(values, np.round(values), atol=1e-9):
            raise ValueError(f"{label}.{column}: expected nonnegative integer counts")


def _flags(frame: pd.DataFrame, mapping: Mapping[str, str], label: str) -> None:
    for target, source in mapping.items():
        if source not in frame.columns:
            raise ValueError(f"{label}: missing boolean column {source}")
        frame[target] = stats.boolean_series(frame[source], label=f"{label}.{source}")


def _room_arm_key(frame: pd.DataFrame) -> pd.Series:
    """Identify a scheduled room arm, not just its working-grid row label.

    The room producer reuses ``fold_id`` (and the test recording) for every
    rotation donor: e.g. ``rotation_matrix_fixed10:01`` occurs once per donor.
    Rotations are separate arms by ``donor_room_designated``.  For the other
    designs ``fold_id`` is already unique and the donor field is empty.
    """
    parts = [
        frame[column].fillna("").astype(str).str.strip()
        for column in ("design", "fold_id", "donor_room_designated")
    ]
    return parts[0].str.cat(parts[1:], sep="\x1f")


def validate_home_tables(
    folds: pd.DataFrame,
    events: pd.DataFrame,
    *,
    expected_participants: int = EXPECTED_HOME_PARTICIPANTS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate the five frozen HGB arms and per-participant accounting."""
    folds = folds.copy()
    events = events.copy()
    required_folds = {
        "method", "test_subject", "evaluable_events", "detected_events",
        "timely_detected_events", "false_alarm_episodes",
        "effective_monitoring_hours",
    }
    required_events = {
        "method", "event_key", "test_subject", "evaluable", "detected",
        "timely_detected", "candidate_delay_s", "decision_delay_s",
    }
    for name, frame, wanted in (("HGB folds", folds, required_folds), ("HGB events", events, required_events)):
        missing = sorted(wanted - set(frame.columns))
        if missing:
            raise ValueError(f"{name}: missing {missing}")
        if frame.empty:
            raise ValueError(f"{name}: empty result table")
    _flags(
        events,
        {"_evaluable": "evaluable", "_detected": "detected", "_timely": "timely_detected"},
        "HGB events",
    )
    _counts(
        folds,
        ("evaluable_events", "detected_events", "timely_detected_events", "false_alarm_episodes"),
        "HGB folds",
    )
    _numeric(folds, ("effective_monitoring_hours",), "HGB folds")
    if (folds["effective_monitoring_hours"] <= 0).any():
        raise ValueError("HGB folds: each held-out participant needs positive effective monitoring time")
    if folds.duplicated(["method", "test_subject"]).any():
        raise ValueError("HGB folds: duplicate method/test_subject rows")
    methods = set(folds["method"].astype(str))
    if methods != set(HOME_METHODS):
        raise ValueError(
            f"HGB folds: expected the five frozen methods {list(HOME_METHODS)}, got {sorted(methods)}"
        )
    subjects = set(folds["test_subject"].astype(str))
    if len(subjects) != expected_participants:
        raise ValueError(f"HGB folds: expected {expected_participants} held-out participants, got {sorted(subjects)}")
    if not events["method"].astype(str).isin(HOME_METHODS).all():
        raise ValueError("HGB events: unexpected method label")
    if events["test_subject"].isna().any() or events["event_key"].isna().any():
        raise ValueError("HGB events: event_key/test_subject cannot be missing")
    if (events["_detected"] & ~events["_evaluable"]).any():
        raise ValueError("HGB events: a non-evaluable event is marked detected")
    if (events["_timely"] & ~events["_detected"]).any():
        raise ValueError("HGB events: timely detection without detection")
    _numeric(events.loc[events["_detected"]].copy(), ("candidate_delay_s", "decision_delay_s"), "HGB events")
    for method in HOME_METHODS:
        f = folds.loc[folds["method"].astype(str).eq(method)].set_index("test_subject")
        if set(f.index.astype(str)) != subjects:
            raise ValueError(f"HGB folds: {method} does not cover the four held-out participants exactly once")
        e = events.loc[events["method"].astype(str).eq(method)]
        if e["event_key"].duplicated().any():
            raise ValueError(f"HGB events: duplicate event_key in {method}")
        for subject in sorted(subjects):
            one = e.loc[e["test_subject"].astype(str).eq(subject)]
            expected = f.loc[subject]
            measured = (
                int(one["_evaluable"].sum()),
                int((one["_detected"] & one["_evaluable"]).sum()),
                int((one["_timely"] & one["_evaluable"]).sum()),
            )
            declared = (
                int(round(float(expected["evaluable_events"]))),
                int(round(float(expected["detected_events"]))),
                int(round(float(expected["timely_detected_events"]))),
            )
            if measured != declared:
                raise ValueError(f"HGB counts disagree between events and folds: {method}/{subject} {measured} != {declared}")
    return folds, events


TCN_ELIGIBLE_STATUS = "eligible_validation_rule_selected"
TCN_INFEASIBLE_STATUS = "no_eligible_validation_rule"
TCN_STATUS_REQUIRED = {
    "test_subject", "status", "budget_per_hour",
    "validation_eligible_rule_count", "lowest_far_rule_false_alarms_per_hour",
}


def _normalise_tcn_status(
    summary: pd.DataFrame,
    expected_subjects: Sequence[str],
    validation_status: pd.DataFrame | None,
) -> pd.DataFrame:
    """Join the completed TCN selection audit to its actually evaluated subjects."""
    expected = sorted(set(map(str, expected_subjects)))
    actual = set(summary["test_subject"].astype(str))
    if validation_status is None:
        if actual != set(expected):
            raise StatisticsNotReady(
                "TCN clean baseline is incomplete; finish the user-run TCN v5 evaluation first. "
                f"Expected held-out participants {expected}, found {sorted(actual)}, "
                f"missing {sorted(set(expected) - actual)}"
            )
        return pd.DataFrame({
            "test_subject": expected,
            "status": TCN_ELIGIBLE_STATUS,
            "budget_per_hour": 2.0,
            "validation_eligible_rule_count": 1,
            "lowest_far_rule_false_alarms_per_hour": 0.0,
            "included_in_test_evaluation": True,
            "exclusion_reason": "",
        })
    status = validation_status.copy()
    missing = sorted(TCN_STATUS_REQUIRED - set(status.columns))
    if missing:
        raise ValueError(f"TCN validation status: missing {missing}")
    status["test_subject"] = status["test_subject"].astype(str)
    if status["test_subject"].duplicated().any():
        raise ValueError("TCN validation status: duplicate participant rows")
    declared = set(status["test_subject"])
    if declared != set(expected):
        raise ValueError(
            f"TCN validation status must cover expected participants exactly: {expected}; got {sorted(declared)}"
        )
    status["status"] = status["status"].astype(str)
    allowed = {TCN_ELIGIBLE_STATUS, TCN_INFEASIBLE_STATUS}
    if not set(status["status"]).issubset(allowed):
        raise ValueError(f"TCN validation status: unrecognized selection status {sorted(set(status['status']) - allowed)}")
    _numeric(
        status,
        ("budget_per_hour", "validation_eligible_rule_count", "lowest_far_rule_false_alarms_per_hour"),
        "TCN validation status",
    )
    if (status["validation_eligible_rule_count"] < 0).any() or not np.allclose(
        status["validation_eligible_rule_count"], np.round(status["validation_eligible_rule_count"]), atol=1e-9,
    ):
        raise ValueError("TCN validation status: eligible rule count must be a nonnegative integer")
    eligible = status["status"].eq(TCN_ELIGIBLE_STATUS)
    infeasible = status["status"].eq(TCN_INFEASIBLE_STATUS)
    if ((status["validation_eligible_rule_count"] > 0) != eligible).any():
        raise ValueError("TCN validation status: eligible count disagrees with selection status")
    if ((status["lowest_far_rule_false_alarms_per_hour"] > status["budget_per_hour"]) != infeasible).any():
        raise ValueError("TCN validation status: infeasibility disagrees with the recorded minimum validation FAR")
    if status.loc[infeasible, "test_subject"].isin(actual).any():
        raise ValueError("TCN validation status marks an evaluated participant as infeasible")
    if set(status.loc[eligible, "test_subject"]) != actual:
        raise StatisticsNotReady(
            "TCN clean baseline is incomplete or inconsistent with its validation audit. "
            f"Eligible according to validation: {sorted(status.loc[eligible, 'test_subject'])}; "
            f"found in completed test outputs: {sorted(actual)}; "
            f"missing eligible outputs: {sorted(set(status.loc[eligible, 'test_subject']) - actual)}"
        )
    status["included_in_test_evaluation"] = eligible.to_numpy()
    status["exclusion_reason"] = np.where(
        infeasible,
        "no validation rule within the primary false-alarm budget; missing by feasibility, not a negative test result",
        "",
    )
    return status.loc[
        :,
        [*sorted(TCN_STATUS_REQUIRED), "included_in_test_evaluation", "exclusion_reason"],
    ].sort_values("test_subject").reset_index(drop=True)


def validate_tcn(
    events: pd.DataFrame,
    summary: pd.DataFrame,
    *,
    expected_subjects: Sequence[str],
    validation_status: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Require completed TCN outputs, allowing only audited validation infeasibility."""
    events = events.copy()
    summary = summary.copy()
    required_events = {
        "event_key", "test_subject", "evaluable", "detected",
        "candidate_delay_s", "decision_delay_s",
    }
    required_summary = {
        "test_subject", "evaluable_events", "detected_events",
        "false_alarm_episodes", "effective_monitoring_hours",
    }
    missing = sorted(required_events - set(events.columns))
    if missing:
        raise ValueError(f"TCN events: missing {missing}")
    missing = sorted(required_summary - set(summary.columns))
    if missing:
        raise ValueError(f"TCN summary: missing {missing}")
    actual = set(summary["test_subject"].astype(str))
    _normalise_tcn_status(summary, expected_subjects, validation_status)
    if summary.duplicated("test_subject").any():
        raise ValueError("TCN summary: duplicate participant rows")
    _flags(events, {"_evaluable": "evaluable", "_detected": "detected"}, "TCN events")
    _counts(summary, ("evaluable_events", "detected_events", "false_alarm_episodes"), "TCN summary")
    _numeric(summary, ("effective_monitoring_hours",), "TCN summary")
    if (summary["effective_monitoring_hours"] <= 0).any():
        raise ValueError("TCN summary: positive effective monitoring time required")
    if events["event_key"].duplicated().any() or events["test_subject"].isna().any():
        raise ValueError("TCN events: duplicate event_key or missing participant")
    if set(events["test_subject"].astype(str)) != actual:
        raise ValueError("TCN events and summary contain different participants")
    _numeric(events.loc[events["_detected"]].copy(), ("candidate_delay_s", "decision_delay_s"), "TCN events")
    for _, declared in summary.iterrows():
        subject = str(declared["test_subject"])
        one = events.loc[events["test_subject"].astype(str).eq(subject)]
        measured = (int(one["_evaluable"].sum()), int((one["_detected"] & one["_evaluable"]).sum()))
        stated = (int(round(float(declared["evaluable_events"]))), int(round(float(declared["detected_events"]))))
        if measured != stated:
            raise ValueError(f"TCN counts disagree between events and summary for {subject}: {measured} != {stated}")
    return events, summary


def validate_room_selection_feasibility(
    folds: pd.DataFrame,
    infeasible: pd.DataFrame | None = None,
    *,
    scheduled_counts: Mapping[str, int] | None = None,
) -> pd.DataFrame:
    """Account for scheduled arms that had no validation rule within budget.

    Infeasible arms are not test negatives and receive no imputed metrics.
    Every scheduled fold must appear exactly once as either an evaluated fold
    or an explicit infeasible selection record.
    """
    if infeasible is None:
        infeasible = pd.DataFrame(columns=sorted(INFEASIBLE_REQUIRED))
    missing = sorted(INFEASIBLE_REQUIRED - set(infeasible.columns))
    if missing:
        raise ValueError(f"infeasible rule selections: missing {missing}")
    infeasible_keys = _room_arm_key(infeasible)
    if infeasible_keys.duplicated().any():
        raise ValueError("infeasible rule selections: duplicate room arm (design, fold_id, donor)")
    overlap = set(_room_arm_key(folds)) & set(infeasible_keys)
    if overlap:
        shown = sorted(key.replace("\x1f", "|") for key in overlap)
        raise ValueError(f"room fold is both evaluated and infeasible: {shown}")
    known = set(ROOM_DESIGNS)
    if not set(infeasible["design"].astype(str)).issubset(known):
        raise ValueError("infeasible rule selections contain an unknown design")
    if not infeasible.empty:
        _flags(infeasible, {"_primary_cycle": "primary_cycle"}, "infeasible rule selections")
        for column in ("budget_per_hour", "scheduled_rule_candidates", "finite_far_rule_candidates", "eligible_rule_candidates"):
            _numeric(infeasible, (column,), "infeasible rule selections")
        if not np.allclose(infeasible["budget_per_hour"], 2.0, rtol=0, atol=1e-12):
            raise ValueError("infeasible rule selections: primary budget must remain 2/hour")
        if (infeasible["eligible_rule_candidates"] != 0).any():
            raise ValueError("infeasible rule selections: eligible candidate count must be zero")
        if (infeasible["scheduled_rule_candidates"] <= 0).any():
            raise ValueError("infeasible rule selections: no rule candidates were evaluated")
        if (infeasible["finite_far_rule_candidates"] < 0).any() or (
            infeasible["finite_far_rule_candidates"] > infeasible["scheduled_rule_candidates"]
        ).any():
            raise ValueError("infeasible rule selections: invalid finite candidate count")
        finite_min = pd.to_numeric(infeasible["minimum_validation_far_per_hour"], errors="coerce").to_numpy(dtype=float)
        has_finite = infeasible["finite_far_rule_candidates"].to_numpy(dtype=float) > 0
        if not np.isfinite(finite_min[has_finite]).all() or (finite_min[has_finite] <= 2.0).any():
            raise ValueError("infeasible rule selections: finite diagnostic must lie above the 2/hour budget")
        if not np.isnan(finite_min[~has_finite]).all():
            raise ValueError("infeasible rule selections: nonfinite candidates require a missing diagnostic")
    if scheduled_counts is None:
        scheduled: dict[str, int] = {}
        for design in ROOM_DESIGNS:
            scheduled[design] = int(folds["design"].astype(str).eq(design).sum()) + int(
                infeasible["design"].astype(str).eq(design).sum()
            )
    else:
        scheduled = {design: int(scheduled_counts[design]) for design in ROOM_DESIGNS}
    rows: list[dict[str, Any]] = []
    for design in ROOM_DESIGNS:
        evaluated = int(folds["design"].astype(str).eq(design).sum())
        unavailable = int(infeasible["design"].astype(str).eq(design).sum())
        if evaluated + unavailable != scheduled[design]:
            raise ValueError(
                f"room selection accounting differs from schedule for {design}: "
                f"evaluated={evaluated}, infeasible={unavailable}, scheduled={scheduled[design]}"
            )
        if evaluated == 0:
            raise ValueError(f"room selection: no evaluated arms remain for {design}")
        rows.append(
            {
                "design": design,
                "scheduled_folds": scheduled[design],
                "evaluated_folds": evaluated,
                "infeasible_at_2_per_hour_folds": unavailable,
                "selection_complete": unavailable == 0,
                "handling": (
                    "all scheduled arms had a rule within budget"
                    if unavailable == 0
                    else "no rule within budget; held-out test not evaluated, no fallback or budget relaxation"
                ),
            }
        )
    return pd.DataFrame(rows)


def validate_room_folds(
    folds: pd.DataFrame,
    *,
    expected_subjects: Sequence[str],
) -> pd.DataFrame:
    folds = folds.copy()
    required = {
        "design", "fold_id", "test_recording", "test_subject", "test_room",
        "evaluable_events", "detected_events", "timely_detected_events",
        "false_alarm_episodes", "effective_monitoring_hours",
        "donor_room_designated", "primary_cycle", "condition",
    }
    missing = sorted(required - set(folds.columns))
    if missing:
        raise ValueError(f"room folds: missing {missing}")
    _counts(folds, ("evaluable_events", "detected_events", "timely_detected_events", "false_alarm_episodes"), "room folds")
    _numeric(folds, ("effective_monitoring_hours",), "room folds")
    _flags(folds, {"_primary_cycle": "primary_cycle"}, "room folds")
    if (folds["effective_monitoring_hours"] <= 0).any():
        raise ValueError("room folds: positive effective monitoring time required")
    numeric = folds[["evaluable_events", "detected_events", "timely_detected_events"]]
    if (numeric["timely_detected_events"] > numeric["detected_events"]).any() or (numeric["detected_events"] > numeric["evaluable_events"]).any():
        raise ValueError("room folds: timely/detected/evaluable count ordering is invalid")
    if _room_arm_key(folds).duplicated().any():
        raise ValueError("room folds: duplicate room arm (design, fold_id, donor)")
    designs = set(folds["design"].astype(str))
    if designs != set(ROOM_DESIGNS):
        raise ValueError(f"room folds: expected designs {list(ROOM_DESIGNS)}, got {sorted(designs)}")
    expected = set(map(str, expected_subjects))
    for design in ROOM_DESIGNS:
        got = set(folds.loc[folds["design"].astype(str).eq(design), "test_subject"].astype(str))
        if got != expected:
            raise ValueError(f"room folds: {design} participant set {sorted(got)} != {sorted(expected)}")
    return folds


def _delay_fragment(events: pd.DataFrame, *, experiment_family: str, model: str, condition: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "experiment_family": experiment_family,
            "model": model,
            "condition": condition,
            "detected": events["detected"],
            "candidate_delay_s": events["candidate_delay_s"],
            "decision_delay_s": events["decision_delay_s"],
        }
    )


def make_delay_tables(
    home_events: pd.DataFrame,
    tcn_events: pd.DataFrame,
    stage2_events: pd.DataFrame,
    stage3_events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use one median-over-detected-events rule for every reported model."""
    fragments: list[pd.DataFrame] = []
    for method in HOME_METHODS:
        fragments.append(
            _delay_fragment(
                home_events.loc[home_events["method"].astype(str).eq(method)],
                experiment_family="stage4_home_environment_hgb",
                model="hgb",
                condition=method,
            )
        )
    fragments.append(_delay_fragment(tcn_events, experiment_family="stage3_tcn_clean_with_protocol_v5", model="tcn", condition="clean_baseline"))
    lr = stage2_events.loc[stage2_events["model"].astype(str).eq("lr")]
    if lr.empty:
        raise ValueError("v5 formal results: LR clean baseline is missing")
    fragments.append(_delay_fragment(lr, experiment_family="v5_formal_frozen_rules", model="lr", condition="clean_baseline"))
    clean = stage3_events.loc[
        stage3_events["kind"].astype(str).eq("clean")
        & stage3_events["condition_id"].astype(str).eq("clean")
    ]
    for model in ("rf", "xgb"):
        one = clean.loc[clean["model"].astype(str).eq(model)]
        if one.empty:
            raise ValueError(f"stage3 clean baseline is missing for {model}")
        fragments.append(_delay_fragment(one, experiment_family="stage3_missing_frame_reference", model=model, condition="clean_baseline"))
    all_arms = pd.concat(fragments, ignore_index=True)
    columns = ["experiment_family", "model", "condition"]
    # Keep the five HGB environment methods separate from the other model
    # families: this table must not silently contain nine mixed rows.
    hgb_arms = all_arms.loc[all_arms["model"].eq("hgb")]
    summary_hgb_methods = stats.summarize_detected_delays(hgb_arms, group_columns=columns)
    all_models = all_arms.loc[
        ~(
            all_arms["model"].eq("hgb")
            & ~all_arms["condition"].eq(PRIMARY_HGB)
        )
    ]
    summary_models = stats.summarize_detected_delays(all_models, group_columns=columns)
    if set(summary_models["model"].astype(str)) != {"hgb", "tcn", "rf", "xgb", "lr"}:
        raise ValueError("delay summary did not retain all five reported models")
    return summary_models, summary_hgb_methods


def _annotate(rows: pd.DataFrame, **fields: Any) -> pd.DataFrame:
    out = rows.copy()
    for column, value in fields.items():
        out[column] = value
    return out


def _single_model_room_row(
    frame: pd.DataFrame,
    *,
    label: str,
    scope: str,
    group_fields: Mapping[str, Any],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    """Observed accuracy/FAR with cluster and conditional count intervals."""
    recall_rows, _ = stats.bootstrap_fold_recall(
        frame, frame, left_label=label, right_label=label,
        replicates=replicates, seed=seed,
    )
    recall_absolute = recall_rows.loc[recall_rows["estimand"].eq("left_absolute")].iloc[0]
    far_rows, _ = stats.bootstrap_false_alarm_absolute(
        frame, label=label, replicates=replicates, seed=seed,
    )
    far = stats.false_alarm_interval_row(frame, model=label, cluster_bootstrap_rows=far_rows)
    evaluable = int(round(float(frame["evaluable_events"].sum())))
    detected = int(round(float(frame["detected_events"].sum())))
    timely = int(round(float(frame["timely_detected_events"].sum())))
    recordings = int(frame["test_recording"].astype(str).nunique())
    row: dict[str, Any] = {
        "scope": scope,
        **dict(group_fields),
        "label": label,
        "arms": int(len(frame)),
        "participants": int(frame["test_subject"].astype(str).nunique()),
        "unique_test_recordings": recordings,
        "arms_per_test_recording": float(len(frame) / recordings),
        "evaluable_events": evaluable,
        "detected_events": detected,
        "timely_detected_events": timely,
        "event_recall": detected / evaluable if evaluable else np.nan,
        "timely_event_recall": timely / evaluable if evaluable else np.nan,
        # bootstrap_fold_recall already returns recall and its limits on a
        # percentage-point scale (observed 0.75 is stored as 75.0), whereas
        # ``event_recall`` above is a 0--1 proportion. Do not multiply again.
        "event_recall_bootstrap_ci_low_pct": float(recall_absolute["ci_low"]),
        "event_recall_bootstrap_ci_high_pct": float(recall_absolute["ci_high"]),
        "event_recall_bootstrap_resampling": str(recall_absolute["resampling"]),
        "false_alarm_episodes": far["false_alarm_episodes"],
        "effective_monitoring_hours": far["effective_monitoring_hours"],
        "false_alarms_per_hour": far["false_alarms_per_hour"],
        "false_alarm_cluster_ci_low_per_hour": far["cluster_bootstrap_ci_low_per_hour"],
        "false_alarm_cluster_ci_high_per_hour": far["cluster_bootstrap_ci_high_per_hour"],
        "false_alarm_poisson_ci_low_per_hour": far["poisson_exact_ci_low_per_hour"],
        "false_alarm_poisson_ci_high_per_hour": far["poisson_exact_ci_high_per_hour"],
        "poisson_interval_scope": far["poisson_interval_scope"],
        "repeats_within_recording_or_participant": bool(len(frame) > recordings),
    }
    if row["repeats_within_recording_or_participant"]:
        row["interpretation_note"] = (
            "Multiple experimental arms reuse held-out recordings/participants. "
            "Rates describe the evaluated arms; arms are not independent observations. "
            "Participant-cluster bootstrap resamples whole participants."
        )
    else:
        row["interpretation_note"] = "One evaluated arm per held-out recording within this group."
    return row


def compute_tables(
    *,
    home_folds: pd.DataFrame,
    home_events: pd.DataFrame,
    tcn_events: pd.DataFrame,
    tcn_summary: pd.DataFrame,
    room_folds: pd.DataFrame,
    stage2_events: pd.DataFrame,
    stage3_events: pd.DataFrame,
    tcn_validation_status: pd.DataFrame | None = None,
    room_infeasible: pd.DataFrame | None = None,
    room_scheduled_counts: Mapping[str, int] | None = None,
    replicates: int = stats.DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = stats.DEFAULT_BOOTSTRAP_SEED,
) -> dict[str, pd.DataFrame]:
    """Pure-table calculation (synthetic-testable; no filesystem side effects)."""
    home_folds, home_events = validate_home_tables(home_folds, home_events)
    expected_subjects = sorted(home_folds["test_subject"].astype(str).unique())
    tcn_events, tcn_summary = validate_tcn(
        tcn_events, tcn_summary, expected_subjects=expected_subjects,
        validation_status=tcn_validation_status,
    )
    tcn_selection = _normalise_tcn_status(tcn_summary, expected_subjects, tcn_validation_status)
    tables: dict[str, pd.DataFrame] = {"tcn_selection_feasibility.csv": tcn_selection}
    included_tcn = sorted(tcn_summary["test_subject"].astype(str).unique())
    excluded_tcn = sorted(set(expected_subjects) - set(included_tcn))
    tcn_scope_note = (
        f"TCN complete-case coverage: {len(included_tcn)} of {len(expected_subjects)} participants "
        f"({', '.join(included_tcn)}). Excluded: {', '.join(excluded_tcn) if excluded_tcn else 'none'}. "
        "An excluded subject had no validation rule within the 2/hour budget; it is missing by feasibility, "
        "not a negative test outcome, and is not included in TCN or HGB-minus-TCN estimates."
    )
    room_folds = validate_room_folds(room_folds, expected_subjects=expected_subjects)
    feasibility = validate_room_selection_feasibility(
        room_folds, room_infeasible, scheduled_counts=room_scheduled_counts,
    )
    tables["room_selection_feasibility.csv"] = feasibility

    delay_models, delay_arms = make_delay_tables(home_events, tcn_events, stage2_events, stage3_events)
    delay_models["coverage_note"] = ""
    delay_models.loc[delay_models["model"].astype(str).eq("tcn"), "coverage_note"] = tcn_scope_note
    tables["delay_summary_all_models.csv"] = delay_models
    tables["delay_summary_all_hgb_methods.csv"] = delay_arms

    # The two pre-registered model contrasts requested in stage 4.
    hgb_main = home_events.loc[
        home_events["method"].astype(str).eq(PRIMARY_HGB)
        & home_events["test_subject"].astype(str).isin(included_tcn)
    ]
    paired = stats.paired_event_flags(
        hgb_main, tcn_events,
        left_label=PRIMARY_HGB_LABEL, right_label=PRIMARY_TCN_LABEL,
    )
    tables["main_hgb_vs_tcn_paired_events.csv"] = paired
    paired_summary = stats.paired_event_summary(
        paired, left_label=PRIMARY_HGB_LABEL, right_label=PRIMARY_TCN_LABEL,
    )
    paired_summary.update({
        "comparison": "hgb_formal_nested_weight_donor_rule_minus_tcn_clean_baseline",
        "direction": "left_minus_right",
        "observational_unit_note": (
            f"One row per distinct evaluable fall event shared by HGB and TCN in {len(included_tcn)} "
            f"participants ({', '.join(included_tcn)}); events repeat within participants. "
            "This is the requested event-level McNemar test, unadjusted for clustering. "
            + tcn_scope_note
        ),
        "tcn_infeasible_subjects_excluded": ";".join(excluded_tcn),
        "coverage_note": tcn_scope_note,
    })
    tables["main_hgb_vs_tcn_mcnemar.csv"] = pd.DataFrame([paired_summary])
    recall_rows, _ = stats.bootstrap_paired_event_recall(
        paired, left_label=PRIMARY_HGB_LABEL, right_label=PRIMARY_TCN_LABEL,
        replicates=replicates, seed=seed,
    )
    tables["main_hgb_vs_tcn_bootstrap_recall.csv"] = _annotate(
        recall_rows,
        comparison="hgb_formal_minus_tcn_clean",
        observational_unit=f"distinct paired events clustered within {len(included_tcn)} TCN-evaluated Home participants",
        coverage_note=tcn_scope_note,
    )
    far_rows, _ = stats.bootstrap_false_alarm_rate(
        home_folds.loc[
            home_folds["method"].astype(str).eq(PRIMARY_HGB)
            & home_folds["test_subject"].astype(str).isin(included_tcn)
        ],
        tcn_summary,
        left_label=PRIMARY_HGB_LABEL, right_label=PRIMARY_TCN_LABEL,
        replicates=replicates, seed=seed,
    )
    tables["main_hgb_vs_tcn_bootstrap_far.csv"] = _annotate(
        far_rows,
        comparison="hgb_formal_minus_tcn_clean",
        observational_unit=f"counts aggregated within {len(included_tcn)} TCN-evaluated Home participants before resampling",
        coverage_note=tcn_scope_note,
    )

    # FAR uncertainty for every source/calibration variant, not only the winner.
    home_far: list[dict[str, Any]] = []
    for method in HOME_METHODS:
        one = home_folds.loc[home_folds["method"].astype(str).eq(method)]
        abs_rows, _ = stats.bootstrap_false_alarm_absolute(
            one, label=method, replicates=replicates, seed=seed,
        )
        row = stats.false_alarm_interval_row(one, model=method, cluster_bootstrap_rows=abs_rows)
        row["experiment_family"] = "stage4_home_environment_hgb"
        row["condition"] = method
        row["participants"] = int(one["test_subject"].nunique())
        row["cluster_bootstrap_resampling"] = str(abs_rows.iloc[0]["resampling"])
        home_far.append(row)
    abs_tcn, _ = stats.bootstrap_false_alarm_absolute(
        tcn_summary, label=PRIMARY_TCN_LABEL, replicates=replicates, seed=seed,
    )
    tcn_far = stats.false_alarm_interval_row(tcn_summary, model=PRIMARY_TCN_LABEL, cluster_bootstrap_rows=abs_tcn)
    tcn_far["experiment_family"] = "stage3_tcn_clean_with_protocol_v5"
    tcn_far["condition"] = "clean_baseline"
    tcn_far["participants"] = int(tcn_summary["test_subject"].nunique())
    tcn_far["cluster_bootstrap_resampling"] = str(abs_tcn.iloc[0]["resampling"])
    tcn_far["infeasible_subjects_excluded"] = ";".join(excluded_tcn)
    tcn_far["coverage_note"] = tcn_scope_note
    tables["home_far_intervals.csv"] = pd.DataFrame(home_far + [tcn_far])

    # Shared vs disjoint: retain different arm-specific event denominators.
    shared = room_folds.loc[room_folds["design"].astype(str).eq(SHARED)]
    disjoint = room_folds.loc[room_folds["design"].astype(str).eq(DISJOINT)]
    contrast_rows, _ = stats.bootstrap_fold_recall(
        shared, disjoint, left_label="room_shared_fixed10", right_label="room_disjoint_fixed10",
        replicates=replicates, seed=seed,
    )
    tables["shared_minus_disjoint_bootstrap_recall.csv"] = _annotate(
        contrast_rows,
        comparison="room_shared_fixed10_minus_room_disjoint_fixed10",
        observational_unit="fold counts summed per Home participant; arms differ by room allocation",
    )
    room_far_rows, _ = stats.bootstrap_false_alarm_rate(
        shared, disjoint,
        left_label="room_shared_fixed10", right_label="room_disjoint_fixed10",
        replicates=replicates, seed=seed,
    )
    tables["shared_minus_disjoint_bootstrap_far.csv"] = _annotate(
        room_far_rows,
        comparison="room_shared_fixed10_minus_room_disjoint_fixed10",
        observational_unit="fold counts/exposure summed within four Home participants before resampling",
    )
    shared_det = int(round(float(shared["detected_events"].sum())))
    shared_eval = int(round(float(shared["evaluable_events"].sum())))
    disjoint_det = int(round(float(disjoint["detected_events"].sum())))
    disjoint_eval = int(round(float(disjoint["evaluable_events"].sum())))
    recall_diff = contrast_rows.loc[
        contrast_rows["estimand"].eq("paired_difference_left_minus_right")
    ].iloc[0]
    far_diff = room_far_rows.loc[
        room_far_rows["estimand"].eq("paired_difference_left_minus_right")
    ].iloc[0]
    tables["shared_minus_disjoint_summary.csv"] = pd.DataFrame([{
        "comparison": "room_shared_fixed10_minus_room_disjoint_fixed10",
        "shared_arms": len(shared), "disjoint_arms": len(disjoint),
        "shared_evaluable_events": shared_eval, "shared_detected_events": shared_det,
        "disjoint_evaluable_events": disjoint_eval, "disjoint_detected_events": disjoint_det,
        "shared_event_recall_pct": 100.0 * shared_det / shared_eval if shared_eval else np.nan,
        "disjoint_event_recall_pct": 100.0 * disjoint_det / disjoint_eval if disjoint_eval else np.nan,
        "shared_minus_disjoint_recall_pp": float(recall_diff["observed"]),
        "recall_cluster_bootstrap_ci_low_pp": float(recall_diff["ci_low"]),
        "recall_cluster_bootstrap_ci_high_pp": float(recall_diff["ci_high"]),
        "shared_minus_disjoint_far_per_hour": float(far_diff["observed"]),
        "far_cluster_bootstrap_ci_low_per_hour": float(far_diff["ci_low"]),
        "far_cluster_bootstrap_ci_high_per_hour": float(far_diff["ci_high"]),
        "participants": int(shared["test_subject"].nunique()),
        "shared_infeasible_at_budget_arms": int(feasibility.loc[feasibility["design"].eq(SHARED), "infeasible_at_2_per_hour_folds"].iloc[0]),
        "disjoint_infeasible_at_budget_arms": int(feasibility.loc[feasibility["design"].eq(DISJOINT), "infeasible_at_2_per_hour_folds"].iloc[0]),
        "bootstrap_resampling": str(recall_diff["resampling"]),
        "interpretation_note": (
            "Intervals are unadjusted percentile intervals over ordered participant-cluster resamples. "
            "They quantify between-participant sampling variability only and are not population tolerance intervals. "
            "Only arms with a rule meeting the validation-side 2/hour budget contribute; "
            "infeasible arms are listed in infeasible_rules.csv and are not negative test outcomes."
        ),
    }])

    # All room families: descriptive arm-level summaries plus cluster/count intervals.
    room_rows = [
        _single_model_room_row(
            room_folds.loc[room_folds["design"].astype(str).eq(design)],
            label=design, scope="all_frozen_arms_in_design",
            group_fields={
                "design": design, "condition": "all",
                "donor_room_designated": "all", "test_room": "all",
            },
            replicates=replicates, seed=seed,
        )
        for design in ROOM_DESIGNS
    ]
    room_inference = pd.DataFrame(room_rows)
    room_inference["scheduled_folds"] = room_inference["design"].map(
        feasibility.set_index("design")["scheduled_folds"]
    )
    room_inference["infeasible_at_2_per_hour_folds"] = room_inference["design"].map(
        feasibility.set_index("design")["infeasible_at_2_per_hour_folds"]
    )
    room_inference["selection_complete"] = room_inference["design"].map(
        feasibility.set_index("design")["selection_complete"]
    )
    tables["room_design_inference.csv"] = room_inference
    rotation = room_folds.loc[room_folds["design"].astype(str).eq(ROTATION)]
    cells: list[dict[str, Any]] = []
    for (donor, test_room), group in rotation.groupby(["donor_room_designated", "test_room"], sort=True, dropna=False):
        label = f"rotation_donor={donor}|test_room={test_room}"
        cells.append(_single_model_room_row(
            group, label=label, scope="rotation_donor_by_test_room_cell",
            group_fields={"design": ROTATION, "condition": "all", "donor_room_designated": donor, "test_room": test_room},
            replicates=replicates, seed=seed,
        ))
    tables["room_rotation_cells.csv"] = pd.DataFrame(cells)
    matched_primary = room_folds.loc[
        room_folds["design"].astype(str).eq(MATCHED) & room_folds["_primary_cycle"]
    ]
    if matched_primary.empty:
        raise ValueError("room folds: no primary-cycle matched-room arms")
    matched_rows: list[dict[str, Any]] = []
    for condition, group in matched_primary.groupby("condition", sort=True, dropna=False):
        matched_rows.append(_single_model_room_row(
            group, label=f"matched_primary_cycle_condition={condition}", scope="matched_room_primary_cycle_by_condition",
            group_fields={"design": MATCHED, "condition": condition, "donor_room_designated": "not_applicable", "test_room": "all"},
            replicates=replicates, seed=seed,
        ))
    tables["room_matched_primary_conditions.csv"] = pd.DataFrame(matched_rows)
    return tables


def _load_room_schedule(rooms_dir: Path) -> tuple[Path, dict[str, int]]:
    path = Path(rooms_dir).parent / "metadata_rooms.json"
    if not path.is_file():
        raise StatisticsNotReady(f"room metadata: missing completed run metadata {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    counts = payload.get("design_fold_counts")
    if not isinstance(counts, dict) or set(counts) != set(ROOM_DESIGNS):
        raise ValueError("room metadata: design_fold_counts does not contain the four frozen designs")
    scheduled: dict[str, int] = {}
    for design in ROOM_DESIGNS:
        value = counts[design]
        if isinstance(value, bool) or int(value) != value or int(value) <= 0:
            raise ValueError(f"room metadata: invalid scheduled fold count for {design}: {value}")
        scheduled[design] = int(value)
    return path, scheduled


def _default_paths() -> dict[str, Path]:
    return {
        "home_dir": DEFAULT_HOME,
        "rooms_dir": DEFAULT_ROOMS,
        "tcn_dir": DEFAULT_TCN,
        "stage2_dir": DEFAULT_STAGE2,
        "stage3_dir": DEFAULT_STAGE3,
        "output": DEFAULT_OUTPUT,
    }


def _tcn_diagnostics_dir(tcn_dir: Path) -> Path:
    """Locate diagnostics beside the TCN evaluation directory.

    The TCN producer writes tables under ``<run>/evaluation/`` and the
    no-eligible-rule audit under ``<run>/diagnostics/``.  They are siblings,
    not nested.  ``--tcn-dir`` continues to point to the evaluation tables.
    """
    return tcn_dir.parent / "diagnostics"


def load_and_compute(
    *,
    home_dir: Path,
    rooms_dir: Path,
    tcn_dir: Path,
    stage2_dir: Path,
    stage3_dir: Path,
    replicates: int,
    seed: int,
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    room_metadata_path, room_scheduled_counts = _load_room_schedule(rooms_dir)
    sources: dict[str, Path] = {
        "home_folds": home_dir / "folds.csv",
        "home_events": home_dir / "events.csv",
        "room_folds": rooms_dir / "folds.csv",
        "room_selection_infeasible": rooms_dir / "infeasible_rules.csv",
        "room_metadata": room_metadata_path,
        "tcn_selection_status": tcn_dir / "validation_subject_status.csv",
        "tcn_events": tcn_dir / "test_events.csv",
        "tcn_summary": tcn_dir / "test_summary.csv",
        "stage2_events": stage2_dir / "events_test.csv",
        "stage3_events": stage3_dir / "events.csv",
    }
    # Load and validate model tables first so a missing TCN participant yields
    # the actionable "still running" message instead of a generic missing column.
    home_folds = _read(sources["home_folds"], ["method", "test_subject"], "HGB folds")
    home_events = _read(sources["home_events"], ["method", "event_key"], "HGB events")
    validated_folds, validated_events = validate_home_tables(home_folds, home_events)
    subjects = sorted(validated_folds["test_subject"].astype(str).unique())
    tcn_events = _read(
        sources["tcn_events"],
        ["event_key", "test_subject", "evaluable", "detected", "candidate_delay_s", "decision_delay_s"],
        "TCN events",
    )
    tcn_summary = _read(
        sources["tcn_summary"],
        ["test_subject", "evaluable_events", "detected_events", "false_alarm_episodes", "effective_monitoring_hours"],
        "TCN summary",
    )
    tcn_validation_status = _read(
        sources["tcn_selection_status"],
        sorted(TCN_STATUS_REQUIRED),
        "TCN validation selection status",
    )
    declared_tcn_status = _normalise_tcn_status(tcn_summary, subjects, tcn_validation_status)
    for _, row in declared_tcn_status.loc[
        declared_tcn_status["status"].eq(TCN_INFEASIBLE_STATUS)
    ].iterrows():
        subject = str(row["test_subject"])
        diagnostic_path = _tcn_diagnostics_dir(tcn_dir) / f"{subject}_no_eligible_rule.json"
        if not diagnostic_path.is_file():
            raise StatisticsNotReady(
                f"TCN validation infeasibility for {subject} lacks its completed-run diagnostic {diagnostic_path}"
            )
        try:
            diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"TCN infeasibility diagnostic is unreadable: {diagnostic_path}") from exc
        expected_diagnostic = {"subject": subject, "budget": 2.0, "scope": "continuously_valid"}
        if any(diagnostic.get(key) != value for key, value in expected_diagnostic.items()):
            raise ValueError(
                f"TCN infeasibility diagnostic disagrees with validation status: {diagnostic_path}: {diagnostic}"
            )
        sources[f"tcn_infeasible_audit_{subject}"] = diagnostic_path
    room_folds = _read(
        sources["room_folds"],
        ["design", "fold_id", "test_recording", "test_subject", "evaluable_events", "detected_events"],
        "room folds",
    )
    validate_room_folds(room_folds, expected_subjects=subjects)
    room_infeasible = _read(
        sources["room_selection_infeasible"],
        sorted(INFEASIBLE_REQUIRED),
        "room infeasible rule selections",
        allow_empty=True,
    )
    stage2_events = _read(sources["stage2_events"], ["model", "detected"], "v5 formal events")
    stage3_events = _read(
        sources["stage3_events"], ["model", "kind", "condition_id", "detected"], "stage3 events"
    )
    tables = compute_tables(
        home_folds=validated_folds, home_events=validated_events,
        tcn_events=tcn_events, tcn_summary=tcn_summary, room_folds=room_folds,
        stage2_events=stage2_events, stage3_events=stage3_events,
        tcn_validation_status=tcn_validation_status,
        room_infeasible=room_infeasible, room_scheduled_counts=room_scheduled_counts,
        replicates=replicates, seed=seed,
    )
    feasibility = tables["room_selection_feasibility.csv"]
    infeasible_by_design = {
        str(row.design): int(row.infeasible_at_2_per_hour_folds)
        for row in feasibility.itertuples(index=False)
    }
    evaluated_by_design = {
        str(row.design): int(row.evaluated_folds)
        for row in feasibility.itertuples(index=False)
    }
    tcn_selection = tables["tcn_selection_feasibility.csv"]
    tcn_included = sorted(tcn_selection.loc[tcn_selection["included_in_test_evaluation"], "test_subject"].astype(str))
    tcn_infeasible = sorted(tcn_selection.loc[~tcn_selection["included_in_test_evaluation"], "test_subject"].astype(str))
    tcn_excluded = sorted(set(subjects) - set(tcn_included))
    tcn_coverage_note = (
        f"HGB vs TCN is a complete-case contrast on {len(tcn_included)} of {len(subjects)} held-out participants "
        f"({', '.join(tcn_included)}). Excluded TCN participants: {', '.join(tcn_excluded) if tcn_excluded else 'none'}; "
        "no validation rule met the 2/hour budget for an excluded participant, so its test recording was not evaluated. "
        "It is missing by validation feasibility, not a negative test result; no rule was tuned on test data."
    )
    metadata: dict[str, Any] = {
        "script": str(Path(__file__).resolve()),
        "statistics_module_sha256": _sha256(Path(stats.__file__).resolve()),
        "real_experiment_run_by_agent": False,
        "paper_modified": False,
        "inputs_sha256": {
            name: {"path": str(path), "sha256": _sha256(path), "bytes": path.stat().st_size}
            for name, path in sources.items()
        },
        "settings": {
            "alpha": stats.ALPHA,
            "requested_bootstrap_resamples": int(replicates),
            "bootstrap_seed_for_monte_carlo": int(seed),
            "with_four_home_participants_exact_ordered_resamples": 4**4,
            "hgb_vs_tcn_complete_case_participants": len(tcn_included),
            "hgb_vs_tcn_exact_ordered_resamples": len(tcn_included) ** len(tcn_included),
            "bootstrap_method": (
                "participant clusters resampled as ordered draws with replacement; "
                "when K**K <= 100000 all ordered resamples are enumerated exactly"
            ),
            "ci_method": stats.CI_METHOD,
            "mcnemar": "two-sided exact binomial discordant-pair test; event is the unit; not cluster-adjusted",
            "far_count_interval": "Garwood exact Poisson conditional on observed exposure; count uncertainty only",
            "delay_summary": "median over actually detected events; candidate and decision delays remain separate; no imputation",
        },
        "primary_contrasts": {
            "hgb": PRIMARY_HGB,
            "tcn": "clean baseline from completed v5 stage3 evaluation",
            "hgb_vs_tcn_coverage": tcn_coverage_note,
            "shared_minus_disjoint": "room_shared_fixed10 minus room_disjoint_fixed10; percentage points for recall",
        },
        "tcn_validation_feasibility": {
            "validation_false_alarm_budget_per_hour": 2.0,
            "expected_subjects": sorted(subjects),
            "included_in_test_evaluation": tcn_included,
            "no_eligible_rule_subjects": tcn_infeasible,
            "excluded_from_hgb_vs_tcn": tcn_excluded,
            "handling": tcn_coverage_note,
            "selection_status_source": str(sources["tcn_selection_status"]),
            "selection_complete_for_all_participants": len(tcn_excluded) == 0,
        },
        "room_rule_selection_feasibility": {
            "validation_false_alarm_budget_per_hour": 2.0,
            "scheduled_folds_by_design": room_scheduled_counts,
            "evaluated_folds_by_design": evaluated_by_design,
            "infeasible_at_budget_by_design": infeasible_by_design,
            "infeasible_fold_ids": sorted(room_infeasible["fold_id"].astype(str)),
            "handling": (
                "No validation rule (or nested weight) met 2/hour in these arms. "
                "Their held-out recordings were not evaluated; no fallback or budget relaxation was applied. "
                "They are missing-by-feasibility, not negative test outcomes, and are excluded from budget-compliant primary summaries."
            ),
            "selection_complete_all_designs": bool(feasibility["selection_complete"].all()),
        },
        "limitations": [
            "At most four held-out Home participants contribute to a participant-cluster bootstrap. "
            f"The HGB-vs-TCN contrast includes only {len(tcn_included)} participants "
            f"({', '.join(tcn_included)}); excluded participants: {', '.join(tcn_excluded) if tcn_excluded else 'none'}.",
            "Percentile intervals over three or four clusters are coarse and describe sampling variability in this small cohort; they do not establish transportability to other people or rooms. "
            "With three TCN-evaluated clusters the complete enumeration has only 27 resamples and is especially unstable.",
            "TCN participant-level FAR intervals use only TCN-evaluated participants and must be read alongside tcn_selection_feasibility.csv. "
            "No missing TCN test result was imputed as a miss; excluding an infeasible validation fold may bias complete-case contrasts.",
            "The 146 recurrent fall events are repeated within the four participants; across positions/phases/deletion conditions the same underlying events are reused.",
            "Repeated phase or room-arm rows must not be counted as independent participants, independent events, or independent replications.",
            "Event-level McNemar p values treat events as paired units and do not adjust for within-participant clustering; report them alongside participant-level uncertainty.",
            "Exact Poisson FAR intervals condition on observed exposure and assume independent counts; with repeated arms or few participants they do not replace the cluster bootstrap.",
            "Room summaries include only arms with a validation rule within the 2/hour budget. If any scheduled arm had no such rule, its test recording was not evaluated; report room_selection_feasibility.csv alongside the performance tables. Complete-case room estimates may be affected by which validation folds are feasible.",
        ],
        "outputs": {name: int(len(frame)) for name, frame in tables.items()},
    }
    return tables, metadata


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    defaults = _default_paths()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--home-dir", type=Path, default=defaults["home_dir"])
    parser.add_argument("--rooms-dir", type=Path, default=defaults["rooms_dir"])
    parser.add_argument("--tcn-dir", type=Path, default=defaults["tcn_dir"])
    parser.add_argument("--stage2-dir", type=Path, default=defaults["stage2_dir"])
    parser.add_argument("--stage3-dir", type=Path, default=defaults["stage3_dir"])
    parser.add_argument("--output", type=Path, default=defaults["output"])
    parser.add_argument("--bootstrap-replicates", type=int, default=stats.DEFAULT_BOOTSTRAP_REPLICATES)
    parser.add_argument("--seed", type=int, default=stats.DEFAULT_BOOTSTRAP_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.bootstrap_replicates < 1:
        raise ValueError("--bootstrap-replicates must be positive")
    try:
        tables, metadata = load_and_compute(
            home_dir=args.home_dir, rooms_dir=args.rooms_dir, tcn_dir=args.tcn_dir,
            stage2_dir=args.stage2_dir, stage3_dir=args.stage3_dir,
            replicates=args.bootstrap_replicates, seed=args.seed,
        )
    except StatisticsNotReady as exc:
        print(f"[statistics not run] {exc}", file=sys.stderr)
        return 2
    output = args.output.resolve()
    input_dirs = {p.resolve() for p in (args.home_dir, args.rooms_dir, args.tcn_dir, args.stage2_dir, args.stage3_dir)}
    if output in input_dirs:
        raise ValueError("Statistics output must be a separate directory, not an input result directory")
    for pattern, frame in tables.items():
        if not pattern.endswith(".csv"):
            raise ValueError(f"Unexpected output name {pattern}")
        destination = output / pattern
        destination.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(destination, index=False, encoding="utf-8-sig")
    metadata["output_directory"] = str(output)
    metadata["output_file_sha256"] = {
        name: _sha256(output / name) for name in tables
    }
    (output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[statistics complete] wrote {len(tables)} CSV tables to {output}")
    print("All inputs were completed result tables; no model training or scoring was run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
