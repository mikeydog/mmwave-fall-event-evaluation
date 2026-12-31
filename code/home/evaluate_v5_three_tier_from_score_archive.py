"""Stage-2 offline evaluation of a complete four-model raw-score archive.

No model fitting occurs here.  The input must be the complete four-subject
(four Home LOSO folds) score archive built by
``build_v5_three_tier_score_archive.py``.  The program:

1. selects each model's weight/rule on donor validation under the v5
   label-retained scope at 2 confirmed false alarms/hour, freezes that choice,
   and evaluates the same test scores at all three window scopes;
2. separately re-selects weight/rule on donor validation under the proposed
   main continuously-valid scope at 2 non-event alarms/hour, freezes it,
   and evaluates the once-held-out subject only at that main scope;
3. writes per-person, per-room, per-event and per-alarm details, including
   recovery-phase and annotation-indeterminate alarms, plus a row-level diff
   locating alarms that newly appear when the scope is widened.

The primary FAR used by selection is conservative: every confirmed episode
not associated with a known event counts against the budget, including
recovery-associated and annotation-indeterminate episodes.  Confirmed-only and
known-non-event rates are exported separately; indeterminate alarms are never
reported as confirmed false alarms.

The two streams are deliberately separate.  Nothing is written to the paper,
the source sequences, or an older experiment directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import mmadl_three_tier_evaluation_v5 as tier


ROOT = Path(__file__).resolve().parents[2]
STAGE_ROOT = (
    ROOT / "04_Experiments" / "mmadl_geom_v1" / "v5_three_tier_evaluation_1s_backward"
)
DEFAULT_ARCHIVE = STAGE_ROOT / "score_archive_fit_v5"
DEFAULT_OUTPUT = STAGE_ROOT / "evaluation_from_complete_score_archive_label1s"
MODELS = ("rf", "lr", "hgb", "xgb")
SMOOTH = (1, 3, 5)
PERSIST = (1, 2, 3)
BUDGET = 2.0
POLICY = "point"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def _json(path: Path, value: object) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )


def _csv(path: Path, frame: pd.DataFrame) -> None:
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _prediction_path(archive: Path, model: str, subject: str, weight: float, split: str) -> Path:
    return archive / "predictions" / model / subject / f"weight_{weight:g}_{split}.csv"


def _read_scores(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing score file: {path}. Build the complete archive first; "
            "partial legacy predictions are not a substitute."
        )
    # Epoch timestamps (about 1.7e9 seconds) and probabilities written at full
    # float64 precision must survive the read exactly.  Pandas' default C
    # parser can move the last bit, which is enough to break the strict
    # score-to-source evidence timestamp alignment even though every CSV row
    # is present.  The archives are UTF-8 CSV; round-trip parsing is exact.
    frame = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    if list(frame.columns) != ["recording_id", "window_end_time", "score"]:
        raise ValueError(f"{path}: unexpected score columns {list(frame.columns)}")
    frame = frame.copy()
    frame["window_end_time"] = pd.to_numeric(
        frame["window_end_time"], errors="raise"
    ).astype(float)
    frame["score"] = pd.to_numeric(frame["score"], errors="raise").astype(float)
    return frame


def validate_archive(archive: Path, metadata: dict[str, object], subjects: list[str]) -> pd.DataFrame:
    """Refuse partial or legacy archives before producing any metric."""

    if metadata.get("archive_version") != "v5_three_tier.raw_scores.1":
        raise ValueError("Not a stage-2 complete raw-score archive")
    if not metadata.get("fit_inventory_complete", False):
        raise ValueError("Score fitting did not finish. Resume the fitting script first.")
    models = list(metadata.get("models", []))
    weights = [float(value) for value in metadata.get("calibration_weights", [])]
    if set(models) != set(MODELS):
        raise ValueError(f"All four classifiers are required, got {models}")
    if int(metadata.get("candidate_windows", 0)) != 71300:
        raise ValueError("The archive does not cover all 71,300 candidates")
    rows: list[dict[str, object]] = []
    for model in MODELS:
        for subject in subjects:
            for weight in weights:
                for split in ("validation", "test"):
                    path = _prediction_path(archive, model, subject, weight, split)
                    frame = _read_scores(path)
                    if frame.empty or frame.duplicated(["recording_id", "window_end_time"]).any():
                        raise ValueError(f"{path}: empty or duplicate windows")
                    rows.append(
                        {
                            "model": model,
                            "test_subject": subject,
                            "calibration_weight": weight,
                            "split": split,
                            "rows": len(frame),
                            "sha256": _sha256(path),
                        }
                    )
    return pd.DataFrame(rows)


def _event_lookup(events: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {
        str(recording): group.sort_values("start_time_s")
        for recording, group in events.groupby("recording_id", sort=True)
    }


def _room_map(splits: pd.DataFrame) -> dict[str, str]:
    pairs = splits[["recording_id", "room_id"]].drop_duplicates()
    if pairs["recording_id"].duplicated().any():
        raise ValueError("A recording maps to more than one room")
    return dict(zip(pairs["recording_id"].astype(str), pairs["room_id"].astype(str)))


def _enrich_details(
    frame: pd.DataFrame,
    *,
    stream: str,
    split: str,
    scope: str,
    model: str,
    test_subject: str,
    calibration_weight: float,
    rule: pd.Series,
    rooms: dict[str, str],
) -> pd.DataFrame:
    result = frame.copy()
    for key, value in {
        "evidence_stream": stream,
        "split": split,
        "scope": scope,
        "model": model,
        "test_subject": test_subject,
        "budget": BUDGET,
        "calibration_weight": calibration_weight,
        "threshold": float(rule["threshold"]),
        "smooth_windows": int(rule["smooth_windows"]),
        "min_alarm_windows": int(rule["min_alarm_windows"]),
    }.items():
        result[key] = value
    result["room_id"] = result["recording_id"].astype(str).map(rooms)
    if result["room_id"].isna().any():
        raise ValueError("Some detailed rows have no room attribution")
    return result


def _rule_columns(model: str, test_subject: str, weight: float, selected: pd.Series) -> dict[str, object]:
    return {
        "model": model,
        "test_subject": test_subject,
        "budget": BUDGET,
        "selection_policy": POLICY,
        "calibration_weight": float(weight),
        "threshold": float(selected["threshold"]),
        "smooth_windows": int(selected["smooth_windows"]),
        "min_alarm_windows": int(selected["min_alarm_windows"]),
        "validation_event_recall": float(selected["event_recall"]),
        "validation_timely_event_recall": float(selected["timely_event_recall"]),
        "validation_false_alarms_per_hour": float(selected["false_alarms_per_hour"]),
        "validation_confirmed_false_alarms": int(selected["confirmed_false_alarms"]),
        "validation_effective_monitoring_hours": float(selected["effective_monitoring_hours"]),
        "selected_from_scope": str(selected["scope"]),
    }


def _metric_row(
    *,
    stream: str,
    split: str,
    model: str,
    test_subject: str,
    weight: float,
    selected: pd.Series,
    summary: dict[str, object],
) -> dict[str, object]:
    return {
        "evidence_stream": stream,
        "split": split,
        **{key: value for key, value in _rule_columns(model, test_subject, weight, selected).items()
           if key not in {"validation_event_recall", "validation_timely_event_recall",
                          "validation_false_alarms_per_hour", "validation_confirmed_false_alarms",
                          "validation_effective_monitoring_hours"}},
        **summary,
    }


def _finite_median(values: pd.Series) -> float:
    array = pd.to_numeric(values, errors="coerce").to_numpy(float)
    array = array[np.isfinite(array)]
    return float(np.median(array)) if len(array) else math.nan


def _pool_test(folds: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (model, scope), group in folds.loc[folds["split"] == "test"].groupby(
        ["model", "scope"], sort=True
    ):
        evaluable = int(group["evaluable_events"].sum())
        false_alarms = int(group["false_alarm_episodes"].sum())
        hours = float(group["effective_monitoring_hours"].sum())
        matching_events = events.loc[
            (events["evidence_stream"] == group["evidence_stream"].iloc[0])
            & (events["split"] == "test")
            & (events["model"] == model)
            & (events["scope"] == scope)
        ]
        detected = matching_events.loc[
            matching_events["evaluable"].fillna(False).astype(bool)
            & matching_events["detected"].fillna(False).astype(bool)
        ]
        timely = detected.loc[detected["timely_detected"].fillna(False).astype(bool)]
        rows.append(
            {
                "model": model,
                "scope": scope,
                "folds": int(len(group)),
                "evaluable_events": evaluable,
                "detected_events": int(len(detected)),
                "event_recall": len(detected) / evaluable if evaluable else math.nan,
                "timely_detected_events": int(len(timely)),
                "timely_event_recall": len(timely) / evaluable if evaluable else math.nan,
                "false_alarm_episodes": false_alarms,
                "confirmed_false_alarms": int(group["confirmed_false_alarms"].sum()),
                "confirmed_false_alarms_per_hour": (
                    float(group["confirmed_false_alarms"].sum() / hours)
                    if hours
                    else math.nan
                ),
                "recovery_associated_alarms": int(group["recovery_associated_alarms"].sum()),
                "annotation_indeterminate_alarms": int(group["annotation_indeterminate_alarms"].sum()),
                "episodes_overlapping_recovery": int(group["episodes_overlapping_recovery"].sum()),
                "episodes_overlapping_annotation_invalid": int(
                    group["episodes_overlapping_annotation_invalid"].sum()
                ),
                "all_alarm_episodes": int(group["all_alarm_episodes"].sum()),
                "effective_monitoring_seconds": float(group["effective_monitoring_seconds"].sum()),
                "effective_monitoring_hours": hours,
                "false_alarms_per_hour": false_alarms / hours if hours else math.nan,
                # Pool event-level delays before taking the median.  A median
                # of per-subject medians is not a median over events.
                "median_candidate_delay_s": _finite_median(detected["candidate_delay_s"]),
                "median_decision_delay_s": _finite_median(detected["decision_delay_s"]),
                "median_timely_decision_delay_s": _finite_median(timely["timely_decision_delay_s"]),
            }
        )
    return pd.DataFrame(rows)


def _by_room(
    events: pd.DataFrame,
    episodes: pd.DataFrame,
    audit: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if audit.empty:
        return pd.DataFrame()
    for (model, scope, room), monitoring in audit.groupby(
        ["model", "scope", "room_id"], sort=True
    ):
        event_part = events.loc[
            (events["model"] == model)
            & (events["scope"] == scope)
            & (events["room_id"] == room)
        ]
        alarm_part = episodes.loc[
            (episodes["model"] == model)
            & (episodes["scope"] == scope)
            & (episodes["room_id"] == room)
        ]
        evaluable = event_part["evaluable"].fillna(False).astype(bool)
        detected = event_part["detected"].fillna(False).astype(bool)
        timely = event_part["timely_detected"].fillna(False).astype(bool)
        n = int(evaluable.sum())
        detected_count = int((evaluable & detected).sum())
        timely_count = int((evaluable & detected & timely).sum())
        non_event = alarm_part["is_false_alarm"].fillna(False).astype(bool)
        false_alarms = int(non_event.sum())
        confirmed = int(alarm_part["is_confirmed_false_alarm"].fillna(False).astype(bool).sum())
        hours = float(monitoring["effective_monitoring_hours"].sum())
        rows.append(
            {
                "model": model,
                "scope": scope,
                "room_id": room,
                "evaluable_events": n,
                "detected_events": detected_count,
                "event_recall": detected_count / n if n else math.nan,
                "timely_detected_events": timely_count,
                "timely_event_recall": timely_count / n if n else math.nan,
                "false_alarm_episodes": false_alarms,
                "confirmed_false_alarms": confirmed,
                "confirmed_false_alarms_per_hour": confirmed / hours if hours else math.nan,
                "recovery_associated_alarms": int((alarm_part["alarm_class"] == "recovery_associated").sum()),
                "annotation_indeterminate_alarms": int((alarm_part["alarm_class"] == "annotation_indeterminate").sum()),
                "effective_monitoring_hours": hours,
                "false_alarms_per_hour": false_alarms / hours if hours else math.nan,
            }
        )
    return pd.DataFrame(rows)


def annotate_scope_expansion(episodes: pd.DataFrame) -> pd.DataFrame:
    """Flag diagnostic alarms that newly appear when a scope is widened.

    Model, held-out subject, split, rule and score are identical across the
    three diagnostic scopes.  An expanded-scope alarm is linked to a baseline
    alarm when their candidate support intervals overlap (same recording,
    model, subject and split).  Thus a boundary shift of the same alarm is not
    misreported as a new false alarm.  ``new_vs_*`` means that no overlapping
    episode existed in the narrower scope.  Row-level times and alarm_class
    then identify exactly where each new alarm occurred and its evidence status.
    """

    result = episodes.copy()
    if result.empty:
        for column in (
            "matched_label_retained_episode_ids",
            "new_vs_label_retained",
            "matched_continuously_valid_episode_ids",
            "new_vs_continuously_valid",
        ):
            result[column] = pd.Series(dtype=object if "ids" in column else bool)
        return result
    index: dict[tuple[object, ...], pd.DataFrame] = {}
    for keys, group in result.groupby(
        ["model", "test_subject", "split", "scope", "recording_id"], sort=False
    ):
        index[tuple(keys)] = group
    eps = 1e-9
    for baseline, wider, id_col, new_col in (
        (
            "label_retained",
            "continuously_valid",
            "matched_label_retained_episode_ids",
            "new_vs_label_retained",
        ),
        (
            "continuously_valid",
            "all_candidates",
            "matched_continuously_valid_episode_ids",
            "new_vs_continuously_valid",
        ),
    ):
        ids: list[str] = []
        flags: list[bool] = []
        for row in result.itertuples(index=False):
            if row.scope != wider:
                ids.append("")
                flags.append(False)
                continue
            base = index.get(
                (row.model, row.test_subject, row.split, baseline, row.recording_id)
            )
            if base is None or base.empty:
                matched_ids: list[str] = []
            else:
                overlap = (base["start_time"] <= float(row.end_time) + eps) & (
                    base["end_time"] >= float(row.start_time) - eps
                )
                matched_ids = base.loc[overlap, "episode_id"].astype(str).tolist()
            ids.append(";".join(matched_ids))
            flags.append(len(matched_ids) == 0)
        result[id_col] = ids
        result[new_col] = flags
    # Rows in the narrowest scope are not expansions.
    narrow = result["scope"] == "label_retained"
    result.loc[narrow, "new_vs_label_retained"] = False
    return result


def run(archive: Path, output: Path) -> None:
    # Heavy model dependencies belong to the user's experiment environment;
    # validation helpers remain importable for dependency-light synthetic tests.
    import run_v3_classifier_benchmark_1s as benchmark
    from run_mmadl_hgb_geometry_nested import (
        EVENT_SUMMARY,
        GRID_THRESHOLDS,
        SPLIT_ASSIGNMENTS,
    )
    from run_mmadl_rf_geometry_delayed import MANIFEST, SEQUENCE_ROOT

    archive, output = archive.resolve(), output.resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is non-empty; preserve it: {output}")
    metadata = json.loads((archive / "metadata.json").read_text(encoding="utf-8"))
    events_all = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    home_events = events_all.loc[events_all["dataset"] == "mm-ADL-Home"].copy()
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home") & (splits["split_protocol"] == "LOSO")
    ].copy()
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    home_manifest = manifest.loc[manifest["dataset"] == "mm-ADL-Home"].copy()
    subjects = sorted(home_manifest["subject_id"].astype(str).unique())
    split_subjects = sorted(splits["heldout_group"].astype(str).unique())
    if len(subjects) != 4 or set(subjects) != set(split_subjects):
        raise ValueError(
            "Expected the four Home LOSO held-out subjects to match the split "
            f"table; manifest={subjects}, heldout_group={split_subjects}"
        )
    rooms = _room_map(splits)
    inventory = validate_archive(archive, metadata, subjects)
    archive_weights = [float(value) for value in metadata["calibration_weights"]]
    evidence = tier.load_window_evidence(
        SEQUENCE_ROOT,
        "mm-ADL-Home",
        home_manifest["recording_id"].astype(str).unique(),
        events=home_events,
        post_event_seconds=tier.LABEL_POST_EVENT_SECONDS,
    )
    output.mkdir(parents=True, exist_ok=True)
    _csv(output / "input_score_inventory.csv", inventory)

    diagnostic_folds: list[dict[str, object]] = []
    diagnostic_rules: list[dict[str, object]] = []
    diagnostic_events: list[pd.DataFrame] = []
    diagnostic_episodes: list[pd.DataFrame] = []
    diagnostic_audit: list[pd.DataFrame] = []
    formal_folds: list[dict[str, object]] = []
    formal_rules: list[dict[str, object]] = []
    formal_events: list[pd.DataFrame] = []
    formal_episodes: list[pd.DataFrame] = []
    formal_audit: list[pd.DataFrame] = []
    for subject in subjects:
        donors = [value for value in subjects if value != subject]
        calibration_ids: list[str] = []
        validation_ids: list[str] = []
        for donor in donors:
            donor_ids = (
                home_manifest.loc[home_manifest["subject_id"] == donor, "recording_id"]
                .astype(str)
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
        test_ids = splits.loc[
            (splits["heldout_group"] == subject)
            & (splits["assigned_split"] == "test"),
            "recording_id",
        ].astype(str).tolist()
        validation_events = home_events.loc[home_events["recording_id"].isin(validation_ids)]
        test_events = home_events.loc[home_events["recording_id"].isin(test_ids)]
        val_lookup, test_lookup = _event_lookup(validation_events), _event_lookup(test_events)
        val_evidence = {key: evidence[key] for key in sorted(set(validation_ids))}
        test_evidence = {key: evidence[key] for key in sorted(set(test_ids))}
        if set(val_evidence) - set(rooms) or set(test_evidence) - set(rooms):
            raise ValueError("Score recordings lack room attribution")

        for model in MODELS:
            selected_in_scope: dict[str, tuple[float, pd.Series]] = {}
            for source_scope in ("label_retained", "continuously_valid"):
                candidates: list[pd.DataFrame] = []
                for weight in archive_weights:
                    predictions = _read_scores(
                        _prediction_path(archive, model, subject, weight, "validation")
                    )
                    grid = tier.evaluate_grid_scoped_v5(
                        predictions,
                        val_lookup,
                        val_evidence,
                        scope=source_scope,
                        thresholds=GRID_THRESHOLDS,
                        smooth_windows=SMOOTH,
                        min_alarm_windows=PERSIST,
                    )
                    grid["calibration_weight"] = weight
                    candidates.append(grid)
                combined = pd.concat(candidates, ignore_index=True)
                selected = benchmark.select_rule(
                    combined, BUDGET, POLICY, int(len(validation_events))
                )
                if selected is None:
                    raise ValueError(
                        f"{model} {subject}: no rule at {BUDGET:g}/hour under "
                        f"{source_scope}; the four-model main result is incomplete. "
                        "Do not silently omit this fold or change the budget."
                    )
                weight = float(selected["calibration_weight"])
                selected_in_scope[source_scope] = (weight, selected)

            # Frozen-rule diagnostic: retain the weight/rule selected on the
            # retained scope, then change ONLY the evaluation scope.
            weight, selected = selected_in_scope["label_retained"]
            diagnostic_rules.append(_rule_columns(model, subject, weight, selected))
            for split, ids, lookup, split_evidence in (
                ("validation", validation_ids, val_lookup, val_evidence),
                ("test", test_ids, test_lookup, test_evidence),
            ):
                predictions = _read_scores(
                    _prediction_path(archive, model, subject, weight, split)
                )
                for scope in tier.SCOPE_ORDER:
                    result = tier.evaluate_scope_v5(
                        predictions, lookup, split_evidence,
                        scope=scope,
                        threshold=float(selected["threshold"]),
                        smooth_windows=int(selected["smooth_windows"]),
                        min_alarm_windows=int(selected["min_alarm_windows"]),
                    )
                    diagnostic_folds.append(
                        _metric_row(
                            stream="frozen_label_retained_rule", split=split,
                            model=model, test_subject=subject, weight=weight,
                            selected=selected, summary=result["summary"],
                        )
                    )
                    ev = _enrich_details(
                        result["events"], stream="frozen_label_retained_rule",
                        split=split, scope=scope, model=model, test_subject=subject,
                        calibration_weight=weight, rule=selected, rooms=rooms,
                    )
                    ep = _enrich_details(
                        result["episodes"], stream="frozen_label_retained_rule",
                        split=split, scope=scope, model=model, test_subject=subject,
                        calibration_weight=weight, rule=selected, rooms=rooms,
                    )
                    au = result["recording_audit"].copy()
                    au["room_id"] = au["recording_id"].map(rooms)
                    au["model"], au["test_subject"], au["split"] = model, subject, split
                    diagnostic_events.append(ev)
                    diagnostic_episodes.append(ep)
                    diagnostic_audit.append(au)
            # Formal stream: re-select on continuously-valid donor validation,
            # freeze before touching that held-out subject's test scores, and
            # report the test result at the declared main scope.
            weight, selected = selected_in_scope["continuously_valid"]
            formal_rules.append(_rule_columns(model, subject, weight, selected))
            predictions = _read_scores(
                _prediction_path(archive, model, subject, weight, "test")
            )
            result = tier.evaluate_scope_v5(
                predictions, test_lookup, test_evidence,
                scope="continuously_valid",
                threshold=float(selected["threshold"]),
                smooth_windows=int(selected["smooth_windows"]),
                min_alarm_windows=int(selected["min_alarm_windows"]),
            )
            formal_folds.append(
                _metric_row(
                    stream="formal_continuous_reselection", split="test",
                    model=model, test_subject=subject, weight=weight,
                    selected=selected, summary=result["summary"],
                )
            )
            formal_events.append(
                _enrich_details(
                    result["events"], stream="formal_continuous_reselection",
                    split="test", scope="continuously_valid", model=model, test_subject=subject,
                    calibration_weight=weight, rule=selected, rooms=rooms,
                )
            )
            formal_episodes.append(
                _enrich_details(
                    result["episodes"], stream="formal_continuous_reselection",
                    split="test", scope="continuously_valid", model=model, test_subject=subject,
                    calibration_weight=weight, rule=selected, rooms=rooms,
                )
            )
            au = result["recording_audit"].copy()
            au["room_id"] = au["recording_id"].map(rooms)
            au["model"], au["test_subject"], au["split"] = model, subject, "test"
            formal_audit.append(au)
            print(f"finished {subject} / {model}", flush=True)

    def _frames(items: list[pd.DataFrame]) -> pd.DataFrame:
        nonempty = [item for item in items if not item.empty]
        return pd.concat(nonempty, ignore_index=True) if nonempty else pd.DataFrame()

    diag_dir, formal_dir = output / "frozen_rule_diagnostic", output / "formal_main"
    diag_dir.mkdir(); formal_dir.mkdir()
    diag_folds = pd.DataFrame(diagnostic_folds)
    diag_test_folds = diag_folds.loc[diag_folds["split"] == "test"].copy()
    diag_event_frame = _frames(diagnostic_events)
    diag_episode_frame = annotate_scope_expansion(_frames(diagnostic_episodes))
    diag_audit_frame = pd.concat(diagnostic_audit, ignore_index=True)
    _csv(diag_dir / "folds_all_splits.csv", diag_folds)
    _csv(diag_dir / "per_person_test.csv", diag_test_folds)
    _csv(diag_dir / "summary_test.csv", _pool_test(diag_folds, diag_event_frame))
    _csv(diag_dir / "rules_frozen_from_validation.csv", pd.DataFrame(diagnostic_rules))
    _csv(diag_dir / "events_all_splits.csv", diag_event_frame)
    _csv(diag_dir / "alarms_all_splits.csv", diag_episode_frame)
    if not diag_episode_frame.empty:
        incremental = diag_episode_frame.loc[
            diag_episode_frame["new_vs_label_retained"]
            | diag_episode_frame["new_vs_continuously_valid"]
        ]
    else:
        incremental = diag_episode_frame
    _csv(diag_dir / "new_alarms_at_scope_expansion.csv", incremental)
    _csv(diag_dir / "monitoring_time_by_recording.csv", diag_audit_frame)
    _csv(
        diag_dir / "per_room_test.csv",
        _by_room(
            diag_event_frame.loc[diag_event_frame["split"] == "test"],
            diag_episode_frame.loc[diag_episode_frame["split"] == "test"],
            diag_audit_frame.loc[diag_audit_frame["split"] == "test"],
        ),
    )
    formal_dir = output / "formal_main"
    formal_folds_frame = pd.DataFrame(formal_folds)
    formal_event_frame = _frames(formal_events)
    formal_episode_frame = _frames(formal_episodes)
    formal_audit_frame = pd.concat(formal_audit, ignore_index=True)
    _csv(formal_dir / "per_person_test.csv", formal_folds_frame)
    formal_fold_table = pd.DataFrame(formal_folds)
    _csv(formal_dir / "summary_test.csv", _pool_test(formal_fold_table, formal_event_frame))
    _csv(formal_dir / "rules_frozen_from_validation.csv", pd.DataFrame(formal_rules))
    _csv(formal_dir / "events_test.csv", formal_event_frame)
    _csv(formal_dir / "alarms_test.csv", formal_episode_frame)
    _csv(formal_dir / "monitoring_time_by_recording.csv", formal_audit_frame)
    _csv(
        formal_dir / "per_room_test.csv",
        _by_room(formal_event_frame, formal_episode_frame, formal_audit_frame),
    )
    _json(
        output / "metadata.json",
        {
            "tier_protocol_id": tier.TIER_PROTOCOL_ID,
            "base_protocol_id": "v5.timely_event_eval.1",
            "label_retained_definition": "event-extended terminal label in {0,1} with post_event_seconds=1.0, all 40 frames valid, radar available, finite score; label_valid comes from binary_label plus event intervals, not the NPZ strict window_label",
            "label_post_event_seconds": tier.LABEL_POST_EVENT_SECONDS,
            "budget_per_hour": BUDGET,
            "selection_policy": POLICY,
            "models": list(MODELS),
            "calibration_weights": archive_weights,
            "scope_definitions": {
                "label_retained": "all 40 frames valid AND extended terminal label in {0,1}",
                "continuously_valid": "all 40 frames valid; terminal label may be outside extended support",
                "all_candidates": "all source-grid candidate windows",
            },
            "effective_monitoring_time": "scope-eligible & radar-available & finite-score windows * 0.2 s",
            "primary_far": "all confirmed alarm episodes not associated with any known fall event / effective monitoring hours; includes recovery-associated and annotation-indeterminate episodes (conservative operational budget)",
            "confirmed_far": "confirmed_false_alarm class only / the same effective monitoring hours",
            "recovery_overlap": "actual alarm active period from decision_time through end_time overlaps a recovery terminal window",
            "alarm_classes": list(tier.ALARM_CLASSES),
            "alarm_class_priority": "event association > explicit recovery terminal context > annotation invalid support > confirmed false alarm",
            "diagnostic": "fixed weight/rule selected under label_retained validation; only scope changes",
            "new_alarm_definition": "same model/subject/split/rule; candidate support interval has no overlap with an episode in the immediately narrower scope on the same recording; see new_alarms_at_scope_expansion.csv",
            "formal_main": "weight/rule re-selected under continuously_valid validation at 2/h; frozen for held-out test",
            "paper_numbers_changed": False,
            "real_experiment_run_by_agent": False,
        },
    )
    print(f"Evaluation tables written to {output}", flush=True)


if __name__ == "__main__":
    args = parse_args()
    run(args.archive, args.output)
