"""User-run v5 stage-4 environment calibration and room experiments.

The script never runs on import.  The assistant only syntax-checks and tests
pure helpers on synthetic data.  Run it yourself after inspecting the plan.
All scores and tables go to a new v5 stage-4 directory; old experiments,
the stage-2 archive, the three-tier evaluation and the paper are read-only.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import v5_stage4_environment_core as core


DEFAULT_OUTPUT = core.OUTPUT / "hgb_run"
DESIGNS = (
    "room_shared_fixed10",
    "room_disjoint_fixed10",
    "rotation_matrix_fixed10",
    "matched_room_nested_weight",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--stage", choices=("all", "source", "replay", "rooms"), default="all"
    )
    parser.add_argument("--resume", action="store_true", help="Reuse verified raw-score task files.")
    return parser.parse_args()


def _guard_output(output: Path) -> Path:
    output = output.resolve()
    geom = core.GEOM.resolve()
    if geom not in output.parents or output.name == "v5_stage4_environment_calibration_1s_backward":
        raise ValueError(f"Choose a run subdirectory inside {geom / 'v5_stage4_environment_calibration_1s_backward'}")
    protected = (geom / "v5_three_tier_evaluation_1s_backward").resolve()
    if output == protected or protected in output.parents:
        raise ValueError("Refusing to write into the frozen stage-2/3 output")
    return output


def _context():
    import run_mmadl_rf_geometry_delayed as delayed
    import run_v3_classifier_benchmark_1s as benchmark

    event_frame = pd.read_csv(benchmark.EVENT_SUMMARY, encoding="utf-8-sig")
    splits = pd.read_csv(benchmark.SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    home_splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ].copy()
    events = event_frame.loc[event_frame["dataset"] == "mm-ADL-Home"].copy()
    target = benchmark.load_delayed_dataset(
        "mm-ADL-Home", event_frame, post_event_seconds=benchmark.POST_EVENT_SECONDS
    )
    return benchmark, delayed, target, events, home_splits


def _save_predictions(path: Path, frame: pd.DataFrame) -> None:
    checked = core.validate_predictions(frame, label=str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    checked.to_csv(temp, index=False, encoding="utf-8-sig", float_format="%.17g")
    os.replace(temp, path)


def _aggregate_folds(folds: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if folds.empty:
        return pd.DataFrame()
    for key, group in folds.groupby(labels, dropna=False, sort=True):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(labels, key))
        events = float(group["evaluable_events"].sum())
        detected = float(group["detected_events"].sum())
        timely = float(group["timely_detected_events"].sum())
        hours = float(group["effective_monitoring_hours"].sum())
        false_alarms = float(group["false_alarm_episodes"].sum())
        row.update(
            {
                "folds": int(len(group)),
                "evaluable_events": events,
                "detected_events": detected,
                "event_recall": detected / events if events else np.nan,
                "timely_detected_events": timely,
                "timely_event_recall": timely / events if events else np.nan,
                "false_alarm_episodes": false_alarms,
                "effective_monitoring_hours": hours,
                "false_alarms_per_hour": false_alarms / hours if hours else np.nan,
                "mean_fold_event_recall": float(group["event_recall"].mean()),
                "mean_fold_timely_event_recall": float(group["timely_event_recall"].mean()),
                "mean_fold_false_alarms_per_hour": float(group["false_alarms_per_hour"].mean()),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _common_metadata() -> dict[str, Any]:
    return {
        "stage": "v5_stage4_environment_calibration",
        "protocol_id": core.protocol.PROTOCOL_ID,
        "tier_protocol_id": core.tier.TIER_PROTOCOL_ID,
        "primary_scope": core.SCOPE,
        "scope_definition": core.SCOPE_DEFINITION,
        "model": core.MODEL,
        "model_seed": 42,
        # Stage-4 HGB models and the frozen stage-2 donor-score archive all
        # use the classifier-benchmark/delayed-loader training labels (1 s).
        # The legacy 2 s constant in the original nested script must not be
        # copied into this experiment's provenance.
        "training_label_post_event_seconds": core.TRAINING_LABEL_POST_EVENT_SECONDS,
        "training_label_provenance": (
            "score_archive_fit_v5/metadata.json: training_post_event_seconds=1.0; "
            "run_v3_classifier_benchmark_1s.py: POST_EVENT_SECONDS=1.0"
        ),
        "evaluation_label_post_event_seconds": float(core.protocol.POST_EVENT_SECONDS),
        "timely_window": "fall_start through fall_end + 1.0 second, delayed decision must also precede that boundary",
        "budget_per_hour": core.BUDGET,
        "selection_policy": core.POLICY,
        "far_definition": "all confirmed non-event alarm episodes, conservatively including recovery-associated and annotation-indeterminate episodes, divided by effective monitoring hours",
        "thresholds": list(core.THRESHOLDS),
        "smooth_windows": list(core.SMOOTH_WINDOWS),
        "min_alarm_windows": list(core.MIN_ALARM_WINDOWS),
        "nested_calibration_weights": list(core.WEIGHTS),
        "fixed_calibration_weight": core.FIXED_WEIGHT,
        "real_experiment_run_by_agent": False,
        "paper_numbers_changed": False,
    }


def source_stage(output: Path, resume: bool) -> pd.DataFrame:
    """Fit ONE source-domain HGB and score all 71,300 Home candidate rows."""
    benchmark, _, target, _, _ = _context()
    import build_v5_three_tier_score_archive as builder

    source = benchmark.load_delayed_dataset(
        "mm-ADL",
        pd.read_csv(benchmark.EVENT_SUMMARY, encoding="utf-8-sig"),
        post_event_seconds=benchmark.POST_EVENT_SECONDS,
    )
    grid = builder.load_home_all_candidate_grid(target["manifest"])
    expected = pd.DataFrame(
        {"recording_id": grid["recording_id"], "window_end_time": grid["window_end_time"]}
    )
    path = output / "predictions" / "source_home.csv"
    if path.is_file() and resume:
        saved = core.read_predictions(path, expected_rows=71300)
        if np.array_equal(saved["recording_id"].to_numpy(), expected["recording_id"].astype(str).to_numpy()) and np.allclose(
            saved["window_end_time"].to_numpy(float), expected["window_end_time"].to_numpy(float), rtol=0, atol=0
        ):
            return saved
        raise ValueError(f"Existing source predictions differ from the frozen grid: {path}; preserve and use a new output")
    x = np.asarray(source["features"])
    if x.shape[1] != benchmark.EXPECTED_FEATURES:
        raise ValueError(f"Source feature count {x.shape[1]} != {benchmark.EXPECTED_FEATURES}")
    y = np.asarray(source["target"])
    weights = np.ones(len(y), dtype=np.float32)
    (scores,), spec = benchmark.fit_predict_many(
        core.MODEL, x, y, weights, (np.asarray(grid["features"]),), seed=42
    )
    frame = expected.copy()
    frame["score"] = np.asarray(scores, dtype=float)
    if len(frame) != 71300 or not np.isfinite(frame["score"]).all():
        raise ValueError("Source-only scorer did not return 71,300 finite Home candidate scores")
    _save_predictions(path, frame)
    core.write_json(
        output / "metadata_source.json",
        {
            "method": "source_train_source_rule",
            "model_spec": spec,
            "source_training_rows": int(len(y)),
            "home_scored_rows": int(len(frame)),
            "home_labels_used_for_fitting_or_tuning": False,
            "home_rule": "frozen source-domain HGB rule, loaded from SOURCE_RULES",
            "source_rule_sha256": core.sha256(core.SOURCE_RULES),
            "raw_score_file_sha256": core.sha256(path),
        },
    )
    return frame


def _frozen_home_schedule(
    target: dict[str, Any], events: pd.DataFrame, splits: pd.DataFrame
) -> dict[str, dict[str, list[str]]]:
    benchmark = __import__("run_v3_classifier_benchmark_1s")
    manifest = target["manifest"]
    subjects = sorted(manifest["subject_id"].astype(str).unique())
    result: dict[str, dict[str, list[str]]] = {}
    for subject in subjects:
        calibration_id: list[str] = []
        validation_ids: list[str] = []
        for donor in subjects:
            if donor == subject:
                continue
            ids = manifest.loc[manifest["subject_id"] == donor, "recording_id"].astype(str).tolist()
            chosen = next(
                rid for rid in ids
                if len(events.loc[events["recording_id"] == rid]) >= benchmark.SHOTS_PER_DONOR
            )
            calibration_id.append(chosen)
            validation_ids.extend(rid for rid in ids if rid != chosen)
        test_ids = splits.loc[
            (splits["heldout_group"].astype(str) == subject)
            & (splits["assigned_split"] == "test"),
            "recording_id",
        ].astype(str).tolist()
        result[subject] = {
            "calibration": calibration_id, "validation": validation_ids, "test": test_ids
        }
    if len(result) != 4 or sum(len(x["test"]) for x in result.values()) != 14:
        raise ValueError("Expected four Home folds and fourteen held-out test recordings")
    return result


def replay_stage(output: Path, resume: bool) -> None:
    """Replay frozen stage-2 HGB scores and the frozen source reference rule."""
    benchmark, delayed, target, home_events, splits = _context()
    evidence = core.tier.load_window_evidence(
        delayed.SEQUENCE_ROOT,
        "mm-ADL-Home",
        target["manifest"]["recording_id"].astype(str).tolist(),
        events=home_events,
        post_event_seconds=core.tier.LABEL_POST_EVENT_SECONDS,
    )
    lookup_all = core.event_lookup(home_events)
    source = core.read_predictions(output / "predictions" / "source_home.csv", expected_rows=71300)
    source_ref = core.load_source_reference_rule()
    schedule = _frozen_home_schedule(target, home_events, splits)
    folds: list[pd.DataFrame] = []
    events_out: list[pd.DataFrame] = []
    alarms_out: list[pd.DataFrame] = []
    monitoring_out: list[pd.DataFrame] = []
    rules_out: list[pd.DataFrame] = []
    weight_rows: list[pd.DataFrame] = []

    for subject, parts in schedule.items():
        val_ids, test_ids = parts["validation"], parts["test"]
        ev_val = core.subset_evidence(evidence, val_ids)
        ev_test = core.subset_evidence(evidence, test_ids)
        val_lookup = {k: v for k, v in lookup_all.items() if k in ev_val}
        test_lookup = {k: v for k, v in lookup_all.items() if k in ev_test}
        src_val = source.loc[source["recording_id"].isin(val_ids)].reset_index(drop=True)
        src_test = source.loc[source["recording_id"].isin(test_ids)].reset_index(drop=True)
        source_val_grid = core.evaluation_grid(src_val, val_lookup, ev_val)
        source_donor_rule = core.select_rule(source_val_grid)
        calibrated: dict[float, pd.DataFrame] = {}
        grids: dict[float, pd.DataFrame] = {}
        for weight in core.WEIGHTS:
            path = core.archive_weight_file(subject, weight, "validation")
            if "predictions" not in path.parts or "score_archive_fit_v5" not in path.parts:
                raise ValueError(f"Unexpected frozen archive path: {path}")
            val_pred = core.read_predictions(path)
            val_pred = val_pred.loc[val_pred["recording_id"].isin(val_ids)].reset_index(drop=True)
            calibrated[weight] = val_pred
            grids[weight] = core.evaluation_grid(val_pred, val_lookup, ev_val)
        nested = core.nested_weight_select(grids)
        if nested is None:
            raise ValueError(f"No nested-weight rule satisfies budget {core.BUDGET}/h for {subject}")
        nested_weight, nested_rule, nested_table = nested
        nested_table.insert(0, "test_subject", subject)
        weight_rows.append(nested_table)
        if source_donor_rule is None:
            raise ValueError(f"No source-only donor-validation rule satisfies budget {core.BUDGET}/h for {subject}")
        donor_rule = core.rule_fields(source_donor_rule)
        chosen_fixed10 = core.select_rule(grids[core.FIXED_WEIGHT])
        if chosen_fixed10 is None:
            raise ValueError(f"No fixed-weight-10 donor-validation rule satisfies budget {core.BUDGET}/h for {subject}")
        fixed10_rule = core.rule_fields(chosen_fixed10)
        test_sets: dict[float, pd.DataFrame] = {}
        for weight in core.WEIGHTS:
            path = core.archive_weight_file(subject, weight, "test")
            raw = core.read_predictions(path)
            test_sets[weight] = raw.loc[raw["recording_id"].isin(test_ids)].reset_index(drop=True)

        variants = [
            ("source_only_source_rule", src_val, src_test, source_ref, 0.0),
            ("source_only_donor_rule", src_val, src_test, donor_rule, 0.0),
            ("calibrated_fixed10_source_rule", calibrated[10.0], test_sets[10.0], source_ref, 10.0),
            ("calibrated_fixed10_donor_rule", calibrated[10.0], test_sets[10.0], fixed10_rule, 10.0),
            ("calibrated_nested_weight_donor_rule", calibrated[nested_weight], test_sets[nested_weight], nested_rule, nested_weight),
        ]
        for method, val_pred, test_pred, rule, used_weight in variants:
            val_raw = core.evaluate_rule(val_pred, val_lookup, ev_val, rule)
            val_ann = core.annotate_result(
                val_raw, method=method, test_subject=subject, calibration_weight=used_weight
            )
            rules = pd.DataFrame([val_ann["summary"]]).copy()
            rules["frozen_rule_origin"] = (
                "source_domain_reference" if method in ("source_only_source_rule", "calibrated_fixed10_source_rule")
                else "nested_weight_ranking" if method == "calibrated_nested_weight_donor_rule"
                else "donor_validation_v5_continuous"
            )
            rules_out.append(rules)
            test_raw = core.evaluate_rule(test_pred, test_lookup, ev_test, rule)
            test_ann = core.annotate_result(
                test_raw, method=method, test_subject=subject, calibration_weight=used_weight
            )
            folds.append(pd.DataFrame([test_ann["summary"]]))
            events_out.append(test_ann["events"])
            alarms_out.append(test_ann["episodes"])
            monitoring_out.append(test_ann["recording_audit"])

    tables = output / "tables_home"
    rules_frame = pd.concat(rules_out, ignore_index=True)
    folds_frame = pd.concat(folds, ignore_index=True)
    core.write_csv(tables / "rules_frozen.csv", rules_frame)
    core.write_csv(tables / "folds.csv", folds_frame)
    core.write_csv(tables / "summary.csv", _aggregate_folds(folds_frame, ["method"]))
    core.write_csv(tables / "events.csv", pd.concat(events_out, ignore_index=True))
    core.write_csv(tables / "alarms.csv", pd.concat(alarms_out, ignore_index=True))
    core.write_csv(tables / "monitoring.csv", pd.concat(monitoring_out, ignore_index=True))
    core.write_csv(tables / "weight_selection.csv", pd.concat(weight_rows, ignore_index=True))
    core.write_json(
        output / "metadata_home.json",
        {
            **_common_metadata(),
            "source_reference_rule": core.load_source_reference_rule(),
            "source_predictions_sha256": core.sha256(output / "predictions" / "source_home.csv"),
            "archive_path": str(core.STAGE2),
            "source_model_fits_added": 1,
            "donor_hgb_fits_added": 0,
            "reused": "existing frozen stage-2 donor HGB validation/test scores and original weights",
            "methods": [x[0] for x in variants],
            "test_evaluation_scope": core.SCOPE,
        },
    )


if __name__ == "__main__":
    args = parse_args()
    out = _guard_output(args.output)
    if out.exists() and any(out.iterdir()) and not args.resume:
        raise FileExistsError(f"Output is non-empty; preserve it and use --resume or a new run subdirectory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("all", "source"):
        source_stage(out, args.resume)
    if args.stage in ("all", "replay"):
        replay_stage(out, args.resume)
    if args.stage in ("all", "rooms"):
        from run_v5_stage4_room_environment_hgb import rooms_stage

        rooms_stage(out, args.resume)
