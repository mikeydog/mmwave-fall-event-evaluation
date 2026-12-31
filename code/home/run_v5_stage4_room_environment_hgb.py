"""User-run v5 room calibration, shared/disjoint, rotation and matched audit.

Training uses the frozen source window set plus only the calibration
recordings listed by the original split table.  The four old room designs are
read solely for their recording schedules; no legacy metric or selected rule
is reused.  Every new validation selection and test evaluation uses v5
continuously-valid windows, including radar and annotation audits.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import v5_stage4_environment_core as core
import run_v5_stage4_environment_hgb as common


INFEASIBLE_RULE_COLUMNS = (
    "design", "fold_id", "test_recording", "test_subject", "test_room",
    "calibration_room", "validation_room", "validation_recordings",
    "donor_room_designated", "pair_id", "primary_cycle", "condition",
    "calibration_weight", "diagnostic_weight_at_minimum_far",
    "selection_status", "selection_policy", "budget_per_hour", "reason",
    "scheduled_rule_candidates", "finite_far_rule_candidates", "eligible_rule_candidates",
    "minimum_validation_far_per_hour", "diagnostic_event_recall_at_minimum_far",
    "diagnostic_threshold_at_minimum_far", "diagnostic_smooth_windows_at_minimum_far",
    "diagnostic_min_alarm_windows_at_minimum_far", "nested_weight_diagnostics_json",
)


def _ids(value: object) -> list[str]:
    return [x for x in str(value).split(";") if x]


def _optional_text(value: object) -> str:
    """Keep missing legacy annotations empty rather than the string 'nan'."""
    return "" if pd.isna(value) else str(value)


def _optional_bool(value: object) -> bool:
    return False if pd.isna(value) else bool(value)


def _legacy(relative: str) -> pd.DataFrame:
    path = core.GEOM / relative
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen schedule source: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def _fixed_rows(design: str, frame: pd.DataFrame, donor_room: str | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, item in frame.iterrows():
        weight = float(item["calibration_weight"])
        if not np.isclose(weight, core.FIXED_WEIGHT):
            raise ValueError(f"{design} legacy final schedule is expected at weight 10, got {weight}")
        calibration = _ids(item["calibration_recordings"])
        validation = _ids(item["validation_recordings"])
        test = _ids(item["test_recording"])
        if len(test) != 1 or not calibration or not validation:
            raise ValueError(f"Invalid frozen room schedule row in {design}: {item.to_dict()}")
        recorded_donor = _optional_text(item.get("donor_room", ""))
        rows.append(
            {
                "design": design,
                "fold_id": f"{design}:{index:02d}",
                "test_recording": test[0],
                "test_ids": test,
                "test_subject": str(item["test_subject"]),
                "test_room": str(item["test_room"]),
                "calibration_room": recorded_donor or (
                    donor_room
                    if donor_room is not None
                    else "+".join(sorted({x.split("_")[0] for x in calibration}))
                ),
                "donor_room_designated": donor_room or "",
                "pair_id": _optional_text(item.get("pair_id", "")),
                "primary_cycle": _optional_bool(item.get("primary_cycle", False)),
                "condition": _optional_text(item.get("condition", "")),
                "calibration_ids": calibration,
                "validation_ids": validation,
                "weights": [core.FIXED_WEIGHT],
            }
        )
    return rows


def _schedule() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fixed = _legacy("v3_room_isolated_benchmark_1s_backward_deletefix_shared/folds.csv")
    disjoint = _legacy("v3_room_isolated_benchmark_1s_backward_deletefix_disjoint/folds.csv")
    rows = _fixed_rows("room_shared_fixed10", fixed)
    rows += _fixed_rows("room_disjoint_fixed10", disjoint)
    rotation_count = 0
    for donor in ("room-01", "room-02", "room-03", "room-04"):
        part = _legacy(
            f"v3_room_rotation_matrix_1s_backward_isolated_deletefix/donor_{donor}/folds.csv"
        )
        rotation_count += len(part)
        rows += _fixed_rows("rotation_matrix_fixed10", part, donor_room=donor)
    matched = _legacy("v3_room_matched_audit_1s_backward/folds.csv")
    matched_rows: list[dict[str, Any]] = []
    for index, item in matched.iterrows():
        calibration = _ids(item["calibration_recordings"])
        validation = _ids(item["validation_recordings"])
        test = _ids(item["test_recording"])
        if len(test) != 1 or len(calibration) != 3 or len(validation) != 3:
            raise ValueError(f"Unexpected matched-room schedule: {item.to_dict()}")
        matched_rows.append(
            {
                "design": "matched_room_nested_weight",
                "fold_id": f"matched_room_nested_weight:{index:02d}",
                "test_recording": test[0],
                "test_subject": str(item["test_subject"]),
                "test_room": str(item["test_room"]),
                "calibration_room": str(item["donor_room"]),
                "validation_room": str(item["validation_room"]),
                "pair_id": str(item["pair_id"]),
                "primary_cycle": bool(item["primary_cycle"]),
                "condition": str(item["condition"]),
                "calibration_ids": calibration,
                "validation_ids": validation,
                "weights": list(core.WEIGHTS),
            }
        )
    counts = {
        "room_shared_fixed10": len(fixed),
        "room_disjoint_fixed10": len(disjoint),
        "rotation_matrix_fixed10": rotation_count,
        "matched_room_nested_weight": len(matched_rows),
    }
    if counts != {
        "room_shared_fixed10": 14,
        "room_disjoint_fixed10": 14,
        "rotation_matrix_fixed10": 56,
        "matched_room_nested_weight": 48,
    }:
        raise ValueError(f"Frozen room schedule counts changed: {counts}")
    return rows + matched_rows, counts


def _task_id(calibration: list[str], score_ids: list[str], weight: float) -> str:
    text = "|".join(
        [
            core.MODEL,
            f"{float(weight):g}",
            "cal=" + ",".join(sorted(calibration)),
            "eval=" + ",".join(sorted(score_ids)),
        ]
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:20]


def _assign_tasks(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Create one fitting/scoring task per distinct training/evaluation set."""
    tasks: dict[str, dict[str, Any]] = {}
    matched_groups: dict[tuple[tuple[str, ...], str], list[dict[str, Any]]] = {}
    for row in rows:
        if row["design"] != "matched_room_nested_weight":
            eval_ids = sorted(set(row["validation_ids"]) | set(row["test_ids"]))
            task_id = _task_id(row["calibration_ids"], eval_ids, row["weights"][0])
            row["task_by_weight"] = {row["weights"][0]: task_id}
            tasks[task_id] = {
                "task_id": task_id, "test_subject": row["test_subject"],
                "calibration_ids": row["calibration_ids"], "score_ids": eval_ids,
                "calibration_weight": row["weights"][0],
            }
        else:
            test_text = str(row.get("test_recording", ""))
            row["test_ids"] = [test_text] if test_text else []
            key = (tuple(sorted(row["calibration_ids"])), row["test_subject"])
            matched_groups.setdefault(key, []).append(row)
    for (calibration, subject), group in matched_groups.items():
        score_ids = sorted(
            set().union(*[set(x["validation_ids"]) | set(x["test_ids"]) for x in group])
        )
        for weight in core.WEIGHTS:
            task_id = _task_id(list(calibration), score_ids, weight)
            tasks[task_id] = {
                "task_id": task_id, "test_subject": subject,
                "calibration_ids": list(calibration), "score_ids": score_ids,
                "calibration_weight": weight,
            }
            for row in group:
                row.setdefault("task_by_weight", {})[weight] = task_id
    return list(tasks.values())


def _fit_tasks(
    output: Path, tasks: list[dict[str, Any]], resume: bool
) -> tuple[dict[str, pd.DataFrame], list[dict[str, Any]]]:
    """Fit the user-authorized HGB tasks; only called from the guarded main."""
    benchmark, _, target, _, _ = common._context()
    import build_v5_three_tier_score_archive as builder

    event_frame = pd.read_csv(benchmark.EVENT_SUMMARY, encoding="utf-8-sig")
    source = benchmark.load_delayed_dataset(
        "mm-ADL", event_frame, post_event_seconds=benchmark.POST_EVENT_SECONDS
    )
    grid = builder.load_home_all_candidate_grid(target["manifest"])
    grid_ids = np.asarray(grid["recording_id"]).astype(str)
    grid_features = np.asarray(grid["features"])
    grid_times = np.asarray(grid["window_end_time"], dtype=float)
    source_x = np.asarray(source["features"])
    source_y = np.asarray(source["target"])
    target_x = np.asarray(target["features"])
    target_y = np.asarray(target["target"])
    target_rec = np.asarray(target["recording_id"]).astype(str)
    if source_x.shape[1] != benchmark.EXPECTED_FEATURES or grid_features.shape[1] != benchmark.EXPECTED_FEATURES:
        raise ValueError("Source training, retained training and all-candidate feature counts differ")
    cache: dict[str, pd.DataFrame] = {}
    inventory: list[dict[str, Any]] = []
    directory = output / "predictions" / "room_tasks"
    directory.mkdir(parents=True, exist_ok=True)
    for number, task in enumerate(tasks, 1):
        ids = task["score_ids"]
        mask = np.isin(grid_ids, ids)
        if set(np.unique(grid_ids[mask])) != set(ids):
            raise ValueError(f"Scoring grid does not cover requested task recordings: {ids}")
        expected = pd.DataFrame(
            {"recording_id": grid_ids[mask], "window_end_time": grid_times[mask]}
        )
        path = directory / f"{task['task_id']}.csv"
        reused = False
        if path.is_file() and resume:
            frame = core.read_predictions(path, expected_rows=len(expected))
            if not (
                np.array_equal(frame["recording_id"].to_numpy(), expected["recording_id"].astype(str).to_numpy())
                and np.allclose(frame["window_end_time"].to_numpy(float), expected["window_end_time"].to_numpy(float), rtol=0, atol=0)
            ):
                raise ValueError(f"Existing task score keys differ from its schedule: {path}")
            reused = True
        else:
            if path.exists():
                raise FileExistsError(f"Task score file exists; use --resume or a new run directory: {path}")
            calib_mask = np.isin(target_rec, task["calibration_ids"])
            if set(np.unique(target_rec[calib_mask])) != set(task["calibration_ids"]):
                raise ValueError(f"Retained training loader lacks calibration recordings: {task['calibration_ids']}")
            train_x = np.concatenate([source_x, target_x[calib_mask]], axis=0)
            train_y = np.concatenate([source_y, target_y[calib_mask]], axis=0)
            sample_weight = np.ones(len(train_y), dtype=np.float32)
            sample_weight[-int(calib_mask.sum()):] = float(task["calibration_weight"])
            (scores,), _ = benchmark.fit_predict_many(
                core.MODEL, train_x, train_y, sample_weight, (grid_features[mask],), seed=42
            )
            frame = expected.copy()
            frame["score"] = np.asarray(scores, dtype=float)
            common._save_predictions(path, frame)
        cache[task["task_id"]] = frame
        inventory.append(
            {
                **{k: v for k, v in task.items() if k != "score_ids"},
                "score_recordings": ";".join(ids),
                "calibration_recordings": ";".join(task["calibration_ids"]),
                "source_training_rows": int(len(source_y)),
                "calibration_training_rows": int(np.isin(target_rec, task["calibration_ids"]).sum()),
                "score_rows": int(len(frame)),
                "score_file": str(path.relative_to(output)),
                "sha256": core.sha256(path),
                "reused_completed_task": reused,
            }
        )
        print(f"[room task {number}/{len(tasks)}] {task['test_subject']} w={task['calibration_weight']:g} reused={reused} rows={len(frame)}", flush=True)
    return cache, inventory


def _row_fields(row: dict[str, Any], weight: float) -> dict[str, Any]:
    return {
        "design": row["design"],
        "fold_id": row["fold_id"],
        "test_recording": row["test_recording"],
        "test_subject": row["test_subject"],
        "test_room": row["test_room"],
        "calibration_room": row["calibration_room"],
        "validation_room": row.get("validation_room", ""),
        "donor_room_designated": row.get("donor_room_designated", ""),
        "pair_id": row.get("pair_id", ""),
        "primary_cycle": row.get("primary_cycle", False),
        "condition": row.get("condition", ""),
        "calibration_weight": float(weight),
    }


def _infeasible_rule_record(
    annotation: dict[str, Any],
    row: dict[str, Any],
    validation_ids: list[str],
    grids: dict[float, pd.DataFrame],
) -> dict[str, Any]:
    """Record an empty validation selection; never choose a rule above budget.

    A fixed-weight design supplies one grid and a nested-weight design supplies
    four.  For the latter, ``calibration_weight`` is intentionally missing: no
    weight was selected.  The diagnostic weight is reported separately.
    """
    diagnostics = [
        {
            "calibration_weight": float(weight),
            **core.infeasible_selection_diagnostics(grids[weight]),
        }
        for weight in sorted(grids)
    ]
    finite = [
        item for item in diagnostics
        if np.isfinite(float(item["minimum_validation_far_per_hour"]))
    ]
    best: dict[str, Any] | None = None
    if finite:
        best = min(
            finite,
            key=lambda item: (
                float(item["minimum_validation_far_per_hour"]),
                -float(item["diagnostic_event_recall_at_minimum_far"]),
                float(item["calibration_weight"]),
            ),
        )
    record: dict[str, Any] = {
        **annotation,
        "calibration_weight": float(next(iter(grids))) if len(grids) == 1 else np.nan,
        "validation_recordings": ";".join(validation_ids),
        "diagnostic_weight_at_minimum_far": (
            float(best["calibration_weight"]) if best is not None else np.nan
        ),
        "selection_status": "infeasible_at_primary_false_alarm_budget",
        "selection_policy": str(diagnostics[0]["selection_policy"]),
        "budget_per_hour": float(core.BUDGET),
        "reason": ";".join(sorted({str(item["reason"]) for item in diagnostics})),
        "scheduled_rule_candidates": int(sum(item["scheduled_rule_candidates"] for item in diagnostics)),
        "finite_far_rule_candidates": int(sum(item["finite_far_rule_candidates"] for item in diagnostics)),
        "eligible_rule_candidates": 0,
        "nested_weight_diagnostics_json": (
            pd.Series(diagnostics).to_json(orient="records", force_ascii=False)
            if len(diagnostics) > 1 else ""
        ),
    }
    for field in (
        "minimum_validation_far_per_hour",
        "diagnostic_event_recall_at_minimum_far",
        "diagnostic_threshold_at_minimum_far",
        "diagnostic_smooth_windows_at_minimum_far",
        "diagnostic_min_alarm_windows_at_minimum_far",
    ):
        record[field] = best[field] if best is not None else np.nan
    return record


def _evaluate_room_rows(
    output: Path, rows: list[dict[str, Any]], cache: dict[str, pd.DataFrame],
    evidence: dict[str, pd.DataFrame], lookup_all: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    folds: list[pd.DataFrame] = []
    events_out: list[pd.DataFrame] = []
    alarms_out: list[pd.DataFrame] = []
    monitoring_out: list[pd.DataFrame] = []
    rules_out: list[pd.DataFrame] = []
    weights_out: list[pd.DataFrame] = []
    infeasible_out: list[dict[str, Any]] = []
    grid_cache: dict[tuple[str, tuple[str, ...]], pd.DataFrame] = {}

    for row in rows:
        annotation = _row_fields(row, row["weights"][0])
        val_ids, test_ids = row["validation_ids"], row["test_ids"]
        ev_val = core.subset_evidence(evidence, val_ids)
        ev_test = core.subset_evidence(evidence, test_ids)
        val_lookup = {k: v for k, v in lookup_all.items() if k in ev_val}
        test_lookup = {k: v for k, v in lookup_all.items() if k in ev_test}
        if row["design"] == "matched_room_nested_weight":
            grids: dict[float, pd.DataFrame] = {}
            for weight in core.WEIGHTS:
                task_id = row["task_by_weight"][weight]
                ck = (task_id, tuple(val_ids))
                if ck not in grid_cache:
                    raw = cache[task_id]
                    val_pred = raw.loc[raw["recording_id"].isin(val_ids)].reset_index(drop=True)
                    grid_cache[ck] = core.evaluation_grid(val_pred, val_lookup, ev_val)
                grids[weight] = grid_cache[ck]
            selected = core.nested_weight_select(grids)
            if selected is None:
                infeasible_out.append(
                    _infeasible_rule_record(annotation, row, val_ids, grids)
                )
                print(
                    f"[rule unavailable at budget] {row['fold_id']} "
                    "no nested weight has a validation rule within "
                    f"{core.BUDGET:g}/h; held-out test not evaluated",
                    flush=True,
                )
                continue
            weight, rule, candidates = selected
            candidates.insert(0, "fold_id", row["fold_id"])
            for key in ("design", "pair_id", "condition", "test_subject", "test_room"):
                candidates[key] = annotation[key]
            weights_out.append(candidates)
            chosen_grid_row = grids[weight].loc[
                np.isclose(grids[weight]["threshold"], rule["threshold"])
                & (grids[weight]["smooth_windows"] == rule["smooth_windows"])
                & (grids[weight]["min_alarm_windows"] == rule["min_alarm_windows"])
            ]
            if len(chosen_grid_row) != 1:
                raise ValueError("Nested-weight selected rule did not resolve uniquely in its validation grid")
            chosen_grid_row = chosen_grid_row.iloc[0]
            annotation["calibration_weight"] = float(weight)
        else:
            weight = core.FIXED_WEIGHT
            task_id = row["task_by_weight"][weight]
            ck = (task_id, tuple(val_ids))
            if ck not in grid_cache:
                raw = cache[task_id]
                val_pred = raw.loc[raw["recording_id"].isin(val_ids)].reset_index(drop=True)
                grid_cache[ck] = core.evaluation_grid(val_pred, val_lookup, ev_val)
            chosen = core.select_rule(grid_cache[ck])
            if chosen is None:
                infeasible_out.append(
                    _infeasible_rule_record(annotation, row, val_ids, {weight: grid_cache[ck]})
                )
                print(
                    f"[rule unavailable at budget] {row['fold_id']} "
                    "no validation rule within "
                    f"{core.BUDGET:g}/h; held-out test not evaluated",
                    flush=True,
                )
                continue
            chosen_grid_row = chosen
            rule = core.rule_fields(chosen)
        raw_test = cache[row["task_by_weight"][weight]]
        test_pred = raw_test.loc[raw_test["recording_id"].isin(test_ids)].reset_index(drop=True)
        test_raw = core.evaluate_rule(test_pred, test_lookup, ev_test, rule)
        test_ann = core.annotate_result(test_raw, **annotation)
        folds.append(pd.DataFrame([test_ann["summary"]]))
        events_out.append(test_ann["events"])
        alarms_out.append(test_ann["episodes"])
        monitoring_out.append(test_ann["recording_audit"])
        rule_record = pd.DataFrame([chosen_grid_row]).copy()
        rule_record.insert(0, "design", row["design"])
        rule_record.insert(1, "fold_id", row["fold_id"])
        for key in ("test_recording", "test_subject", "test_room", "calibration_room", "validation_room", "donor_room_designated", "pair_id", "primary_cycle", "condition"):
            if key not in rule_record:
                rule_record[key] = annotation[key]
        rules_out.append(rule_record)
        print(f"[evaluate room fold {len(folds)}/{len(rows)}] {row['fold_id']} weight={weight:g}", flush=True)

    tables = output / "tables_rooms"
    folds_frame = pd.concat(folds, ignore_index=True)
    core.write_csv(tables / "folds.csv", folds_frame)
    core.write_csv(tables / "summary_by_design.csv", common._aggregate_folds(folds_frame, ["design"]))
    core.write_csv(
        tables / "summary_by_condition.csv",
        common._aggregate_folds(
            folds_frame, ["design", "condition"] if "condition" in folds_frame else ["design"]
        ),
    )
    core.write_csv(tables / "rules_frozen.csv", pd.concat(rules_out, ignore_index=True))
    core.write_csv(tables / "events.csv", pd.concat(events_out, ignore_index=True))
    core.write_csv(tables / "alarms.csv", pd.concat(alarms_out, ignore_index=True))
    core.write_csv(tables / "monitoring.csv", pd.concat(monitoring_out, ignore_index=True))
    if weights_out:
        core.write_csv(tables / "matched_weight_candidates.csv", pd.concat(weights_out, ignore_index=True))
    infeasible_frame = pd.DataFrame(infeasible_out)
    if infeasible_frame.empty:
        infeasible_frame = pd.DataFrame(columns=list(INFEASIBLE_RULE_COLUMNS))
    else:
        infeasible_frame = infeasible_frame.reindex(columns=list(INFEASIBLE_RULE_COLUMNS))
    core.write_csv(tables / "infeasible_rules.csv", infeasible_frame)
    return infeasible_frame


def rooms_stage(output: Path, resume: bool) -> None:
    """Run all four frozen room designs; only called by the user-facing CLI."""
    rows, counts = _schedule()
    tasks = _assign_tasks(rows)
    cache, inventory = _fit_tasks(output, tasks, resume)
    core.write_csv(output / "model_tasks.csv", pd.DataFrame(inventory))
    _, delayed, target, home_events, _ = common._context()
    evidence = core.tier.load_window_evidence(
        delayed.SEQUENCE_ROOT,
        "mm-ADL-Home",
        target["manifest"]["recording_id"].astype(str).tolist(),
        events=home_events,
        post_event_seconds=core.tier.LABEL_POST_EVENT_SECONDS,
    )
    lookup_all = core.event_lookup(home_events)
    infeasible = _evaluate_room_rows(output, rows, cache, evidence, lookup_all)
    tables = output / "tables_rooms"
    folds = pd.read_csv(tables / "folds.csv", encoding="utf-8-sig")
    counts_out = folds["design"].value_counts().to_dict()
    evaluated_counts = {k: int(counts_out.get(k, 0)) for k in counts}
    infeasible_counts_raw = infeasible["design"].value_counts().to_dict()
    infeasible_counts = {k: int(infeasible_counts_raw.get(k, 0)) for k in counts}
    for design, scheduled in counts.items():
        if evaluated_counts[design] + infeasible_counts[design] != scheduled:
            raise ValueError(
                "Room evaluation accounting does not equal the frozen schedule for "
                f"{design}: evaluated={evaluated_counts[design]}, "
                f"infeasible={infeasible_counts[design]}, scheduled={scheduled}"
            )
    core.write_json(
        output / "metadata_rooms.json",
        {
            **common._common_metadata(),
            "design_fold_counts": counts,
            "evaluated_fold_counts": evaluated_counts,
            "infeasible_rule_selection_fold_counts": infeasible_counts,
            "primary_false_alarm_budget_per_hour": float(core.BUDGET),
            "rule_selection_on_infeasible_fold": (
                "No calibration weight/rule met the validation false-alarm budget. "
                "The held-out arm was not evaluated, no fallback rule was selected, "
                "and the budget was not weakened. See tables_rooms/infeasible_rules.csv."
            ),
            "budget_compliant_primary_analysis_includes_only_evaluated_folds": True,
            "infeasible_folds_are_not_negative_test_outcomes": True,
            "hgb_fits_added": len(tasks),
            "fixed_rooms_inherit_frozen_schedules": [
                "v3_room_isolated_benchmark_1s_backward_deletefix_shared/folds.csv",
                "v3_room_isolated_benchmark_1s_backward_deletefix_disjoint/folds.csv",
                "v3_room_rotation_matrix_1s_backward_isolated_deletefix/donor_room-01..04/folds.csv",
            ],
            "matched_room_schedule": "v3_room_matched_audit_1s_backward/folds.csv",
            "legacy_metrics_or_selected_rules_reused": False,
            "shared_disjoint_rotation_weights": [10.0],
            "matched_weights": list(core.WEIGHTS),
            "validation_to_test_rule_transfer": "Each experiment has its own frozen selected rule(s); test labels never enter selection.",
        },
    )
