"""TCN temporal baseline under the repaired v5 three-scope protocol.

This is a fresh, clean-input WINDOW-LEVEL baseline, not a missing-frame arm.
It keeps the frozen v4 TCN architecture, optimizer, 12-epoch procedure, seed,
and train-fold temperature/bias calibration.  Unlike v4, scoring covers EVERY
candidate window (not only label-retained windows), weight/rule are re-selected
on donor validation under continuously_valid v5 at 2 alarms/hour, then frozen
for the held-out test participant.  Heavy torch work happens only in main.
The user runs this script; nothing trains on import.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

import mmadl_three_tier_evaluation_v5 as tier

ROOT = Path(__file__).resolve().parents[2]
STAGE2 = ROOT / "04_Experiments" / "mmadl_geom_v1" / "v5_three_tier_evaluation_1s_backward"
DEFAULT_OUTPUT = STAGE2.parent / "v5_stage3_missing_frames_backward" / "tcn_v5_fit"
WEIGHTS = (1.0, 3.0, 10.0, 30.0)
SEED = 42
BUDGET = 2.0
SMOOTH = (1, 3, 5)
PERSIST = (1, 2, 3)
SCOPE = "continuously_valid"
WINDOW_FRAMES = 40
STRIDE_FRAMES = 4
RAW_FEATURE_CHANNELS = 30
STATUS_RULE_SELECTED = "eligible_validation_rule_selected"
STATUS_NO_ELIGIBLE_RULE = "no_eligible_validation_rule"


def summarize_validation_subject(
    subject: str,
    grid: pd.DataFrame,
    selected: pd.Series | None,
    *,
    budget: float,
    validation_event_count: int,
) -> dict[str, object]:
    """Describe one subject's validation search without choosing a fallback rule.

    ``selected`` must be the result of the existing budget-constrained selector,
    or ``None``.  This helper only reports the search and checks consistency; it
    never widens the budget or chooses a replacement rule.  Lowest-FAR fields
    are diagnostic descriptions of the raw grid, not a recommendation.
    """
    required = (
        "calibration_weight", "threshold", "smooth_windows", "min_alarm_windows",
        "event_recall", "timely_event_recall", "false_alarms_per_hour",
        "effective_monitoring_hours",
    )
    missing = [column for column in required if column not in grid.columns]
    if missing or grid.empty:
        raise ValueError(
            f"{subject}: incomplete validation grid; empty={grid.empty}, missing={missing}"
        )
    exposure = pd.to_numeric(grid["effective_monitoring_hours"], errors="coerce").to_numpy(dtype=float)
    if (
        not np.isfinite(exposure).all()
        or np.any(exposure <= 0.0)
        or not np.allclose(exposure, exposure[0], rtol=0.0, atol=1e-12)
    ):
        raise ValueError(f"{subject}: validation exposure must be finite, positive and constant across rules")
    numeric = {}
    for column in ("calibration_weight", "threshold", "smooth_windows", "min_alarm_windows", "event_recall", "timely_event_recall", "false_alarms_per_hour"):
        numeric[column] = pd.to_numeric(grid[column], errors="coerce")
        if not np.isfinite(numeric[column].to_numpy(dtype=float)).all():
            raise ValueError(f"{subject}: non-finite validation grid column {column}")
    far = numeric["false_alarms_per_hour"]
    eligible_count = int((far <= float(budget)).sum())
    if selected is None and eligible_count:
        raise ValueError(f"{subject}: selector returned no rule although {eligible_count} rules meet the budget")
    if selected is not None and not eligible_count:
        raise ValueError(f"{subject}: selector returned a rule although no grid row meets the budget")
    if selected is not None:
        selected_far = float(selected["false_alarms_per_hour"])
        if not np.isfinite(selected_far) or selected_far > float(budget):
            raise ValueError(f"{subject}: selected rule exceeds the validation budget")
        matches = (
            np.isclose(numeric["threshold"], float(selected["threshold"]))
            & (numeric["smooth_windows"] == int(selected["smooth_windows"]))
            & (numeric["min_alarm_windows"] == int(selected["min_alarm_windows"]))
            & np.isclose(numeric["calibration_weight"], float(selected["calibration_weight"]))
        )
        if int(matches.sum()) != 1:
            raise ValueError(f"{subject}: selected validation rule does not resolve uniquely in this grid")

    # The extra metric keys are used only to make ties in the descriptive
    # lowest-FAR row deterministic; they do not change the formal selector.
    descriptive = grid.assign(
        _far=far,
        _recall=numeric["event_recall"],
        _timely=numeric["timely_event_recall"],
        _weight=numeric["calibration_weight"],
        _threshold=numeric["threshold"],
    ).sort_values(
        ["_far", "_recall", "_timely", "_weight", "_threshold", "smooth_windows", "min_alarm_windows"],
        ascending=[True, False, False, True, True, True, True],
        kind="mergesort",
    )
    lowest = descriptive.iloc[0]
    row: dict[str, object] = {
        "test_subject": subject,
        "scope": SCOPE,
        "budget_per_hour": float(budget),
        "status": STATUS_RULE_SELECTED if selected is not None else STATUS_NO_ELIGIBLE_RULE,
        "validation_event_count": int(validation_event_count),
        "validation_effective_monitoring_hours": float(exposure[0]),
        "validation_rule_count": int(len(grid)),
        "validation_eligible_rule_count": eligible_count,
        "lowest_far_rule_calibration_weight": float(lowest["calibration_weight"]),
        "lowest_far_rule_threshold": float(lowest["threshold"]),
        "lowest_far_rule_smooth_windows": int(lowest["smooth_windows"]),
        "lowest_far_rule_min_alarm_windows": int(lowest["min_alarm_windows"]),
        "lowest_far_rule_event_recall": float(lowest["event_recall"]),
        "lowest_far_rule_timely_event_recall": float(lowest["timely_event_recall"]),
        "lowest_far_rule_false_alarms_per_hour": float(lowest["false_alarms_per_hour"]),
        "selected_calibration_weight": None,
        "selected_threshold": None,
        "selected_smooth_windows": None,
        "selected_min_alarm_windows": None,
        "selected_validation_event_recall": None,
        "selected_validation_timely_event_recall": None,
        "selected_validation_false_alarms_per_hour": None,
    }
    if selected is not None:
        row.update(
            {
                "selected_calibration_weight": float(selected["calibration_weight"]),
                "selected_threshold": float(selected["threshold"]),
                "selected_smooth_windows": int(selected["smooth_windows"]),
                "selected_min_alarm_windows": int(selected["min_alarm_windows"]),
                "selected_validation_event_recall": float(selected["event_recall"]),
                "selected_validation_timely_event_recall": float(selected["timely_event_recall"]),
                "selected_validation_false_alarms_per_hour": float(selected["false_alarms_per_hour"]),
            }
        )
    return row


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--subjects", nargs="+", default=None)
    p.add_argument("--weights", default="1,3,10,30")
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--channels", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--device", default="auto")
    p.add_argument("--resume", action="store_true", help="Reuse verified score files; train missing weight scores")
    return p.parse_args(argv)


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    def fallback(value):
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(f"Not JSON serializable: {type(value)}")

    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=fallback), encoding="utf-8")
    os.replace(tmp, path)


def load_all_candidates(
    manifest: pd.DataFrame, *, expected_candidates: int = 71300,
) -> dict[str, np.ndarray]:
    """Raw full-grid sequences for mm-ADL-Home, no label filtering."""
    feature_parts, mask_parts = [], []
    recording_parts, time_parts = [], []
    for rec in manifest.loc[manifest["dataset"] == "mm-ADL-Home"].itertuples(index=False):
        path = Path(manifest.attrs["sequence_root"]) / "mm-ADL-Home" / f"{rec.recording_id}.npz"
        with np.load(path) as data:
            ts = np.asarray(data["timestamp"], dtype=np.float64)
            raw = np.asarray(data["features"], dtype=np.float32)
            obs = np.asarray(data["observed_mask"], dtype=np.bool_)
        if ts.ndim != 1 or raw.shape != (len(ts), RAW_FEATURE_CHANNELS) or obs.shape != ts.shape:
            raise ValueError(
                f"{rec.recording_id}: expected frame-level raw features (frames, {RAW_FEATURE_CHANNELS}), "
                f"observed_mask (frames,), timestamp (frames,); got features={raw.shape}, "
                f"observed_mask={obs.shape}, timestamp={ts.shape}"
            )
        starts = np.arange(0, len(ts) - WINDOW_FRAMES + 1, STRIDE_FRAMES, dtype=np.int64)
        ends = starts + WINDOW_FRAMES - 1
        indices = starts[:, None] + np.arange(WINDOW_FRAMES, dtype=np.int64)[None, :]
        feature_parts.append(raw[indices].transpose(0, 2, 1))
        mask_parts.append(obs[indices][:, None, :].astype(np.float32))
        recording_parts.append(np.full(len(starts), str(rec.recording_id), dtype=object))
        time_parts.append(ts[ends])
    result = {
        "features": np.concatenate(feature_parts, axis=0).astype(np.float32, copy=False),
        "masks": np.concatenate(mask_parts, axis=0),
        "recording_id": np.concatenate(recording_parts),
        "window_end_time": np.concatenate(time_parts).astype(np.float64),
    }
    if len(result["features"]) != expected_candidates:
        raise ValueError(
            f"TCN v5 expected {expected_candidates} Home candidate windows; "
            f"the manifest produced {len(result['features'])}"
        )
    # Raw geometry has 30 channels.  v4.standardize_features appends the
    # observed-mask channel immediately before the first Conv1d, making 31.
    if result["features"].shape[1:] != (RAW_FEATURE_CHANNELS, WINDOW_FRAMES) or result["masks"].shape[1:] != (1, WINDOW_FRAMES):
        raise ValueError("Unexpected raw full-grid TCN input shape before mask-channel append")
    return result


def retained_training_arrays(
    loaded: dict[str, object],
) -> tuple[np.ndarray, np.ndarray]:
    """Normalize the NumPy arrays returned by the frozen v4 window loader."""
    recording_id = np.asarray(loaded["recording_id"], dtype=str).reshape(-1)
    target = np.asarray(loaded["target"], dtype=np.float32).reshape(-1)
    if len(recording_id) != len(target):
        raise ValueError("Retained TCN recording_id/target length mismatch")
    return recording_id, target


def calibration_split(
    subject: str,
    subjects: list[str],
    manifest: pd.DataFrame,
    home_events: pd.DataFrame,
    min_events: int = 10,
) -> tuple[list[str], list[str], list[str]]:
    calibration_ids: list[str] = []
    validation_ids: list[str] = []
    for donor in (s for s in subjects if s != subject):
        donor_ids = manifest.loc[(manifest["dataset"] == "mm-ADL-Home") & (manifest["subject_id"].astype(str) == donor), "recording_id"].astype(str).tolist()
        calibration_id = next((rid for rid in donor_ids if len(home_events.loc[home_events["recording_id"].astype(str) == rid]) >= min_events), None)
        if calibration_id is None:
            raise ValueError(f"{subject}: donor {donor} has no calibration recording")
        calibration_ids.append(calibration_id)
        validation_ids.extend(rid for rid in donor_ids if rid != calibration_id)
    test_ids = manifest.loc[(manifest["dataset"] == "mm-ADL-Home") & (manifest["subject_id"].astype(str) == subject), "recording_id"].astype(str).tolist()
    return calibration_ids, validation_ids, test_ids


def validate_prediction_frame(frame: pd.DataFrame, expected: pd.DataFrame, n_channels: int = 0) -> None:
    """Fail closed rather than resume from incomplete/reordered/stale scores."""
    if list(frame.columns) != ["recording_id", "window_end_time", "score"]:
        raise ValueError("Prediction header must be recording_id,window_end_time,score")
    if len(frame) != len(expected):
        raise ValueError(f"Prediction row count {len(frame)} != expected full grid {len(expected)}")
    if not np.array_equal(frame["recording_id"].astype(str).to_numpy(), expected["recording_id"].astype(str).to_numpy()):
        raise ValueError("Prediction recording_id/order does not match full candidate grid")
    candidate_times = expected["window_end_time"].astype(float).to_numpy()
    saved_times = pd.to_numeric(frame["window_end_time"], errors="coerce").to_numpy(dtype=float)
    if not np.array_equal(saved_times, candidate_times):
        raise ValueError("Prediction window_end_time does not match full candidate grid")
    scores = pd.to_numeric(frame["score"], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(scores)) or not np.all((scores >= 0.0) & (scores <= 1.0)):
        raise ValueError("Prediction score must be finite probability in [0,1]")


def read_verified_predictions(path: Path, expected: pd.DataFrame) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    validate_prediction_frame(frame, expected)
    return frame


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    # Heavy imports live here so design helpers stay importable in synthetic QA.
    import torch
    import run_v3_classifier_benchmark_1s as benchmark
    import run_v4_tcn_nested_1s as v4
    from run_mmadl_hgb_geometry_nested import GRID_THRESHOLDS

    output = args.output.resolve()
    if output == STAGE2.resolve() or STAGE2.resolve() in output.parents:
        raise ValueError("Refusing to write inside the frozen stage-2 output")
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f"Non-empty output; preserve it or use --resume: {output}")
    output.mkdir(parents=True, exist_ok=True)
    weights = tuple(float(x) for x in args.weights.split(",") if x.strip())
    if tuple(weights) != WEIGHTS:
        raise ValueError("This formal comparison fixes the four stage-2 calibration weights 1,3,10,30")
    frozen_training = {
        "epochs": 12, "batch_size": 512, "channels": 32, "dropout": 0.2,
        "learning_rate": 1e-3, "weight_decay": 1e-4, "seed": 42,
    }
    changed = [key for key, value in frozen_training.items() if getattr(args, key) != value]
    if changed:
        raise ValueError(
            "This formal TCN comparison fixes the v4 training recipe; "
            f"changed options: {', '.join(changed)}"
        )
    device = v4.choose_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    manifest = pd.read_csv(v4.MANIFEST, encoding="utf-8-sig")
    manifest.attrs["sequence_root"] = str(v4.SEQUENCE_ROOT)
    event_frame = pd.read_csv(benchmark.EVENT_SUMMARY, encoding="utf-8-sig")
    home_events = event_frame.loc[event_frame["dataset"] == "mm-ADL-Home"].copy()
    subjects = sorted(manifest.loc[manifest["dataset"] == "mm-ADL-Home", "subject_id"].astype(str).unique())
    if args.subjects:
        unknown = set(args.subjects) - set(subjects)
        if unknown:
            raise ValueError(f"Unknown subjects: {sorted(unknown)}")
    # Fit 31-dim observed-only standardization on source training rows only.
    source = v4.load_sequence_windows("mm-ADL", event_frame)
    mean, std = v4.fit_feature_standardizer(source["features"], source["masks"])
    source_x = torch.from_numpy(v4.standardize_features(source["features"], source["masks"], mean, std)).to(device)
    source_y = torch.from_numpy(source["target"]).to(device)
    del source
    # Retained Home training rows for calibration: reuse the frozen v4 loader.
    target_train = v4.load_sequence_windows("mm-ADL-Home", event_frame)
    cal_x_all = v4.standardize_features(target_train["features"], target_train["masks"], mean, std)
    # Both fields are already NumPy arrays, not pandas Series.  In particular
    # an ndarray has no .to_numpy(); normalise with np.asarray without
    # changing row order or the retained labels.
    retained_recording_id, retained_target = retained_training_arrays(target_train)
    del target_train
    # Full-grid Home inputs and their standardised copy for scoring all scopes.
    home_raw = load_all_candidates(manifest)
    recording_id = home_raw["recording_id"]
    window_end = home_raw["window_end_time"]
    home_x_np = v4.standardize_features(home_raw["features"], home_raw["masks"], mean, std)
    del home_raw
    home_t = torch.from_numpy(home_x_np)
    manifest_home = manifest.loc[manifest["dataset"] == "mm-ADL-Home"]
    evidence_all = tier.load_window_evidence(v4.SEQUENCE_ROOT, "mm-ADL-Home", manifest_home["recording_id"].astype(str).unique(), events=home_events)
    metadata = {"config_version": "v5.stage3.tcn.1", "role": "clean-input temporal comparison only; no missing-frame arm", "architecture": "v4 TCNClassifier CausalConv1d dilations 1,2,4,8", "weights": list(weights), "epochs": args.epochs, "batch_size": args.batch_size, "learning_rate": args.learning_rate, "weight_decay": args.weight_decay, "channels": args.channels, "dropout": args.dropout, "seed": args.seed, "scope": SCOPE, "budget_per_hour": BUDGET, "smooth_windows": list(SMOOTH), "min_alarm_windows": list(PERSIST), "train_post_event_seconds": 1.0, "all_candidate_rows": int(len(recording_id)), "user_run_required": True}
    metadata_path = output / "metadata.json"
    if args.resume and metadata_path.is_file():
        prior = json.loads(metadata_path.read_text(encoding="utf-8"))
        for key in (
            "config_version", "weights", "epochs", "batch_size", "learning_rate",
            "weight_decay", "channels", "dropout", "seed", "scope",
            "budget_per_hour", "smooth_windows", "min_alarm_windows",
            "train_post_event_seconds", "all_candidate_rows",
        ):
            if prior.get(key) != metadata[key]:
                raise ValueError(
                    f"Refusing to resume TCN scores under a changed setting: {key}"
                )
    elif args.resume and any(output.iterdir()):
        raise FileNotFoundError(
            "Refusing to resume TCN scores without matching metadata.json"
        )
    else:
        write_json(metadata_path, metadata)
    rule_rows, summary_rows, status_rows, valgrid_rows = [], [], [], []
    test_event_parts, test_alarm_parts, audit_parts = [], [], []
    for subject in subjects:
        if args.subjects and subject not in args.subjects:
            continue
        calibration_ids, validation_ids, test_ids = calibration_split(subject, subjects, manifest, home_events, int(benchmark.SHOTS_PER_DONOR))
        cal_mask = np.isin(retained_recording_id, calibration_ids)
        if not cal_mask.any():
            raise ValueError(f"{subject}: no retained calibration rows")
        cal_x = torch.from_numpy(cal_x_all[cal_mask]).to(device)
        cal_y = torch.from_numpy(retained_target[cal_mask]).to(device)
        val_mask = np.isin(recording_id, validation_ids)
        test_mask = np.isin(recording_id, test_ids)
        if not (val_mask.any() and test_mask.any()):
            raise ValueError(f"{subject}: empty validation/test grid")
        val_idx = torch.from_numpy(np.flatnonzero(val_mask))
        test_idx = torch.from_numpy(np.flatnonzero(test_mask))
        val_pred_path = lambda w: output / "predictions" / subject / f"weight_{w:g}_validation.csv"
        test_pred_path = lambda w: output / "predictions" / subject / f"weight_{w:g}_test.csv"
        expected_val = pd.DataFrame({"recording_id": recording_id[val_mask], "window_end_time": window_end[val_mask]})
        expected_test = pd.DataFrame({"recording_id": recording_id[test_mask], "window_end_time": window_end[test_mask]})
        for weight in weights:
            p_val, p_test = val_pred_path(weight), test_pred_path(weight)
            if args.resume and p_val.is_file() and p_test.is_file():
                read_verified_predictions(p_val, expected_val)
                read_verified_predictions(p_test, expected_test)
                print(f"[resume verified] tcn {subject} weight={weight:g} val={len(val_idx)} test={len(test_idx)}", flush=True)
                continue
            if args.resume and (p_val.exists() or p_test.exists()):
                raise FileExistsError(f"Incomplete prediction pair at {subject} weight={weight:g}; move both aside before retrying (nothing deleted)")
            train_x = torch.cat([source_x, cal_x], dim=0)
            train_y = torch.cat([source_y, cal_y], dim=0)
            train_w = torch.ones_like(train_y)
            train_w[-len(cal_y):] = weight
            model, train_seconds, parameter_count, temperature, bias = v4.train_model(train_x, train_y, train_w, args, device, f"tcn/{subject}/weight={weight:g}")
            # Transfer indexed batches explicitly to the model device.
            def score_indices(indices):
                values = []
                for start in range(0, len(indices), args.batch_size):
                    batch = home_t[indices[start:start+args.batch_size]].to(device)
                    values.append(v4.predict_logits(model, batch, args.batch_size))
                return v4.calibrated_probabilities(np.concatenate(values), temperature, bias)
            val_scores, test_scores = score_indices(val_idx), score_indices(test_idx)
            for path, expected, scores in ((p_val, expected_val, val_scores), (p_test, expected_test, test_scores)):
                frame = pd.DataFrame({"recording_id": expected["recording_id"].astype(str), "window_end_time": expected["window_end_time"].astype(float), "score": scores.astype(float)})
                validate_prediction_frame(frame, expected)
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".csv.tmp")
                frame.to_csv(tmp, index=False)
                os.replace(tmp, path)
            write_json(output / "calibrators" / f"{subject}_weight_{weight:g}.json", {"test_subject": subject, "weight": weight, "temperature": temperature, "bias": bias, "train_seconds": train_seconds, "parameter_count": parameter_count})
            print(f"[scored tcn] {subject} weight={weight:g} val={len(val_idx)} test={len(test_idx)}", flush=True)
            del train_x, train_y, train_w, model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        del cal_x, cal_y
        # Re-select on donor validation under the SAME v5 rules as tabular.
        validation_events = home_events.loc[home_events["recording_id"].astype(str).isin(validation_ids)]
        test_events = home_events.loc[home_events["recording_id"].astype(str).isin(test_ids)]
        val_lookup = {str(rid): g.sort_values("start_time_s") for rid, g in validation_events.groupby("recording_id", sort=True)}
        test_lookup = {str(rid): g.sort_values("start_time_s") for rid, g in test_events.groupby("recording_id", sort=True)}
        val_evidence = {rid: evidence_all[rid] for rid in sorted(set(validation_ids))}
        test_evidence = {rid: evidence_all[rid] for rid in sorted(set(test_ids))}
        grids = []
        for weight in weights:
            preds = read_verified_predictions(val_pred_path(weight), expected_val)
            grid = tier.evaluate_grid_scoped_v5(preds, val_lookup, val_evidence, scope=SCOPE, thresholds=GRID_THRESHOLDS, smooth_windows=SMOOTH, min_alarm_windows=PERSIST)
            grid["calibration_weight"] = weight
            grids.append(grid)
        combined = pd.concat(grids, ignore_index=True)
        combined.insert(0, "test_subject", subject)
        valgrid_rows.append(combined)
        selected = benchmark.select_rule(combined, BUDGET, "point", int(len(validation_events)))
        status = summarize_validation_subject(
            subject, combined, selected, budget=BUDGET,
            validation_event_count=len(validation_events),
        )
        status_rows.append(status)
        if selected is None:
            # A genuine no-feasible-rule result is data, not a reason to abort
            # the remaining donors or to widen the prespecified budget.  Keep
            # the held-out test unscored under any replacement rule; a later
            # decision must be explicit, recorded, and outside this selection.
            print(
                f"[validation: no eligible rule] tcn {subject}: "
                f"{status['validation_eligible_rule_count']}/{status['validation_rule_count']} rules "
                f"meet {BUDGET:g}/hour; lowest FAR={status['lowest_far_rule_false_alarms_per_hour']:.6f}/hour. "
                "Continue with remaining subjects; held-out test is not evaluated under a replacement rule.",
                flush=True,
            )
            continue
        weight = float(selected["calibration_weight"])
        rule = {"model": "tcn", "test_subject": subject, "budget": BUDGET, "selection_policy": "point", "calibration_weight": weight}
        for key in ("threshold", "smooth_windows", "min_alarm_windows", "event_recall", "timely_event_recall", "false_alarms_per_hour"):
            rule["validation_" + key if key in ("event_recall", "timely_event_recall", "false_alarms_per_hour") else key] = selected[key]
        rule["selected_from_scope"] = SCOPE
        rule_rows.append(rule)
        test_preds = read_verified_predictions(test_pred_path(weight), expected_test)
        result = tier.evaluate_scope_v5(test_preds, test_lookup, test_evidence, scope=SCOPE, threshold=float(selected["threshold"]), smooth_windows=int(selected["smooth_windows"]), min_alarm_windows=int(selected["min_alarm_windows"]))
        row = dict(rule)
        row.update(result["summary"])
        summary_rows.append(row)
        for name, frame, parts in (("events", result["events"], test_event_parts), ("alarms", result["episodes"], test_alarm_parts), ("recording", result["recording_audit"], audit_parts)):
            copy = frame.copy()
            for key in ("model", "test_subject", "calibration_weight", "threshold", "smooth_windows", "min_alarm_windows", "scope"):
                copy[key] = row[key] if key in row else SCOPE
            copy["model"] = "tcn"
            copy["test_subject"] = subject
            parts.append(copy)
    for name, parts in (
        ("validation_selection_grid", valgrid_rows),
        ("validation_subject_status", status_rows),
        ("test_summary", summary_rows),
        ("test_events", test_event_parts),
        ("test_alarms", test_alarm_parts),
        ("test_recording_audit", audit_parts),
    ):
        if parts:
            # Concatenate every processed subject.  Validation artifacts cover
            # feasible and infeasible subjects; test artifacts only cover
            # subjects for which the frozen validation budget yielded a rule.
            frame = pd.concat(parts, ignore_index=True) if isinstance(parts[0], pd.DataFrame) else pd.DataFrame(parts)
            path = output / "evaluation" / f"{name}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            frame.to_csv(path, index=False, encoding="utf-8-sig")
    write_json(output / "evaluation" / "rules_selected.json", rule_rows)
    evaluated = [str(row["test_subject"]) for row in status_rows if row["status"] == STATUS_RULE_SELECTED]
    unevaluated = [str(row["test_subject"]) for row in status_rows if row["status"] == STATUS_NO_ELIGIBLE_RULE]
    print(
        f"Validation complete for {len(status_rows)} subject(s): "
        f"eligible={evaluated}; no_eligible_rule={unevaluated}. "
        f"Review {output / 'evaluation' / 'validation_subject_status.csv'} and "
        f"{output / 'evaluation' / 'validation_selection_grid.csv'} together before deciding any further handling.",
        flush=True,
    )
    print(f"Done TCN v5 clean-input run: {output}", flush=True)


if __name__ == "__main__":
    main()
