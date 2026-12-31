"""Stage-3 tabular missing-frame experiment runner (for the user to execute).

For each model / held-out subject it reads the already-frozen validation-selected
calibration weight and alarm rule, fits that model ONCE, and scores the clean
and missing-frame versions of the same test windows.  It never re-selects a
weight/rule, never edits labels or the source NPZ, and never evaluates test
performance.  HGB has 61 unique conditions; RF and XGB each have 13 (the 12
fixed-count-20 conditions are shared canonical IDs with HGB).

No work runs at import.  Output is a new archive; use --resume to skip already
verified conditions.  See v5_stage3_运行说明.md for the user-run commands.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import stage3_missing_frame_design_v5 as design

ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1"
STAGE2_EVAL = EXPERIMENT_ROOT / "v5_three_tier_evaluation_1s_backward" / "evaluation_from_complete_score_archive_label1s"
RULES = STAGE2_EVAL / "formal_main" / "rules_frozen_from_validation.csv"
STAGE2_SCORES = EXPERIMENT_ROOT / "v5_three_tier_evaluation_1s_backward" / "score_archive_fit_v5" / "predictions"
DEFAULT_OUTPUT = EXPERIMENT_ROOT / "v5_stage3_missing_frames_backward" / "tabular_fit_v5"
MODELS = ("hgb", "rf", "xgb")
SEED = design.FROZEN_SEED
CFG_VERSION = "v5.stage3.tabular.1"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--subjects", nargs="+", default=None, help="Held-out subjects (default: all in frozen rules)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--resume", action="store_true", help="Verify and reuse complete score files in this same archive")
    return parser.parse_args(argv)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    os.replace(tmp, path)


def load_frozen_weights(path: Path = RULES, subjects: list[str] | None = None) -> dict[tuple[str, str], float]:
    rules = pd.read_csv(path, encoding="utf-8-sig")
    required = {"model", "test_subject", "calibration_weight", "threshold", "smooth_windows", "min_alarm_windows"}
    missing = required - set(rules.columns)
    if missing:
        raise ValueError(f"Frozen-rule file is missing columns: {sorted(missing)}")
    selected = rules.loc[rules["model"].isin(MODELS)].copy()
    result: dict[tuple[str, str], float] = {}
    for row in selected.itertuples(index=False):
        key = (str(row.model), str(row.test_subject))
        if key in result:
            raise ValueError(f"Duplicate frozen rule for {key}")
        result[key] = float(row.calibration_weight)
    expected = {(m, s) for m in MODELS for s in rules["test_subject"].astype(str).unique()}
    if set(result) != expected:
        raise ValueError("Frozen rule table does not cover every stage-3 model/subject pair")
    if subjects is not None:
        unknown = set(subjects) - {s for _, s in result}
        if unknown:
            raise ValueError(f"Unknown subjects: {sorted(unknown)}")
        result = {key: value for key, value in result.items() if key[1] in set(subjects)}
    return result


def fit_frozen_model(model_name: str, features: np.ndarray, target: np.ndarray, weights: np.ndarray, *, seed: int = SEED):
    """The exact estimators and fitting settings of stage-2 frozen rules.

    Returns estimator plus the data transform expected at prediction time (LR
    only) and a serialisable specification.  This runner is for rf/hgb/xgb.
    """
    if model_name == "lr":
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler()
        scaled = scaler.fit_transform(features, sample_weight=weights)
        estimator = LogisticRegression(C=1.0, penalty="l2", solver="lbfgs", max_iter=3000, class_weight="balanced", random_state=seed)
        estimator.fit(scaled, target, sample_weight=weights)
        def predict(X: np.ndarray) -> np.ndarray:
            return np.asarray(estimator.predict_proba(scaler.transform(X))[:, 1], dtype=float)
        return predict, {"family": "logistic regression", "C": 1.0, "penalty": "l2", "solver": "lbfgs", "class_weight": "balanced"}
    if model_name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        estimator = RandomForestClassifier(n_estimators=200, max_features="sqrt", min_samples_leaf=3, max_depth=24, class_weight="balanced_subsample", n_jobs=-1, random_state=seed)
        estimator.fit(features, target, sample_weight=weights)
        def predict(X: np.ndarray) -> np.ndarray:
            return np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
        return predict, {"family": "random forest", "n_estimators": 200, "max_features": "sqrt", "min_samples_leaf": 3, "max_depth": 24, "class_weight": "balanced_subsample", "n_jobs": -1}
    if model_name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        estimator = HistGradientBoostingClassifier(learning_rate=0.06, max_iter=250, max_leaf_nodes=31, l2_regularization=1.0, class_weight="balanced", early_stopping=False, random_state=seed)
        estimator.fit(features, target, sample_weight=weights)
        def predict(X: np.ndarray) -> np.ndarray:
            return np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
        return predict, {"family": "histogram gradient boosting", "learning_rate": 0.06, "max_iter": 250, "max_leaf_nodes": 31, "l2_regularization": 1.0, "class_weight": "balanced", "early_stopping": False}
    if model_name == "xgb":
        from xgboost import XGBClassifier
        positives = float(np.sum(target == 1))
        negatives = float(np.sum(target == 0))
        if positives <= 0 or negatives <= 0:
            raise ValueError("Both classes are required to fit XGBoost")
        estimator = XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=3, subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=1.0, objective="binary:logistic", eval_metric="logloss", tree_method="hist", scale_pos_weight=negatives / positives, n_jobs=-1, random_state=seed)
        estimator.fit(features, target, sample_weight=weights, verbose=False)
        def predict(X: np.ndarray) -> np.ndarray:
            return np.asarray(estimator.predict_proba(X)[:, 1], dtype=float)
        return predict, {"family": "extreme gradient boosting", "n_estimators": 300, "learning_rate": 0.05, "max_depth": 6, "min_child_weight": 3, "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 1.0, "tree_method": "hist", "scale_pos_weight": "negative/positive", "n_jobs": -1}
    raise ValueError(f"Unsupported model: {model_name}")


def score_frame(recording_ids: np.ndarray, end_times: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    if not (len(recording_ids) == len(end_times) == len(scores)):
        raise ValueError("Score arrays have inconsistent lengths")
    frame = pd.DataFrame({"recording_id": np.asarray(recording_ids, dtype=str), "window_end_time": np.asarray(end_times, dtype=np.float64), "score": np.asarray(scores, dtype=np.float64)})
    if not np.all(np.isfinite(frame["score"].to_numpy(float))):
        raise ValueError("Non-finite model scores")
    return frame


def verify_score_file(path: Path, expected: pd.DataFrame) -> bool:
    if not path.is_file():
        return False
    try:
        saved = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    except Exception:
        return False
    if list(saved.columns) != ["recording_id", "window_end_time", "score"] or len(saved) != len(expected):
        return False
    if not np.array_equal(saved["recording_id"].astype(str).to_numpy(), expected["recording_id"].astype(str).to_numpy()):
        return False
    if not np.allclose(saved["window_end_time"].to_numpy(float), expected["window_end_time"].to_numpy(float), rtol=0.0, atol=1e-7):
        return False
    score = saved["score"].to_numpy(float)
    return bool(np.all(np.isfinite(score)) and np.all((score >= 0.0) & (score <= 1.0)))


def check_clean_matches_stage2(clean: pd.DataFrame, archive_path: Path) -> float:
    """Reject a new clean fit that is not numerically the frozen stage-2 fit."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Frozen stage-2 score file missing: {archive_path}")
    old = pd.read_csv(archive_path, encoding="utf-8-sig", float_precision="round_trip")
    old = old.sort_values(["recording_id", "window_end_time"], kind="mergesort").reset_index(drop=True)
    new = clean.sort_values(["recording_id", "window_end_time"], kind="mergesort").reset_index(drop=True)
    if len(old) != len(new) or not np.array_equal(old["recording_id"].astype(str).to_numpy(), new["recording_id"].astype(str).to_numpy()):
        raise ValueError("Clean refit does not cover the frozen stage-2 test rows")
    if not np.allclose(old["window_end_time"].to_numpy(float), new["window_end_time"].to_numpy(float), rtol=0.0, atol=1e-7):
        raise ValueError("Clean refit timestamps differ from stage-2 archive")
    diff = np.abs(old["score"].to_numpy(float) - new["score"].to_numpy(float))
    maximum = float(np.max(diff)) if len(diff) else float("nan")
    if not np.allclose(old["score"].to_numpy(float), new["score"].to_numpy(float), rtol=1e-7, atol=1e-9):
        raise ValueError(f"Clean scores do not reproduce the frozen stage-2 weight refit (max abs diff={maximum:.3g}); do not use this archive")
    return maximum


def prepare_training(event_frame: pd.DataFrame, splits: pd.DataFrame, subject: str):
    """Reconstruct exactly the stage-2 LOSO training rows and weights."""
    import run_v3_classifier_benchmark_1s as benchmark
    target = benchmark.load_delayed_dataset("mm-ADL-Home", event_frame, post_event_seconds=benchmark.POST_EVENT_SECONDS)
    source = benchmark.load_delayed_dataset("mm-ADL", event_frame, post_event_seconds=benchmark.POST_EVENT_SECONDS)
    subjects = sorted(target["manifest"]["subject_id"].astype(str).unique())
    home_events = event_frame.loc[event_frame["dataset"] == "mm-ADL-Home"]
    if subject not in subjects:
        raise ValueError(f"Not a held-out Home subject: {subject}")
    calibration_ids: list[str] = []
    for donor in (s for s in subjects if s != subject):
        ids = target["manifest"].loc[target["manifest"]["subject_id"] == donor, "recording_id"].tolist()
        match = [r for r in ids if len(home_events.loc[home_events["recording_id"] == r]) >= benchmark.SHOTS_PER_DONOR]
        if not match:
            raise ValueError(f"No calibration recording for donor {donor}")
        calibration_ids.append(match[0])
    # load_delayed_dataset returns recording_id as a NumPy array, not a pandas
    # Series, so use NumPy's membership test here.  This is the same mask used
    # by stage 2 (np.isin on the retained Home rows) and preserves their order.
    target_recording_id = np.asarray(target["recording_id"]).astype(str)
    cal_mask = np.isin(target_recording_id, np.asarray(calibration_ids, dtype=str))
    calibration_n = int(cal_mask.sum())
    if calibration_n == 0:
        raise ValueError("No calibration windows")
    train_features = np.concatenate([np.asarray(source["features"]), np.asarray(target["features"])[cal_mask]], axis=0)
    train_target = np.concatenate([np.asarray(source["target"]), np.asarray(target["target"])[cal_mask]], axis=0)
    if train_features.shape[1] != benchmark.EXPECTED_FEATURES:
        raise ValueError("Unexpected training feature width")
    test_ids = splits.loc[(splits["heldout_group"].astype(str) == subject) & (splits["assigned_split"] == "test"), "recording_id"].astype(str).tolist()
    if not test_ids:
        raise ValueError(f"No held-out test recordings for {subject}")
    return train_features, train_target, calibration_n, test_ids


def load_subject_recordings(test_ids: list[str]):
    """Read each test recording once; deletions only alter the in-memory mask."""
    import run_mmadl_rf_geometry_delayed as delayed
    import mmadl_evaluation_protocol_v5 as protocol_v5
    payloads = []
    for rid in test_ids:
        path = delayed.SEQUENCE_ROOT / "mm-ADL-Home" / f"{rid}.npz"
        with np.load(path) as data:
            ts = np.asarray(data["timestamp"], dtype=np.float64)
            features = np.asarray(data["features"], dtype=np.float32)
            observed = np.asarray(data["observed_mask"], dtype=bool)
            frame_valid = np.asarray(data["frame_valid"], dtype=bool).reshape(-1)
        if observed.ndim != 1 or observed.shape != ts.shape:
            raise ValueError(f"{rid}: expected 1-D observed_mask matching timestamps")
        starts = np.arange(0, len(ts) - protocol_v5.WINDOW_FRAMES + 1, protocol_v5.STRIDE_FRAMES, dtype=np.int64)
        ends = starts + protocol_v5.WINDOW_FRAMES - 1
        payloads.append({"recording_id": str(rid), "timestamps": ts, "features": features, "observed": observed, "starts": starts, "ends": ends})
    return payloads


def run_subject_model(model: str, subject: str, weight: float, train_features: np.ndarray, train_target: np.ndarray, calibration_n: int, payloads: list[dict[str, Any]], events: pd.DataFrame, output: Path, resume: bool) -> dict[str, Any]:
    """Fit once, then score every isolated condition and write auditable files."""
    import run_mmadl_rf_geometry_delayed as delayed
    out = output / "scores" / model / subject
    audit_dir = output / "deletions" / model
    out.mkdir(parents=True, exist_ok=True)
    audit_dir.mkdir(parents=True, exist_ok=True)
    conditions = design.conditions_for_model(model)
    records = [dict(condition_id=c.condition_id, kind=c.kind, position_offset_s=c.position_offset_s, phase_offset_s=c.phase_offset_s, target_offset_s=c.target_offset_s, requested_observed_frames=c.requested_observed_frames, fixed_duration_s=c.fixed_duration_s) for c in conditions]
    weight_vector = np.ones(len(train_target), dtype=np.float32)
    weight_vector[-calibration_n:] = weight
    started = time.perf_counter()
    predict, spec = fit_frozen_model(model, train_features, train_target, weight_vector)
    fit_seconds = float(time.perf_counter() - started)
    archive_template = STAGE2_SCORES / model / subject / f"weight_{weight:g}_test.csv"
    clean_max_abs_diff: float | None = None
    audit_rows: list[dict[str, Any]] = []
    for condition in conditions:
        score_path = out / f"{condition.condition_id}.csv"
        expected_ids = np.concatenate([np.full(len(p["ends"]), p["recording_id"], dtype=object) for p in payloads])
        expected_times = np.concatenate([p["timestamps"][p["ends"]] for p in payloads])
        expected = pd.DataFrame({"recording_id": expected_ids.astype(str), "window_end_time": expected_times})
        # Rebuild the complete audit even for score files reused with --resume.
        # This makes an interrupted run resumable without trusting a partial or
        # missing audit sidecar.  The operation is purely in-memory arithmetic.
        condition_audit: list[dict[str, Any]] = []
        if condition.kind != "clean":
            for payload in payloads:
                rec_events = events.loc[events["recording_id"].astype(str) == payload["recording_id"]].sort_values("start_time_s")
                _, rows = design.apply_condition_to_recording(payload["timestamps"], payload["observed"], rec_events, condition, recording_id=payload["recording_id"])
                condition_audit.extend(rows)
            audit_rows.extend(condition_audit)
        if resume and verify_score_file(score_path, expected):
            print(f"[resume verified] {model} {subject} {condition.condition_id}", flush=True)
            if condition.kind == "clean":
                clean_max_abs_diff = check_clean_matches_stage2(pd.read_csv(score_path, encoding="utf-8-sig", float_precision="round_trip"), archive_template)
            continue
        condition_start = time.perf_counter()
        feature_parts: list[np.ndarray] = []
        for payload in payloads:
            ts, obs = payload["timestamps"], payload["observed"]
            if condition.kind == "clean":
                masked = obs.copy()
            else:
                rec_events = events.loc[events["recording_id"].astype(str) == payload["recording_id"]].sort_values("start_time_s")
                masked, _ = design.apply_condition_to_recording(ts, obs, rec_events, condition, recording_id=payload["recording_id"])
            feature_parts.append(delayed.summarize_windows(payload["features"], masked, payload["starts"], payload["ends"]))
        masked_features = np.concatenate(feature_parts, axis=0)
        if masked_features.shape[1] != train_features.shape[1]:
            raise ValueError("Masked feature width differs from training width")
        scores = predict(masked_features)
        scored = score_frame(expected_ids, expected_times, scores)
        if condition.kind == "clean":
            clean_max_abs_diff = check_clean_matches_stage2(scored, archive_template)
        tmp = score_path.with_suffix(".csv.tmp")
        scored.to_csv(tmp, index=False)
        os.replace(tmp, score_path)
        print(f"[scored] {model} {subject} {condition.condition_id} rows={len(scored)} seconds={time.perf_counter()-condition_start:.1f} clean_max_abs_diff={clean_max_abs_diff}", flush=True)
    if audit_rows:
        af = pd.DataFrame(audit_rows)
        if af.duplicated(["condition_id", "event_key"]).any():
            raise ValueError("Duplicate deletion audit rows for a condition/event")
        expected_audit_rows = (len(conditions) - 1) * int(events["recording_id"].astype(str).isin([p["recording_id"] for p in payloads]).sum())
        if len(af) != expected_audit_rows:
            raise ValueError(f"Deletion audit row count {len(af)} != expected {expected_audit_rows}")
        ap = audit_dir / f"{subject}.csv"
        tmp = ap.with_suffix(".csv.tmp")
        af.to_csv(tmp, index=False)
        os.replace(tmp, ap)
    record = {"model": model, "test_subject": subject, "calibration_weight": weight, "trained_once": True, "fit_seconds_this_invocation": fit_seconds, "clean_max_abs_diff_vs_stage2": clean_max_abs_diff, "condition_count": len(conditions), "spec": spec, "rows_per_condition": int(sum(len(p["ends"]) for p in payloads))}
    write_json(output / "fit_records" / f"{model}_{subject}.json", record)
    return record


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output = args.output.resolve()
    if output == STAGE2_SCORES.resolve() or STAGE2_SCORES.resolve() in output.parents:
        raise ValueError("Refusing to write into the frozen stage-2 score archive")
    if output.exists() and any(output.iterdir()) and not args.resume:
        raise FileExistsError(f"Output is non-empty; preserve it or use --resume in the same archive: {output}")
    output.mkdir(parents=True, exist_ok=True)
    import run_v3_classifier_benchmark_1s as benchmark
    event_frame = pd.read_csv(benchmark.EVENT_SUMMARY, encoding="utf-8-sig")
    splits = pd.read_csv(benchmark.SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[(splits["dataset"] == "mm-ADL-Home") & (splits["split_protocol"] == "LOSO")]
    events = event_frame.loc[event_frame["dataset"] == "mm-ADL-Home"].copy()
    weights = load_frozen_weights(subjects=args.subjects)
    if not args.resume:
        protected_inputs = {"calibration_rules_sha256": sha256(RULES), "event_summary_sha256": sha256(Path(benchmark.EVENT_SUMMARY)), "split_assignments_sha256": sha256(Path(benchmark.SPLIT_ASSIGNMENTS))}
        write_json(output / "metadata.json", {"config_version": CFG_VERSION, "primary_evaluation_scope": design.PRIMARY_SCOPE, "models": args.models, "frozen_weights": {f"{m}|{s}": w for (m, s), w in weights.items() if m in args.models}, "seed": SEED, "fit_once_per_model_subject": True, "human_run_required": True, "test_metrics_computed_here": False, "protected_inputs": protected_inputs, "conditions": [c.__dict__ for c in design.canonical_conditions()]})
    for subject in sorted({s for _, s in weights}):
        train_features, train_target, calibration_n, test_ids = prepare_training(event_frame, splits, subject)
        payloads = load_subject_recordings(test_ids)
        for model in args.models:
            key = (model, subject)
            if key not in weights:
                continue
            print(f"[fit once] {model} {subject} weight={weights[key]:g}", flush=True)
            run_subject_model(model, subject, weights[key], train_features, train_target, calibration_n, payloads, events, output, args.resume)
        del train_features, train_target, payloads
    print(f"Done. Raw scores only; run the stage-3 evaluator separately. Output: {output}", flush=True)


if __name__ == "__main__":
    main()
