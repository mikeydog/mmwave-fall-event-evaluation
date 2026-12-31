"""Single frozen HGB continuous-alarm replication on the independent RD data.

IMPORTANT: run this only in your own WSL/Python environment with h5py, numpy,
pandas and scikit-learn installed.  No real matrix is downloaded, trained or
scored by the assistant.  This program writes only to a fresh --output-dir.

Example after freezing protocol_v1.json and completing annotation audit:
python run_hgb_replication.py \
  --data-root /mnt/e/bathroom_release/data \
  --output-dir /mnt/e/跌倒检测/04_Experiments/bathroom_fall_replication_v1/formal_run_001
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from audit_annotation_manifest import audit, sha256_file
from bathroom_labels import read_action_intervals
from bathroom_protocol import (
    ACTION_FALL,
    BUDGET_NON_EVENT_PER_HOUR,
    DELTA_MAIN,
    DELTA_SHORT,
    DOPPLER_BINS,
    FEATURE_DIM,
    FPS,
    HGB_PARAMS,
    MIN_RUNS,
    POOL_CELLS,
    PROTOCOL_ID,
    RANGE_BINS,
    SMOOTHING_SCORES,
    STEP_S,
    THRESHOLDS,
    AlarmEpisode,
    FallEvent,
    attribute_alarm_episodes,
    associate_episodes_with_events,
    attribution_counts,
    build_score_times,
    decode_alarm_episodes,
    event_is_timely,
    extract_window_features,
    frozen_protocol_dict,
    paired_timing_sensitivity,
    pool_rd_magnitude,
    score_exposure_hours,
    trailing_mean,
)


def _json_dump(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # pandas/numpy scalars otherwise escape the standard JSON encoder.  Keep
    # the output strict (no NaN/Infinity tokens) so downstream parsing is safe.
    path.write_text(
        json.dumps(
            obj,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: x.item() if isinstance(x, np.generic) else str(x),
        ),
        encoding="utf-8",
    )


def _safe_name(record: str) -> str:
    return record.replace("/", "__").replace("\\", "__")


def _fresh_output_dir(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"refusing to overwrite non-empty output directory: {path}")
    path.mkdir(parents=True, exist_ok=True)


def read_rd_pooled(rd_mat: Path, expected_frames: int, chunk_frames: int = 256) -> np.ndarray:
    """Read abs(RD) in chunks, transpose to [frame,range,Doppler], pool log amplitude."""
    try:
        import h5py
    except Exception as e:  # pragma: no cover - depends on user's environment
        raise ImportError("h5py is required to read RD.mat (HDF5/MATLAB v7.3); activate your (fall) environment") from e
    with h5py.File(rd_mat, "r") as h:
        if "RD" not in h:
            raise ValueError(f"{rd_mat}: missing dataset RD")
        ds = h["RD"]
        shape = tuple(int(x) for x in ds.shape)
        if len(shape) != 3 or shape[0] != int(expected_frames) or sorted(shape[1:]) != sorted([DOPPLER_BINS, RANGE_BINS]):
            raise ValueError(
                f"{rd_mat}: unexpected RD shape {shape}; expected first dim {expected_frames} and remaining dims "
                f"{DOPPLER_BINS} Doppler/{RANGE_BINS} range"
            )
        names = tuple(ds.dtype.names or ())
        if not {"real", "imag"}.issubset(set(names)):
            raise ValueError(f"{rd_mat}: RD is not a compound real/imag array; dtype fields={names}")
        chunks: list[np.ndarray] = []
        for start in range(0, shape[0], chunk_frames):
            stop = min(start + chunk_frames, shape[0])
            raw = ds[start:stop]
            re = np.asarray(raw["real"], dtype=np.float32)
            im = np.asarray(raw["imag"], dtype=np.float32)
            mag = np.sqrt(re * re + im * im, dtype=np.float32)
            # MATLAB source is [range, Doppler, frame]; HDF5 commonly exposes
            # [frame, Doppler, range].  Identify the 51/128 axes explicitly.
            if mag.shape[1] == DOPPLER_BINS and mag.shape[2] == RANGE_BINS:
                frd = np.transpose(mag, (0, 2, 1))
            elif mag.shape[1] == RANGE_BINS and mag.shape[2] == DOPPLER_BINS:
                frd = mag
            else:  # defensive; shape was already checked
                raise ValueError(f"{rd_mat}: cannot identify range/Doppler axes in {mag.shape}")
            chunks.append(pool_rd_magnitude(frd))
    pooled = np.concatenate(chunks, axis=0)
    if len(pooled) != int(expected_frames):
        raise AssertionError("pooled frame count mismatch")
    return pooled


def _score_one_record(
    record: str, participant: str, split: str, raw_scores: np.ndarray, times: np.ndarray
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "split": split,
            "record": record,
            "participant": participant,
            "score_index": np.arange(len(raw_scores), dtype=int),
            "time_s": times.astype(float),
            "raw_score": raw_scores.astype(float),
        }
    )


def _events_for_role(falls: pd.DataFrame, rec: pd.DataFrame, role: str) -> dict[str, list[FallEvent]]:
    # `rec` is the audited record table returned by audit_annotation_manifest.
    # Whole-record QC exclusions have already been assigned role=="excluded_qc"
    # there; the boolean `excluded_whole_record_qc` flag exists only on the
    # fall-event table `ff`.  Select by the audited role and do not look for
    # the event-table flag on `rec`.
    kept = set(rec.loc[rec["role"] == role, "记录"])
    out: dict[str, list[FallEvent]] = {r: [] for r in sorted(kept)}
    for _, z in falls[falls["记录"].isin(kept)].sort_values(["记录", "记录内跌倒序号"]).iterrows():
        out[str(z["记录"])].append(
            FallEvent(
                record=str(z["记录"]),
                participant=str(z["参与者"]),
                event_no_in_record=int(z["记录内跌倒序号"]),
                start=float(z["起点_s"]),
                end=float(z["终点_s"]),
                role=role,
            )
        )
    return out


def _training_target(times: np.ndarray, events: list[FallEvent]) -> np.ndarray:
    """Score-endpoint target: 1 iff t is in [fall onset, fall end)."""
    y = np.zeros(len(times), dtype=np.int8)
    for ev in events:
        y[(times >= ev.start - 1e-9) & (times < ev.end - 1e-9)] = 1
    return y


def _decode_for_records(
    score_by_record: dict[str, np.ndarray],
    times_by_record: dict[str, np.ndarray],
    rule: dict,
) -> dict[str, list[AlarmEpisode]]:
    return {
        rec: decode_alarm_episodes(
            score_by_record[rec],
            times_by_record[rec],
            threshold=float(rule["threshold"]),
            smoothing=int(rule["smoothing"]),
            min_run=int(rule["min_run"]),
            record=rec,
        )
        for rec in sorted(score_by_record)
    }


def _validation_metrics(
    score_by_record: dict[str, np.ndarray],
    times_by_record: dict[str, np.ndarray],
    events_by_record: dict[str, list[FallEvent]],
    rule: dict,
) -> dict:
    eps_by_rec = _decode_for_records(score_by_record, times_by_record, rule)
    total_eps, assoc_episodes, event_hits, timely_hits, total_events = 0, 0, 0, 0, 0
    for rec in sorted(eps_by_rec):
        eps = eps_by_rec[rec]
        evs = events_by_record.get(rec, [])
        total_eps += len(eps)
        total_events += len(evs)
        assoc, hit_evs = associate_episodes_with_events(evs, eps, DELTA_MAIN)
        assoc_episodes += len(assoc)
        event_hits += len(hit_evs)
        timely_hits += sum(event_is_timely(e, eps, DELTA_MAIN) for e in evs)
    non_event = total_eps - assoc_episodes
    exposure = score_exposure_hours(len(times_by_record[r]) for r in times_by_record)
    rate = non_event / exposure if exposure > 0 else float("inf")
    return {
        "N_events": total_events,
        "exposure_hours": exposure,
        "total_alarm_episodes": total_eps,
        "event_associated_episodes": assoc_episodes,
        "non_event_episodes": non_event,
        "event_hits_association_main": event_hits,
        "event_recall_association_main": (event_hits / total_events if total_events else None),
        "timely_hits_main": timely_hits,
        "timely_recall_main": (timely_hits / total_events if total_events else None),
        "non_event_rate_per_hour": rate,
    }


def _selection_key(metrics: dict, rule: dict) -> tuple:
    # All components are deterministic.  Higher tuple wins.
    return (
        int(metrics["event_hits_association_main"]),
        int(metrics["timely_hits_main"]),
        -int(metrics["non_event_episodes"]),
        float(rule["threshold"]),
        int(rule["smoothing"]),
        int(rule["min_run"]),
    )


def _select_rules(
    train_scores: dict[str, np.ndarray],
    train_times: dict[str, np.ndarray],
    train_events: dict[str, list[FallEvent]],
    val_scores: dict[str, np.ndarray],
    val_times: dict[str, np.ndarray],
    val_events: dict[str, list[FallEvent]],
) -> tuple[dict, pd.DataFrame]:
    rows: list[dict] = []
    for tau in THRESHOLDS:
        for sm in SMOOTHING_SCORES:
            for mr in MIN_RUNS:
                rule = {"threshold": float(tau), "smoothing": int(sm), "min_run": int(mr)}
                vm = _validation_metrics(val_scores, val_times, val_events, rule)
                tm = _validation_metrics(train_scores, train_times, train_events, rule)
                val_ok = (
                    vm["event_hits_association_main"] >= 1
                    and vm["non_event_rate_per_hour"] <= BUDGET_NON_EVENT_PER_HOUR + 1e-12
                )
                train_ok = (
                    tm["event_hits_association_main"] >= 1
                    and tm["non_event_rate_per_hour"] <= BUDGET_NON_EVENT_PER_HOUR + 1e-12
                )
                row = {**rule, "validation_budget_eligible": bool(val_ok)}
                row.update({"val_" + k: v for k, v in vm.items()})
                row["train_budget_eligible_for_fallback"] = bool(train_ok)
                row.update({"train_" + k: v for k, v in tm.items()})
                rows.append(row)
    tab = pd.DataFrame(rows)
    elig = tab[tab["validation_budget_eligible"]].copy()
    formal_available = len(elig) > 0
    if formal_available:
        # Python's max keeps the first maximal tuple; order is deterministic.
        best_idx = max(
            elig.index,
            key=lambda i: _selection_key(
                {
                    "event_hits_association_main": tab.at[i, "val_event_hits_association_main"],
                    "timely_hits_main": tab.at[i, "val_timely_hits_main"],
                    "non_event_episodes": tab.at[i, "val_non_event_episodes"],
                },
                {"threshold": tab.at[i, "threshold"], "smoothing": tab.at[i, "smoothing"], "min_run": tab.at[i, "min_run"]},
            ),
        )
        formal = {
            "threshold": float(tab.at[best_idx, "threshold"]),
            "smoothing": int(tab.at[best_idx, "smoothing"]),
            "min_run": int(tab.at[best_idx, "min_run"]),
        }
        formal_metrics = {
            k: tab.at[best_idx, k]
            for k in [
                "val_N_events", "val_exposure_hours", "val_event_hits_association_main",
                "val_timely_hits_main", "val_non_event_episodes", "val_non_event_rate_per_hour",
            ]
        }
        tab["selected_formal"] = tab.index == best_idx
    else:
        formal = None
        formal_metrics = None
        tab["selected_formal"] = False
    fb_elig = tab[tab["train_budget_eligible_for_fallback"]]
    pool = fb_elig if len(fb_elig) else tab
    fb_idx = max(
        pool.index,
        key=lambda i: _selection_key(
            {
                "event_hits_association_main": tab.at[i, "train_event_hits_association_main"],
                "timely_hits_main": tab.at[i, "train_timely_hits_main"],
                "non_event_episodes": tab.at[i, "train_non_event_episodes"],
            },
            {"threshold": tab.at[i, "threshold"], "smoothing": tab.at[i, "smoothing"], "min_run": tab.at[i, "min_run"]},
        ),
    )
    fallback = {
        "threshold": float(tab.at[fb_idx, "threshold"]),
        "smoothing": int(tab.at[fb_idx, "smoothing"]),
        "min_run": int(tab.at[fb_idx, "min_run"]),
    }
    tab["selected_fallback_train_only"] = tab.index == fb_idx
    if formal_available:
        primary_rule, origin = formal, "formal_validation_within_budget"
        status = "formal_rule_selected"
    else:
        primary_rule, origin = fallback, "validation_infeasible_training_only_diagnostic"
        status = "formal_no_eligible_rule; diagnostic_uses_training_only_fallback"
    selection = {
        "candidate_count": len(tab),
        "validation_eligible_count": int(len(elig)),
        "rule_selection_status": status,
        "primary_rule": primary_rule,
        "primary_rule_origin": origin,
        "formal_rule": formal,
        "formal_validation_metrics": formal_metrics,
        "training_only_diagnostic_fallback": fallback,
        "fallback_uses_training_budget": bool(len(fb_elig) > 0),
        "selection_axis": "event hits first, then timely hits, then fewer non-event episodes, then higher threshold/smooth/min_run",
        "test_labels_used": False,
    }
    return selection, tab


def _event_level_rows(
    records: list[str],
    events_by_record: dict[str, list[FallEvent]],
    eps_by_record: dict[str, list[AlarmEpisode]],
    times_by_record: dict[str, np.ndarray],
) -> list[dict]:
    rows: list[dict] = []
    for rec in records:
        evs = events_by_record.get(rec, [])
        eps = eps_by_record.get(rec, [])
        t = times_by_record[rec]
        first = float(t[0]) if len(t) else None
        coverage_end = float(t[-1] + STEP_S) if len(t) else None
        for ev in evs:
            h05 = event_is_timely(ev, eps, DELTA_SHORT)
            h1 = event_is_timely(ev, eps, DELTA_MAIN)
            if h05 and not h1:
                raise AssertionError("wider deadline lost a timely hit")
            rows.append(
                {
                    "record": rec,
                    "participant": ev.participant,
                    "event_no_in_record": ev.event_no_in_record,
                    "start_s": ev.start,
                    "end_s": ev.end,
                    "timely_0.5s": bool(h05),
                    "timely_1s": bool(h1),
                    "newly_timely_1s_not_0.5s": bool(h1 and not h05),
                    "onset_before_first_ready": bool(ev.start < first - 1e-9),
                    "deadline_1s_after_record_coverage": bool(ev.end + DELTA_MAIN > coverage_end + 1e-9),
                    "fully_monitorable_for_sensitivity": bool(
                        ev.start >= first - 1e-9 and ev.end + DELTA_MAIN <= coverage_end + 1e-9
                    ),
                }
            )
    return rows


def _summarize_timing(level: pd.DataFrame) -> dict:
    n = len(level)
    h05, h1 = int(level["timely_0.5s"].sum()), int(level["timely_1s"].sum())
    return {
        "N": n,
        "H_0.5s": h05,
        "H_1s": h1,
        "recall_0.5s_percent": 100 * h05 / n if n else None,
        "recall_1s_percent": 100 * h1 / n if n else None,
        "delta_pp_1s_minus_0.5s": 100 * (h1 - h05) / n if n else None,
        "newly_timely_at_1s": int(level["newly_timely_1s_not_0.5s"].sum()),
        "onset_before_first_ready_events": int(level["onset_before_first_ready"].sum()),
        "deadline_1s_after_record_coverage_events": int(level["deadline_1s_after_record_coverage"].sum()),
    }


def run_pipeline(args: argparse.Namespace) -> int:
    data_root = Path(args.data_root)
    out = Path(args.output_dir)
    here = Path(__file__).resolve().parent
    # Pre-flight the external run dependencies before creating any output
    # directory, so a wrong environment does not leave a half-initialized run.
    try:
        import sklearn
        import h5py
        from sklearn.ensemble import HistGradientBoostingClassifier
    except Exception as e:  # pragma: no cover
        raise ImportError("real run requires your (fall) environment with h5py and scikit-learn") from e
    _fresh_output_dir(out)
    records0 = pd.read_csv(args.records, encoding="utf-8-sig")
    falls0 = pd.read_csv(args.falls, encoding="utf-8-sig")
    rec, ff, role_summary, bad_rows, audit_facts = audit(records0, falls0)
    rec.to_csv(out / "record_roles_after_qc.csv", index=False, encoding="utf-8-sig")
    role_summary.to_csv(out / "role_exposure_summary.csv", index=False, encoding="utf-8-sig")
    _json_dump(out / "annotation_audit_summary.json", audit_facts)
    _json_dump(out / "protocol_v1_used.json", frozen_protocol_dict())
    _json_dump(
        out / "run_config.json",
        {
            "data_root": str(data_root),
            "records_manifest": str(Path(args.records).resolve()),
            "falls_manifest": str(Path(args.falls).resolve()),
            "output_dir": str(out.resolve()),
            "python": sys.version,
            "platform": platform.platform(),
            "argv": sys.argv,
        },
    )

    # Label-blind extraction for all prespecified modeling/evaluation roles.
    wanted_roles = ["train", "validation", "test_p02", "negative_p03", "negative_empty"]
    scores_by_split: dict[str, dict[str, np.ndarray]] = {}
    times_by_split: dict[str, dict[str, np.ndarray]] = {}
    frame_counts: dict[str, int] = {}
    for role in wanted_roles:
        sub = rec[rec["role"] == role].sort_values("记录")
        scores_by_split[role], times_by_split[role] = {}, {}
        for _, rr in sub.iterrows():
            record = str(rr["记录"])
            rd = data_root / record / "RD.mat"
            if not rd.is_file():
                raise FileNotFoundError(f"missing release matrix: {rd}")
            pooled = read_rd_pooled(rd, expected_frames=int(rr["雷达帧数"]))
            X, idx, times = extract_window_features(pooled)
            if X.shape[1] != FEATURE_DIM or len(times) != int(rr["decision_scores"]):
                raise AssertionError("feature dimension or score count disagrees with frozen audit")
            frame_counts[record] = int(len(pooled))
            scores_by_split[role][record] = X
            times_by_split[role][record] = times
            if role in ("test_p02", "validation"):
                pd.DataFrame({"score_index": idx, "time_s": times}).to_csv(
                    out / f"score_axis__{_safe_name(record)}.csv", index=False
                )
        del sub

    train_events = _events_for_role(ff, rec, "train")
    val_events = _events_for_role(ff, rec, "validation")
    test_events = _events_for_role(ff, rec, "test_p02")

    # Fit on P01 TOP_SPRAY only; no validation/test target is read by fit.
    x_train_parts, y_train_parts = [], []
    for r in sorted(scores_by_split["train"]):
        y = _training_target(times_by_split["train"][r], train_events[r])
        x_train_parts.append(scores_by_split["train"][r])
        y_train_parts.append(y)
    X_train = np.concatenate(x_train_parts, axis=0).astype(np.float32)
    y_train = np.concatenate(y_train_parts).astype(np.int8)
    if len(np.unique(y_train)) != 2:
        raise ValueError("training target does not contain both classes; check label alignment")
    clf = HistGradientBoostingClassifier(**HGB_PARAMS)
    clf.fit(X_train, y_train)
    if list(clf.classes_) != [0, 1]:
        raise AssertionError(f"unexpected HGB class order {clf.classes_}")

    raw_scores_by_split: dict[str, dict[str, np.ndarray]] = {}
    for role in wanted_roles:
        raw_scores_by_split[role] = {}
        for r, X in scores_by_split[role].items():
            pos = clf.predict_proba(X)[:, 1].astype(np.float64)
            if np.any(~np.isfinite(pos)):
                raise ValueError(f"non-finite raw scores in {r}")
            raw_scores_by_split[role][r] = pos

    selection, candidates = _select_rules(
        raw_scores_by_split["train"],
        times_by_split["train"],
        train_events,
        raw_scores_by_split["validation"],
        times_by_split["validation"],
        val_events,
    )
    candidates.to_csv(out / "validation_candidates.csv", index=False, encoding="utf-8-sig")
    _json_dump(out / "selected_rule_frozen_before_test_labels.json", selection)
    rule = selection["primary_rule"]
    _json_dump(out / "selected_rule.json", rule)
    _json_dump(
        out / "model_environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": np.__version__, "pandas": pd.__version__,
            "sklearn": sklearn.__version__, "h5py": h5py.__version__,
            "hgb_params": HGB_PARAMS,
            "train_rows": int(len(y_train)), "train_positive_rows": int(y_train.sum()),
            "train_records": len(train_events), "validation_records": len(val_events),
            "test_records": len(test_events),
            "raw_score_range_train": [float(np.min(np.concatenate([raw_scores_by_split["train"][r] for r in raw_scores_by_split["train"]]))), float(np.max(np.concatenate([raw_scores_by_split["train"][r] for r in raw_scores_by_split["train"]])))],
        },
    )

    # Save P02 continuous scores and alarms BEFORE opening any P02 label.csv.
    test_records = sorted(raw_scores_by_split["test_p02"])
    p02_scores = raw_scores_by_split["test_p02"]
    p02_times = times_by_split["test_p02"]
    p02_eps = _decode_for_records(p02_scores, p02_times, rule)
    score_dir = out / "continuous_scores" / "p02"
    score_dir.mkdir(parents=True, exist_ok=True)
    long_parts: list[pd.DataFrame] = []
    participant_by_record = rec.set_index("记录")["参与者"].astype(str).to_dict()
    for r in test_records:
        raw = p02_scores[r]
        sm = trailing_mean(raw, int(rule["smoothing"]))
        frame = _score_one_record(r, participant_by_record[r], "test_p02", raw, p02_times[r])
        frame["smoothed_score"] = sm
        frame["qualifies_after_smoothing"] = np.isfinite(sm) & (sm >= float(rule["threshold"]))
        frame.to_csv(score_dir / (_safe_name(r) + ".csv"), index=False)
        long_parts.append(frame)
    pd.concat(long_parts, ignore_index=True).to_csv(out / "p02_all_scores_and_decisions.csv", index=False, encoding="utf-8")
    alarm_rows = [ep.as_row() for r in test_records for ep in p02_eps[r]]
    alarm_df = pd.DataFrame(alarm_rows, columns=list(AlarmEpisode.__dataclass_fields__))
    alarm_df.to_csv(out / "p02_alarm_episodes.csv", index=False, encoding="utf-8-sig")
    _json_dump(
        out / "p02_scoring_complete_before_labels.json",
        {
            "records": len(test_records),
            "scores": int(sum(len(p02_times[r]) for r in test_records)),
            "exposure_hours_decision_time": score_exposure_hours(len(p02_times[r]) for r in test_records),
            "alarm_episodes": len(alarm_rows),
            "label_csv_opened": False,
        },
    )

    # Primary timing analysis.  Uses fall times only, after scores/alarms saved.
    event_level = pd.DataFrame(_event_level_rows(test_records, test_events, p02_eps, p02_times))
    if len(event_level) == 0:
        raise ValueError("P02 has no included events; cannot perform timing analysis")
    # Cross-check manifest event count after whole-record QC.
    expected_N = int(((ff["role"] == "test_p02") & (~ff["excluded_whole_record_qc"])).sum())
    if len(event_level) != expected_N:
        raise AssertionError("P02 event count differs from QC manifest")
    event_level.to_csv(out / "p02_timing_event_level.csv", index=False, encoding="utf-8-sig")
    all_summary = _summarize_timing(event_level)
    monitor_mask = event_level["fully_monitorable_for_sensitivity"].astype(bool)
    monitor_summary = _summarize_timing(event_level[monitor_mask])
    timing = {
        "primary_all_annotated_p02": all_summary,
        "sensitivity_fully_monitorable": monitor_summary,
        "definitions": {
            "primary_all_annotated_p02": "all annotated falls in included P02 records; startup events retained and counted according to observed first-ready times",
            "fully_monitorable": "onset >= first score time (2.0 s) and end+1.0 <= end of last decision coverage; the same subset is used for both deadlines",
            "timely": "any first alarm output-ready time within closed [onset, end+delta]",
        },
    }
    _json_dump(out / "p02_timing_summary.json", timing)
    timing_records: list[dict] = []
    for recname, grp in event_level.groupby("record", sort=True):
        a = _summarize_timing(grp)
        b = _summarize_timing(grp[grp["fully_monitorable_for_sensitivity"].astype(bool)])
        timing_records.append({"record": recname, "collection": recname.split("/")[0], "primary_N": a["N"], "primary_H_0.5s": a["H_0.5s"], "primary_H_1s": a["H_1s"], "primary_delta_pp": a["delta_pp_1s_minus_0.5s"], "fully_monitorable_N": b["N"], "fully_monitorable_H_0.5s": b["H_0.5s"], "fully_monitorable_H_1s": b["H_1s"], "fully_monitorable_delta_pp": b["delta_pp_1s_minus_0.5s"]})
    timing_by_record = pd.DataFrame(timing_records)
    timing_by_record.to_csv(out / "p02_timing_by_record.csv", index=False, encoding="utf-8-sig")
    coll = []
    for k in sorted(event_level["participant"].unique()):
        grp = event_level[event_level["participant"] == k]
        a, b = _summarize_timing(grp), _summarize_timing(grp[grp["fully_monitorable_for_sensitivity"].astype(bool)])
        coll.append({"collection": k, "primary_N": a["N"], "primary_H_0.5s": a["H_0.5s"], "primary_H_1s": a["H_1s"], "primary_delta_pp": a["delta_pp_1s_minus_0.5s"], "fully_monitorable_N": b["N"], "fully_monitorable_H_0.5s": b["H_0.5s"], "fully_monitorable_H_1s": b["H_1s"], "fully_monitorable_delta_pp": b["delta_pp_1s_minus_0.5s"]})
    pd.DataFrame(coll).to_csv(out / "p02_timing_by_collection.csv", index=False, encoding="utf-8-sig")

    # Primary attribution.  Only now open each P02 raw label.csv.
    T_p02 = score_exposure_hours(len(p02_times[r]) for r in test_records)
    attr_parts: list[dict] = []
    by_record_attr: list[dict] = []
    for r in test_records:
        label_path = data_root / r / "label.csv"
        if not label_path.is_file():
            raise FileNotFoundError(f"missing release label.csv: {label_path}")
        intervals = read_action_intervals(label_path)
        raw_falls = [z for z in intervals if z["action"] == ACTION_FALL]
        manifest_falls = test_events[r]
        if len(raw_falls) != len(manifest_falls):
            raise ValueError(f"{r}: raw Fall down count {len(raw_falls)} != dated fall manifest {len(manifest_falls)}")
        rs = sorted((float(z["start_s"]), float(z["end_s"])) for z in raw_falls)
        ms = sorted((e.start, e.end) for e in manifest_falls)
        if any(abs(a[0] - b[0]) > 2e-4 or abs(a[1] - b[1]) > 2e-4 for a, b in zip(rs, ms)):
            raise ValueError(f"{r}: raw Fall down times disagree with dated fall manifest; inspect parser before proceeding")
        rows, assoc = attribute_alarm_episodes(p02_eps[r], manifest_falls, intervals, DELTA_MAIN)
        attr_parts.extend(rows)
        c = attribution_counts(rows)
        Tr = score_exposure_hours([len(p02_times[r])])
        by_record_attr.append({"record": r, **c, "exposure_hours": Tr, "non_event_rate_per_hour": c["non_event_all"] / Tr if Tr else None, "confirmed_false_alarm_rate_per_hour": c["confirmed_false_alarm"] / Tr if Tr else None, "recovery_associated_rate_per_hour": c["recovery_associated_primary"] / Tr if Tr else None, "annotation_indeterminate_rate_per_hour": c["annotation_indeterminate"] / Tr if Tr else None})
    attr_columns = list(AlarmEpisode.__dataclass_fields__) + [
        "category", "is_non_event", "overlaps_getup_recovery", "active_interval_wholly_annotated",
    ]
    attr_df = pd.DataFrame(attr_parts, columns=attr_columns)
    attr_df.to_csv(out / "p02_alarm_episodes_attributed.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(by_record_attr).to_csv(out / "p02_attribution_by_record.csv", index=False, encoding="utf-8-sig")
    counts = attribution_counts(attr_parts)
    attr_summary = {
        "evidence_operation": "fixed P02 generated alarm episodes; only counterfactual attribution definitions change; no score/threshold/alarm regeneration",
        "rule": rule,
        "N_alarm_episodes": counts["all_episodes"],
        "T_hours_decision_time": T_p02,
        **counts,
        "non_event_rate_per_hour": counts["non_event_all"] / T_p02,
        "confirmed_false_alarm_rate_per_hour": counts["confirmed_false_alarm"] / T_p02,
        "recovery_associated_rate_per_hour": counts["recovery_associated_primary"] / T_p02,
        "annotation_indeterminate_rate_per_hour": counts["annotation_indeterminate"] / T_p02,
        "getup_only_sensitivity": {
            "recovery_count_if_getup_only_is_recovery": counts["non_event_overlapping_getup_recovery"],
            "rate_per_hour": counts["non_event_overlapping_getup_recovery"] / T_p02,
            "note": "Counts non-event episodes overlapping the get-up-only post-fall recovery set; primary category counts still use lying+get-up priority. This is not a separately reclassified confirmed-FAR denominator.",
        },
        "rate_difference_all_minus_confirmed_per_hour": (counts["non_event_all"] - counts["confirmed_false_alarm"]) / T_p02,
        "rate_difference_explained_by_recovery_plus_indeterminate_per_hour": (counts["recovery_associated_primary"] + counts["annotation_indeterminate"]) / T_p02,
        "boundary": "Recovery is an offline post-fall annotation attribution, not a clinical recovery estimate; non-event alarms are not all human-verified errors.",
    }
    _json_dump(out / "p02_attribution_summary.json", attr_summary)

    # P03 and annotated empty-room records: separate descriptive negative controls.
    neg_rows: list[dict] = []
    for role in ("negative_p03", "negative_empty"):
        rc_scores = raw_scores_by_split[role]
        rc_times = times_by_split[role]
        rc_eps = _decode_for_records(rc_scores, rc_times, rule)
        for r in sorted(rc_scores):
            eps = rc_eps[r]
            Tr = score_exposure_hours([len(rc_times[r])])
            neg_rows.append({"control_role": role, "record": r, "alarm_episodes": len(eps), "exposure_hours_decision_time": Tr, "alarm_episodes_per_hour": len(eps) / Tr if Tr else None})
    neg = pd.DataFrame(neg_rows)
    neg.to_csv(out / "negative_control_by_record.csv", index=False, encoding="utf-8-sig")
    neg_summary = []
    for role, g in neg.groupby("control_role", sort=False):
        T = float(g["exposure_hours_decision_time"].sum())
        k = int(g["alarm_episodes"].sum())
        neg_summary.append({"control_role": role, "records": len(g), "alarm_episodes": k, "exposure_hours_decision_time": T, "alarm_episodes_per_hour": k / T if T else None})
    pd.DataFrame(neg_summary).to_csv(out / "negative_control_summary.csv", index=False, encoding="utf-8-sig")

    summary = {
        "status": "complete",
        "protocol_id": PROTOCOL_ID,
        "rule_selection_status": selection["rule_selection_status"],
        "primary_rule": rule,
        "primary_rule_origin": selection["primary_rule_origin"],
        "formal_rule": selection["formal_rule"],
        "P01_train_rows": int(len(y_train)),
        "P01_train_positive_rows": int(y_train.sum()),
        "P01_train_records": len(train_events),
        "P01_validation_records": len(val_events),
        "P02_records": len(test_records),
        "P02_score_count": int(sum(len(p02_times[r]) for r in test_records)),
        "P02_exposure_hours_decision_time": T_p02,
        "P02_timing": timing,
        "P02_attribution": {k: v for k, v in attr_summary.items() if k != "boundary"},
        "negative_controls": neg_summary,
        "interpretation_boundary": [
            "new RD representation; not a transfer test of the original 211-dimensional point-cloud model",
            "only one participant (P02) provides held-out fall events; not population/device external validation",
            "all outputs are continuous-alarm evaluation on simulated/protocolized bathroom activities",
        ],
        "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    _json_dump(out / "run_summary.json", summary)
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "output_sha256_manifest.json")
    _json_dump(out / "output_sha256_manifest.json", {str(p.relative_to(out)): sha256_file(p) for p in files})
    print(json.dumps({"status": summary["status"], "rule_selection_status": summary["rule_selection_status"], "primary_rule": rule, "P02_timing_primary": all_summary, "P02_attribution": attr_summary["non_event_rate_per_hour"], "output_dir": str(out)}, ensure_ascii=False, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, help="extracted official release root containing TOP_SPRAY/ and SIDE_SPRAY/")
    ap.add_argument("--output-dir", required=True, help="fresh output directory under your E: experiment area")
    ap.add_argument("--records", default=str(here / "protocol" / "inputs" / "01_记录清单.csv"))
    ap.add_argument("--falls", default=str(here / "protocol" / "inputs" / "02_跌倒时限清单.csv"))
    args = ap.parse_args(argv)
    return run_pipeline(args)


if __name__ == "__main__":
    raise SystemExit(main())
