"""Evaluate stage-3 frozen missing-frame scores with the shared v5 protocol.

This is CPU-light post-processing (no fitting).  It reads the user-produced
score archive, never edits it, and writes a separate evaluation directory.
The primary scope is continuously_valid on the original, unmodified evidence.
Only the model input features see deletion; the alarm decoding, annotation
validity, radar validity, effective monitoring time, thresholds, smoothing,
and minimum-alarm-window rules are identical to stage 2.
"""

from __future__ import annotations

import argparse
import hashlib
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import mmadl_three_tier_evaluation_v5 as tier
import stage3_missing_frame_design_v5 as design

ROOT = Path(__file__).resolve().parents[2]
STAGE2 = ROOT / "04_Experiments" / "mmadl_geom_v1" / "v5_three_tier_evaluation_1s_backward"
DEFAULT_INPUT = STAGE2.parent / "v5_stage3_missing_frames_backward" / "tabular_fit_v5"
RULES = STAGE2 / "evaluation_from_complete_score_archive_label1s" / "formal_main" / "rules_frozen_from_validation.csv"
DEFAULT_OUTPUT = STAGE2.parent / "v5_stage3_missing_frames_backward" / "evaluation_tabular_v5"
MODELS = ("hgb", "rf", "xgb")
SCOPE = design.PRIMARY_SCOPE
POOL_KEYS = [
    "model", "condition_id", "kind", "position_offset_s",
    "requested_observed_frames", "fixed_duration_s", "phase_offset_s",
]
PRIMARY_METRICS = (
    "event_recall", "timely_event_recall", "false_alarms_per_hour",
    "confirmed_false_alarms_per_hour", "median_candidate_delay_s",
    "median_decision_delay_s", "median_timely_decision_delay_s",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    return p.parse_args(argv)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def load_rule(path: Path = RULES) -> pd.DataFrame:
    rules = pd.read_csv(path, encoding="utf-8-sig")
    required = {"model", "test_subject", "calibration_weight", "threshold", "smooth_windows", "min_alarm_windows"}
    if required - set(rules.columns):
        raise ValueError("Frozen stage-2 rule file has missing fields")
    if rules.duplicated(["model", "test_subject"]).any():
        raise ValueError("Duplicate frozen rule")
    return rules


def metadata_row(model: str, subject: str, condition: design.Condition, rule: Any) -> dict[str, Any]:
    return {"model": model, "test_subject": subject, "condition_id": condition.condition_id, "kind": condition.kind, "position_offset_s": condition.position_offset_s, "phase_offset_s": condition.phase_offset_s, "requested_observed_frames": condition.requested_observed_frames, "fixed_duration_s": condition.fixed_duration_s, "calibration_weight": float(rule.calibration_weight), "threshold": float(rule.threshold), "smooth_windows": int(rule.smooth_windows), "min_alarm_windows": int(rule.min_alarm_windows), "scope": SCOPE}


def attach(frame: pd.DataFrame, metadata: dict[str, Any]) -> pd.DataFrame:
    out = frame.copy()
    for key, value in metadata.items():
        out[key] = value
    return out


def _finite_median(values: pd.Series) -> float:
    array = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    array = array[np.isfinite(array)]
    return float(np.median(array)) if len(array) else float("nan")


def _ratio(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    result = numerator.astype(float) / denominator.astype(float)
    return result.where(denominator > 0)


def _normalise_pool_keys(frame: pd.DataFrame) -> pd.DataFrame:
    """Make optional numeric design fields mergeable even for NA placeholders."""
    out = frame.copy()
    out["condition_id"] = out["condition_id"].astype(str)
    out["model"] = out["model"].astype(str)
    out["kind"] = out["kind"].astype(str)
    for column in (
        "position_offset_s", "requested_observed_frames",
        "fixed_duration_s", "phase_offset_s",
    ):
        out[column] = pd.to_numeric(out[column], errors="raise").astype(float)
    return out


def pool_folds_by_condition_phase(
    metrics: pd.DataFrame, events: pd.DataFrame,
) -> pd.DataFrame:
    """Pool held-out participants by condition and phase, before averaging phases.

    Recall is event-count weighted (sum detected / sum evaluable), not an
    average of four fold percentages.  The primary false-alarm rate is total
    non-event alarm episodes / total effective monitoring hours, the
    conservative operating measure fixed in stage 2 (it includes episodes
    overlapping recovery or annotation-invalid regions).  Confirmed false
    alarms are also pooled separately.  Delay fields are medians over the
    pooled held-out events, not means of fold medians.
    """
    m = _normalise_pool_keys(metrics)
    e = _normalise_pool_keys(events)
    pooled = (
        m.groupby(POOL_KEYS, dropna=False, sort=False)
        .agg(
            n_folds=("test_subject", "nunique"),
            evaluable_events=("evaluable_events", "sum"),
            detected_events=("detected_events", "sum"),
            timely_detected_events=("timely_detected_events", "sum"),
            confirmed_false_alarms=("confirmed_false_alarms", "sum"),
            false_alarm_episodes=("false_alarm_episodes", "sum"),
            recovery_associated_alarms=("recovery_associated_alarms", "sum"),
            annotation_indeterminate_alarms=("annotation_indeterminate_alarms", "sum"),
            all_alarm_episodes=("all_alarm_episodes", "sum"),
            effective_monitoring_seconds=("effective_monitoring_seconds", "sum"),
            effective_monitoring_hours=("effective_monitoring_hours", "sum"),
        )
        .reset_index()
    )
    pooled["event_recall"] = _ratio(pooled["detected_events"], pooled["evaluable_events"])
    pooled["timely_event_recall"] = _ratio(
        pooled["timely_detected_events"], pooled["evaluable_events"]
    )
    pooled["false_alarms_per_hour"] = _ratio(
        pooled["false_alarm_episodes"], pooled["effective_monitoring_hours"]
    )
    # Secondary decomposition: do not silently replace the conservative
    # operating rate above with the lower confirmed-only rate.
    pooled["confirmed_false_alarms_per_hour"] = _ratio(
        pooled["confirmed_false_alarms"], pooled["effective_monitoring_hours"]
    )
    delays = (
        e.groupby(POOL_KEYS, dropna=False, sort=False)
        .agg(
            median_candidate_delay_s=("candidate_delay_s", _finite_median),
            median_decision_delay_s=("decision_delay_s", _finite_median),
            median_timely_decision_delay_s=("timely_decision_delay_s", _finite_median),
        )
        .reset_index()
    )
    return pooled.merge(delays, on=POOL_KEYS, how="left", validate="one_to_one")


def aggregate_over_phases(pooled: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight descriptive summary of the three phase-specific pooled rows."""
    keys = [k for k in POOL_KEYS if k != "phase_offset_s"]
    specs: dict[str, tuple[str, str]] = {
        "n_phases": ("phase_offset_s", "nunique"),
        "n_folds_per_phase": ("n_folds", "max"),
    }
    for metric in PRIMARY_METRICS:
        for stat in ("mean", "std", "min", "max"):
            specs[f"{metric}__{stat}"] = (metric, stat)
    return (
        pooled.groupby(keys, dropna=False, sort=False)
        .agg(**specs)
        .reset_index()
    )


def aggregate_folds_and_phases(metrics: pd.DataFrame) -> pd.DataFrame:
    """Secondary macro-average view: held-out participants and phases are rows."""
    m = _normalise_pool_keys(metrics)
    specs: dict[str, tuple[str, str]] = {"n_rows": ("test_subject", "size")}
    for metric in PRIMARY_METRICS:
        for stat in ("mean", "std", "min", "max"):
            specs[f"{metric}__{stat}"] = (metric, stat)
    return (
        m.groupby([k for k in POOL_KEYS if k != "phase_offset_s"], dropna=False, sort=False)
        .agg(**specs)
        .reset_index()
    )


def _color(value: float, vmin: float, vmax: float, palette: str) -> str:
    if not np.isfinite(value):
        return "#e5e7eb"
    x = 0.0 if vmax == vmin else float(np.clip((value - vmin) / (vmax - vmin), 0, 1))
    if palette == "recall":  # low = pale, high = dark blue
        a, b = np.array([239, 246, 255]), np.array([30, 64, 175])
    else:  # bad-high metrics: low = pale, high = dark red
        a, b = np.array([254, 242, 242]), np.array([153, 27, 27])
    rgb = a + x * (b - a)
    return "#%02x%02x%02x" % tuple(int(round(v)) for v in rgb)


def write_heatmap_svg(values: pd.DataFrame, path: Path, title: str, palette: str, note: str) -> None:
    """Small dependency-free SVG heatmap for the HGB primary figure."""
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(values.columns)
    rows = list(values.index)
    width = max(580 if len(columns) == 4 else 100 + 120 * len(columns),
                int(48 + max(len(note) * 7.0, len(title) * 12.0)))
    height, left, top = 150 + 56 * len(rows), 100, 84
    finite = values.to_numpy(float)[np.isfinite(values.to_numpy(float))]
    vmin, vmax = (float(finite.min()), float(finite.max())) if len(finite) else (0.0, 1.0)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height+65}" viewBox="0 0 {width} {height+65}">', '<rect width="100%" height="100%" fill="white"/>', f'<text x="24" y="32" font-family="Arial, sans-serif" font-size="20" font-weight="bold">{html.escape(title)}</text>', f'<text x="24" y="54" font-family="Arial, sans-serif" font-size="12" fill="#475569">{html.escape(note)}</text>']
    for j, col in enumerate(columns):
        parts.append(f'<text x="{left+60*j+60}" y="{top-10}" text-anchor="middle" font-family="Arial, sans-serif" font-size="13">delete {html.escape(str(col))}</text>')
    for i, row in enumerate(rows):
        parts.append(f'<text x="{left-10}" y="{top+28+56*i}" text-anchor="end" font-family="Arial, sans-serif" font-size="13">{html.escape(str(row))}</text>')
        for j, col in enumerate(columns):
            val = float(values.loc[row, col])
            fill = _color(val, vmin, vmax, palette)
            x, y = left + 120*j, top + 56*i
            txt = "NA" if not np.isfinite(val) else f"{val:.3f}"
            txt_color = "white" if (np.isfinite(val) and (val - vmin) / max(vmax - vmin, 1e-12) > 0.55) else "#0f172a"
            parts.extend([f'<rect x="{x}" y="{y}" width="116" height="52" rx="5" fill="{fill}" stroke="white" stroke-width="2"/>', f'<text x="{x+58}" y="{y+32}" text-anchor="middle" font-family="Arial, sans-serif" font-size="14" fill="{txt_color}">{txt}</text>'])
    parts.append(f'<text x="24" y="{height+22}" font-family="Arial, sans-serif" font-size="12" fill="#475569">Color range {vmin:.3f} (light) to {vmax:.3f} (dark).</text></svg>')
    path.write_text("\n".join(parts), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    # Kept local so the pure aggregation/SVG helpers can be tested without
    # sklearn (the training benchmark imports the fitted model libraries).
    import run_v3_classifier_benchmark_1s as benchmark
    import run_mmadl_rf_geometry_delayed as delayed

    args = parse_args(argv)
    source, output = args.input.resolve(), args.output.resolve()
    if not source.is_dir():
        raise FileNotFoundError(f"Run the stage-3 score builder first: {source}")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Evaluation output already exists; preserve it and choose a new --output: {output}")
    rules = load_rule()
    event_frame = pd.read_csv(benchmark.EVENT_SUMMARY, encoding="utf-8-sig")
    splits = pd.read_csv(benchmark.SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[(splits["dataset"] == "mm-ADL-Home") & (splits["split_protocol"] == "LOSO")]
    home_events = event_frame.loc[event_frame["dataset"] == "mm-ADL-Home"].copy()
    summaries: list[dict[str, Any]] = []
    event_parts: list[pd.DataFrame] = []
    episode_parts: list[pd.DataFrame] = []
    recording_parts: list[pd.DataFrame] = []
    for model in args.models:
        model_rules = rules.loc[rules["model"] == model]
        if model_rules.empty:
            continue
        for rule in model_rules.itertuples(index=False):
            subject = str(rule.test_subject)
            test_ids = splits.loc[(splits["heldout_group"].astype(str) == subject) & (splits["assigned_split"] == "test"), "recording_id"].astype(str).tolist()
            if not test_ids:
                raise ValueError(f"No test recordings for {subject}")
            conditions = design.conditions_for_model(model)
            for condition in conditions:
                p = source / "scores" / model / subject / f"{condition.condition_id}.csv"
                if not p.is_file():
                    raise FileNotFoundError(f"Incomplete score archive, missing {model}/{subject}/{condition.condition_id}: {p}")
            evidence = tier.load_window_evidence(delayed.SEQUENCE_ROOT, "mm-ADL-Home", test_ids, events=home_events)
            lookup = {rid: group for rid, group in home_events.loc[home_events["recording_id"].astype(str).isin(test_ids)].groupby("recording_id", sort=True)}
            for condition in conditions:
                p = source / "scores" / model / subject / f"{condition.condition_id}.csv"
                predictions = pd.read_csv(p, encoding="utf-8-sig", float_precision="round_trip")
                result = tier.evaluate_scope_v5(predictions, lookup, evidence, scope=SCOPE, threshold=float(rule.threshold), smooth_windows=int(rule.smooth_windows), min_alarm_windows=int(rule.min_alarm_windows))
                meta = metadata_row(model, subject, condition, rule)
                row = dict(meta)
                row.update(result["summary"])
                row["score_file"] = str(p.relative_to(source))
                summaries.append(row)
                event_parts.append(attach(result["events"], meta))
                episode_parts.append(attach(result["episodes"], meta))
                recording_parts.append(attach(result["recording_audit"], meta))
                print(f"[evaluated] {model} {subject} {condition.condition_id}", flush=True)
    if not summaries:
        raise ValueError("No models were evaluated")
    metrics = pd.DataFrame(summaries)
    events = pd.concat(event_parts, ignore_index=True)
    episodes = pd.concat(episode_parts, ignore_index=True)
    recording = pd.concat(recording_parts, ignore_index=True)
    write_csv(metrics, output / "metrics_condition_level.csv")
    write_csv(events, output / "events.csv")
    write_csv(episodes, output / "alarms.csv")
    write_csv(recording, output / "recording_audit.csv")
    # Two auditable views: (1) pool the four held-out participants by summing
    # counts/exposure, then average the three phase-specific values; (2) the
    # secondary macro view treats each participant-phase row equally.
    pooled = pool_folds_by_condition_phase(metrics, events)
    write_csv(pooled, output / "pooled_by_condition_and_phase.csv")
    over_phases = aggregate_over_phases(pooled)
    write_csv(over_phases, output / "summary_pooled_across_folds_over_phases.csv")
    macro = aggregate_folds_and_phases(metrics)
    write_csv(macro, output / "summary_macro_across_folds_and_phases.csv")
    # Paired changes versus the same model/subject's clean baseline.
    clean = metrics.loc[metrics["condition_id"] == "clean"].set_index(["model", "test_subject"])
    paired_rows: list[dict[str, Any]] = []
    for _, row in metrics.loc[metrics["condition_id"] != "clean"].iterrows():
        base = clean.loc[(row["model"], row["test_subject"])]
        item = {"model": row["model"], "test_subject": row["test_subject"], "condition_id": row["condition_id"], "kind": row["kind"], "position_offset_s": row["position_offset_s"], "requested_observed_frames": row["requested_observed_frames"], "phase_offset_s": row["phase_offset_s"]}
        for m in ("event_recall", "timely_event_recall", "false_alarms_per_hour", "median_decision_delay_s"):
            item[f"clean_{m}"] = base[m]
            item[m] = row[m]
            item[f"delta_{m}"] = row[m] - base[m]
        item["delta_detected_events"] = row["detected_events"] - base["detected_events"]
        item["delta_timely_detected_events"] = row["timely_detected_events"] - base["timely_detected_events"]
        paired_rows.append(item)
    write_csv(pd.DataFrame(paired_rows), output / "paired_changes_vs_clean.csv")
    # Actual deletions: recalculate independently from score artifacts, then
    # join to performance so figures cannot hide shortfall or empty removals.
    audits: list[dict[str, Any]] = []
    for model in args.models:
        if model not in set(metrics["model"]):
            continue
        for subject in sorted(metrics.loc[metrics["model"] == model, "test_subject"].unique()):
            ap = source / "deletions" / model / f"{subject}.csv"
            if not ap.is_file():
                raise FileNotFoundError(f"Missing deletion audit: {ap}")
            frame = pd.read_csv(ap, encoding="utf-8-sig")
            for condition in design.conditions_for_model(model):
                if condition.kind == "clean":
                    continue
                subset = frame.loc[frame["condition_id"] == condition.condition_id]
                if subset.empty:
                    raise ValueError(f"No deletion audit rows for {model}/{subject}/{condition.condition_id}")
                summary = design.summarize_deletions(subset, condition)
                summary.update({"model": model, "test_subject": subject, "condition_id": condition.condition_id, "kind": condition.kind, "position_offset_s": condition.position_offset_s, "phase_offset_s": condition.phase_offset_s, "requested_observed_frames": condition.requested_observed_frames, "fixed_duration_s": condition.fixed_duration_s})
                audits.append(summary)
    audit_summary = pd.DataFrame(audits)
    write_csv(audit_summary, output / "deletion_audit_summary.csv")
    if not audit_summary.empty:
        merged = metrics.merge(audit_summary, on=["model", "test_subject", "condition_id"], how="left", suffixes=("", "_audit"))
        write_csv(merged, output / "metrics_with_deletion_audit.csv")
    # HGB position x count heatmaps: pool held-out participants first, then
    # give each of the three phase shifts equal weight within a cell.
    hgb = pooled.loc[(pooled["model"] == "hgb") & (pooled["kind"] == "position_count")].copy()
    heatmaps: list[str] = []
    if not hgb.empty:
        positions = list(design.POSITION_OFFSETS_SECONDS)
        counts = list(design.OBSERVED_FRAME_COUNTS)
        for metric, filename, palette, note in [
            ("event_recall", "hgb_event_recall.svg", "recall", "HGB | continuously_valid | pooled over 4 held-out participants | mean of 3 phases"),
            ("timely_event_recall", "hgb_timely_event_recall.svg", "recall", "HGB | timely: fall start through end + 1.0 s | pooled counts | mean of 3 phases"),
            ("false_alarms_per_hour", "hgb_false_alarms_per_hour.svg", "risk", "HGB | all non-event alarm episodes/h (includes recovery/indeterminate) | pooled counts and exposure | mean of 3 phases"),
            ("median_decision_delay_s", "hgb_median_decision_delay.svg", "risk", "HGB | pooled event median decision delay (s) | mean of 3 phase-specific medians"),
        ]:
            table = hgb.groupby(["position_offset_s", "requested_observed_frames"])[metric].mean().unstack()
            table = table.reindex(index=positions, columns=counts)
            table.index = [f"fall start {v:+.1f} s" for v in table.index]
            table.columns = [f"{int(v)} frames" for v in table.columns]
            write_csv(table.reset_index(), output / "plots" / f"{filename[:-4]}.csv")
            write_heatmap_svg(table, output / "plots" / filename, metric, palette, note)
            heatmaps.append(str(output / "plots" / filename))
    metadata = {
        "evaluation_version": "v5.stage3.evaluate_tabular.2",
        "scope": SCOPE,
        "declared_post_event_seconds": 1.0,
        "primary_false_alarm_budget_per_hour": design.FROZEN_BUDGET_PER_HOUR,
        "false_alarm_measure": "false_alarms_per_hour counts every non-event alarm episode, including recovery-associated and annotation-indeterminate episodes; it is not the confirmed-only rate.",
        "models": args.models,
        "test_only": True,
        "scores_and_rules_not_reselected": True,
        "features_deleted_only_for_model_input": True,
        "evaluation_evidence_and_exposure_unchanged_by_intervention": True,
        "rows_condition_level": int(len(metrics)),
        "rows_pooled_by_condition_and_phase": int(len(pooled)),
        "pooling": {
            "primary": "Sum counts/exposure over the four held-out participants within each condition and phase, then take ratios; average the three phase-specific values with equal weight for descriptive tables/heatmaps.",
            "delay": "For each condition and phase, take the median over pooled held-out events; heatmaps average the three phase-specific medians.",
            "secondary_macro": "summary_macro_across_folds_and_phases.csv gives equal weight to each participant-phase row and is not the primary estimate.",
            "heatmap_clean_baseline": "Clean is retained in pooled and summary files but is not a position x count cell.",
        },
        "scale_warning": "The four Home held-out participants are repeated under 3 phase shifts; phase summaries are repeated-measures descriptions, not 12 independent participants.",
        "deletion_audit_granularity": "One audit row per targeted test event. Totals sum event-level removals and can count a shared frame more than once when event targets overlap; the intervention mask is their union.",
        "heatmaps": heatmaps,
        "input_sha256": {
            "rules": sha256(RULES),
            "events": sha256(Path(benchmark.EVENT_SUMMARY)),
            "stage3_design": sha256(Path(design.__file__).resolve()),
        },
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done. Wrote {len(metrics)} condition-level rows to {output}", flush=True)


if __name__ == "__main__":
    main()
