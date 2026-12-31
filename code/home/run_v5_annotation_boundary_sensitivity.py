"""Post-hoc annotation-boundary sensitivity for the frozen v5 formal alarms.

WHAT IS HELD FIXED
------------------
For each held-out subject/model, the four classifiers, 211-dimensional feature
windows, standardization, selected weight, threshold, smoothing length,
minimum-alert length, score trace, alarm episodes and their causal
``decision_time`` are all frozen.  The primary annotation, scope and 1 s
post-event window are untouched in every input artifact.

WHAT IS PERTURBED
-----------------
Only for this secondary sensitivity analysis, each evaluable test event has
its annotated onset or end moved by a small symmetric offset.  Start and end
are perturbed separately, one at a time:

* start axis: [start + delta, end]       (end and the original 1 s extension
                                           remain at their primary position);
* end axis:   [start, end + delta]      (the original 1 s extension moves
                                           with the perturbed end).

The original 1 s extension remains the primary rule.  For each shifted
interval, the existing v5 association and inclusive timely-decision boundary
are reapplied to the same episodes.  Alarm attribution is then recalculated
with the original v5 priority: known-event overlap, recovery overlap,
annotation-invalid overlap, else confirmed non-event alarm.  The episode-level
recovery/invalid support flags are held at their original frozen values:
this is a boundary-association sensitivity audit, not a relabelling of raw
signals, a re-annotation exercise, or an estimate of real inter-rater error.

No model is fitted and no raw score is recomputed here.  The script reads
only the user-frozen formal test tables and writes a NEW versioned output
directory.  Effective monitoring time is the original per-subject exposure,
held fixed because the analysis isolates annotation-to-alarm association,
not the three-scope window-selection experiment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

import mmadl_evaluation_protocol_v5 as protocol_v5


ROOT = Path(__file__).resolve().parents[2]
FORMAL_DIR = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v5_three_tier_evaluation_1s_backward"
    / "evaluation_from_complete_score_archive_label1s"
    / "formal_main"
)
DEFAULT_OUTPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v5_measurement_audits_1s_backward"
    / "annotation_boundary"
)

# Pre-specified, symmetric, in units of the 0.2 s evaluation cadence.
# Zero is included to audit exact reproduction of the published primary rows.
BOUNDARY_DELTAS = (-0.4, -0.2, 0.0, 0.2, 0.4)
AXES = ("start", "end")
MODELS = ("hgb", "rf", "xgb", "lr")
SUBJECTS = ("sub-A", "sub-B", "sub-C", "sub-D")
POST_EVENT_SECONDS = float(protocol_v5.POST_EVENT_SECONDS)
ALARM_CLASSES = ("event_associated", "recovery_associated", "annotation_indeterminate", "confirmed_false_alarm")
TOL = 1e-9


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _bool_values(series: pd.Series, name: str) -> np.ndarray:
    values: list[bool] = []
    for value in series:
        if isinstance(value, (bool, np.bool_)):
            values.append(bool(value))
        elif isinstance(value, (int, np.integer)) and value in (0, 1):
            values.append(bool(value))
        elif isinstance(value, str) and value.strip().lower() in {"true", "false", "1", "0"}:
            values.append(value.strip().lower() in {"true", "1"})
        else:
            raise ValueError(f"{name}: non-boolean value {value!r}")
    return np.asarray(values, dtype=bool)


def _read_inputs(formal_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = [formal_dir / name for name in ("alarms_test.csv", "events_test.csv", "per_person_test.csv")]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen formal input: {path}")
    alarms, events, per_person = [
        pd.read_csv(path, encoding="utf-8-sig") for path in paths
    ]
    alarm_required = {
        "episode_key", "episode_id", "recording_id", "start_time", "end_time",
        "decision_time", "overlaps_recovery", "overlaps_annotation_invalid",
        "model", "test_subject", "alarm_class",
    }
    event_required = {
        "event_key", "event_id", "recording_id", "event_start_time",
        "event_end_time", "evaluable", "model", "test_subject",
    }
    person_required = {
        "model", "test_subject", "detected_events", "timely_detected_events",
        "events", "false_alarm_episodes", "confirmed_false_alarms",
        "recovery_associated_alarms", "annotation_indeterminate_alarms",
        "effective_monitoring_hours",
    }
    for frame, required, label in (
        (alarms, alarm_required, "alarms_test.csv"),
        (events, event_required, "events_test.csv"),
        (per_person, person_required, "per_person_test.csv"),
    ):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{label}: missing required columns {sorted(missing)}")
    for frame in (alarms, events, per_person):
        frame["model"] = frame["model"].astype(str)
        frame["test_subject"] = frame["test_subject"].astype(str)
        if set(frame["model"]) != set(MODELS):
            raise ValueError("Expected exactly the four formal selected-rule models")
    if set(events["test_subject"]) != set(SUBJECTS) or set(per_person["test_subject"]) != set(SUBJECTS):
        raise ValueError("Expected exactly sub-A..sub-D")
    if len(per_person) != 16 or per_person.duplicated(["model", "test_subject"]).any():
        raise ValueError("per_person_test.csv: expected one row per model x held-out subject")
    if events.duplicated(["model", "event_key"]).any():
        raise ValueError("events_test.csv: duplicate model/event_key")
    if alarms.duplicated(["model", "episode_key"]).any():
        raise ValueError("alarms_test.csv: duplicate model/episode_key")
    for model in MODELS:
        if len(events.loc[events["model"] == model]) != 146:
            raise ValueError(f"{model}: expected 146 formal evaluable test events")
    if not _bool_values(events["evaluable"], "events.evaluable").all():
        raise ValueError("Boundary audit expects the frozen 146 evaluable events only")
    alarms["overlaps_recovery"] = _bool_values(alarms["overlaps_recovery"], "overlaps_recovery")
    alarms["overlaps_annotation_invalid"] = _bool_values(
        alarms["overlaps_annotation_invalid"], "overlaps_annotation_invalid"
    )
    if set(alarms["alarm_class"].astype(str)) - set(ALARM_CLASSES):
        raise ValueError("Unexpected alarm_class in frozen alarms")
    return alarms, events, per_person


def _baseline_check(
    alarms: pd.DataFrame, events: pd.DataFrame, per_person: pd.DataFrame
) -> None:
    """The delta=0 recomputation must reproduce every frozen person-level count."""

    for model in MODELS:
        for subject in SUBJECTS:
            frozen = per_person.loc[
                (per_person["model"] == model) & (per_person["test_subject"] == subject)
            ]
            if len(frozen) != 1:
                raise ValueError(f"Missing/duplicate frozen per-person row: {model}/{subject}")
            row = frozen.iloc[0]
            a = alarms.loc[
                (alarms["model"] == model) & (alarms["test_subject"] == subject)
            ].copy()
            e = events.loc[
                (events["model"] == model) & (events["test_subject"] == subject)
            ].copy()
            result = reassociate_model(a, e, axis="start", delta=0.0)
            summary = result["episodes"]
            counts = summary["alarm_class"].value_counts()
            observed = {
                "detected_events": int(result["event_rows"]["detected"].sum()),
                "timely_detected_events": int(result["event_rows"]["timely_detected"].sum()),
                "false_alarm_episodes": int(round(float(row["false_alarm_episodes"]))),
                "confirmed_false_alarms": int(counts.get("confirmed_false_alarm", 0)),
                "recovery_associated_alarms": int(counts.get("recovery_associated", 0)),
                "annotation_indeterminate_alarms": int(counts.get("annotation_indeterminate", 0)),
            }
            for name, value in observed.items():
                expected = int(round(float(row[name])))
                if value != expected:
                    raise ValueError(
                        f"Delta=0 guard failed for {model}/{subject} {name}: "
                        f"recomputed {value}, frozen {expected}; inputs are not the matching formal run"
                    )


def _shift_events(events: pd.DataFrame, axis: str, delta: float) -> list[dict[str, Any]]:
    if axis not in AXES:
        raise ValueError(f"Unknown boundary axis: {axis}")
    if not math.isfinite(delta):
        raise ValueError("Boundary delta must be finite")
    rows: list[dict[str, Any]] = []
    for row in events.itertuples(index=False):
        start = float(row.event_start_time)
        end = float(row.event_end_time)
        if not (math.isfinite(start) and math.isfinite(end)):
            raise ValueError("Event boundaries must be finite")
        if axis == "start":
            start += float(delta)
        else:
            end += float(delta)
        if end <= start:
            raise ValueError(f"Boundary perturbation produced an empty interval: {row.event_key}")
        rows.append({
            "event_key": str(row.event_key),
            "event_id": row.event_id,
            "recording_id": str(row.recording_id),
            # protocol_v5.associate_events consumes these generic interval keys.
            "start_time": start,
            "end_time": end,
            "evaluable": True,
            "test_subject": str(row.test_subject),
        })
    return rows


def reassociate_model(
    model_alarms: pd.DataFrame, model_events: pd.DataFrame, *, axis: str, delta: float
) -> dict[str, pd.DataFrame]:
    """Reapply only v5 association/attribution to fixed episodes of ONE model."""

    shifted = _shift_events(model_events, axis, delta)
    episodes_in: list[dict[str, Any]] = []
    for row in model_alarms.itertuples(index=False):
        episode = {
            "episode_id": row.episode_id,
            "episode_key": str(row.episode_key),
            "recording_id": str(row.recording_id),
            "start_time": float(row.start_time),
            "end_time": float(row.end_time),
            "decision_time": float(row.decision_time),
            "overlaps_recovery": bool(row.overlaps_recovery),
            "overlaps_annotation_invalid": bool(row.overlaps_annotation_invalid),
            "test_subject": str(row.test_subject),
        }
        for name, value in (
            ("start_time", episode["start_time"]),
            ("end_time", episode["end_time"]),
            ("decision_time", episode["decision_time"]),
        ):
            if not math.isfinite(value):
                raise ValueError(f"{episode['episode_key']}: non-finite {name}")
        if episode["end_time"] < episode["start_time"]:
            raise ValueError(f"{episode['episode_key']}: end precedes start")
        episodes_in.append(episode)

    episode_out: list[dict[str, Any]] = []
    event_out: list[dict[str, Any]] = []
    # Include recordings with zero alarms: their missed events still belong
    # to the 146-event denominator and must be emitted by associate_events.
    recording_ids = sorted(
        set(model_alarms["recording_id"].astype(str))
        | set(model_events["recording_id"].astype(str))
    )
    for recording_id in recording_ids:
        episodes = [episode for episode in episodes_in if episode["recording_id"] == recording_id]
        events = [dict(event) for event in shifted if event["recording_id"] == recording_id]
        if not events:
            raise ValueError(f"{recording_id}: no test event available for perturbation")
        returned_events, returned_episodes = protocol_v5.associate_events(
            episodes, events, post_event_seconds=POST_EVENT_SECONDS
        )
        for episode in returned_episodes:
            if str(episode.get("matched_event_keys", "")):
                alarm_class = "event_associated"
            elif bool(episode["overlaps_recovery"]):
                alarm_class = "recovery_associated"
            elif bool(episode["overlaps_annotation_invalid"]):
                alarm_class = "annotation_indeterminate"
            else:
                alarm_class = "confirmed_false_alarm"
            episode["alarm_class"] = alarm_class
            episode["is_confirmed_false_alarm"] = alarm_class == "confirmed_false_alarm"
            episode_out.append(episode)
        event_out.extend(returned_events)
    episode_frame = pd.DataFrame(episode_out)
    event_frame = pd.DataFrame(event_out)
    if len(episode_frame) != len(episodes_in) or len(event_frame) != len(shifted):
        raise AssertionError("Association must preserve all alarm episodes and events")
    return {"episodes": episode_frame, "event_rows": event_frame}


def _summarise(model: str, axis: str, delta: float, episode_frame: pd.DataFrame, event_frame: pd.DataFrame) -> dict[str, Any]:
    counts = episode_frame["alarm_class"].value_counts()
    detected = int(event_frame["detected"].astype(bool).sum())
    timely = int(event_frame["timely_detected"].astype(bool).sum())
    n_events = int(len(event_frame))
    if n_events == 0:
        raise ValueError("No events to summarize")
    return {
        "model": model, "axis": axis, "delta_s": float(delta),
        "evaluable_events": n_events,
        "detected_events": detected,
        "timely_detected_events": timely,
        "event_recall": detected / n_events,
        "timely_event_recall": timely / n_events,
        "all_alarm_episodes": int(len(episode_frame)),
        "event_associated_episodes": int(counts.get("event_associated", 0)),
        "recovery_associated_alarms": int(counts.get("recovery_associated", 0)),
        "annotation_indeterminate_alarms": int(counts.get("annotation_indeterminate", 0)),
        "confirmed_false_alarms": int(counts.get("confirmed_false_alarm", 0)),
        # In protocol_v5, is_false_alarm=True is the non-event set
        # (confirmed + recovery + annotation indeterminate).
        "false_alarm_episodes": int(episode_frame["is_false_alarm"].astype(bool).sum()),
    }


def analyze_boundary(
    alarms: pd.DataFrame,
    events: pd.DataFrame,
    per_person: pd.DataFrame,
    *,
    deltas: Sequence[float] = BOUNDARY_DELTAS,
) -> dict[str, pd.DataFrame]:
    """Compute long sensitivity tables without touching any file on disk."""

    summary_rows: list[dict[str, Any]] = []
    subject_rows: list[dict[str, Any]] = []
    outcome_frames: list[pd.DataFrame] = []
    episode_frames: list[pd.DataFrame] = []
    hours_by_model = per_person.groupby("model")["effective_monitoring_hours"].sum().to_dict()
    hours_by_pair = per_person.set_index(["model", "test_subject"])["effective_monitoring_hours"].to_dict()
    for model in MODELS:
        model_alarms = alarms.loc[alarms["model"] == model].copy()
        model_events = events.loc[events["model"] == model].copy()
        for axis in AXES:
            for delta in deltas:
                result = reassociate_model(model_alarms, model_events, axis=axis, delta=float(delta))
                ep = result["episodes"]
                ev = result["event_rows"]
                row = _summarise(model, axis, float(delta), ep, ev)
                hours = float(hours_by_model[model])
                row["effective_monitoring_hours"] = hours
                row["total_non_event_alarm_rate_per_hour"] = row["false_alarm_episodes"] / hours
                row["confirmed_false_alarm_rate_per_hour"] = row["confirmed_false_alarms"] / hours
                summary_rows.append(row)
                rec_to_subject = (
                    model_events.drop_duplicates("recording_id")
                    .assign(recording_id=lambda f: f["recording_id"].astype(str))
                    .set_index("recording_id")["test_subject"].astype(str).to_dict()
                )
                for subject in SUBJECTS:
                    sub_ep = ep.loc[ep["test_subject"] == subject]
                    sub_ev = ev.loc[
                        ev["recording_id"].astype(str).map(rec_to_subject) == subject
                    ]
                    subrow = _summarise(model, axis, float(delta), sub_ep, sub_ev)
                    shours = float(hours_by_pair[(model, subject)])
                    subrow["test_subject"] = subject
                    subrow["effective_monitoring_hours"] = shours
                    subrow["total_non_event_alarm_rate_per_hour"] = subrow["false_alarm_episodes"] / shours
                    subrow["confirmed_false_alarm_rate_per_hour"] = subrow["confirmed_false_alarms"] / shours
                    subject_rows.append(subrow)

                outcomes = ev[[
                    "event_key", "event_id", "recording_id", "event_start_time", "event_end_time",
                    "event_timely_end_time", "evaluable", "detected", "timely_detected",
                    "first_decision_time", "decision_delay_s",
                ]].copy()
                outcomes.insert(0, "delta_s", float(delta))
                outcomes.insert(0, "axis", axis)
                outcomes.insert(0, "model", model)
                outcome_frames.append(outcomes)
                # Keep enough audit information to trace every changed alarm label.
                if axis == "start" and delta == 0.0:
                    ep_out = pd.DataFrame({
                        "model": model, "axis": axis, "delta_s": float(delta),
                        "episode_key": ep["episode_key"], "recording_id": ep["recording_id"],
                        "test_subject": ep["test_subject"], "alarm_class": ep["alarm_class"],
                        "matched_event_keys": ep["matched_event_keys"],
                    })
                    episode_frames.append(ep_out)

    tables = {
        "annotation_boundary_summary.csv": pd.DataFrame(summary_rows),
        "annotation_boundary_per_subject.csv": pd.DataFrame(subject_rows),
    }
    # Delta-zero rows are identical for start/end except for the audit axis label.
    # Use start-axis zero as the baseline identity for event and alarm changes.
    all_outcomes = pd.concat(outcome_frames, ignore_index=True)
    baseline_events = all_outcomes.loc[
        (all_outcomes["axis"] == "start") & (all_outcomes["delta_s"] == 0.0)
    ].copy()
    baseline_lookup = baseline_events.set_index(["model", "event_key"])[
        ["detected", "timely_detected"]
    ].rename(columns={
        "detected": "detected_baseline",
        "timely_detected": "timely_detected_baseline",
    })
    all_outcomes = all_outcomes.join(baseline_lookup, on=["model", "event_key"])
    changed_events = all_outcomes.loc[
        all_outcomes["detected"].ne(all_outcomes["detected_baseline"])
        | all_outcomes["timely_detected"].ne(all_outcomes["timely_detected_baseline"])
    ].copy()
    changed_events = changed_events[
        ["model", "axis", "delta_s", "event_key", "event_id", "recording_id",
         "event_start_time", "event_end_time", "event_timely_end_time",
         "detected_baseline", "timely_detected_baseline", "detected", "timely_detected",
         "first_decision_time", "decision_delay_s"]
    ].rename(columns={"detected_baseline": "original_detected",
                      "timely_detected_baseline": "original_timely_detected",
                      "detected": "perturbed_detected", "timely_detected": "perturbed_timely_detected"})
    tables["annotation_boundary_changed_events.csv"] = changed_events.sort_values(
        ["model", "axis", "delta_s", "recording_id", "event_start_time"]
    ).reset_index(drop=True)

    baseline_episodes = pd.concat(episode_frames, ignore_index=True).set_index(["model", "episode_key"])[
        "alarm_class"
    ]
    changed_alarms: list[pd.DataFrame] = []
    for model in MODELS:
        model_alarms = alarms.loc[alarms["model"] == model].copy()
        for axis in AXES:
            for delta in deltas:
                if delta == 0.0:
                    continue
                result = reassociate_model(model_alarms, events.loc[events["model"] == model].copy(), axis=axis, delta=float(delta))
                ep = result["episodes"]
                original = baseline_episodes.loc[model]
                current = ep.set_index("episode_key")["alarm_class"]
                changed_keys = current.index[current.ne(original.reindex(current.index))]
                if len(changed_keys):
                    frame = ep.loc[ep["episode_key"].isin(changed_keys), [
                        "episode_key", "recording_id", "test_subject", "start_time", "end_time",
                        "decision_time", "alarm_class", "matched_event_keys",
                    ]].copy()
                    frame.insert(0, "delta_s", float(delta))
                    frame.insert(0, "axis", axis)
                    frame.insert(0, "model", model)
                    frame["original_alarm_class"] = original.reindex(frame["episode_key"]).to_numpy()
                    frame = frame.rename(columns={"alarm_class": "perturbed_alarm_class"})
                    changed_alarms.append(frame)
    if changed_alarms:
        tables["annotation_boundary_changed_alarm_attribution.csv"] = pd.concat(
            changed_alarms, ignore_index=True
        ).sort_values(["model", "axis", "delta_s", "recording_id", "start_time"]).reset_index(drop=True)
    else:
        tables["annotation_boundary_changed_alarm_attribution.csv"] = pd.DataFrame(
            columns=["model", "axis", "delta_s", "episode_key", "recording_id", "test_subject",
                     "original_alarm_class", "perturbed_alarm_class"]
        )
    return tables


def run(formal_dir: Path, output: Path, overwrite: bool = False) -> dict[str, Any]:
    alarms, events, per_person = _read_inputs(formal_dir)
    _baseline_check(alarms, events, per_person)
    tables = analyze_boundary(alarms, events, per_person)
    if not overwrite and any((output / name).exists() for name in tables):
        raise FileExistsError("Output exists; choose a new --output or explicitly pass --overwrite")
    output.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(output / name, index=False, encoding="utf-8-sig", float_format="%.12g")
    metadata = {
        "analysis": "v5_annotation_boundary_association_sensitivity_posthoc",
        "execution": "user-run secondary analysis; no fitting/reselection/re-scoring",
        "primary_post_event_seconds": POST_EVENT_SECONDS,
        "timely_interval": "closed [used_event_start, used_event_end + 1 s]",
        "axes": list(AXES),
        "deltas_seconds": [float(x) for x in BOUNDARY_DELTAS],
        "end_axis_moves_primary_grace_with_end": True,
        "recovery_and_annotation_invalid_flags_held_at_original_values": True,
        "effective_monitoring_time_held_at_original_formal_value": True,
        "interpretation": "post-hoc boundary-association robustness, not annotator-error prevalence",
        "inputs": {
            name: {"path": str(formal_dir / name), "sha256": _sha256(formal_dir / name)}
            for name in ("alarms_test.csv", "events_test.csv", "per_person_test.csv")
        },
        "outputs": {name: _sha256(output / name) for name in tables},
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    summary = tables["annotation_boundary_summary.csv"]
    print("Annotation-boundary sensitivity (frozen episodes; only annotation boundaries moved):")
    for model in MODELS:
        for axis in AXES:
            part = summary.loc[(summary["model"] == model) & (summary["axis"] == axis)]
            cells = [
                f"{row.delta_s:+.1f}s: hit={int(row.detected_events)}/{int(row.evaluable_events)} timely={int(row.timely_detected_events)}/{int(row.evaluable_events)}"
                for row in part.itertuples(index=False)
            ]
            print(f"  {model:>3} {axis:>5} | " + " | ".join(cells))
    print(f"Wrote {len(tables)} CSV tables and metadata.json to {output}")
    return {"tables": {name: len(frame) for name, frame in tables.items()}, "output": str(output)}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-dir", type=Path, default=FORMAL_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args.formal_dir, args.output, overwrite=args.overwrite)
    except (FileNotFoundError, ValueError, FileExistsError) as exc:
        print(f"ERROR: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
