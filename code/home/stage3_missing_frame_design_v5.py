"""Stage-3 missing-frame interventions; pure design and audit functions.

No model is fitted, no source file is modified, and no real experiment runs at
import time.  A deletion acts only on the *observed mask*.  Timestamps,
annotation validity, radar availability and the source-grid windows stay
unchanged.  Consequently any performance change is attributable to the
summary features seeing fewer observations, not to redefining an event.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from mmadl_evaluation_protocol_v5 import GRID_FPS

POSITION_OFFSETS_SECONDS = (-1.0, 0.0, 1.0, 2.0)
PHASE_OFFSETS_SECONDS = (0.0, 0.1, 0.2)
OBSERVED_FRAME_COUNTS = (5, 10, 15, 20)
FIXED_TIME_DURATION_SECONDS = 1.0
MISSING_FRAME_MODELS = ("hgb", "rf", "xgb")
FROZEN_SEED = 42
FROZEN_BUDGET_PER_HOUR = 2.0
PRIMARY_SCOPE = "continuously_valid"
FRAME_STEP_SECONDS = 1.0 / GRID_FPS  # 0.05 s frame spacing; not the 0.2 s window stride


@dataclass(frozen=True)
class Condition:
    condition_id: str
    kind: str  # clean | position_count | fixed_time
    position_offset_s: float | None
    phase_offset_s: float | None
    requested_observed_frames: int | None
    fixed_duration_s: float | None

    @property
    def target_offset_s(self) -> float | None:
        if self.position_offset_s is None or self.phase_offset_s is None:
            return None
        return float(self.position_offset_s + self.phase_offset_s)

    @property
    def families(self) -> str:
        if self.kind == "position_count":
            text = "position_x_count"
            if self.requested_observed_frames == 20:
                text += ";fixed_count_alias"
            return text
        return self.kind


def _fmt(value: float) -> str:
    return f"{value:+.1f}" if value else "0.0"


def condition_id(kind: str, position: float | None, phase: float | None,
                 requested: int | None = None, duration: float | None = None) -> str:
    if kind == "clean":
        return "clean"
    prefix = f"pos_{_fmt(float(position))}s__phase_{float(phase):.1f}s"
    if kind == "position_count":
        return f"{prefix}__k{int(requested)}"
    if kind == "fixed_time":
        return f"{prefix}__fixed_{float(duration):.1f}s"
    raise ValueError(f"Unknown condition kind: {kind}")


def canonical_conditions() -> tuple[Condition, ...]:
    """The 61 unique HGB conditions: clean + 48 count + 12 fixed-time.

    The RF/XGB fixed-count-20 experiment is not a new numerical condition: it
    is exactly ``position_count`` with requested frames=20.  We therefore keep
    one canonical ID and one scores column for each unique intervention.
    """
    rows: list[Condition] = [Condition("clean", "clean", None, None, None, None)]
    for position in POSITION_OFFSETS_SECONDS:
        for phase in PHASE_OFFSETS_SECONDS:
            for count in OBSERVED_FRAME_COUNTS:
                rows.append(
                    Condition(
                        condition_id("position_count", position, phase, requested=count),
                        "position_count", position, phase, count, None,
                    )
                )
    for position in POSITION_OFFSETS_SECONDS:
        for phase in PHASE_OFFSETS_SECONDS:
            rows.append(
                Condition(
                    condition_id("fixed_time", position, phase, duration=FIXED_TIME_DURATION_SECONDS),
                    "fixed_time", position, phase, None, FIXED_TIME_DURATION_SECONDS,
                )
            )
    if len(rows) != 61 or len({row.condition_id for row in rows}) != 61:
        raise AssertionError("The canonical HGB design must contain 61 unique IDs")
    return tuple(rows)


def conditions_for_model(model: str) -> tuple[Condition, ...]:
    model = model.lower()
    all_conditions = canonical_conditions()
    if model == "hgb":
        return all_conditions
    if model in ("rf", "xgb"):
        selected = tuple(
            row for row in all_conditions
            if row.kind == "clean"
            or (row.kind == "position_count" and row.requested_observed_frames == 20)
        )
        if len(selected) != 13:
            raise AssertionError("RF/XGB missing-frame design must contain 13 conditions")
        return selected
    raise ValueError("Only hgb, rf and xgb have stage-3 missing-frame conditions")


def catalog_rows() -> list[dict[str, Any]]:
    """Inventory of requested experiments, including explicit RF/XGB aliases."""
    rows: list[dict[str, Any]] = []
    for condition in canonical_conditions():
        included = ["hgb"]
        if condition.kind == "clean" or (
            condition.kind == "position_count" and condition.requested_observed_frames == 20
        ):
            included.extend(["rf", "xgb"])
        rows.append(
            {
                "condition_id": condition.condition_id,
                "kind": condition.kind,
                "families": condition.families,
                "position_offset_s": condition.position_offset_s,
                "phase_offset_s": condition.phase_offset_s,
                "target_offset_s": condition.target_offset_s,
                "requested_observed_frames": condition.requested_observed_frames,
                "fixed_duration_s": condition.fixed_duration_s,
                "executed_for_models": ";".join(included),
                "rf_xgb_fixed_count_alias": bool(
                    condition.kind == "position_count"
                    and condition.requested_observed_frames == 20
                ),
            }
        )
    return rows


def _audit_for_event(
    *,
    event_index: Any,
    event: Any,
    recording_id: str,
    subject_id: str | None,
    room_id: str | None,
    condition: Condition,
    timestamps: np.ndarray,
    baseline_observed: np.ndarray,
    selected: np.ndarray,
) -> dict[str, Any]:
    start = float(event.start_time_s)
    end = float(event.end_time_s)
    target = start + float(condition.target_offset_s)
    count = int(len(selected))
    if count:
        first_ns = float(timestamps[selected[0]])
        last_ns = float(timestamps[selected[-1]])
        span = float(last_ns - first_ns)
        during = selected[(timestamps[selected] >= start) & (timestamps[selected] < end)]
        before = int(np.sum(timestamps[selected] < start))
        after = int(count - len(during) - before)
        # Discrete support is one grid interval wider than the timestamp span.
        overlap_s = max(0.0, min(end, last_ns + FRAME_STEP_SECONDS) - max(start, first_ns))
    else:
        first_ns = last_ns = span = float("nan")
        before = after = 0
        during = np.array([], dtype=np.int64)
        overlap_s = 0.0
    requested = condition.requested_observed_frames
    return {
        "condition_id": condition.condition_id,
        "kind": condition.kind,
        "position_offset_s": condition.position_offset_s,
        "phase_offset_s": condition.phase_offset_s,
        "target_time_s": target,
        "requested_observed_frames": requested,
        "fixed_duration_s": condition.fixed_duration_s,
        "event_id": event_index,
        "event_key": f"{recording_id}@{start:.9f}",
        "recording_id": recording_id,
        "subject_id": subject_id if subject_id is not None else str(event.get("subject_id", "")),
        "room_id": room_id if room_id is not None else str(event.get("room_id", "")),
        "event_start_time_s": start,
        "event_end_time_s": end,
        "event_duration_s": float(end - start),
        "removed_observed_frames": count,
        "requested_count_met": bool(count == requested) if requested is not None else True,
        "removed_first_time_s": first_ns,
        "removed_last_time_s": last_ns,
        "removed_time_span_s": span,
        "removed_before_fall_frames": before,
        "removed_during_fall_frames": int(len(during)),
        "removed_after_fall_frames": int(after),
        "overlap_fraction_of_removed": float(len(during) / count) if count else 0.0,
        "removed_support_overlap_with_fall_s": float(overlap_s),
        "grid_frames_in_requested_fixed_window": (
            int(np.sum((timestamps >= target) & (timestamps < target + float(condition.fixed_duration_s))))
            if condition.kind == "fixed_time" else None
        ),
    }


def apply_condition_to_recording(
    timestamps: np.ndarray,
    observed_mask: np.ndarray,
    recording_events: pd.DataFrame,
    condition: Condition,
    *,
    recording_id: str,
    subject_id: str | None = None,
    room_id: str | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Return masked observations and one audit row per event.

    For ``position_count`` K we remove the first K *currently observed* frames
    whose timestamp is >= fall start + position + phase.  For ``fixed_time`` we
    remove every currently observed frame in the half-open interval
    [target, target + 1.0 s).  No interpolation or relabelling is performed.
    Events are evaluated against the same clean mask.  The returned mask is
    their union, so overlapping event targets do not double-count removals.
    """
    ts = np.asarray(timestamps, dtype=np.float64)
    baseline = np.asarray(observed_mask, dtype=np.bool_)
    if ts.ndim != 1 or baseline.shape != ts.shape:
        raise ValueError("timestamps and observed_mask must be equal-length 1-D arrays")
    if baseline.dtype != np.bool_:
        raise TypeError("observed_mask must be boolean")
    if len(ts) > 1 and not np.all(np.diff(ts) > 0):
        raise ValueError("timestamps must be strictly increasing")
    if condition.kind == "clean":
        return baseline.copy(), []
    if condition.kind not in ("position_count", "fixed_time"):
        raise ValueError(f"Unknown condition kind: {condition.kind}")
    result = baseline.copy()
    rows: list[dict[str, Any]] = []
    for event_index, event in recording_events.iterrows():
        target = float(event["start_time_s"]) + float(condition.target_offset_s)
        if condition.kind == "position_count":
            candidates = np.flatnonzero(baseline & (ts >= target))
            selected = candidates[: int(condition.requested_observed_frames)]
        else:
            selected = np.flatnonzero(
                baseline
                & (ts >= target)
                & (ts < target + float(condition.fixed_duration_s))
            )
        result[selected] = False  # subset of baseline=True by construction
        rows.append(
            _audit_for_event(
                event_index=event_index,
                event=event,
                recording_id=recording_id,
                subject_id=subject_id,
                room_id=room_id,
                condition=condition,
                timestamps=ts,
                baseline_observed=baseline,
                selected=selected,
            )
        )
    return result, rows


def summarize_deletions(audit: pd.DataFrame, condition: Condition) -> dict[str, Any]:
    """Audit what was actually removed, including any finite-sample shortfall."""
    n = int(len(audit))
    if n == 0:
        raise ValueError("Expected one deletion-audit row per targeted test event")
    removed = audit["removed_observed_frames"].astype(int)
    spans = audit["removed_time_span_s"].astype(float)
    nonempty = spans.notna()
    overlap = audit["removed_support_overlap_with_fall_s"].astype(float)
    requested = condition.requested_observed_frames
    shortfall = int((~audit["requested_count_met"].astype(bool)).sum()) if requested is not None else 0
    return {
        "audit_events": n,
        "removed_observed_frames_total": int(removed.sum()),
        "removed_observed_frames_min": int(removed.min()),
        "removed_observed_frames_max": int(removed.max()),
        "removed_observed_frames_mean": float(removed.mean()),
        "events_meeting_requested_count": int(n - shortfall) if requested is not None else None,
        "events_with_count_shortfall": shortfall if requested is not None else None,
        "removed_time_span_min_s": float(spans[nonempty].min()) if nonempty.any() else float("nan"),
        "removed_time_span_max_s": float(spans[nonempty].max()) if nonempty.any() else float("nan"),
        "removed_time_span_median_s": float(spans[nonempty].median()) if nonempty.any() else float("nan"),
        "removed_frames_during_fall_total": int(audit["removed_during_fall_frames"].sum()),
        "removed_frames_before_fall_total": int(audit["removed_before_fall_frames"].sum()),
        "removed_frames_after_fall_total": int(audit["removed_after_fall_frames"].sum()),
        "events_with_removal_overlapping_fall": int((audit["removed_during_fall_frames"] > 0).sum()),
        "mean_overlap_fraction_of_removed": float(audit["overlap_fraction_of_removed"].mean()),
        "max_removed_support_overlap_with_fall_s": float(overlap.max()),
    }
