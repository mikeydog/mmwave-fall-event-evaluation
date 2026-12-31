from __future__ import annotations

"""Shared, deterministic evaluation protocol for the v5 fall-alarm results.

This module changes EVALUATION only.  It does not train a model, construct
training labels, or rewrite any saved prediction file.

Frozen definitions (v5.timely_event_eval.1)
-------------------------------------------
* Decision opportunities are window-end timestamps spaced by 0.2 s.  A step
  within +/- 0.001 s is the normal step; any other step is a discontinuity.
* A window is eligible only when its annotation is valid, its score is finite,
  and radar is available.  Radar is available when at least one of the 40
  source frames in the 2 s window contains an observed radar frame.  A sparse
  but nonempty window remains available.  An all-missing window is unavailable.
* Every reset clears both the smoothing history and the consecutive-alarm
  counter.  Episodes are never merged across a reset, even when their
  timestamps are less than the merge gap apart.
* An episode starts at the first window above the smoothed threshold
  (the candidate), and becomes output-ready when min_alarm_windows consecutive
  above-threshold windows have been seen (the decision time).  Only episodes
  that reach the required persistence are counted as alarm episodes.
* Event association (Event Recall) uses an alarm episode's active span
  [start_time, end_time] and the extended event interval
  [event_start, event_end + 1.0 s].  Event Recall does not require the
  decision to have happened in time.  Timely Event Recall requires an
  output-ready decision_time inside that same interval.
* A false alarm is an alarm episode not associated with any known event.
* Effective Monitoring Time is 0.2 s per eligible decision opportunity.
  Ineligible windows and missing windows do not add exposure time.  The
  denominator of False Alarms per Hour is effective monitoring time.

The old helper functions remain in their original modules for reproducing
the old v3/v4 outputs.  New v5 entry points must call this module explicitly.
"""

import itertools
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd


PROTOCOL_ID = "v5.timely_event_eval.1"
GRID_FPS = 20
WINDOW_FRAMES = 40
STRIDE_FRAMES = 4
STEP_SECONDS = 4 / GRID_FPS
STEP_TOLERANCE_SECONDS = 1e-3
POST_EVENT_SECONDS = 1.0
DEFAULT_MERGE_GAP_SECONDS = 1.0

METRIC_COLUMNS = (
    "events",
    "evaluable_events",
    "not_evaluable_events",
    "detected_events",
    "event_recall",
    "timely_detected_events",
    "timely_event_recall",
    "false_alarm_episodes",
    "effective_monitoring_seconds",
    "effective_monitoring_hours",
    "false_alarms_per_hour",
    "median_candidate_delay_s",
    "median_decision_delay_s",
    "median_timely_decision_delay_s",
    "median_detection_delay_s",
)


def _as_flag(values: Sequence[bool] | np.ndarray | None, n: int) -> np.ndarray:
    if values is None:
        return np.ones(n, dtype=np.bool_)
    flag = np.asarray(values, dtype=np.bool_)
    if flag.ndim != 1 or len(flag) != n:
        raise ValueError(f"Flag length mismatch: expected {n}, got {flag.shape}")
    return flag


def _runs_of_true(values: np.ndarray) -> list[tuple[int, int]]:
    padded = np.r_[False, values, False].astype(np.int8)
    changes = np.diff(padded)
    starts = np.flatnonzero(changes == 1)
    ends = np.flatnonzero(changes == -1) - 1
    return list(zip(starts.tolist(), ends.tolist()))


def detect_alarm_episodes(
    timestamps: Sequence[float] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float,
    smooth_windows: int,
    min_alarm_windows: int,
    merge_gap_seconds: float = DEFAULT_MERGE_GAP_SECONDS,
    *,
    annotation_valid: Sequence[bool] | np.ndarray | None = None,
    radar_available: Sequence[bool] | np.ndarray | None = None,
    step_seconds: float = STEP_SECONDS,
    step_tolerance_seconds: float = STEP_TOLERANCE_SECONDS,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run causal smoothing and persistence separately inside valid segments.

    Input rows must already be in strictly increasing window-end order.  Missing
    rows are represented by omission; the timestamp jump then creates a break.
    Explicit ``annotation_valid`` and ``radar_available`` flags additionally
    reset the state while preserving the reason in the audit counters.
    """

    ts = np.asarray(timestamps, dtype=np.float64)
    raw = np.asarray(scores, dtype=np.float64)
    if ts.ndim != 1 or raw.ndim != 1 or len(ts) != len(raw):
        raise ValueError("timestamps and scores must be equal-length vectors")
    if not np.all(np.isfinite(ts)):
        raise ValueError("timestamps must be finite")
    if len(ts) > 1 and not np.all(np.diff(ts) > 0):
        raise ValueError("timestamps must be strictly increasing")
    if int(smooth_windows) != smooth_windows or smooth_windows < 1:
        raise ValueError("smooth_windows must be a positive integer")
    if int(min_alarm_windows) != min_alarm_windows or min_alarm_windows < 1:
        raise ValueError("min_alarm_windows must be a positive integer")
    if not math.isfinite(float(threshold)):
        raise ValueError("threshold must be finite")
    if not math.isfinite(float(merge_gap_seconds)) or merge_gap_seconds < 0:
        raise ValueError("merge_gap_seconds must be finite and non-negative")

    n = len(ts)
    annotation_ok = _as_flag(annotation_valid, n)
    radar_ok = _as_flag(radar_available, n)
    score_ok = np.isfinite(raw)
    eligible = annotation_ok & radar_ok & score_ok

    nonnormal_step = np.zeros(n, dtype=np.bool_)
    if n > 1:
        nonnormal_step[1:] = (
            np.abs(np.diff(ts) - float(step_seconds)) > float(step_tolerance_seconds)
        )

    audit: dict[str, Any] = {
        "protocol_id": PROTOCOL_ID,
        "input_windows": int(n),
        "eligible_windows": int(eligible.sum()),
        "excluded_windows": int((~eligible).sum()),
        "annotation_invalid_windows": int((~annotation_ok).sum()),
        "radar_unavailable_windows": int((~radar_ok).sum()),
        "radar_unavailable_with_valid_annotation_windows": int(
            (annotation_ok & ~radar_ok).sum()
        ),
        "nonfinite_score_windows": int((~score_ok).sum()),
        "nonnormal_steps": int(nonnormal_step.sum()),
        "eligible_nonnormal_steps": int((eligible & nonnormal_step).sum()),
        "effective_monitoring_seconds": float(eligible.sum() * float(step_seconds)),
        "effective_monitoring_hours": float(
            eligible.sum() * float(step_seconds) / 3600.0
        ),
        "segments": 0,
        "resets": 0,
    }
    indices = np.flatnonzero(eligible)
    if len(indices) == 0:
        return [], audit

    # Links join consecutive input rows only when both are eligible and their
    # timestamps have the normal 0.2 s cadence.  Any omitted row, invalid-label
    # row, unavailable-radar row, or irregular timestamp starts a new segment.
    linked = np.zeros(len(indices), dtype=np.bool_)
    if len(indices) > 1:
        adjacent = indices[1:] == indices[:-1] + 1
        cadence_ok = (
            np.abs(ts[indices[1:]] - ts[indices[:-1]] - float(step_seconds))
            <= float(step_tolerance_seconds)
        )
        linked[1:] = adjacent & cadence_ok
    segment_starts = np.flatnonzero(~linked)
    audit["segments"] = int(len(segment_starts))
    audit["resets"] = max(int(len(segment_starts)) - 1, 0)
    ends = np.r_[segment_starts[1:], len(indices)]

    episodes: list[dict[str, Any]] = []
    next_episode_id = 0
    weights = np.ones(int(smooth_windows), dtype=np.float64)
    persist = int(min_alarm_windows)
    for segment_id, (begin, finish) in enumerate(zip(segment_starts, ends), 1):
        segment_indices = indices[int(begin) : int(finish)]
        values = raw[segment_indices]
        length = len(values)
        if length < persist or length < persist_support(persist, int(smooth_windows)):
            # Even if there were enough raw rows, a threshold crossing and its
            # persistence can only be established after the smoother is full.
            continue
        # Trailing moving average: position j in smoothed is aligned to
        # original segment position j + smooth_windows - 1.
        smoothed = np.convolve(values, weights, mode="valid") / float(smooth_windows)
        above = smoothed >= float(threshold)
        runs = []
        for local_start, local_end in _runs_of_true(above):
            if local_end - local_start + 1 < persist:
                continue
            runs.append((local_start, local_end))

        # Merge only runs in THIS uninterrupted valid segment.  Across resets
        # the segment_id changes and merging is impossible by construction.
        merged: list[dict[str, Any]] = []
        offset = int(smooth_windows) - 1
        for local_start, local_end in runs:
            start_pos = int(local_start) + offset
            decision_pos = start_pos + persist - 1
            end_pos = int(local_end) + offset
            candidate = {
                "episode_id": next_episode_id,
                "segment_id": int(segment_id),
                "start_index": int(segment_indices[start_pos]),
                "end_index": int(segment_indices[end_pos]),
                "start_time": float(ts[segment_indices[start_pos]]),
                "end_time": float(ts[segment_indices[end_pos]]),
                "decision_index": int(segment_indices[decision_pos]),
                "decision_time": float(ts[segment_indices[decision_pos]]),
                "max_smoothed_score": float(
                    smoothed[local_start : local_end + 1].max()
                ),
                "above_threshold_windows": int(local_end - local_start + 1),
                "merged_components": 1,
            }
            if (
                merged
                and candidate["start_time"] - merged[-1]["end_time"]
                <= float(merge_gap_seconds) + 1e-12
            ):
                previous = merged[-1]
                previous["end_index"] = candidate["end_index"]
                previous["end_time"] = candidate["end_time"]
                previous["max_smoothed_score"] = max(
                    previous["max_smoothed_score"],
                    candidate["max_smoothed_score"],
                )
                previous["above_threshold_windows"] += candidate[
                    "above_threshold_windows"
                ]
                previous["merged_components"] += 1
            else:
                next_episode_id += 1
                merged.append(candidate)
        episodes.extend(merged)
    return episodes, audit


def persist_support(min_alarm_windows: int, smooth_windows: int) -> int:
    """Minimum raw-window positions needed for a complete smoothing history."""
    return int(min_alarm_windows) + int(smooth_windows) - 1


def _finite_median(values: Iterable[Any]) -> float:
    array = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(float)
    array = array[np.isfinite(array)]
    return float(np.median(array)) if len(array) else math.nan


def associate_events(
    episodes: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    *,
    post_event_seconds: float = POST_EVENT_SECONDS,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Associate confirmed alarm episodes with events and compute delays.

    Delays are signed.  A negative candidate or decision delay means that the
    corresponding alarm state existed before the annotated fall onset.  The
    timely-specific delay is always in [0, event duration + 1 s].
    """

    episode_rows = [dict(episode) for episode in episodes]
    event_rows: list[dict[str, Any]] = []
    for event in events:
        event_start = float(event["start_time"])
        event_end = float(event["end_time"])
        grace_end = event_end + float(post_event_seconds)
        evaluable = bool(event.get("evaluable", True))
        associated: list[tuple[int, Mapping[str, Any]]] = []
        for position, episode in enumerate(episode_rows):
            if (
                float(episode["start_time"]) <= grace_end + 1e-12
                and float(episode["end_time"]) >= event_start - 1e-12
            ):
                associated.append((position, episode))
                matched = list(episode.get("matched_event_keys", []))
                key = str(event["event_key"])
                if key not in matched:
                    matched.append(key)
                episode["matched_event_keys"] = matched
        candidate_times = [float(ep["start_time"]) for _, ep in associated]
        decision_times = [float(ep["decision_time"]) for _, ep in associated]
        timely_decisions = [
            float(ep["decision_time"])
            for _, ep in associated
            if event_start - 1e-12
            <= float(ep["decision_time"])
            <= grace_end + 1e-12
        ]
        detected = bool(associated)
        timely = bool(timely_decisions)
        event_rows.append(
            {
                "event_key": str(event["event_key"]),
                "event_id": event.get("event_id"),
                "recording_id": event.get("recording_id"),
                "event_start_time": event_start,
                "event_end_time": event_end,
                "event_timely_end_time": grace_end,
                "evaluable": evaluable,
                "detected": detected,
                "timely_detected": timely,
                "matched_episode_ids": ";".join(
                    str(ep["episode_id"]) for _, ep in associated
                ),
                "associated_episode_count": len(associated),
                "first_candidate_time": min(candidate_times)
                if candidate_times
                else math.nan,
                "candidate_delay_s": (
                    min(candidate_times) - event_start if candidate_times else math.nan
                ),
                "first_decision_time": min(decision_times)
                if decision_times
                else math.nan,
                "decision_delay_s": (
                    min(decision_times) - event_start if decision_times else math.nan
                ),
                "first_timely_decision_time": min(timely_decisions)
                if timely_decisions
                else math.nan,
                "timely_decision_delay_s": (
                    min(timely_decisions) - event_start
                    if timely_decisions
                    else math.nan
                ),
            }
        )
    for episode in episode_rows:
        matched = episode.get("matched_event_keys", [])
        episode["matched_event_keys"] = ";".join(str(key) for key in matched)
        episode["is_false_alarm"] = not bool(matched)
    return event_rows, episode_rows


def summarize_detection(
    event_rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
    episode_rows: Sequence[Mapping[str, Any]] | pd.DataFrame,
    effective_monitoring_seconds: float,
) -> dict[str, Any]:
    """Compute the pooled v5 metrics from per-event/per-episode rows."""

    events = (
        event_rows.copy()
        if isinstance(event_rows, pd.DataFrame)
        else pd.DataFrame(list(event_rows))
    )
    episodes = (
        episode_rows.copy()
        if isinstance(episode_rows, pd.DataFrame)
        else pd.DataFrame(list(episode_rows))
    )
    if events.empty:
        events = pd.DataFrame(
            columns=[
                "evaluable",
                "detected",
                "timely_detected",
                "candidate_delay_s",
                "decision_delay_s",
                "timely_decision_delay_s",
            ]
        )
    if episodes.empty:
        episodes = pd.DataFrame(columns=["is_false_alarm"])
    evaluable = events["evaluable"].astype(bool)
    valid = events.loc[evaluable]
    n_events = int(len(valid))
    detected_mask = valid["detected"].astype(bool)
    timely_mask = valid["timely_detected"].astype(bool)
    detected = int(detected_mask.sum())
    timely = int(timely_mask.sum())
    false_alarms = int(episodes["is_false_alarm"].astype(bool).sum())
    seconds = float(effective_monitoring_seconds)
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("effective_monitoring_seconds must be finite and non-negative")
    hours = seconds / 3600.0
    candidate_delay = _finite_median(
        valid.loc[detected_mask, "candidate_delay_s"]
    )
    decision_delay = _finite_median(
        valid.loc[detected_mask, "decision_delay_s"]
    )
    timely_decision_delay = _finite_median(
        valid.loc[timely_mask, "timely_decision_delay_s"]
    )
    return {
        "events": int(len(events)),
        "evaluable_events": n_events,
        "not_evaluable_events": int((~evaluable).sum()),
        "detected_events": detected,
        "event_recall": detected / n_events if n_events else math.nan,
        "timely_detected_events": timely,
        "timely_event_recall": timely / n_events if n_events else math.nan,
        "false_alarm_episodes": false_alarms,
        "effective_monitoring_seconds": seconds,
        "effective_monitoring_hours": hours,
        "false_alarms_per_hour": (
            false_alarms / hours if hours > 0 else math.nan
        ),
        "median_candidate_delay_s": candidate_delay,
        "median_decision_delay_s": decision_delay,
        "median_timely_decision_delay_s": timely_decision_delay,
        # Legacy consumers use this name for the first-candidate delay.
        "median_detection_delay_s": candidate_delay,
    }


def evaluate_predictions_v5(
    predictions: pd.DataFrame,
    event_lookup: Mapping[str, Sequence[Mapping[str, Any]] | pd.DataFrame],
    *,
    radar_available: Sequence[bool] | np.ndarray | None = None,
    annotation_valid: Sequence[bool] | np.ndarray | None = None,
    threshold: float,
    smooth_windows: int,
    min_alarm_windows: int,
    merge_gap_seconds: float = DEFAULT_MERGE_GAP_SECONDS,
) -> dict[str, Any]:
    """Evaluate one fixed alarm rule on saved scores, with explicit resets."""

    frame = predictions.copy()
    if radar_available is not None:
        frame["_v5_radar_available"] = _as_flag(radar_available, len(frame))
    elif "radar_available" in frame.columns:
        frame["_v5_radar_available"] = frame["radar_available"].astype(bool)
    else:
        raise ValueError(
            "radar_available is required for v5; radar-unavailable windows "
            "must not be treated as valid continuation"
        )
    if annotation_valid is not None:
        frame["_v5_annotation_valid"] = _as_flag(annotation_valid, len(frame))
    elif "annotation_valid" in frame.columns:
        frame["_v5_annotation_valid"] = frame["annotation_valid"].astype(bool)
    else:
        frame["_v5_annotation_valid"] = True
    for required in ("recording_id", "window_end_time", "score"):
        if required not in frame.columns:
            raise ValueError(f"Missing prediction column: {required}")

    episode_records: list[dict[str, Any]] = []
    event_records: list[dict[str, Any]] = []
    totals = {
        "input_windows": 0,
        "eligible_windows": 0,
        "excluded_windows": 0,
        "annotation_invalid_windows": 0,
        "radar_unavailable_windows": 0,
        "radar_unavailable_with_valid_annotation_windows": 0,
        "nonfinite_score_windows": 0,
        "nonnormal_steps": 0,
        "eligible_nonnormal_steps": 0,
        "segments": 0,
        "resets": 0,
    }
    grouped = {
        str(recording_id): group.sort_values("window_end_time")
        for recording_id, group in frame.groupby("recording_id", sort=True)
    }
    all_recordings = sorted(set(grouped) | {str(key) for key in event_lookup})
    for recording_key in all_recordings:
        group = grouped.get(recording_key)
        if group is None:
            timestamps = np.array([], dtype=float)
            scores = np.array([], dtype=float)
            radar = np.array([], dtype=bool)
            annotation = np.array([], dtype=bool)
            recording_id = recording_key
        else:
            timestamps = group["window_end_time"].to_numpy(float)
            scores = group["score"].to_numpy(float)
            radar = group["_v5_radar_available"].to_numpy(bool)
            annotation = group["_v5_annotation_valid"].to_numpy(bool)
            recording_id = recording_key
        episodes, audit = detect_alarm_episodes(
            timestamps,
            scores,
            threshold,
            smooth_windows,
            min_alarm_windows,
            merge_gap_seconds,
            annotation_valid=annotation,
            radar_available=radar,
        )
        for episode in episodes:
            episode["recording_id"] = recording_id
            episode["episode_key"] = f"{recording_id}@{episode['episode_id']}"
        for key in totals:
            totals[key] += int(audit[key])

        raw_events = event_lookup.get(recording_key, event_lookup.get(recording_id, []))
        normalized_events: list[dict[str, Any]] = []
        if isinstance(raw_events, pd.DataFrame):
            start_column = (
                "start_time" if "start_time" in raw_events.columns else "start_time_s"
            )
            end_column = (
                "end_time" if "end_time" in raw_events.columns else "end_time_s"
            )
            for event_id, row in raw_events.sort_values(start_column).iterrows():
                event_start = float(row[start_column])
                event_end = float(row[end_column])
                normalized_events.append(
                    {
                        "event_id": event_id,
                        "recording_id": recording_id,
                        "event_key": f"{recording_id}@{event_start:.9f}",
                        "start_time": event_start,
                        "end_time": event_end,
                        "evaluable": bool(row.get("evaluable", True)),
                    }
                )
        else:
            for event in raw_events:
                item = dict(event)
                if "start_time" not in item and "start_time_s" in item:
                    item["start_time"] = item["start_time_s"]
                if "end_time" not in item and "end_time_s" in item:
                    item["end_time"] = item["end_time_s"]
                item.setdefault("event_id", item.get("event_key"))
                item.setdefault("recording_id", recording_id)
                item.setdefault(
                    "event_key",
                    f"{recording_id}@{float(item['start_time']):.9f}",
                )
                normalized_events.append(item)
        matched_events, annotated_episodes = associate_events(episodes, normalized_events)
        event_records.extend(matched_events)
        episode_records.extend(annotated_episodes)

    seconds = totals["eligible_windows"] * STEP_SECONDS
    summary = summarize_detection(event_records, episode_records, seconds)
    totals["effective_monitoring_seconds"] = seconds
    totals["effective_monitoring_hours"] = seconds / 3600.0
    totals["protocol_id"] = PROTOCOL_ID
    return {
        "summary": summary,
        "events": pd.DataFrame(event_records),
        "episodes": pd.DataFrame(episode_records),
        "audit": totals,
    }


def evaluate_grid_v5(
    predictions: pd.DataFrame,
    event_lookup: Mapping[str, Sequence[Mapping[str, Any]] | pd.DataFrame],
    *,
    radar_available: Sequence[bool] | np.ndarray,
    thresholds: Sequence[float],
    smooth_windows: Sequence[int],
    min_alarm_windows: Sequence[int],
    annotation_valid: Sequence[bool] | np.ndarray | None = None,
    merge_gap_seconds: float = DEFAULT_MERGE_GAP_SECONDS,
) -> pd.DataFrame:
    """Exhaustively evaluate the fixed candidate rules under protocol v5."""

    rows: list[dict[str, Any]] = []
    for threshold, smooth, minimum in itertools.product(
        thresholds, smooth_windows, min_alarm_windows
    ):
        result = evaluate_predictions_v5(
            predictions,
            event_lookup,
            radar_available=radar_available,
            annotation_valid=annotation_valid,
            threshold=float(threshold),
            smooth_windows=int(smooth),
            min_alarm_windows=int(minimum),
            merge_gap_seconds=merge_gap_seconds,
        )
        rows.append(
            {
                "threshold": float(threshold),
                "smooth_windows": int(smooth),
                "min_alarm_windows": int(minimum),
                **result["summary"],
            }
        )
    return pd.DataFrame(rows)


def load_window_radar_availability(
    sequence_root: str | Path,
    dataset: str,
    recording_ids: Sequence[str] | np.ndarray,
    window_end_times: Sequence[float] | np.ndarray,
    *,
    window_frames: int = WINDOW_FRAMES,
    stride_frames: int = STRIDE_FRAMES,
    post_event_seconds: float = POST_EVENT_SECONDS,
) -> np.ndarray:
    """Recover window-level radar availability from the frozen source NPZs.

    Only the saved/in-memory predictions' keys are used.  No feature, label,
    score, split, or mask is changed on disk.  The returned boolean means "at
    least one observed radar frame in this window"; see the module docstring.
    """

    recordings = np.asarray(recording_ids, dtype=object)
    ends_requested = np.asarray(window_end_times, dtype=np.float64)
    if recordings.ndim != 1 or len(recordings) != len(ends_requested):
        raise ValueError("recording_ids and window_end_times must align")
    result = np.zeros(len(recordings), dtype=np.bool_)
    root = Path(sequence_root)
    for recording_id in pd.unique(recordings):
        positions = np.flatnonzero(recordings == recording_id)
        path = root / str(dataset) / f"{recording_id}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing source sequence for radar audit: {path}")
        with np.load(path) as data:
            timestamps = np.asarray(data["timestamp"], dtype=np.float64)
            observed_raw = np.asarray(data["observed_mask"], dtype=np.bool_)
            frame_observed = (
                np.any(observed_raw, axis=1)
                if observed_raw.ndim > 1
                else observed_raw
            )
            frame_valid = np.asarray(data["frame_valid"], dtype=np.bool_)
            base_binary = np.asarray(data["binary_label"], dtype=np.int8)
            starts = np.arange(
                0,
                len(timestamps) - int(window_frames) + 1,
                int(stride_frames),
                dtype=np.int64,
            )
            ends = starts + int(window_frames) - 1
            # Only a diagnostic check that the recovered grid is the frozen
            # loader grid; it never changes which rows are passed to evaluation.
            if post_event_seconds <= 0:
                raise ValueError("post_event_seconds must be positive")
            observed_prefix = np.r_[0, np.cumsum(~frame_observed, dtype=np.int64)]
            missing_count = observed_prefix[ends + 1] - observed_prefix[starts]
            available = missing_count < int(window_frames)
            all_end_times = timestamps[ends]
            order = np.argsort(all_end_times)
            sorted_ends = all_end_times[order]
            sorted_available = available[order]
            query = ends_requested[positions]
            insertion = np.searchsorted(sorted_ends, query)
            right = np.clip(insertion, 0, len(sorted_ends) - 1)
            left = np.clip(insertion - 1, 0, len(sorted_ends) - 1)
            choose_left = np.abs(query - sorted_ends[left]) <= np.abs(
                query - sorted_ends[right]
            )
            nearest = np.where(choose_left, left, right)
            delta = np.abs(query - sorted_ends[nearest])
            if np.any(delta > 1e-6):
                bad = query[delta > 1e-6][0]
                raise ValueError(
                    f"{recording_id}: window end {bad!r} does not align with source grid"
                )
            result[positions] = sorted_available[nearest]
    return result
