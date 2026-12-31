"""Three-tier evaluation on one complete raw-score archive (stage 2).

The existing ``mmadl_evaluation_protocol_v5`` and its archived results are not
modified.  This module reuses its causal alarm detector and event association,
but separates three nested window scopes:

* ``label_retained``: every frame valid AND the extended terminal label is 0/1;
* ``continuously_valid``: every frame has valid annotation, irrespective of the
  terminal activity outside the extended label support;
* ``all_candidates``: every candidate window emitted by the frozen grid.

Radar unavailability is a separate reason.  A scope selects which windows may
participate in alarm state; an unavailable radar window never does.  Effective
monitoring time is the number of scope windows that have usable radar and a
 finite score, multiplied by 0.2 s.  Only non-event, recovery-free alarms whose
 support is entirely within valid annotation count as *confirmed* false alarms.

 The primary operational FAR and the 2/hour rule-selection constraint count
 every confirmed alarm episode not associated with a known fall event.  This
 conservative budget therefore includes recovery-associated and
 annotation-indeterminate non-event alarms.  The latter are not asserted to be
 confirmed false alarms: separate confirmed-only and post-fall/recovery rates
 and counts are always exported alongside the conservative total.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

import mmadl_evaluation_protocol_v5 as protocol_v5


TIER_PROTOCOL_ID = "v5.three_scope.3"
LABEL_POST_EVENT_SECONDS = float(protocol_v5.POST_EVENT_SECONDS)
SCOPE_ORDER = ("label_retained", "continuously_valid", "all_candidates")
ALARM_CLASSES = (
    "event_associated",
    "recovery_associated",
    "annotation_indeterminate",
    "confirmed_false_alarm",
)


def _flags(values: Sequence[bool] | np.ndarray, n: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.bool_)
    if array.ndim != 1 or len(array) != n:
        raise ValueError(f"{name} must be a boolean vector of length {n}")
    return array


def annotation_mask_for_scope(
    scope: str,
    frame_valid_all: Sequence[bool] | np.ndarray,
    label_valid: Sequence[bool] | np.ndarray,
) -> np.ndarray:
    """Return the annotation participation mask, *not* radar eligibility."""

    frame_all = _flags(frame_valid_all, len(frame_valid_all), "frame_valid_all")
    labels = _flags(label_valid, len(label_valid), "label_valid")
    if len(frame_all) != len(labels):
        raise ValueError("frame_valid_all and label_valid must align")
    if scope == "label_retained":
        return frame_all & labels
    if scope == "continuously_valid":
        return frame_all.copy()
    if scope == "all_candidates":
        return np.ones(len(frame_all), dtype=np.bool_)
    raise ValueError(f"Unknown scope: {scope}")


def _terminal(values: np.ndarray, ends: np.ndarray, n_frames: int, windows: int) -> np.ndarray:
    if len(values) == n_frames:
        return np.asarray(values[ends])
    if len(values) == windows:
        return np.asarray(values)
    raise ValueError(
        f"Array of length {len(values)} is neither frame-level ({n_frames}) "
        f"nor window-level ({windows})"
    )


def extended_terminal_labels(
    timestamps: Sequence[float] | np.ndarray,
    binary_label: Sequence[int] | np.ndarray,
    recording_events: pd.DataFrame,
    starts: np.ndarray,
    ends: np.ndarray,
    post_event_seconds: float = LABEL_POST_EVENT_SECONDS,
) -> np.ndarray:
    """Return terminal labels for the frozen 1 s event-extended evidence.

    This mirrors the evidence definition in ``load_delayed_dataset`` and must
    not be confused with the NPZ ``window_label`` field, which only serializes
    the strict-label subset.  Known negatives have label 0.  A frame in
    ``[event_start, event_end + post_event_seconds)`` has label 1.  All other
    frames, including recovery/invalid frames outside that support, have
    label -1.  A positive interval takes precedence over an underlying 0.
    """

    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    base = np.asarray(binary_label, dtype=np.int8).reshape(-1)
    starts_array = np.asarray(starts, dtype=np.int64).reshape(-1)
    ends_array = np.asarray(ends, dtype=np.int64).reshape(-1)
    if len(base) != len(ts):
        raise ValueError("binary_label and timestamp must have the same frame length")
    if not np.all(np.isfinite(ts)) or np.any(np.diff(ts) <= 0):
        raise ValueError("timestamps must be finite and strictly increasing")
    if not np.any(np.isin(base, (-1, 0, 1))):
        raise ValueError("binary_label is empty or contains no valid class")
    if not np.all(np.isin(base, (-1, 0, 1))):
        raise ValueError("binary_label values must be in {-1, 0, 1}")
    if len(starts_array) != len(ends_array) or np.any(starts_array < 0):
        raise ValueError("window starts and ends must align and be non-negative")
    if np.any(ends_array < starts_array) or np.any(ends_array >= len(ts)):
        raise ValueError("window bounds fall outside the source frames")
    extension = float(post_event_seconds)
    if not math.isfinite(extension) or extension < 0:
        raise ValueError("post_event_seconds must be finite and non-negative")
    extended_positive = np.zeros(len(ts), dtype=np.bool_)
    for row in recording_events.itertuples(index=False):
        try:
            event_start = float(row.start_time_s)
            event_end = float(row.end_time_s)
        except (AttributeError, TypeError, ValueError) as exc:
            raise ValueError(
                "recording_events requires numeric start_time_s and end_time_s"
            ) from exc
        if not math.isfinite(event_start) or not math.isfinite(event_end) or event_end < event_start:
            raise ValueError("event start/end times must be finite with end >= start")
        extended_positive |= (ts >= event_start) & (ts < event_end + extension)
    extended_binary = np.full(len(ts), -1, dtype=np.int8)
    extended_binary[base == 0] = 0
    extended_binary[extended_positive] = 1
    return extended_binary[ends_array].astype(np.int8) if len(starts_array) else np.empty(0, dtype=np.int8)


def load_window_evidence(
    sequence_root: str | Path,
    dataset: str,
    recording_ids: Sequence[str] | np.ndarray,
    *,
    events: pd.DataFrame,
    post_event_seconds: float = LABEL_POST_EVENT_SECONDS,
    window_frames: int = protocol_v5.WINDOW_FRAMES,
    stride_frames: int = protocol_v5.STRIDE_FRAMES,
) -> dict[str, pd.DataFrame]:
    """Read window masks and recovery evidence from frozen source NPZ files.

    This is a read-only masks loader.  It never writes to the source data and
    never fits or predicts.  Returned rows are the complete candidate grid per
    recording, sorted by window end time.  ``label_valid`` is defined from the
    event-extended terminal label, not from the strict ``window_label`` array
    stored in the NPZ.  ``events`` must contain recording_id, start_time_s and
    end_time_s and may span several recordings.
    """

    required_events = {"recording_id", "start_time_s", "end_time_s"}
    missing_event_columns = required_events - set(events.columns)
    if missing_event_columns:
        raise ValueError(
            "events is missing columns: " + ", ".join(sorted(missing_event_columns))
        )
    evidence: dict[str, pd.DataFrame] = {}
    for recording_id in pd.unique(np.asarray(recording_ids, dtype=object)):
        path = Path(sequence_root) / str(dataset) / f"{recording_id}.npz"
        if not path.is_file():
            raise FileNotFoundError(f"Missing source sequence: {path}")
        with np.load(path) as data:
            timestamps = np.asarray(data["timestamp"], dtype=np.float64)
            binary_label = np.asarray(data["binary_label"], dtype=np.int8).reshape(-1)
            observed = np.asarray(data["observed_mask"], dtype=np.bool_)
            frame_valid = np.asarray(data["frame_valid"], dtype=np.bool_).reshape(-1)
            if len(frame_valid) != len(timestamps):
                raise ValueError(f"{recording_id}: frame_valid length mismatch")
            if observed.ndim == 0 or len(observed) != len(timestamps):
                raise ValueError(f"{recording_id}: observed_mask length mismatch")
            starts = np.arange(
                0, len(timestamps) - window_frames + 1, stride_frames, dtype=np.int64
            )
            ends = starts + window_frames - 1
            n_windows = len(starts)
            if n_windows == 0:
                raise ValueError(f"{recording_id}: recording has no candidate windows")
            # The NPZ window_* arrays are stored only for strict-label windows.
            # Validate that they lie on the fixed grid, but do not use them as
            # the three-tier evidence: that would silently remove all windows
            # outside the strict support, including 1 s event-extension rows.
            stored_starts = np.asarray(data["window_start"], dtype=np.int64).reshape(-1)
            stored_ends = np.asarray(data["window_end"], dtype=np.int64).reshape(-1)
            stored_labels = np.asarray(data["window_label"]).reshape(-1)
            if not (len(stored_starts) == len(stored_ends) == len(stored_labels)):
                raise ValueError(f"{recording_id}: inconsistent labelled-window arrays")
            positions = np.searchsorted(ends, stored_ends)
            if (
                np.any(positions >= len(ends))
                or np.any(ends[np.clip(positions, 0, len(ends) - 1)] != stored_ends)
                or np.any(starts[np.clip(positions, 0, len(ends) - 1)] != stored_starts)
            ):
                raise ValueError(f"{recording_id}: labelled windows are off the fixed grid")
            if not np.array_equal(
                stored_labels.astype(np.int64), binary_label[stored_ends].astype(np.int64)
            ):
                raise ValueError(
                    f"{recording_id}: stored strict window labels disagree with frame labels"
                )
            recording_events = events.loc[
                events["recording_id"].astype(str) == str(recording_id)
            ]
            terminal_labels = extended_terminal_labels(
                timestamps,
                binary_label,
                recording_events,
                starts,
                ends,
                post_event_seconds=post_event_seconds,
            )
            observed_per_frame = (
                np.any(observed, axis=1) if observed.ndim > 1 else observed.reshape(-1)
            )
            observed_prefix = np.r_[0, np.cumsum(~observed_per_frame, dtype=np.int64)]
            radar_available = (
                observed_prefix[ends + 1] - observed_prefix[starts]
                < window_frames
            )
            invalid_prefix = np.r_[0, np.cumsum(~frame_valid, dtype=np.int64)]
            frame_valid_all = (
                invalid_prefix[ends + 1] - invalid_prefix[starts] == 0
            )
            label_valid = terminal_labels >= 0
            recovery_frame = (
                np.asarray(data["post_fall_context"], dtype=np.bool_).reshape(-1)
                & ~np.asarray(data["fall_active"], dtype=np.bool_).reshape(-1)
                & frame_valid
            )
            is_recovery = _terminal(recovery_frame, ends, len(timestamps), n_windows)
            frame = pd.DataFrame(
                {
                    "recording_id": str(recording_id),
                    "window_end_time": timestamps[ends],
                    "frame_valid_all": frame_valid_all,
                    "label_valid": label_valid,
                    "radar_available": radar_available,
                    "is_recovery": is_recovery,
                }
            ).sort_values("window_end_time", ignore_index=True)
            if not frame["window_end_time"].is_unique:
                raise ValueError(f"{recording_id}: duplicate window end times")
            evidence[str(recording_id)] = frame
    return evidence


def _aligned_arrays(
    predictions: pd.DataFrame,
    evidence: Mapping[str, pd.DataFrame],
) -> dict[str, dict[str, np.ndarray]]:
    for column in ("recording_id", "window_end_time", "score"):
        if column not in predictions.columns:
            raise ValueError(f"Missing prediction column: {column}")
    aligned: dict[str, dict[str, np.ndarray]] = {}
    for recording_id, raw_group in predictions.groupby("recording_id", sort=True):
        key = str(recording_id)
        if key not in evidence:
            raise ValueError(f"No window evidence for recording {key}")
        group = raw_group.copy()
        group["window_end_time"] = pd.to_numeric(
            group["window_end_time"], errors="raise"
        ).astype(float)
        group = group.sort_values("window_end_time")
        ts = group["window_end_time"].to_numpy(float)
        scores = pd.to_numeric(group["score"], errors="raise").to_numpy(float)
        if not np.all(np.isfinite(ts)) or not np.all(np.diff(ts) > 0):
            raise ValueError(f"{key}: timestamps must be finite and strictly increasing")
        source = evidence[key].sort_values("window_end_time")
        expected = source["window_end_time"].to_numpy(float)
        if len(ts) != len(expected) or not np.allclose(
            ts, expected, rtol=0.0, atol=1e-7
        ):
            raise ValueError(
                f"{key}: raw scores must cover every source-grid candidate window "
                f"(scores={len(ts)}, evidence={len(expected)})"
            )
        aligned[key] = {
            "ts": ts,
            "score": scores,
            "frame_all": source["frame_valid_all"].to_numpy(bool),
            "label_valid": source["label_valid"].to_numpy(bool),
            "radar": source["radar_available"].to_numpy(bool),
            "recovery": source["is_recovery"].to_numpy(bool),
        }
    missing = set(str(key) for key in evidence) - set(aligned)
    if missing:
        raise ValueError(
            "Predictions do not cover every evidence recording: " + ", ".join(sorted(missing))
        )
    return aligned


def evaluate_scope_v5(
    predictions: pd.DataFrame,
    event_lookup: Mapping[str, Sequence[Mapping[str, Any]] | pd.DataFrame],
    evidence: Mapping[str, pd.DataFrame],
    *,
    scope: str,
    threshold: float,
    smooth_windows: int,
    min_alarm_windows: int,
    merge_gap_seconds: float = protocol_v5.DEFAULT_MERGE_GAP_SECONDS,
) -> dict[str, Any]:
    """Run causal decoding in one scope and audit every confirmed alarm."""

    if scope not in SCOPE_ORDER:
        raise ValueError(f"Unknown scope: {scope}")
    aligned = _aligned_arrays(predictions, evidence)
    episodes_all: list[dict[str, Any]] = []
    events_all: list[dict[str, Any]] = []
    recording_rows: list[dict[str, Any]] = []
    for key in sorted(aligned):
        arrays = aligned[key]
        ts = arrays["ts"]
        n = len(ts)
        scope_mask = annotation_mask_for_scope(
            scope, arrays["frame_all"], arrays["label_valid"]
        )
        broad_valid = arrays["frame_all"] & arrays["label_valid"]
        eligible = scope_mask & arrays["radar"] & np.isfinite(arrays["score"])
        episodes, _ = protocol_v5.detect_alarm_episodes(
            ts,
            arrays["score"],
            float(threshold),
            int(smooth_windows),
            int(min_alarm_windows),
            float(merge_gap_seconds),
            annotation_valid=scope_mask,
            radar_available=arrays["radar"],
        )
        for episode in episodes:
            left = int(np.searchsorted(ts, episode["start_time"] - 1e-9, side="left"))
            right = int(np.searchsorted(ts, episode["end_time"] + 1e-9, side="right"))
            episode["recording_id"] = key
            episode["episode_key"] = f"{key}@{episode['episode_id']}"
            # Recovery attribution starts only when the confirmed rule can
            # actually output an alarm, not during its unconfirmed candidate
            # lead-in.  The ongoing episode remains active through its end.
            decision_left = int(
                np.searchsorted(ts, episode["decision_time"] - 1e-9, side="left")
            )
            episode["overlaps_recovery"] = bool(
                np.any(arrays["recovery"][decision_left:right])
            )
            episode["overlaps_annotation_invalid"] = bool(
                np.any(~broad_valid[left:right])
            )
        raw_events = event_lookup.get(key, [])
        normalized: list[dict[str, Any]] = []
        if isinstance(raw_events, pd.DataFrame):
            start_column = "start_time" if "start_time" in raw_events.columns else "start_time_s"
            end_column = "end_time" if "end_time" in raw_events.columns else "end_time_s"
            for event_id, row in raw_events.sort_values(start_column).iterrows():
                start = float(row[start_column])
                normalized.append(
                    {
                        "event_id": row["event_id"] if "event_id" in raw_events.columns else event_id,
                        "recording_id": key,
                        "event_key": f"{key}@{start:.9f}",
                        "start_time": start,
                        "end_time": float(row[end_column]),
                        "evaluable": bool(row.get("evaluable", True)),
                    }
                )
        else:
            for event in raw_events:
                item = dict(event)
                start = float(item.get("start_time", item.get("start_time_s")))
                end = float(item.get("end_time", item.get("end_time_s")))
                item["start_time"], item["end_time"] = start, end
                item.setdefault("event_id", item.get("event_key"))
                item.setdefault("recording_id", key)
                item.setdefault("event_key", f"{key}@{start:.9f}")
                normalized.append(item)
        matched_events, associated = protocol_v5.associate_events(episodes, normalized)
        for episode in associated:
            if str(episode.get("matched_event_keys", "")):
                alarm_class = "event_associated"
            elif episode["overlaps_recovery"]:
                alarm_class = "recovery_associated"
            elif episode["overlaps_annotation_invalid"]:
                alarm_class = "annotation_indeterminate"
            else:
                alarm_class = "confirmed_false_alarm"
            episode["alarm_class"] = alarm_class
            episode["is_confirmed_false_alarm"] = alarm_class == "confirmed_false_alarm"
            # Base v5 is_false_alarm means "not associated with a known fall".
            # It remains the conservative budget numerator: recovery and
            # annotation-indeterminate episodes also count until evidence shows
            # they belong to a fall event.  Confirmed-only metrics are separate.
        episodes_all.extend(associated)
        events_all.extend(matched_events)
        recording_rows.append(
            {
                "recording_id": key,
                "scope": scope,
                "scope_windows": int(scope_mask.sum()),
                "radar_available_scope_windows": int((scope_mask & arrays["radar"]).sum()),
                "radar_unavailable_scope_windows": int((scope_mask & ~arrays["radar"]).sum()),
                "eligible_windows": int(eligible.sum()),
                "nonfinite_score_windows": int((scope_mask & ~np.isfinite(arrays["score"])).sum()),
                "effective_monitoring_seconds": float(eligible.sum() * protocol_v5.STEP_SECONDS),
                "effective_monitoring_hours": float(
                    eligible.sum() * protocol_v5.STEP_SECONDS / 3600.0
                ),
                "recovery_annotation_windows_in_scope": int(
                    (scope_mask & arrays["recovery"]).sum()
                ),
                "broad_label_invalid_windows_in_scope": int(
                    (scope_mask & ~broad_valid).sum()
                ),
            }
        )

    episode_frame = pd.DataFrame(episodes_all)
    if episode_frame.empty:
        episode_frame = pd.DataFrame(
            columns=[
                "recording_id", "episode_key", "alarm_class",
                "is_confirmed_false_alarm", "overlaps_recovery",
                "overlaps_annotation_invalid",
            ]
        )
    else:
        for column in ("is_confirmed_false_alarm", "overlaps_recovery", "overlaps_annotation_invalid"):
            episode_frame[column] = episode_frame[column].astype(bool)
    recording_frame = pd.DataFrame(recording_rows)
    effective_seconds = float(recording_frame["effective_monitoring_seconds"].sum())
    effective_hours = effective_seconds / 3600.0
    summary = protocol_v5.summarize_detection(
        events_all, episode_frame.copy(), effective_seconds
    )
    counts = episode_frame["alarm_class"].value_counts()
    confirmed = int(counts.get("confirmed_false_alarm", 0))
    recovery = int(counts.get("recovery_associated", 0))
    indeterminate = int(counts.get("annotation_indeterminate", 0))
    summary.update(
        {
            "tier_protocol_id": TIER_PROTOCOL_ID,
            "scope": scope,
            "scope_windows": int(recording_frame["scope_windows"].sum()),
            "radar_unavailable_in_scope_windows": int(
                recording_frame["radar_unavailable_scope_windows"].sum()
            ),
            "all_alarm_episodes": int(len(episode_frame)),
            "event_associated_episodes": int(counts.get("event_associated", 0)),
            "recovery_associated_alarms": recovery,
            "annotation_indeterminate_alarms": indeterminate,
            "confirmed_false_alarms": confirmed,
            "confirmed_false_alarms_per_hour": (
                float(confirmed / effective_hours) if effective_hours else math.nan
            ),
            "known_non_event_false_alarms": confirmed + recovery,
            "known_non_event_false_alarms_per_hour": (
                float((confirmed + recovery) / effective_hours)
                if effective_hours
                else math.nan
            ),
            "indeterminate_share_of_non_event_alarms": (
                float(indeterminate / summary["false_alarm_episodes"])
                if summary["false_alarm_episodes"]
                else math.nan
            ),
            "episodes_overlapping_recovery": int(episode_frame["overlaps_recovery"].sum()),
            "episodes_overlapping_annotation_invalid": int(
                episode_frame["overlaps_annotation_invalid"].sum()
            ),
        }
    )
    return {
        "summary": summary,
        "events": pd.DataFrame(events_all),
        "episodes": episode_frame,
        "recording_audit": recording_frame.sort_values("recording_id", ignore_index=True),
    }


def evaluate_grid_scoped_v5(
    predictions: pd.DataFrame,
    event_lookup: Mapping[str, Sequence[Mapping[str, Any]] | pd.DataFrame],
    evidence: Mapping[str, pd.DataFrame],
    *,
    scope: str,
    thresholds: Sequence[float],
    smooth_windows: Sequence[int],
    min_alarm_windows: Sequence[int],
    merge_gap_seconds: float = protocol_v5.DEFAULT_MERGE_GAP_SECONDS,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for threshold, smooth, minimum in itertools.product(
        thresholds, smooth_windows, min_alarm_windows
    ):
        result = evaluate_scope_v5(
            predictions,
            event_lookup,
            evidence,
            scope=scope,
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
