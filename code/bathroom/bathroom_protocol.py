"""Frozen, label-blind scoring and event-level measurement rules for protocol v1.

This module contains synthetic-testable primitives only.  Real dataset matrices
are read exclusively by run_hgb_replication.py in the user's Python environment.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Sequence
import numpy as np

PROTOCOL_ID = "bathroom-fall-replication-v1"
PROTOCOL_DATE = "2026-12-27"
DATASET_DOI = "10.5281/zenodo.23087458"

FPS = 20
STEP_FRAMES = 4
WINDOW_FRAMES = 40
STEP_S = STEP_FRAMES / FPS
WINDOW_S = WINDOW_FRAMES / FPS
FIRST_SCORE_FRAME_INDEX = WINDOW_FRAMES       # 1-based frame 41, t=2.0 s
RANGE_BINS = 51
DOPPLER_BINS = 128
POOL_RANGE_GROUPS = 6
POOL_DOPPLER_GROUPS = 8
POOL_CELLS = POOL_RANGE_GROUPS * POOL_DOPPLER_GROUPS
FEATURE_DIM = 2 * POOL_CELLS

DELTA_MAIN = 1.0
DELTA_SHORT = 0.5
BUDGET_NON_EVENT_PER_HOUR = 2.0
THRESHOLDS = tuple(round(0.10 + 0.05 * k, 2) for k in range(18))
SMOOTHING_SCORES = (1, 3, 5)
MIN_RUNS = (1, 2, 3)

HGB_PARAMS = {
    "learning_rate": 0.06,
    "max_iter": 250,
    "max_leaf_nodes": 31,
    "l2_regularization": 1.0,
    "class_weight": "balanced",
    "early_stopping": False,
    "random_state": 42,
}

ACTION_FALL = "Fall down"
ACTION_LYING = "Lying posture"
ACTION_GETUP = "Fall down and get up"
ACTION_STANDING = "Standing posture"

QC_EXCLUDED_RECORD = "TOP_SPRAY/0shower_fall_front_p01_run01"

ROLE_MAP = {
    "开发训练": "train",
    "开发验证": "validation",
    "受试者留出测试": "test_p02",
    "下蹲负对照": "negative_p03",
    "空场负对照": "negative_empty",
    "排除于有监督评价": "excluded_unlabeled",
}


@dataclass(frozen=True)
class FallEvent:
    record: str
    participant: str
    event_no_in_record: int
    start: float
    end: float
    role: str = ""


@dataclass(frozen=True)
class AlarmEpisode:
    record: str
    episode_no: int
    run_start_score_index: int
    run_end_score_index: int
    ready_score_index: int
    ready_time: float
    last_active_time: float
    coverage_end: float
    n_active_scores: int

    def as_row(self) -> dict:
        return asdict(self)


def build_score_times(n_frames: int) -> tuple[np.ndarray, np.ndarray]:
    """Zero-based frame indices 40,44,... and their 20 Hz timestamps."""
    if isinstance(n_frames, (bool, np.bool_)) or int(n_frames) != n_frames:
        raise ValueError("n_frames must be an integer")
    n_frames = int(n_frames)
    if n_frames < 0:
        raise ValueError("n_frames must be non-negative")
    if n_frames <= FIRST_SCORE_FRAME_INDEX:
        idx = np.empty(0, dtype=np.int64)
    else:
        idx = np.arange(FIRST_SCORE_FRAME_INDEX, n_frames, STEP_FRAMES, dtype=np.int64)
    return idx, idx.astype(np.float64) / float(FPS)


def trailing_mean(scores: np.ndarray, smoothing: int) -> np.ndarray:
    """Causal trailing moving average, with NaN until `smoothing` scores exist."""
    x = np.asarray(scores, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    if smoothing < 1 or int(smoothing) != smoothing:
        raise ValueError("smoothing must be a positive integer")
    if not np.all(np.isfinite(x)):
        raise ValueError("scores contain non-finite values")
    s = int(smoothing)
    out = np.full(x.shape, np.nan, dtype=np.float64)
    if len(x) and s <= len(x):
        c = np.concatenate(([0.0], np.cumsum(x, dtype=np.float64)))
        out[s - 1 :] = (c[s:] - c[:-s]) / float(s)
    return out


def decode_alarm_episodes(
    scores: np.ndarray,
    times: np.ndarray,
    threshold: float,
    smoothing: int,
    min_run: int,
    record: str = "",
) -> list[AlarmEpisode]:
    """Decode a record independently; never joins alarms across a gap/reset.

    A run of qualifying smoothed scores of length >= min_run starts an alarm
    episode at the score index where the min_run-th score arrives.  Its
    coverage starts at that ready time and lasts through one sampling interval
    after the last qualifying score.  Gaps always separate episodes.
    """
    x = np.asarray(scores, dtype=np.float64)
    t = np.asarray(times, dtype=np.float64)
    if x.ndim != 1 or t.shape != x.shape:
        raise ValueError("scores and times must be matching 1-D arrays")
    if len(t) > 1 and not np.all(np.diff(t) > 0):
        raise ValueError("score times must be strictly increasing")
    if min_run < 1 or int(min_run) != min_run:
        raise ValueError("min_run must be a positive integer")
    sm = trailing_mean(x, smoothing)
    active = np.isfinite(sm) & (sm >= float(threshold))
    episodes: list[AlarmEpisode] = []
    i, n = 0, len(active)
    m = int(min_run)
    while i < n:
        if not active[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and active[j + 1]:
            j += 1
        if j - i + 1 >= m:
            r = i + m - 1
            episodes.append(
                AlarmEpisode(
                    record=record,
                    episode_no=len(episodes) + 1,
                    run_start_score_index=int(i),
                    run_end_score_index=int(j),
                    ready_score_index=int(r),
                    ready_time=float(t[r]),
                    last_active_time=float(t[j]),
                    coverage_end=float(t[j] + STEP_S),
                    n_active_scores=int(j - i + 1),
                )
            )
        i = j + 1
    return episodes


def overlaps_closed(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    """Closed-interval intersection with a small float tolerance."""
    tol = 1e-9
    return max(a_start, b_start) <= min(a_end, b_end) + tol


def event_is_timely(event: FallEvent, episodes: Sequence[AlarmEpisode], delta: float) -> bool:
    """First output-ready time lies in the closed [onset, end + delta] window."""
    lo = float(event.start) - 1e-9
    hi = float(event.end) + float(delta) + 1e-9
    return any(lo <= ep.ready_time <= hi for ep in episodes)


def associate_episodes_with_events(
    events: Sequence[FallEvent], episodes: Sequence[AlarmEpisode], delta: float
) -> tuple[set[int], list[FallEvent]]:
    """Associate by any temporal overlap of an episode coverage with the event window.

    This association rule is used for validation event recall and for the
    prespecified primary attribution at delta=1 s.  It is deliberately
    different from the first-ready timing rule in event_is_timely.
    """
    assoc: set[int] = set()
    hit_events: list[FallEvent] = []
    for ev in events:
        hit = False
        for k, ep in enumerate(episodes):
            if overlaps_closed(ep.ready_time, ep.coverage_end, ev.start, ev.end + delta):
                assoc.add(k)
                hit = True
        if hit:
            hit_events.append(ev)
    return assoc, hit_events


def score_exposure_hours(score_counts: Iterable[int]) -> float:
    """Decision-time exposure: every actually produced score contributes 0.2 s."""
    return float(sum(int(n) for n in score_counts)) * STEP_S / 3600.0


def timing_summary(
    events: Sequence[FallEvent], episodes: Sequence[AlarmEpisode], delta: float
) -> dict:
    flags = [event_is_timely(e, episodes, delta) for e in events]
    n = len(events)
    h = int(sum(flags))
    return {"delta_s": float(delta), "N": n, "H": h, "recall": (h / n if n else None), "flags": flags}


def paired_timing_sensitivity(
    events: Sequence[FallEvent],
    episodes: Sequence[AlarmEpisode],
    delta_main: float = DELTA_MAIN,
    delta_short: float = DELTA_SHORT,
) -> dict:
    if delta_short > delta_main:
        raise ValueError("short deadline must not exceed main deadline")
    wide = timing_summary(events, episodes, delta_main)
    short = timing_summary(events, episodes, delta_short)
    if wide["N"] != short["N"]:
        raise AssertionError("paired timing analyses must use exactly the same events")
    if wide["H"] < short["H"]:
        raise AssertionError("a wider deadline cannot reduce the timely hit count")
    n = wide["N"]
    return {
        "N": n,
        "H_main": wide["H"],
        "H_short": short["H"],
        "recall_main_percent": (100.0 * wide["H"] / n if n else None),
        "recall_short_percent": (100.0 * short["H"] / n if n else None),
        "difference_main_minus_short_pp": (100.0 * (wide["H"] - short["H"]) / n if n else None),
        "main_flags": wide["flags"],
        "short_flags": short["flags"],
    }


def pool_rd_magnitude(
    magnitude_chunk: np.ndarray,
    range_groups: int = POOL_RANGE_GROUPS,
    doppler_groups: int = POOL_DOPPLER_GROUPS,
) -> np.ndarray:
    """Causal log-amplitude spatial pooling: frames x 6 range x 8 Doppler.

    `magnitude_chunk` is abs(RD) with shape [frames, range-bin, Doppler-bin].
    Pooling partitions are deterministic `np.array_split` groups, not bins
    inferred from data.  No temporal statistics are computed here.
    """
    a = np.asarray(magnitude_chunk)
    if a.ndim != 3 or a.shape[1] != RANGE_BINS or a.shape[2] != DOPPLER_BINS:
        raise ValueError(f"expected [frames,{RANGE_BINS},{DOPPLER_BINS}], got {a.shape}")
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError("magnitude must be finite and non-negative")
    lg = np.log1p(a.astype(np.float32, copy=False))
    r_groups = np.array_split(np.arange(RANGE_BINS), range_groups)
    d_groups = np.array_split(np.arange(DOPPLER_BINS), doppler_groups)
    rs = np.array([g[0] for g in r_groups], dtype=np.int64)
    ds = np.array([g[0] for g in d_groups], dtype=np.int64)
    rc = np.array([len(g) for g in r_groups], dtype=np.float32)
    dc = np.array([len(g) for g in d_groups], dtype=np.float32)
    # np.add.reduceat sums each group from its start to the next start - 1.
    rm = np.add.reduceat(lg, rs, axis=1) / rc[None, :, None]
    pooled = np.add.reduceat(rm, ds, axis=2) / dc[None, None, :]
    return np.ascontiguousarray(pooled, dtype=np.float32)


def extract_window_features(
    pooled_frames: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return features, zero-based score frame indices, and score times.

    Each feature vector concatenates the temporal mean of all 48 pooled log
    amplitudes followed by their population standard deviation (ddof=0), over
    the 40 observed frames ending at and including each score frame.  The
    first scored window uses zero-based frames 1..40 (one-based 2..41).
    """
    p = np.asarray(pooled_frames)
    if p.ndim != 3 or p.shape[1:] != (POOL_RANGE_GROUPS, POOL_DOPPLER_GROUPS):
        raise ValueError("pooled_frames must have shape [frames,6,8]")
    if not np.all(np.isfinite(p)):
        raise ValueError("pooled_frames contain non-finite values")
    idx, times = build_score_times(len(p))
    flat = p.reshape(len(p), POOL_CELLS).astype(np.float64, copy=False)
    if len(idx) == 0:
        return np.empty((0, FEATURE_DIM), dtype=np.float32), idx, times
    feats = np.empty((len(idx), FEATURE_DIM), dtype=np.float32)
    for k, end in enumerate(idx):
        win = flat[end - WINDOW_FRAMES + 1 : end + 1]
        if len(win) != WINDOW_FRAMES or int(end) < WINDOW_FRAMES:
            raise AssertionError("invalid trailing window index")
        mean = np.mean(win, axis=0)
        std = np.std(win, axis=0, ddof=0)
        feats[k, :POOL_CELLS] = mean
        feats[k, POOL_CELLS:] = std
    return feats, idx, times


def merge_intervals(intervals: Iterable[tuple[float, float]], gap_tol: float = 1e-9) -> list[tuple[float, float]]:
    """Union of closed intervals, merging touching/overlapping intervals."""
    xs = sorted((float(a), float(b)) for a, b in intervals if b >= a)
    out: list[list[float]] = []
    for a, b in xs:
        if not out or a > out[-1][1] + gap_tol:
            out.append([a, b])
        else:
            out[-1][1] = max(out[-1][1], b)
    return [(a, b) for a, b in out]


def overlaps_any(start: float, end: float, intervals: Iterable[tuple[float, float]]) -> bool:
    return any(overlaps_closed(start, end, a, b) for a, b in intervals)


def wholly_covered(start: float, end: float, merged: Sequence[tuple[float, float]], tol: float = 1e-7) -> bool:
    """Whether [start,end] is contained in the union of merged closed intervals."""
    for a, b in merged:
        if a <= start + tol and end <= b + tol:
            return True
    return False


def post_fall_recovery_intervals(
    intervals: Sequence[dict], include_lying: bool = True
) -> list[tuple[float, float]]:
    """Prespecified post-fall lying/get-up intervals for recovery attribution.

    For each annotated fall, consider lying and/or get-up actions from that
    fall's onset until the earliest of: the next fall onset, the next standing
    annotation starting at/after the fall end, or the last annotated time.
    This is an offline alarm-attribution annotation, not an online detector
    and not an estimate of recovery physiology.
    """
    norm = sorted(
        [
            {
                "start": float(x["start_s"]),
                "end": float(x["end_s"]),
                "action": canonical_action_name(x["action"]),
            }
            for x in intervals
        ],
        key=lambda z: (z["start"], z["end"]),
    )
    if not norm:
        return []
    falls = [z for z in norm if z["action"] == ACTION_FALL]
    stand_starts = sorted(z["start"] for z in norm if z["action"] == ACTION_STANDING)
    record_last = max(z["end"] for z in norm)
    wanted = {ACTION_GETUP} | ({ACTION_LYING} if include_lying else set())
    out: list[tuple[float, float]] = []
    for ev in falls:
        f0, f1 = ev["start"], ev["end"]
        next_falls = [z["start"] for z in falls if z["start"] > f0 + 1e-9]
        next_st = [s for s in stand_starts if s >= f1 - 1e-9]
        bounds = next_falls + next_st + [record_last]
        upper = min(bounds) if bounds else record_last
        if upper <= f0:
            continue
        for z in norm:
            if z["action"] not in wanted:
                continue
            if z["end"] > f0 + 1e-9 and z["start"] < upper - 1e-9:
                lo, hi = max(z["start"], f0), min(z["end"], upper)
                if hi > lo + 1e-9:
                    out.append((lo, hi))
    return merge_intervals(out)


def canonical_action_name(x: str) -> str:
    s = " ".join(str(x).strip().split())
    lookup = {a.casefold(): a for a in (ACTION_FALL, ACTION_LYING, ACTION_GETUP, ACTION_STANDING)}
    return lookup.get(s.casefold(), s)


def attribute_alarm_episodes(
    episodes: Sequence[AlarmEpisode],
    events: Sequence[FallEvent],
    action_intervals: Sequence[dict],
    delta: float = DELTA_MAIN,
) -> tuple[list[dict], set[int]]:
    """Classify fixed episodes; returns per-episode rows and event-associated indices."""
    assoc, _ = associate_episodes_with_events(events, episodes, delta)
    recovery_primary = post_fall_recovery_intervals(action_intervals, include_lying=True)
    recovery_getup = post_fall_recovery_intervals(action_intervals, include_lying=False)
    annotated_union = merge_intervals(
        (float(x["start_s"]), float(x["end_s"])) for x in action_intervals
    )
    rows: list[dict] = []
    for k, ep in enumerate(episodes):
        is_event = k in assoc
        is_recovery_any = (not is_event) and overlaps_any(ep.ready_time, ep.coverage_end, recovery_primary)
        is_getup = (not is_event) and overlaps_any(ep.ready_time, ep.coverage_end, recovery_getup)
        covered = wholly_covered(ep.ready_time, ep.coverage_end, annotated_union)
        if is_event:
            category = "event_associated"
        elif is_recovery_any:
            category = "recovery_associated"
        elif not covered:
            category = "annotation_indeterminate"
        else:
            category = "confirmed_false_alarm"
        row = ep.as_row()
        row.update(
            category=category,
            is_non_event=not is_event,
            overlaps_getup_recovery=bool(is_getup),
            active_interval_wholly_annotated=bool(covered),
        )
        rows.append(row)
    return rows, assoc


def attribution_counts(rows: Sequence[dict]) -> dict:
    non = [r for r in rows if r["is_non_event"]]
    return {
        "all_episodes": len(rows),
        "event_associated": sum(r["category"] == "event_associated" for r in rows),
        "non_event_all": len(non),
        "confirmed_false_alarm": sum(r["category"] == "confirmed_false_alarm" for r in rows),
        "recovery_associated_primary": sum(r["category"] == "recovery_associated" for r in rows),
        "annotation_indeterminate": sum(r["category"] == "annotation_indeterminate" for r in rows),
        "non_event_overlapping_getup_recovery": sum(bool(r["overlaps_getup_recovery"]) for r in non),
    }


def frozen_protocol_dict() -> dict:
    return {
        "protocol_id": PROTOCOL_ID,
        "frozen_date": PROTOCOL_DATE,
        "dataset_doi": DATASET_DOI,
        "license_note": "Dataset CC BY 4.0; derived manifest provided by the user.",
        "sampling_hz": FPS,
        "first_score_zero_based_frame": FIRST_SCORE_FRAME_INDEX,
        "first_score_time_s": FIRST_SCORE_FRAME_INDEX / FPS,
        "score_step_frames": STEP_FRAMES,
        "score_step_s": STEP_S,
        "score_exposure_s_per_score": STEP_S,
        "feature": {
            "representation": "RD_magnitude_only",
            "transform": "ln(1 + abs(RD))",
            "spatial_pool": "np.array_split range51 into6, Doppler128 into8; arithmetic mean",
            "causal_window_zero_based": "end-39..end inclusive",
            "temporal_statistics": ["mean", "population_std_ddof0"],
            "dimension": FEATURE_DIM,
            "uses_future_frames": False,
            "uses_label_centered_windows": False,
        },
        "classifier": {"type": "HistGradientBoostingClassifier", **HGB_PARAMS},
        "training_target": "1 iff score_time in [fall_onset, fall_end); record-local; no test targets.",
        "qc": {
            "excluded_whole_record": QC_EXCLUDED_RECORD,
            "reason": "radar ends at 53.95 s but reference labels run to 187.23833 s; 26 starts beyond radar coverage",
        },
        "rule_search": {
            "thresholds": list(THRESHOLDS),
            "smoothing_scores": list(SMOOTHING_SCORES),
            "min_run_scores": list(MIN_RUNS),
            "n_candidates": len(THRESHOLDS) * len(SMOOTHING_SCORES) * len(MIN_RUNS),
            "validation_budget_non_event_per_hour": BUDGET_NON_EVENT_PER_HOUR,
            "eligibility": "validation event hits >= 1 and validation non-event rate <= 2/h",
            "selection_lexicographic": [
                "max validation event hits (coverage intersects onset..end+1)",
                "max validation timely hits at delta=1",
                "min validation non-event episode count",
                "max threshold",
                "max smoothing",
                "max min_run",
            ],
            "if_no_feasible_rule": "Do not silently tune on test. Report formal infeasibility; use the separately training-only frozen diagnostic fallback, clearly labeled exploratory.",
            "diagnostic_fallback": "Same lexicographic criterion on TRAIN ONLY, first within its 2/h budget if any event hit exists; otherwise unrestricted by rate. Never reads P02 labels.",
        },
        "alarm_decoder": {
            "smoothed_score": "mean of current and previous smoothing-1 scores within the same record; undefined before full window",
            "qualifying": "finite smoothed score >= threshold",
            "run": "maximal consecutive qualifying score indices with no break",
            "ready_time": "time of the min_run-th score in a qualifying run",
            "coverage": "[ready_time, last qualifying score time + 0.2 s], closed",
            "alignment_matches_official_frames_1_based": "score frame f=i+1 uses MATLAB frames f-39..f; first score at f41,t2.0s",
        },
        "primary_timing": {
            "event_set": "all falls in included P02 records, same N for both deadlines; startup events retained",
            "criterion": "first alarm ready time within closed [fall onset, fall end + delta]",
            "delta_main_s": DELTA_MAIN,
            "delta_short_prespecified_s": DELTA_SHORT,
            "sensitivity_subset": "fully monitorable: onset >= first score time and end + delta_main <= last decision coverage",
            "difference_pp": "100 * (H(1.0) - H(0.5)) / N",
            "constraint": "A wider interval cannot have fewer timely hits; direction is not evidence of validation.",
        },
        "primary_attribution": {
            "fixed": "P02 alarm episodes from the frozen rule, their ready times, and P02 decision-time exposure T",
            "event_association": "first match any episode coverage intersect [fall onset, fall end + 1.0]",
            "non_event_order": [
                "recovery-associated: unmatched episode coverage intersects lying or get-up interval following a fall and before next fall/standing boundary",
                "annotation-indeterminate: otherwise, episode coverage is not wholly inside the union of annotated intervals",
                "confirmed false alarm: otherwise",
            ],
            "recovery_sensitivity": "repeat recovery association using Fall down and get up only; lying remains non-event",
            "rates": "episode count / T_hours; confirmed is a component, not a substitute for all non-event alarms",
        },
        "secondary_diagnostics": {
            "negative_controls": "P03 crouch and annotated empty room: separate alarm counts/exposure/rate, not pooled into P02 denominators",
            "unsupervised_records": "six records without temporal labels are excluded from supervised evaluation and confirmed-FAR denominators",
            "not_in_v1": [
                "monitoring-scope sensitivity (optional; needs adequate annotation support and separate decoding)",
                "RF ranking replication", "missing-frame intervention", "environment adaptation", "TCN comparison"
            ],
        },
    }
