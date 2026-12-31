"""Synthetic-testable statistical helpers for the corrected v5 protocol.

This module contains only inference and tabulation helpers.  It does not load
real forecasts, fit models, or start an evaluation when imported.

Inference is deliberately split by question:

* paired event comparisons use the exact two-sided McNemar test;
* uncertainty across Home participants uses a subject-cluster bootstrap,
  resampling whole participants and retaining all their paired observations;
* false-alarm counts also receive an exact Poisson interval conditional on
  the observed exposure.  That interval describes count uncertainty only;
  it is not a substitute for the clustered bootstrap.
"""

from __future__ import annotations

import math
from itertools import product
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd


ALPHA = 0.05
DEFAULT_BOOTSTRAP_SEED = 20261221
DEFAULT_BOOTSTRAP_REPLICATES = 10_000
MAX_EXACT_CLUSTER_RESAMPLES = 100_000
CI_METHOD = (
    "percentile subject-cluster bootstrap; ordered resamples of participants "
    "with replacement; all paired observations retained within a sampled participant"
)


def boolean_series(values: pd.Series, *, label: str) -> pd.Series:
    """Strictly parse a CSV boolean without treating arbitrary strings as True."""
    if values.isna().any():
        raise ValueError(f"{label}: missing boolean value")
    if pd.api.types.is_bool_dtype(values.dtype):
        return values.astype(bool)
    if pd.api.types.is_numeric_dtype(values.dtype):
        numeric = pd.to_numeric(values, errors="raise")
        if numeric.isna().any() or not numeric.isin([0, 1]).all():
            raise ValueError(f"{label}: expected boolean/0/1 values without missingness")
        return numeric.astype(bool)
    text = values.astype("string").str.strip().str.lower()
    mapping = pd.Series(pd.NA, index=values.index, dtype="boolean")
    mapping.loc[text.isin(["true", "1", "1.0"])] = True
    mapping.loc[text.isin(["false", "0", "0.0"])] = False
    if mapping.isna().any():
        bad = sorted(set(values.loc[mapping.isna()].astype(str)))[:5]
        raise ValueError(f"{label}: unrecognized boolean values {bad}")
    return mapping.astype(bool)


def exact_mcnemar_two_sided(left_only: int, right_only: int) -> float:
    """Exact two-sided McNemar p value using only the discordant pairs."""
    left_only = int(left_only)
    right_only = int(right_only)
    if left_only < 0 or right_only < 0:
        raise ValueError("Discordant counts must be nonnegative")
    discordant = left_only + right_only
    if discordant == 0:
        return 1.0
    b, c = sorted((left_only, right_only))
    n = b + c

    def log_mass(k: int) -> float:
        return (
            math.lgamma(n + 1)
            - math.lgamma(k + 1)
            - math.lgamma(n - k + 1)
            - n * math.log(2.0)
        )

    # Standard exact two-sided McNemar: sum both tails whose point mass is no
    # larger than that of the observed discordant split, then double the
    # smaller tail.  The factor two is essential for (0, 5), (1, 1), etc.
    observed_mass = log_mass(b)
    probability = 0.0
    for k in range(b + 1):
        mass = log_mass(k)
        if mass <= observed_mass + 1e-12:
            probability += math.exp(mass)
    return float(min(1.0, 2.0 * probability))


def paired_event_flags(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    left_label: str,
    right_label: str,
    key: str = "event_key",
    cluster: str = "test_subject",
    detected: str = "detected",
    evaluable: str = "evaluable",
) -> pd.DataFrame:
    """Validate and align two event tables without inventing missing events.

    Only events evaluable under both compared outputs enter the paired table.
    Any disagreement about evaluability, duplicate key, or cluster is an error.
    """
    required = {key, cluster, detected}
    for name, frame in ((left_label, left), (right_label, right)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name}: missing event columns {sorted(missing)}")
        if frame[key].isna().any():
            raise ValueError(f"{name}: missing {key}")
        if frame.duplicated(key).any():
            raise ValueError(f"{name}: duplicate {key}")
    left_flags = pd.DataFrame(
        {
            key: left[key].astype(str),
            "cluster": left[cluster].astype(str),
            "left_detected": boolean_series(left[detected], label=f"{left_label}.{detected}"),
            "left_evaluable": (
                boolean_series(left[evaluable], label=f"{left_label}.{evaluable}")
                if evaluable in left.columns
                else True
            ),
        }
    )
    right_flags = pd.DataFrame(
        {
            key: right[key].astype(str),
            "cluster": right[cluster].astype(str),
            "right_detected": boolean_series(right[detected], label=f"{right_label}.{detected}"),
            "right_evaluable": (
                boolean_series(right[evaluable], label=f"{right_label}.{evaluable}")
                if evaluable in right.columns
                else True
            ),
        }
    )
    paired = left_flags.merge(right_flags, on=key, how="outer", suffixes=("", "_r"), validate="one_to_one")
    if paired["cluster"].isna().any() or paired["cluster_r"].isna().any():
        missing_left = int(paired["cluster"].isna().sum())
        missing_right = int(paired["cluster_r"].isna().sum())
        raise ValueError(
            f"{left_label}/{right_label}: paired event keys differ "
            f"(left missing {missing_left}, right missing {missing_right})"
        )
    if not paired["cluster"].eq(paired["cluster_r"]).all():
        raise ValueError(f"{left_label}/{right_label}: event cluster differs between outputs")
    if not paired["left_evaluable"].eq(paired["right_evaluable"]).all():
        raise ValueError(f"{left_label}/{right_label}: evaluability differs between outputs")
    paired = paired.loc[paired["left_evaluable"].astype(bool)].copy()
    paired = paired.loc[:, [key, "cluster", "left_detected", "right_detected"]]
    return paired.sort_values(key).reset_index(drop=True)


def paired_event_summary(
    pairs: pd.DataFrame,
    *,
    left_label: str,
    right_label: str,
) -> dict[str, Any]:
    """Count paired outcomes and compute exact event-level McNemar inference."""
    required = {"event_key", "cluster", "left_detected", "right_detected"}
    if not required.issubset(pairs.columns):
        raise ValueError(f"Paired table lacks {sorted(required - set(pairs.columns))}")
    if pairs.empty:
        raise ValueError("No evaluable paired events")
    left = pairs["left_detected"].astype(bool)
    right = pairs["right_detected"].astype(bool)
    both = int((left & right).sum())
    left_only = int((left & ~right).sum())
    right_only = int((~left & right).sum())
    neither = int((~left & ~right).sum())
    total = len(pairs)
    if both + left_only + right_only + neither != total:
        raise AssertionError("Paired event table does not partition the outcomes")
    return {
        "left_label": left_label,
        "right_label": right_label,
        "paired_events": int(total),
        "subjects": int(pairs["cluster"].nunique()),
        "both_detected": both,
        "left_only_detected": left_only,
        "right_only_detected": right_only,
        "neither_detected": neither,
        "left_detected": int(left.sum()),
        "right_detected": int(right.sum()),
        "left_event_recall": float(left.sum()) / total,
        "right_event_recall": float(right.sum()) / total,
        "difference_recall_pp": 100.0 * (int(left.sum()) - int(right.sum())) / total,
        "mcnemar_b_left_only": left_only,
        "mcnemar_c_right_only": right_only,
        "mcnemar_exact_two_sided_p": exact_mcnemar_two_sided(left_only, right_only),
        "mcnemar_unit": "event",
        "mcnemar_cluster_adjusted": False,
        "mcnemar_note": (
            "Descriptive event-level test; the two-sided exact p conditions on "
            "discordant events and does not adjust for within-participant clustering."
        ),
    }


def _ordered_or_monte_carlo_resamples(
    clusters: int,
    *,
    replicates: int,
    seed: int,
) -> tuple[np.ndarray, str]:
    if clusters < 1:
        raise ValueError("At least one subject cluster is required")
    if replicates < 1:
        raise ValueError("replicates must be positive")
    total = clusters**clusters
    if total <= MAX_EXACT_CLUSTER_RESAMPLES:
        return np.asarray(list(product(range(clusters), repeat=clusters)), dtype=np.int16), "exact enumeration"
    rng = np.random.default_rng(seed)
    return rng.integers(0, clusters, size=(replicates, clusters), dtype=np.int16), "fixed-seed Monte Carlo"


def _bootstrap_ratio_difference(
    cluster_frame: pd.DataFrame,
    *,
    numerator_columns: Sequence[str],
    denominator_columns: Sequence[str],
    left_label: str,
    right_label: str,
    metric: str,
    unit: str,
    scale: float,
    replicates: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired subject-cluster percentile bootstrap for two ratio measures."""
    if len(numerator_columns) != 2 or len(denominator_columns) != 2:
        raise ValueError("Expected exactly two left/right numerator/denominator columns")
    required = {"cluster", *numerator_columns, *denominator_columns}
    if not required.issubset(cluster_frame.columns):
        raise ValueError(f"Cluster table lacks {sorted(required - set(cluster_frame.columns))}")
    ordered = cluster_frame.sort_values("cluster").reset_index(drop=True)
    nums = ordered.loc[:, numerator_columns].to_numpy(dtype=float)
    dens = ordered.loc[:, denominator_columns].to_numpy(dtype=float)
    if not np.isfinite(nums).all() or not np.isfinite(dens).all() or (nums < 0).any() or (dens < 0).any():
        raise ValueError("Bootstrap counts/exposures must be finite and nonnegative")
    if not np.isfinite(nums.sum(axis=0)).all() or not np.isfinite(dens.sum(axis=0)).all():
        raise ValueError("Bootstrap sums overflowed")
    if (dens.sum(axis=0) <= 0).any():
        raise ValueError("Each compared condition needs positive exposure")
    k = len(ordered)
    sampled_indices, method = _ordered_or_monte_carlo_resamples(
        k, replicates=replicates, seed=seed
    )
    # sampled_indices[i] lists which participant columns were drawn for
    # replicate i.  Convert those draws to multiplicities before summing:
    # [1, 0] means one A and one B, not zero B and one copy of A's data.
    weights = np.zeros((len(sampled_indices), k), dtype=float)
    row_indices = np.repeat(np.arange(len(sampled_indices)), sampled_indices.shape[1])
    np.add.at(weights, (row_indices, sampled_indices.astype(np.intp).ravel()), 1.0)
    num_draws = weights @ nums
    den_draws = weights @ dens
    valid = (den_draws > 0).all(axis=1)
    zero_denominator = int((~valid).sum())
    rate = np.full(num_draws.shape, np.nan, dtype=float)
    rate[valid] = scale * num_draws[valid] / den_draws[valid]
    if not valid.any():
        raise ValueError("Every bootstrap resample had zero exposure")
    difference = rate[:, 0] - rate[:, 1]
    observed = scale * nums.sum(axis=0) / dens.sum(axis=0)
    observed_difference = float(observed[0] - observed[1])
    draws = pd.DataFrame(
        {
            "metric": metric,
            "left_label": left_label,
            "right_label": right_label,
            "replicate": np.arange(len(weights)),
            "left_rate": rate[:, 0],
            "right_rate": rate[:, 1],
            "difference": difference,
            "valid_exposure": valid,
        }
    )
    rows: list[dict[str, Any]] = []
    for estimand, values, estimate in (
        ("left_absolute", rate[:, 0], float(observed[0])),
        ("right_absolute", rate[:, 1], float(observed[1])),
        ("paired_difference_left_minus_right", difference, observed_difference),
    ):
        sample = values[np.isfinite(values)]
        low, high = np.percentile(sample, [100 * ALPHA / 2, 100 * (1 - ALPHA / 2)])
        rows.append(
            {
                "metric": metric,
                "unit": unit,
                "estimand": estimand,
                "left_label": left_label,
                "right_label": right_label,
                "clusters": k,
                "observed": estimate,
                "ci_low": float(low),
                "ci_high": float(high),
                "ci_level": 1 - ALPHA,
                "bootstrap_se": float(np.std(sample, ddof=1)) if len(sample) > 1 else np.nan,
                "valid_resamples": int(len(sample)),
                "zero_denominator_resamples": zero_denominator,
                "exact_ordered_resamples": method == "exact enumeration",
                "requested_resamples": int(replicates),
                "resampling": method,
                "ci_method": CI_METHOD,
                "seed": int(seed) if method != "exact enumeration" else -1,
            }
        )
    return pd.DataFrame(rows), draws


def bootstrap_paired_event_recall(
    pairs: pd.DataFrame,
    *,
    left_label: str,
    right_label: str,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Subject-cluster percentile interval, with recall expressed in pp."""
    grouped = (
        pairs.assign(
            left_detected=pairs["left_detected"].astype(bool).astype(int),
            right_detected=pairs["right_detected"].astype(bool).astype(int),
        )
        .groupby("cluster", sort=True)
        .agg(
            evaluable=("event_key", "size"),
            left_detected=("left_detected", "sum"),
            right_detected=("right_detected", "sum"),
        )
        .reset_index()
    )
    grouped["left_denominator"] = grouped["evaluable"]
    grouped["right_denominator"] = grouped["evaluable"]
    return _bootstrap_ratio_difference(
        grouped,
        numerator_columns=["left_detected", "right_detected"],
        denominator_columns=["left_denominator", "right_denominator"],
        left_label=left_label,
        right_label=right_label,
        metric="event_recall",
        unit="percentage_points",
        scale=100.0,
        replicates=replicates,
        seed=seed,
    )


def subject_exposure_counts(
    folds: pd.DataFrame,
    *,
    cluster: str = "test_subject",
    alarms: str = "false_alarm_episodes",
    hours: str = "effective_monitoring_hours",
) -> pd.DataFrame:
    required = {cluster, alarms, hours}
    if not required.issubset(folds.columns):
        raise ValueError(f"Fold table lacks {sorted(required - set(folds.columns))}")
    result = folds.loc[:, [cluster, alarms, hours]].copy()
    result[cluster] = result[cluster].astype(str)
    for column in (alarms, hours):
        result[column] = pd.to_numeric(result[column], errors="raise").astype(float)
        if not np.isfinite(result[column]).all() or (result[column] < 0).any():
            raise ValueError(f"{column}: expected finite nonnegative values")
    return result.groupby(cluster, sort=True, as_index=False).sum()


def bootstrap_fold_recall(
    left_folds: pd.DataFrame,
    right_folds: pd.DataFrame,
    *,
    left_label: str,
    right_label: str,
    detected: str = "detected_events",
    evaluable: str = "evaluable_events",
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired participant bootstrap for recall from per-fold count tables.

    The two arms retain their own denominators.  This is needed for room
    contrasts, where the same held-out participant can contribute different
    evaluable event counts under the two room allocations.  Counts within a
    participant are summed before resampling; participant labels must agree.
    """
    def aggregate(frame: pd.DataFrame, label: str) -> pd.DataFrame:
        required = {"test_subject", detected, evaluable}
        if not required.issubset(frame.columns):
            raise ValueError(f"{label}: fold table lacks {sorted(required - set(frame.columns))}")
        if frame["test_subject"].isna().any():
            raise ValueError(f"{label}: missing test_subject")
        work = frame.loc[:, ["test_subject", detected, evaluable]].copy()
        work["test_subject"] = work["test_subject"].astype(str)
        for column in (detected, evaluable):
            work[column] = pd.to_numeric(work[column], errors="raise")
            values = work[column].to_numpy(dtype=float)
            if not np.isfinite(values).all() or (values < 0).any():
                raise ValueError(f"{label}.{column}: expected finite nonnegative counts")
            if not np.allclose(values, np.round(values), atol=1e-9):
                raise ValueError(f"{label}.{column}: expected integer counts")
        if (work[detected].to_numpy() > work[evaluable].to_numpy()).any():
            raise ValueError(f"{label}: detected events exceed evaluable events")
        return work.groupby("test_subject", sort=True, as_index=False).sum()

    left = aggregate(left_folds, left_label)
    right = aggregate(right_folds, right_label)
    paired = left.merge(
        right, on="test_subject", how="outer", suffixes=("_left", "_right"),
        validate="one_to_one", indicator=True,
    )
    if not paired["_merge"].eq("both").all():
        raise ValueError("The two fold tables do not contain the same participant clusters")
    paired = paired.drop(columns="_merge").rename(columns={"test_subject": "cluster"})
    return _bootstrap_ratio_difference(
        paired,
        numerator_columns=[f"{detected}_left", f"{detected}_right"],
        denominator_columns=[f"{evaluable}_left", f"{evaluable}_right"],
        left_label=left_label,
        right_label=right_label,
        metric="event_recall",
        unit="percentage_points",
        scale=100.0,
        replicates=replicates,
        seed=seed,
    )


def bootstrap_false_alarm_rate(
    left_folds: pd.DataFrame,
    right_folds: pd.DataFrame,
    *,
    left_label: str,
    right_label: str,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired subject bootstrap for confirmed non-event alarms per hour."""
    left = subject_exposure_counts(left_folds).rename(
        columns={"false_alarm_episodes": "left_alarms", "effective_monitoring_hours": "left_hours"}
    )
    right = subject_exposure_counts(right_folds).rename(
        columns={"false_alarm_episodes": "right_alarms", "effective_monitoring_hours": "right_hours"}
    )
    paired = left.merge(right, on="test_subject", how="outer", validate="one_to_one")
    if paired.isna().any().any():
        raise ValueError("The two conditions do not contain the same participants")
    paired = paired.rename(columns={"test_subject": "cluster"})
    return _bootstrap_ratio_difference(
        paired,
        numerator_columns=["left_alarms", "right_alarms"],
        denominator_columns=["left_hours", "right_hours"],
        left_label=left_label,
        right_label=right_label,
        metric="false_alarms_per_hour",
        unit="episodes_per_hour",
        scale=1.0,
        replicates=replicates,
        seed=seed,
    )


def bootstrap_false_alarm_absolute(
    folds: pd.DataFrame,
    *,
    label: str,
    replicates: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Participant bootstrap interval for one condition's false-alarm rate."""
    rows, draws = bootstrap_false_alarm_rate(
        folds, folds, left_label=label, right_label=label,
        replicates=replicates, seed=seed,
    )
    absolute = rows.loc[rows["estimand"].eq("left_absolute")].copy().reset_index(drop=True)
    absolute["participants"] = int(len(subject_exposure_counts(folds)))
    return absolute, draws


def _gamma_p(a: float, x: float) -> float:
    """Regularized lower incomplete gamma P(a, x), for shape a > 0."""
    if a <= 0 or x < 0:
        raise ValueError("gamma shape must be positive and x nonnegative")
    if x == 0:
        return 0.0
    epsilon = 1e-14
    if x < a + 1.0:
        term = 1.0 / a
        total = term
        ap = a
        for _ in range(100_000):
            ap += 1.0
            term *= x / ap
            total += term
            if abs(term) <= abs(total) * epsilon:
                break
        else:
            raise ArithmeticError("incomplete gamma series did not converge")
        return float(total * math.exp(-x + a * math.log(x) - math.lgamma(a)))
    # Lentz continued fraction for the upper tail Q(a, x).
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 100_000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) <= epsilon:
            break
    else:
        raise ArithmeticError("incomplete gamma continued fraction did not converge")
    q = math.exp(-x + a * math.log(x) - math.lgamma(a)) * h
    return float(min(1.0, max(0.0, 1.0 - q)))


def _gamma_ppf(a: float, probability: float) -> float:
    if not 0 < probability < 1 or a <= 0:
        raise ValueError("gamma quantile requires positive shape and probability in (0, 1)")
    low = 0.0
    high = max(a + 12.0 * math.sqrt(a), 2 * a, 1.0)
    while _gamma_p(a, high) < probability:
        high *= 2.0
    for _ in range(120):
        middle = 0.5 * (low + high)
        if _gamma_p(a, middle) < probability:
            low = middle
        else:
            high = middle
        if high - low <= 1e-12 * max(1.0, middle):
            break
    return 0.5 * (low + high)


def poisson_exact_interval(count: int, exposure: float, level: float = 0.95) -> tuple[float, float]:
    """Garwood exact Poisson rate interval (count / exposure units).

    Conditional on the observed exposure, independent of the bootstrap.  For
    k events the count bounds are 0.5*chi2(alpha/2, 2k) and
    0.5*chi2(1-alpha/2, 2k+2), with the lower bound zero when k == 0.
    """
    count = int(count)
    exposure = float(exposure)
    if count < 0 or not np.isfinite(exposure) or exposure <= 0 or not 0 < level < 1:
        raise ValueError("Invalid count/exposure/confidence level")
    alpha = 1.0 - level
    lower_count = 0.0 if count == 0 else _gamma_ppf(count, alpha / 2.0)
    upper_count = _gamma_ppf(count + 1.0, 1.0 - alpha / 2.0)
    return lower_count / exposure, upper_count / exposure


def false_alarm_interval_row(
    folds: pd.DataFrame,
    *,
    model: str,
    cluster_bootstrap_rows: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Describe count uncertainty and, when supplied, cluster bootstrap limits."""
    totals = subject_exposure_counts(folds)
    alarms = float(totals["false_alarm_episodes"].sum())
    hours = float(totals["effective_monitoring_hours"].sum())
    if abs(alarms - round(alarms)) > 1e-9:
        raise ValueError("false_alarm_episodes must sum to an integer")
    count = int(round(alarms))
    poisson_low, poisson_high = poisson_exact_interval(count, hours)
    row: dict[str, Any] = {
        "model": model,
        "participants": int(len(totals)),
        "false_alarm_episodes": count,
        "effective_monitoring_hours": hours,
        "false_alarms_per_hour": count / hours,
        "poisson_exact_ci_low_per_hour": poisson_low,
        "poisson_exact_ci_high_per_hour": poisson_high,
        "poisson_ci_level": 0.95,
        "poisson_interval_scope": "conditional on observed exposure; count uncertainty only",
        "cluster_bootstrap_ci_low_per_hour": np.nan,
        "cluster_bootstrap_ci_high_per_hour": np.nan,
        "cluster_bootstrap_estimand": "",
    }
    if cluster_bootstrap_rows is not None and not cluster_bootstrap_rows.empty:
        absolute = cluster_bootstrap_rows.loc[
            cluster_bootstrap_rows["estimand"].isin(["left_absolute", "right_absolute"])
        ]
        for _, item in absolute.iterrows():
            if item["left_label"] == model and item["estimand"] == "left_absolute":
                row["cluster_bootstrap_ci_low_per_hour"] = float(item["ci_low"])
                row["cluster_bootstrap_ci_high_per_hour"] = float(item["ci_high"])
                row["cluster_bootstrap_estimand"] = "left_absolute"
            elif item["right_label"] == model and item["estimand"] == "right_absolute":
                row["cluster_bootstrap_ci_low_per_hour"] = float(item["ci_low"])
                row["cluster_bootstrap_ci_high_per_hour"] = float(item["ci_high"])
                row["cluster_bootstrap_estimand"] = "right_absolute"
    return row


def summarize_detected_delays(
    events: pd.DataFrame,
    *,
    group_columns: Sequence[str] = ("model",),
    detected: str = "detected",
    candidate: str = "candidate_delay_s",
    decision: str = "decision_delay_s",
) -> pd.DataFrame:
    """One delay rule for every model: median over actually detected events.

    Candidate and decision delays remain separate.  No delay is imputed for an
    undetected event, and every detected event must have both finite delays.
    """
    required = {detected, candidate, decision, *group_columns}
    if not required.issubset(events.columns):
        raise ValueError(f"Event table lacks {sorted(required - set(events.columns))}")
    frame = events.copy()
    frame["_detected"] = boolean_series(frame[detected], label="events.detected")
    for column in (candidate, decision):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    flagged = frame.loc[frame["_detected"]]
    if not np.isfinite(flagged.loc[:, candidate].to_numpy(dtype=float)).all():
        raise ValueError("A detected event lacks finite candidate_delay_s")
    if not np.isfinite(flagged.loc[:, decision].to_numpy(dtype=float)).all():
        raise ValueError("A detected event lacks finite decision_delay_s")
    if flagged.empty:
        return pd.DataFrame(columns=[*group_columns, "detected_events"])
    rows: list[dict[str, Any]] = []
    grouper: Any = list(group_columns)
    for key, group in frame.groupby(grouper, dropna=False, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        detected_group = group.loc[group["_detected"]]
        if detected_group.empty:
            continue
        row = dict(zip(group_columns, key))
        row.update(
            {
                "detected_events": int(len(detected_group)),
                "median_candidate_delay_s": float(np.median(detected_group[candidate])),
                "median_decision_delay_s": float(np.median(detected_group[decision])),
                "min_decision_delay_s": float(np.min(detected_group[decision])),
                "max_decision_delay_s": float(np.max(detected_group[decision])),
                "delay_population": "actually detected events; undetected events are not imputed",
                "delay_aggregation": "median within each model or declared group; never pooled across models",
            }
        )
        rows.append(row)
    return pd.DataFrame(rows)
