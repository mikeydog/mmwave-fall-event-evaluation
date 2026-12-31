from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tcn", type=Path, required=True)
    parser.add_argument("--hgb", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-repetitions", type=int, default=50000)
    return parser.parse_args()


def event_frame(path: Path, model: str) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig")
    if "model" in frame.columns:
        frame = frame.loc[frame["model"] == model]
    if "donor_budget" in frame.columns:
        frame = frame.loc[frame["donor_budget"] == 2.0]
    if len(frame) != 146 or frame["event_key"].nunique() != 146:
        raise ValueError(f"{path}: expected 146 unique events")
    frame = frame.copy()
    frame["detected"] = (
        frame["detected"].astype(str).str.lower().isin({"true", "1"})
    )
    return frame


def cluster_interval(differences: pd.DataFrame) -> tuple[float, float]:
    values = []
    subjects = differences.sort_values("test_subject").reset_index(drop=True)
    for indices in product(range(len(subjects)), repeat=len(subjects)):
        sample = subjects.iloc[list(indices)]
        values.append(
            float(sample["reference_minus_comparator_pp"].mean())
        )
    return tuple(
        float(value) for value in np.percentile(values, [2.5, 97.5])
    )


def event_bootstrap_interval(
    differences: np.ndarray,
    repetitions: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.empty(repetitions, dtype=float)
    for index in range(repetitions):
        sample = rng.choice(differences, size=len(differences), replace=True)
        values[index] = 100.0 * float(sample.mean())
    return tuple(
        float(value) for value in np.percentile(values, [2.5, 97.5])
    )


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    reference = event_frame(args.hgb, "hgb").rename(
        columns={"detected": "hgb_detected"}
    )
    comparator = event_frame(args.tcn, "tcn").rename(
        columns={"detected": "tcn_detected"}
    )
    events = reference.merge(
        comparator,
        on="event_key",
        suffixes=("_hgb", "_tcn"),
        validate="one_to_one",
    )
    if not events["test_subject_hgb"].eq(events["test_subject_tcn"]).all():
        raise ValueError("Paired subject labels differ")
    hgb_only = int((events["hgb_detected"] & ~events["tcn_detected"]).sum())
    tcn_only = int((~events["hgb_detected"] & events["tcn_detected"]).sum())
    both = int((events["hgb_detected"] & events["tcn_detected"]).sum())
    neither = int((~events["hgb_detected"] & ~events["tcn_detected"]).sum())
    discordant = hgb_only + tcn_only
    p_value = (
        float(
            binomtest(
                min(hgb_only, tcn_only),
                discordant,
                0.5,
            ).pvalue
        )
        if discordant
        else 1.0
    )
    differences = (
        events["hgb_detected"].astype(int)
        - events["tcn_detected"].astype(int)
    ).to_numpy()
    event_interval = event_bootstrap_interval(
        differences,
        args.bootstrap_repetitions,
        42,
    )
    by_subject = (
        events.groupby("test_subject_hgb", as_index=False)
        .agg(
            events=("event_key", "size"),
            hgb_detected=("hgb_detected", "sum"),
            tcn_detected=("tcn_detected", "sum"),
        )
        .rename(columns={"test_subject_hgb": "test_subject"})
    )
    by_subject["hgb_recall"] = (
        by_subject["hgb_detected"] / by_subject["events"]
    )
    by_subject["tcn_recall"] = (
        by_subject["tcn_detected"] / by_subject["events"]
    )
    by_subject["reference_minus_comparator_pp"] = 100.0 * (
        by_subject["hgb_recall"] - by_subject["tcn_recall"]
    )
    cluster = cluster_interval(by_subject)
    by_subject.to_csv(
        args.output / "subject_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    events.to_csv(
        args.output / "paired_events.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = {
        "reference": "hgb",
        "comparator": "tcn",
        "events": 146,
        "hgb_detected": 143,
        "tcn_detected": 122,
        "both_detected": both,
        "hgb_only_detected": hgb_only,
        "tcn_only_detected": tcn_only,
        "neither_detected": neither,
        "recall_difference_pp": 100.0 * (143 - 122) / 146.0,
        "mcnemar_exact_p": p_value,
        "event_bootstrap_95ci_pp": list(event_interval),
        "subject_cluster_pct_interval_pp": list(cluster),
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "bootstrap_seed": 42,
    }
    (args.output / "paired_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pd.DataFrame([summary]).to_csv(
        args.output / "paired_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(by_subject.to_string(index=False))


if __name__ == "__main__":
    main()
