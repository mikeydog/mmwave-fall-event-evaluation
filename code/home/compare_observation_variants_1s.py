from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


PAIRS = (
    ("masked_no_fraction", "zero_fill"),
    ("masked_plus_fraction", "zero_fill"),
    ("masked_plus_fraction", "masked_no_fraction"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--bootstrap-repetitions", type=int, default=50000)
    return parser.parse_args()


def cluster_interval(subjects: pd.DataFrame) -> tuple[float, float]:
    values = []
    ordered = subjects.sort_values("test_subject").reset_index(drop=True)
    for indices in product(range(len(ordered)), repeat=len(ordered)):
        sample = ordered.iloc[list(indices)]
        values.append(float(sample["difference_pp"].mean()))
    return tuple(
        float(value) for value in np.percentile(values, [2.5, 97.5])
    )


def event_bootstrap_interval(
    differences: np.ndarray,
    repetitions: int,
    seed: int = 42,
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
    events = pd.read_csv(
        args.input / "events.csv",
        encoding="utf-8-sig",
    )
    events["detected"] = (
        events["detected"].astype(str).str.lower().isin({"true", "1"})
    )
    summary_rows = []
    subject_rows = []
    for reference, comparator in PAIRS:
        ref = events.loc[
            events["variant"] == reference,
            ["event_key", "test_subject", "detected"],
        ].rename(
            columns={
                "test_subject": "test_subject_ref",
                "detected": "ref_detected",
            }
        )
        comp = events.loc[
            events["variant"] == comparator,
            ["event_key", "test_subject", "detected"],
        ].rename(
            columns={
                "test_subject": "test_subject_comp",
                "detected": "comp_detected",
            }
        )
        paired = ref.merge(
            comp,
            on="event_key",
            how="outer",
            validate="one_to_one",
        )
        if len(paired) != 146:
            raise ValueError("Event pairing does not contain 146 events")
        ref_only = int(
            (paired["ref_detected"] & ~paired["comp_detected"]).sum()
        )
        comp_only = int(
            (~paired["ref_detected"] & paired["comp_detected"]).sum()
        )
        discordant = ref_only + comp_only
        p_value = (
            float(
                binomtest(
                    min(ref_only, comp_only),
                    discordant,
                    0.5,
                ).pvalue
            )
            if discordant
            else 1.0
        )
        ref_total = int(paired["ref_detected"].sum())
        comp_total = int(paired["comp_detected"].sum())
        differences = (
            paired["ref_detected"].astype(int)
            - paired["comp_detected"].astype(int)
        ).to_numpy()
        by_subject = (
            paired.groupby("test_subject_ref", as_index=False)
            .agg(
                events=("event_key", "size"),
                ref_detected=("ref_detected", "sum"),
                comp_detected=("comp_detected", "sum"),
            )
            .rename(columns={"test_subject_ref": "test_subject"})
        )
        by_subject["difference_pp"] = 100.0 * (
            by_subject["ref_detected"] - by_subject["comp_detected"]
        ) / by_subject["events"]
        cluster = cluster_interval(by_subject)
        event_interval = event_bootstrap_interval(
            differences,
            args.bootstrap_repetitions,
        )
        summary_rows.append(
            {
                "reference": reference,
                "comparator": comparator,
                "reference_detected": ref_total,
                "comparator_detected": comp_total,
                "difference_pp": 100.0 * (ref_total - comp_total) / 146.0,
                "reference_only": ref_only,
                "comparator_only": comp_only,
                "mcnemar_exact_p": p_value,
                "event_bootstrap_95ci_pp": json.dumps(event_interval),
                "subject_cluster_95ci_pp": json.dumps(cluster),
            }
        )
        for row in by_subject.itertuples(index=False):
            subject_rows.append(
                {
                    "reference": reference,
                    "comparator": comparator,
                    "test_subject": row.test_subject,
                    "events": row.events,
                    "reference_detected": row.ref_detected,
                    "comparator_detected": row.comp_detected,
                    "difference_pp": row.difference_pp,
                }
            )
    pd.DataFrame(summary_rows).to_csv(
        args.input / "paired_variant_comparisons.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(subject_rows).to_csv(
        args.input / "paired_subject_comparisons.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(pd.DataFrame(summary_rows).to_string(index=False))


if __name__ == "__main__":
    main()
