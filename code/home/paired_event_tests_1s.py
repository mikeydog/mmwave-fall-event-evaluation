from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    ROOT / "04_Experiments" / "mmadl_geom_v1" / "v3_protocol_benchmark_1s"
)


def exact_binomial_two_sided(successes: int, trials: int) -> float:
    if trials == 0:
        return 1.0
    probability = 0.5
    observed = math.comb(trials, successes) * probability**trials
    total = 0.0
    for value in range(trials + 1):
        mass = math.comb(trials, value) * probability**trials
        if mass <= observed + 1e-15:
            total += mass
    return min(1.0, total)


def percentile(values: np.ndarray, probability: float) -> float:
    return float(np.quantile(values, probability))


def paired_bootstrap(
    differences: np.ndarray,
    groups: np.ndarray,
    repetitions: int,
    seed: int,
) -> dict[str, list[float]]:
    rng = np.random.default_rng(seed)
    event_values = np.empty(repetitions, dtype=float)
    for index in range(repetitions):
        sample = rng.integers(0, len(differences), len(differences))
        event_values[index] = differences[sample].mean()

    unique_groups = sorted(set(groups))
    group_indices = {
        group: np.flatnonzero(groups == group) for group in unique_groups
    }
    cluster_values = []
    for combination in itertools.product(
        unique_groups,
        repeat=len(unique_groups),
    ):
        selected = np.concatenate(
            [group_indices[group] for group in combination]
        )
        cluster_values.append(float(differences[selected].mean()))
    cluster_values_array = np.asarray(cluster_values)
    return {
        "event_bootstrap_pct_95": [
            percentile(event_values, 0.025),
            percentile(event_values, 0.975),
        ],
        "subject_cluster_bootstrap_pct_95": [
            percentile(cluster_values_array, 0.025),
            percentile(cluster_values_array, 0.975),
        ],
        "subject_cluster_bootstrap_replicates": [
            float(v) for v in cluster_values_array
        ],
    }


def compare(
    reference: pd.DataFrame,
    comparator: pd.DataFrame,
    reference_name: str,
    comparator_name: str,
    repetitions: int,
    seed: int,
) -> tuple[dict[str, object], pd.DataFrame]:
    columns = ["event_key", "test_subject", "detected"]
    left = reference[columns].rename(
        columns={"detected": "reference_detected"}
    )
    right = comparator[columns].rename(
        columns={"detected": "comparator_detected"}
    )
    paired = left.merge(
        right,
        on=["event_key", "test_subject"],
        how="inner",
        validate="one_to_one",
    )
    if len(paired) != len(reference) or len(paired) != len(comparator):
        raise ValueError("Reference and comparator event sets do not align")
    paired["difference"] = (
        paired["reference_detected"].astype(int)
        - paired["comparator_detected"].astype(int)
    )
    reference_only = int(
        (
            paired["reference_detected"]
            & ~paired["comparator_detected"]
        ).sum()
    )
    comparator_only = int(
        (
            ~paired["reference_detected"]
            & paired["comparator_detected"]
        ).sum()
    )
    both_detected = int(
        (
            paired["reference_detected"]
            & paired["comparator_detected"]
        ).sum()
    )
    both_missed = int(
        (
            ~paired["reference_detected"]
            & ~paired["comparator_detected"]
        ).sum()
    )
    event_bootstrap = paired_bootstrap(
        paired["difference"].to_numpy(float),
        paired["test_subject"].to_numpy(str),
        repetitions,
        seed,
    )
    recall_difference = float(paired["difference"].mean())
    result = {
        "reference": reference_name,
        "comparator": comparator_name,
        "events": int(len(paired)),
        "reference_detected": int(paired["reference_detected"].sum()),
        "comparator_detected": int(paired["comparator_detected"].sum()),
        "reference_recall": float(paired["reference_detected"].mean()),
        "comparator_recall": float(paired["comparator_detected"].mean()),
        "recall_difference": recall_difference,
        "both_detected": both_detected,
        "reference_only_detected": reference_only,
        "comparator_only_detected": comparator_only,
        "both_missed": both_missed,
        "mcnemar_exact_p": exact_binomial_two_sided(
            reference_only,
            reference_only + comparator_only,
        ),
        **event_bootstrap,
    }
    paired["reference"] = reference_name
    paired["comparator"] = comparator_name
    return result, paired


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--reference", default="hgb")
    parser.add_argument("--comparators", default="rf,lr,xgb")
    parser.add_argument("--budget", type=float, default=2.0)
    parser.add_argument("--bootstrap-repetitions", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=20261208)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    events = pd.read_csv(args.input / "events.csv", encoding="utf-8-sig")
    events = events.loc[np.isclose(events["donor_budget"], args.budget)]
    comparators = [
        value.strip()
        for value in args.comparators.split(",")
        if value.strip()
    ]
    reference = events.loc[events["model"] == args.reference].copy()
    if reference.empty:
        raise ValueError(f"No events found for {args.reference}")
    results = []
    paired_rows = []
    for comparator_name in comparators:
        comparator = events.loc[
            events["model"] == comparator_name
        ].copy()
        if comparator.empty:
            raise ValueError(f"No events found for {comparator_name}")
        result, paired = compare(
            reference,
            comparator,
            args.reference,
            comparator_name,
            args.bootstrap_repetitions,
            args.seed,
        )
        results.append(result)
        paired_rows.append(paired)
    result_frame = pd.DataFrame(results)
    result_frame.drop(
        columns=["subject_cluster_bootstrap_replicates"],
        errors="ignore",
    ).to_csv(
        args.input / "paired_tests.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.concat(paired_rows, ignore_index=True).to_csv(
        args.input / "paired_event_differences.csv",
        index=False,
        encoding="utf-8-sig",
    )
    report = {
        "donor_budget": args.budget,
        "bootstrap_repetitions": args.bootstrap_repetitions,
        "bootstrap_seed": args.seed,
        "primary_interval": (
            "paired event bootstrap; treat as an event-conditional "
            "sensitivity analysis"
        ),
        "sensitivity_interval": (
            "enumerated subject-cluster bootstrap percentile interval; "
            "the 256/other repeated draws are enumerated, but this is not "
            "an exact confidence interval for the population"
        ),
        "results": results,
    }
    (args.input / "paired_tests.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        result_frame.drop(
            columns=["subject_cluster_bootstrap_replicates"],
            errors="ignore",
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
