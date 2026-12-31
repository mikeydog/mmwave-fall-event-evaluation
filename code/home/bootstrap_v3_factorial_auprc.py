from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


ROOT = Path(__file__).resolve().parents[2]
GEOM_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1"
OUTPUT_ROOT = GEOM_ROOT / "v3_factorial_2s"
REPLICATES = 2000
SEED = 42


def main():
    paths = {
        "14-RF": GEOM_ROOT / "oldfeatures_delayed/predictions.csv",
        "30-RF": GEOM_ROOT / "geometry_rf_delayed_2s/predictions.csv",
        "14-HGB": GEOM_ROOT / "hgb_oldfeatures_delayed/predictions.csv",
        "30-HGB": GEOM_ROOT / "hgb_delayed/predictions.csv",
    }
    frames = {
        name: pd.read_csv(path, encoding="utf-8-sig")
        for name, path in paths.items()
    }
    reference = frames["14-RF"]
    for name, frame in frames.items():
        if not np.array_equal(
            frame["recording_id"].astype(str),
            reference["recording_id"].astype(str),
        ):
            raise ValueError(f"{name}: row order mismatch")
        if not np.allclose(
            frame["window_end_time"],
            reference["window_end_time"],
        ):
            raise ValueError(f"{name}: timestamp mismatch")
    labels = reference["y_true"].to_numpy(int)
    recordings = reference["recording_id"].to_numpy()
    unique_recordings = np.unique(recordings)
    recording_indices = {
        recording_id: np.flatnonzero(recordings == recording_id)
        for recording_id in unique_recordings
    }
    point = {
        name: average_precision_score(
            labels,
            frame["score"].to_numpy(float),
        )
        for name, frame in frames.items()
    }
    rng = np.random.default_rng(SEED)
    draws = {name: [] for name in frames}
    for _ in range(REPLICATES):
        sampled = rng.choice(
            unique_recordings,
            size=len(unique_recordings),
            replace=True,
        )
        indices = np.concatenate(
            [recording_indices[value] for value in sampled]
        )
        sampled_labels = labels[indices]
        if sampled_labels.min() == sampled_labels.max():
            continue
        for name, frame in frames.items():
            draws[name].append(
                average_precision_score(
                    sampled_labels,
                    frame["score"].to_numpy(float)[indices],
                )
            )
    rows = []
    for name in frames:
        values = np.asarray(draws[name])
        rows.append(
            {
                "method": name,
                "auprc": point[name],
                "bootstrap_ci_low": np.quantile(values, 0.025),
                "bootstrap_ci_high": np.quantile(values, 0.975),
                "bootstrap_replicates": len(values),
            }
        )
    comparisons = (
        ("30-RF - 14-RF", "30-RF", "14-RF"),
        ("30-HGB - 14-HGB", "30-HGB", "14-HGB"),
        ("30-HGB - 30-RF", "30-HGB", "30-RF"),
    )
    for label, left, right in comparisons:
        paired = np.asarray(draws[left]) - np.asarray(draws[right])
        rows.append(
            {
                "method": label,
                "auprc": point[left] - point[right],
                "bootstrap_ci_low": np.quantile(paired, 0.025),
                "bootstrap_ci_high": np.quantile(paired, 0.975),
                "bootstrap_replicates": len(paired),
            }
        )
    result = pd.DataFrame(rows)
    result.to_csv(
        OUTPUT_ROOT / "auprc_bootstrap.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
