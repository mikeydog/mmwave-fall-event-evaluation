from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

from run_mmadl_rf_baseline import calculate_metrics, load_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "coral_adaptation"
SEED = 42
REGULARIZATION = 1e-3


def matrix_sqrt(matrix, positive=True):
    values, vectors = np.linalg.eigh(matrix)
    values = np.maximum(values, REGULARIZATION)
    powers = np.sqrt(values) if positive else 1.0 / np.sqrt(values)
    return (vectors * powers[None, :]) @ vectors.T


def coral_align(source, target):
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    source_cov = source_centered.T @ source_centered / max(
        len(source) - 1,
        1,
    )
    target_cov = target_centered.T @ target_centered / max(
        len(target) - 1,
        1,
    )
    transform = (
        matrix_sqrt(source_cov, positive=False)
        @ matrix_sqrt(target_cov, positive=True)
    )
    adapted = source_centered @ transform + target_mean
    return np.clip(adapted, -20.0, 20.0).astype(np.float32)


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    source = load_dataset("mm-ADL")
    target = load_dataset("mm-ADL-Home")
    adapted_source = coral_align(
        source["features"],
        target["features"],
    )
    model = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=3,
        max_depth=24,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    )
    model.fit(adapted_source, source["target"])
    score = model.predict_proba(target["features"])[:, 1]
    report = {
        "method": "CORAL source-to-target covariance alignment",
        "uses_target_features_without_labels": True,
        "cross_environment": calculate_metrics(target["target"], score),
    }
    (OUTPUT_ROOT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
