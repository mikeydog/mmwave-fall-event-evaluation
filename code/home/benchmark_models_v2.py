from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

from run_mmadl_cnn import TinyFallCNN, load_dataset as load_cnn_dataset
from run_mmadl_rf_baseline import load_dataset as load_rf_dataset


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2"
OUTPUT = EXPERIMENT_ROOT / "runtime"
SEED = 42
BATCH_SIZE = 512
REPEATS = 20


def benchmark_callable(function, batches):
    for batch in batches[:2]:
        function(batch)
    started = time.perf_counter()
    for batch in batches:
        function(batch)
    elapsed = time.perf_counter() - started
    windows = sum(len(batch) for batch in batches)
    return {
        "batches": len(batches),
        "windows": windows,
        "total_seconds": elapsed,
        "milliseconds_per_window": elapsed * 1000 / windows,
        "windows_per_second": windows / elapsed,
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)

    rf_data = load_rf_dataset("mm-ADL")
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=3,
        max_depth=24,
        class_weight="balanced_subsample",
        n_jobs=1,
        random_state=SEED,
    )
    started = time.perf_counter()
    rf_model.fit(rf_data["features"], rf_data["target"])
    rf_fit_seconds = time.perf_counter() - started
    sample_count = min(20000, len(rf_data["features"]))
    rf_sample = rf_data["features"][:sample_count]
    rf_batches = [
        rf_sample[start : start + BATCH_SIZE]
        for start in range(0, len(rf_sample), BATCH_SIZE)
    ][:REPEATS]
    rf_runtime = benchmark_callable(rf_model.predict_proba, rf_batches)

    cnn_data = load_cnn_dataset("mm-ADL")
    checkpoint = (
        EXPERIMENT_ROOT
        / "cnn"
        / "mm-ADL__LOSO"
        / "models"
        / "loso_sub-11.pt"
    )
    cnn_model = TinyFallCNN(feature_channels=14)
    cnn_model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    cnn_model.eval()
    cnn_sample = torch.from_numpy(cnn_data["features"][:sample_count])
    cnn_batches = [
        cnn_sample[start : start + BATCH_SIZE]
        for start in range(0, len(cnn_sample), BATCH_SIZE)
    ][:REPEATS]

    def cnn_predict(batch):
        with torch.inference_mode():
            return torch.sigmoid(cnn_model(batch))

    cnn_runtime = benchmark_callable(cnn_predict, cnn_batches)
    report = {
        "device": "CPU, one PyTorch thread, RF n_jobs=1",
        "batch_size": BATCH_SIZE,
        "rf": {
            "window_features": int(rf_data["features"].shape[1]),
            "trees": len(rf_model.estimators_),
            "nodes": int(
                sum(tree.tree_.node_count for tree in rf_model.estimators_)
            ),
            "fit_seconds_full_mm_adl": rf_fit_seconds,
            "inference": rf_runtime,
        },
        "cnn": {
            "input_shape": [
                int(cnn_data["features"].shape[1]),
                int(cnn_data["features"].shape[2]),
            ],
            "parameters": int(
                sum(parameter.numel() for parameter in cnn_model.parameters())
            ),
            "checkpoint_bytes": checkpoint.stat().st_size,
            "inference": cnn_runtime,
        },
    }
    (OUTPUT / "runtime_benchmark.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
