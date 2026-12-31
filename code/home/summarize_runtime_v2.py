from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2"
OUTPUT = EXPERIMENT_ROOT / "runtime" / "runtime_benchmark_complete.json"


def main():
    benchmark = json.loads(
        (
            EXPERIMENT_ROOT / "runtime" / "runtime_benchmark.json"
        ).read_text(encoding="utf-8")
    )
    rf_folds = pd.read_csv(
        EXPERIMENT_ROOT / "rf" / "mm-ADL__LOSO" / "fold_metrics.csv",
        encoding="utf-8-sig",
    )
    cnn_folds = pd.read_csv(
        EXPERIMENT_ROOT / "cnn" / "mm-ADL__LOSO" / "fold_metrics.csv",
        encoding="utf-8-sig",
    )
    benchmark["rf"]["fold_fit_predict_seconds"] = {
        "mean": float(rf_folds["fit_predict_seconds"].mean()),
        "sum": float(rf_folds["fit_predict_seconds"].sum()),
    }
    benchmark["cnn"]["fold_train_seconds"] = {
        "mean": float(cnn_folds["train_seconds"].mean()),
        "sum": float(cnn_folds["train_seconds"].sum()),
    }
    OUTPUT.write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(benchmark, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
