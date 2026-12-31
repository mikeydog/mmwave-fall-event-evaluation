from __future__ import annotations

import os
import time
from pathlib import Path

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from run_mmadl_rf_baseline import EXPERIMENT_ROOT
from run_mmadl_rf_geometry_delayed import load_delayed_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1" / "runtime"
EVENTS = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
SEED = 42


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(EVENTS, encoding="utf-8-sig")
    source = load_delayed_dataset(
        "mm-ADL",
        events,
        post_event_seconds=2.0,
    )
    target = load_delayed_dataset(
        "mm-ADL-Home",
        events,
        post_event_seconds=2.0,
    )
    model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=250,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=False,
        random_state=SEED,
    )
    started = time.perf_counter()
    model.fit(source["features"], source["target"])
    fit_seconds = time.perf_counter() - started
    sample = target["features"][:10240]
    model.predict_proba(sample[:512])
    model.predict_proba(sample[512:1024])
    started = time.perf_counter()
    for offset in range(0, len(sample), 512):
        model.predict_proba(sample[offset : offset + 512])
    inference_seconds = time.perf_counter() - started
    model_path = OUTPUT_ROOT / "hgb_model.joblib"
    joblib.dump(model, model_path)
    report = {
        "device": "CPU, one OpenMP thread",
        "training_windows": int(len(source["features"])),
        "test_windows_benchmarked": int(len(sample)),
        "window_features": int(source["features"].shape[1]),
        "model": "HistGradientBoostingClassifier",
        "max_iter": 250,
        "max_leaf_nodes": 31,
        "fit_seconds": fit_seconds,
        "inference_seconds": inference_seconds,
        "milliseconds_per_window": inference_seconds * 1000 / len(sample),
        "model_bytes": model_path.stat().st_size,
    }
    (OUTPUT_ROOT / "hgb_runtime.json").write_text(
        __import__("json").dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(__import__("json").dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
