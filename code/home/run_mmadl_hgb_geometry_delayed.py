from __future__ import annotations

import json
import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from run_mmadl_rf_baseline import EXPERIMENT_ROOT, calculate_metrics
from run_mmadl_rf_geometry_delayed import load_delayed_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1" / "hgb_delayed"
EVENT_SUMMARY = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
SEED = 42


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--post-event-seconds", type=float, default=1.0)
    args = parser.parse_args()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    source = load_delayed_dataset(
        "mm-ADL",
        events,
        post_event_seconds=args.post_event_seconds,
    )
    target = load_delayed_dataset(
        "mm-ADL-Home",
        events,
        post_event_seconds=args.post_event_seconds,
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
    model.fit(source["features"], source["target"])
    score = model.predict_proba(target["features"])[:, 1]
    metrics = calculate_metrics(target["target"], score)
    pd.DataFrame(
        {
            "recording_id": target["recording_id"],
            "window_end_time": target["window_end_time"],
            "y_true": target["target"],
            "score": score,
        }
    ).to_csv(
        OUTPUT_ROOT / "predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    report = {
        "method": "histogram gradient boosting on delayed geometry features",
        "post_event_seconds": args.post_event_seconds,
        "cross_environment": metrics,
    }
    output_name = f"metrics_{args.post_event_seconds:.1f}s.json"
    (OUTPUT_ROOT / output_name).write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
