from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from run_mmadl_hgb_geometry_nested import EVENT_SUMMARY
from run_mmadl_rf_geometry_delayed import load_delayed_dataset


ROOT = Path(__file__).resolve().parents[2]
PRED_DIR = (
    ROOT / "04_Experiments" / "mmadl_geom_v1" / "v3_main_source_1s"
)
OUTPUT = PRED_DIR / "calibrated_window_metrics.csv"


def main():
    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    target = load_delayed_dataset(
        "mm-ADL-Home",
        events,
        post_event_seconds=1.0,
    )
    labels = pd.DataFrame(
        {
            "recording_id": target["recording_id"],
            "window_end_time": pd.Series(
                target["window_end_time"]
            ).round(6),
            "y_true": target["target"],
        }
    )
    rows = []
    for path in sorted(PRED_DIR.glob("predictions_sub-*.csv")):
        subject = path.stem.split("_", 1)[1]
        predictions = pd.read_csv(path, encoding="utf-8-sig")
        predictions["window_end_time"] = predictions[
            "window_end_time"
        ].round(6)
        merged = predictions.merge(
            labels,
            on=["recording_id", "window_end_time"],
            how="left",
            validate="one_to_one",
        )
        if merged["y_true"].isna().any():
            raise ValueError(f"{subject}: missing labels after merge")
        rows.append(
            {
                "group": subject,
                "windows": len(merged),
                "positives": int(merged["y_true"].sum()),
                "auroc": roc_auc_score(
                    merged["y_true"], merged["score"]
                ),
                "auprc": average_precision_score(
                    merged["y_true"], merged["score"]
                ),
            }
        )
    all_predictions = pd.concat(
        [
            pd.read_csv(path, encoding="utf-8-sig").assign(
                window_end_time=lambda frame: frame[
                    "window_end_time"
                ].round(6)
            )
            for path in sorted(
                PRED_DIR.glob("predictions_sub-*.csv")
            )
        ],
        ignore_index=True,
    )
    merged = all_predictions.merge(
        labels,
        on=["recording_id", "window_end_time"],
        how="left",
        validate="one_to_one",
    )
    rows.append(
        {
            "group": "pooled",
            "windows": len(merged),
            "positives": int(merged["y_true"].sum()),
            "auroc": roc_auc_score(merged["y_true"], merged["score"]),
            "auprc": average_precision_score(
                merged["y_true"], merged["score"]
            ),
        }
    )
    result = pd.DataFrame(rows)
    result.to_csv(OUTPUT, index=False, encoding="utf-8-sig")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
