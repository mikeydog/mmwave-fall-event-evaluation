from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


from run_mmadl_rf_oldfeatures_delayed import (
    EVENTS,
    load_dataset as load_old_features,
)
from run_mmadl_rf_geometry_delayed import (
    fit_rf as fit_geometry_rf,
    load_delayed_dataset,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = (
    ROOT / "04_Experiments" / "mmadl_geom_v1" / "v3_factorial_2s_backward"
)


def fit_hgb(train_features, train_target, test_features):
    model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=250,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=False,
        random_state=42,
    )
    model.fit(train_features, train_target)
    return model.predict_proba(test_features)[:, 1]


def fit_rf_old(train_features, train_target, test_features):
    model = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=3,
        max_depth=24,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=42,
    )
    model.fit(train_features, train_target)
    return model.predict_proba(test_features)[:, 1]


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / "predictions").mkdir(exist_ok=True)
    events = pd.read_csv(EVENTS, encoding="utf-8-sig")

    old_source = load_old_features("mm-ADL", events)
    old_target = load_old_features("mm-ADL-Home", events)
    geometry_source = load_delayed_dataset(
        "mm-ADL", events, post_event_seconds=2.0
    )
    geometry_target = load_delayed_dataset(
        "mm-ADL-Home", events, post_event_seconds=2.0
    )

    if len(old_target["target"]) != len(geometry_target["target"]):
        raise ValueError(
            "14-feature and 30-feature target windows do not match: "
            f"{len(old_target['target'])} vs {len(geometry_target['target'])}"
        )

    runs = [
        ("14-RF", old_source, old_target),
        ("14-HGB", old_source, old_target),
        ("30-RF", geometry_source, geometry_target),
        ("30-HGB", geometry_source, geometry_target),
    ]

    rows = []
    for name, source, target in runs:
        if name == "14-RF":
            score = fit_rf_old(
                source["features"], source["target"], target["features"]
            )
        elif name == "30-RF":
            score = fit_geometry_rf(source, target)
        else:
            score = fit_hgb(
                source["features"], source["target"], target["features"]
            )
        predictions = pd.DataFrame(
            {
                "recording_id": target["recording_id"],
                "window_end_time": target["window_end_time"],
                "y_true": target["target"],
                "score": score,
            }
        )
        predictions.to_csv(
            OUTPUT_ROOT / "predictions" / f"{name}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        rows.append(
            {
                "method": name,
                "windows": len(target["target"]),
                "positives": int(target["target"].sum()),
                "auroc": float(roc_auc_score(target["target"], score)),
                "auprc": float(average_precision_score(target["target"], score)),
            }
        )
        print(name, rows[-1], flush=True)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(
        OUTPUT_ROOT / "window_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (OUTPUT_ROOT / "metadata.json").write_text(
        json.dumps(
            {
                "post_event_seconds": 2.0,
                "protocol": "source mm-ADL to target mm-ADL-Home, 14 vs 30 single-frame features, RF/HGB",
                "alignment": "backward nearest radar frame at or before each grid time",
                "windows": len(geometry_target["target"]),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
