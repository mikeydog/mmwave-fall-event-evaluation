from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from run_mmadl_rf_baseline import EXPERIMENT_ROOT, calculate_metrics
from run_mmadl_rf_geometry_delayed import load_delayed_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1" / "hgb_delayed_fewshot"
EVENT_SUMMARY = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
SPLIT_ASSIGNMENTS = EXPERIMENT_ROOT / "mmadl_split_assignments.csv"
SHOTS = [1, 3, 5, 10]
POST_EVENT_SECONDS = 2.0
CALIBRATION_WEIGHT = 10.0
NEGATIVES_PER_POSITIVE = 10
SEED = 42


def fit_hgb(train_features, train_target, weights, test_features):
    model = HistGradientBoostingClassifier(
        learning_rate=0.06,
        max_iter=250,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        class_weight="balanced",
        early_stopping=False,
        random_state=SEED,
    )
    model.fit(train_features, train_target, sample_weight=weights)
    return model.predict_proba(test_features)[:, 1]


def select_calibration(dataset, events, subject, shots, rng):
    manifest = dataset["manifest"].set_index("recording_id")
    record_subject = manifest.loc[
        dataset["recording_id"],
        "subject_id",
    ].to_numpy()
    subject_mask = record_subject == subject
    candidate_events = events.loc[events["subject_id"] == subject]
    selected_events = candidate_events.sample(
        n=shots,
        random_state=int(rng.integers(0, 2**31 - 1)),
    )
    positive_mask = np.zeros(len(dataset["target"]), dtype=bool)
    for event in selected_events.itertuples(index=False):
        positive_mask |= (
            subject_mask
            & (dataset["recording_id"] == event.recording_id)
            & (dataset["window_end_time"] >= event.start_time_s)
            & (
                dataset["window_end_time"]
                < event.end_time_s + POST_EVENT_SECONDS
            )
        )
    positive = np.flatnonzero(positive_mask)
    negative = np.flatnonzero(subject_mask & (dataset["target"] == 0))
    sample_negative = rng.choice(
        negative,
        size=min(
            len(negative),
            max(50, len(positive) * NEGATIVES_PER_POSITIVE),
        ),
        replace=False,
    )
    selected = np.r_[positive, sample_negative]
    return dataset["features"][selected], dataset["target"][selected]


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    event_frame = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    source = load_delayed_dataset(
        "mm-ADL",
        event_frame,
        post_event_seconds=POST_EVENT_SECONDS,
    )
    target = load_delayed_dataset(
        "mm-ADL-Home",
        event_frame,
        post_event_seconds=POST_EVENT_SECONDS,
    )
    events = event_frame.loc[event_frame["dataset"] == "mm-ADL-Home"]
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]
    subjects = sorted(target["manifest"]["subject_id"].unique())
    donor_for = {
        subject: subjects[(index + 1) % len(subjects)]
        for index, subject in enumerate(subjects)
    }
    report = {"donor_for": donor_for, "results": {}}
    prediction_rows = []
    for shots in SHOTS:
        fold_rows = []
        for subject_index, subject in enumerate(subjects):
            test_ids = list(
                splits.loc[
                    (splits["heldout_group"] == subject)
                    & (splits["assigned_split"] == "test"),
                    "recording_id",
                ]
            )
            test_mask = np.isin(target["recording_id"], test_ids)
            calibration_subject = donor_for[subject]
            rng = np.random.default_rng(
                SEED + subject_index * 100 + shots
            )
            calibration_features, calibration_target = select_calibration(
                target,
                events,
                calibration_subject,
                shots,
                rng,
            )
            train_features = np.concatenate(
                [source["features"], calibration_features],
            )
            train_target = np.concatenate(
                [source["target"], calibration_target],
            )
            weights = np.ones(len(train_target), dtype=np.float32)
            weights[-len(calibration_target) :] = CALIBRATION_WEIGHT
            score = fit_hgb(
                train_features,
                train_target,
                weights,
                target["features"][test_mask],
            )
            metrics = calculate_metrics(target["target"][test_mask], score)
            fold_rows.append(
                {
                    "fold_id": f"home_loso_{subject}",
                    "test_subject": subject,
                    "calibration_subject": calibration_subject,
                    **metrics,
                }
            )
            test_indices = np.flatnonzero(test_mask)
            for index, value in zip(test_indices, score):
                prediction_rows.append(
                    {
                        "shots": shots,
                        "recording_id": target["recording_id"][index],
                        "window_end_time": target["window_end_time"][index],
                        "y_true": target["target"][index],
                        "score": value,
                    }
                )
            print(
                f"shots={shots} subject={subject} "
                f"AUROC={metrics['auroc']:.4f} "
                f"AUPRC={metrics['auprc']:.4f}",
                flush=True,
            )
        frame = pd.DataFrame(fold_rows)
        report["results"][str(shots)] = {
            "folds": fold_rows,
            "auroc_mean": float(frame["auroc"].mean()),
            "auroc_std": float(frame["auroc"].std(ddof=1)),
            "auprc_mean": float(frame["auprc"].mean()),
            "auprc_std": float(frame["auprc"].std(ddof=1)),
        }
    pd.DataFrame(prediction_rows).to_csv(
        OUTPUT_ROOT / "predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (OUTPUT_ROOT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
