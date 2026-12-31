from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from run_mmadl_rf_baseline import (
    EXPERIMENT_ROOT,
    calculate_metrics,
    load_dataset,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "fewshot"
EVENT_SUMMARY = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
SPLIT_ASSIGNMENTS = EXPERIMENT_ROOT / "mmadl_split_assignments.csv"
SHOTS = [0, 1, 3, 5, 10]
CALIBRATION_WEIGHT = 20.0
NEGATIVES_PER_POSITIVE = 10
SEED = 42


def fit_rf(train_features, train_target, weights, test_features):
    model = RandomForestClassifier(
        n_estimators=200,
        max_features="sqrt",
        min_samples_leaf=3,
        max_depth=24,
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=SEED,
    )
    model.fit(train_features, train_target, sample_weight=weights)
    return model.predict_proba(test_features)[:, 1]


def select_calibration_windows(
    dataset,
    event_frame,
    calibration_subject,
    shots,
    rng,
):
    subject_mask = dataset["manifest"].set_index("recording_id").loc[
        dataset["recording_id"],
        "subject_id",
    ].to_numpy() == calibration_subject
    if shots == 0:
        return (
            dataset["features"][subject_mask][:0],
            dataset["target"][subject_mask][:0],
        )

    candidate_events = event_frame.loc[
        event_frame["subject_id"] == calibration_subject
    ].copy()
    if len(candidate_events) < shots:
        raise ValueError(
            f"{calibration_subject}: only {len(candidate_events)} events"
        )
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
            & (dataset["window_end_time"] < event.end_time_s)
        )
    positive_indices = np.flatnonzero(positive_mask)
    negative_indices = np.flatnonzero(
        subject_mask & (dataset["target"] == 0)
    )
    negative_count = min(
        len(negative_indices),
        max(50, len(positive_indices) * NEGATIVES_PER_POSITIVE),
    )
    selected_negative = rng.choice(
        negative_indices,
        size=negative_count,
        replace=False,
    )
    selected = np.r_[positive_indices, selected_negative]
    return dataset["features"][selected], dataset["target"][selected]


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    source = load_dataset("mm-ADL")
    target = load_dataset("mm-ADL-Home")
    event_frame = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    event_frame = event_frame.loc[event_frame["dataset"] == "mm-ADL-Home"]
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
    results = {}
    for shots in SHOTS:
        fold_rows = []
        for subject in subjects:
            test_ids = set(
                splits.loc[
                    (splits["heldout_group"] == subject)
                    & (splits["assigned_split"] == "test"),
                    "recording_id",
                ]
            )
            test_mask = np.isin(target["recording_id"], list(test_ids))
            calibration_subject = donor_for[subject]
            rng = np.random.default_rng(SEED + subjects.index(subject) * 100 + shots)
            calibration_features, calibration_target = select_calibration_windows(
                target,
                event_frame,
                calibration_subject,
                shots,
                rng,
            )
            train_features = np.concatenate(
                [source["features"], calibration_features],
                axis=0,
            )
            train_target = np.concatenate(
                [source["target"], calibration_target],
                axis=0,
            )
            weights = np.ones(len(train_target), dtype=np.float32)
            if len(calibration_target):
                weights[-len(calibration_target) :] = CALIBRATION_WEIGHT
            score = fit_rf(
                train_features,
                train_target,
                weights,
                target["features"][test_mask],
            )
            fold_rows.append(
                {
                    "fold_id": f"home_loso_{subject}",
                    "test_subject": subject,
                    "calibration_subject": calibration_subject,
                    "calibration_positives": int(calibration_target.sum()),
                    "calibration_negatives": int(
                        (calibration_target == 0).sum()
                    ),
                    **calculate_metrics(
                        target["target"][test_mask],
                        score,
                    ),
                }
            )
            print(
                f"shots={shots} test={subject} donor={calibration_subject} "
                f"AUROC={fold_rows[-1]['auroc']:.4f} "
                f"AUPRC={fold_rows[-1]['auprc']:.4f}",
                flush=True,
            )
        frame = pd.DataFrame(fold_rows)
        results[str(shots)] = {
            "folds": fold_rows,
            "auroc_mean": float(frame["auroc"].mean()),
            "auroc_std": float(frame["auroc"].std(ddof=1)),
            "auprc_mean": float(frame["auprc"].mean()),
            "auprc_std": float(frame["auprc"].std(ddof=1)),
        }

    report = {
        "protocol": (
            "source-trained few-shot target calibration; each Home test "
            "subject is disjoint from its cyclic calibration subject"
        ),
        "calibration_weight": CALIBRATION_WEIGHT,
        "donor_for": donor_for,
        "results": results,
    }
    (OUTPUT_ROOT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
