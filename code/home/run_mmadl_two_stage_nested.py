from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from evaluate_mmadl_events import extract_alarms
from run_mmadl_rf_baseline import EXPERIMENT_ROOT
from run_mmadl_rf_geometry_delayed import load_delayed_dataset
from run_mmadl_hgb_geometry_nested import fit_hgb
from run_mmadl_two_stage_verifier import load_context


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = (
    ROOT / "04_Experiments" / "mmadl_geom_v1" / "two_stage_nested"
)
EVENTS = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
RECORDINGS = EXPERIMENT_ROOT / "mmadl_recording_summary.csv"
SPLITS = EXPERIMENT_ROOT / "mmadl_split_assignments.csv"
SOURCE_PREDICTIONS = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "hgb_loso"
    / "predictions.csv"
)

POST_EVENT_SECONDS = 2.0
CONTEXT_SECONDS = 6.0
DECISION_WAIT_SECONDS = 2.0
SHOTS_PER_DONOR = 10
CALIBRATION_WEIGHT = 10.0
STAGE1_THRESHOLD = 0.45
STAGE1_SMOOTH = 5
STAGE1_MIN_WINDOWS = 3
VERIFIER_THRESHOLDS = np.round(np.arange(0.10, 0.96, 0.05), 2)
FALSE_ALARM_BUDGETS = [0.5, 1.0, 2.0, 5.0]
SEED = 42


def fit_verifier(features, target):
    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=31,
        l2_regularization=2.0,
        class_weight="balanced",
        early_stopping=False,
        random_state=SEED,
    )
    model.fit(features, target)
    return model


def candidate_rows(dataset, predictions, events, context_end_offset):
    event_lookup = {
        recording_id: group.sort_values("start_time_s")
        for recording_id, group in events.loc[
            events["dataset"] == dataset
        ].groupby("recording_id")
    }
    rows = []
    for recording_id, group in predictions.groupby("recording_id"):
        group = group.sort_values("window_end_time")
        alarms = extract_alarms(
            group["window_end_time"].to_numpy(float),
            group["score"].to_numpy(float),
            STAGE1_THRESHOLD,
            STAGE1_SMOOTH,
            STAGE1_MIN_WINDOWS,
            1.0,
        )
        ground_truth = event_lookup.get(recording_id)
        for alarm in alarms:
            decision_time = alarm["start_time"] + context_end_offset
            if ground_truth is None or ground_truth.empty:
                matched = False
            else:
                matched = bool(
                    (
                        (decision_time >= ground_truth["start_time_s"])
                        & (
                            decision_time
                            <= ground_truth["end_time_s"] + POST_EVENT_SECONDS
                        )
                    ).any()
                )
            context = load_context(
                dataset,
                recording_id,
                decision_time,
            )
            rows.append(
                {
                    "recording_id": recording_id,
                    "stage1_start_time": alarm["start_time"],
                    "decision_time": decision_time,
                    "label": int(matched),
                    "stage1_score": alarm["max_score"],
                    "candidate_duration": (
                        alarm["end_time"] - alarm["start_time"]
                    ),
                    "context": context,
                }
            )
    if not rows:
        return empty_candidates()
    return pd.DataFrame(rows)


def verifier_matrix(candidates):
    if candidates.empty:
        return np.empty((0, 0), dtype=np.float32)
    context = np.vstack(candidates["context"].to_numpy())
    extra = candidates[
        ["stage1_score", "candidate_duration"]
    ].to_numpy(dtype=np.float32)
    return np.concatenate([context, extra], axis=1)


def add_oof_verifier_scores(
    source_candidates,
    candidates,
    donor_lookup,
):
    scored = []
    donors = sorted(donor_lookup.unique())
    source_x = verifier_matrix(source_candidates)
    source_y = source_candidates["label"].to_numpy(int)
    for donor in donors:
        train_rows = candidates.loc[
            candidates["recording_id"].map(donor_lookup).ne(donor)
        ]
        test_rows = candidates.loc[
            candidates["recording_id"].map(donor_lookup).eq(donor)
        ].copy()
        if test_rows.empty:
            continue
        train_x = np.concatenate(
            [source_x, verifier_matrix(train_rows)],
            axis=0,
        )
        train_y = np.concatenate(
            [source_y, train_rows["label"].to_numpy(int)],
        )
        model = fit_verifier(train_x, train_y)
        test_rows["verifier_score"] = model.predict_proba(
            verifier_matrix(test_rows)
        )[:, 1]
        scored.append(test_rows)
    if not scored:
        return candidates.iloc[0:0].assign(verifier_score=[])
    return pd.concat(scored, ignore_index=True)


def event_curve(candidates, events, hours, thresholds=None):
    if thresholds is None:
        thresholds = VERIFIER_THRESHOLDS
    event_lookup = {
        recording_id: group.sort_values("start_time_s")
        for recording_id, group in events.groupby("recording_id")
    }
    total_events = int(len(events))
    rows = []
    for threshold in thresholds:
        selected = candidates.loc[
            candidates["verifier_score"] >= threshold
        ]
        detected = set()
        false_alarms = 0
        delays = []
        for row in selected.itertuples(index=False):
            ground_truth = event_lookup.get(row.recording_id)
            if ground_truth is None or ground_truth.empty:
                false_alarms += 1
                continue
            overlapping = ground_truth[
                (row.decision_time >= ground_truth["start_time_s"])
                & (
                    row.decision_time
                    <= ground_truth["end_time_s"] + POST_EVENT_SECONDS
                )
            ]
            if overlapping.empty:
                false_alarms += 1
                continue
            for event_index, event in overlapping.iterrows():
                detected.add(event_index)
                delays.append(
                    row.decision_time - float(event["start_time_s"])
                )
        rows.append(
            {
                "verifier_threshold": float(threshold),
                "events": total_events,
                "detected_events": len(detected),
                "event_recall": (
                    len(detected) / total_events if total_events else math.nan
                ),
                "false_alarm_episodes": false_alarms,
                "false_alarms_per_hour": false_alarms / hours,
                "median_detection_delay_s": (
                    float(np.median(delays)) if delays else math.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def select_budget_rule(curve, budget):
    eligible = curve.loc[
        curve["false_alarms_per_hour"] <= budget
    ]
    if eligible.empty:
        return None
    return eligible.sort_values(
        ["event_recall", "false_alarms_per_hour"],
        ascending=[False, True],
    ).iloc[0]


def wilson_interval(successes, total, z=1.959963984540054):
    if total == 0:
        return [math.nan, math.nan]
    p = successes / total
    denominator = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denominator
    half = (
        z
        * math.sqrt(
            p * (1.0 - p) / total + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [center - half, center + half]


def empty_candidates():
    return pd.DataFrame(
        columns=[
            "recording_id",
            "stage1_start_time",
            "decision_time",
            "label",
            "stage1_score",
            "candidate_duration",
            "context",
        ]
    )


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    event_frame = pd.read_csv(EVENTS, encoding="utf-8-sig")
    recording_frame = pd.read_csv(RECORDINGS, encoding="utf-8-sig")
    source_predictions = pd.read_csv(
        SOURCE_PREDICTIONS,
        encoding="utf-8-sig",
    )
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
    home_events = event_frame.loc[
        event_frame["dataset"] == "mm-ADL-Home"
    ]
    home_recording_frame = recording_frame.loc[
        recording_frame["dataset"] == "mm-ADL-Home"
    ]
    duration_lookup = home_recording_frame.set_index("recording_id")[
        "grid_duration_s"
    ].to_dict()
    subject_lookup = target["manifest"].set_index("recording_id")[
        "subject_id"
    ].to_dict()
    target_subject = pd.Series(
        target["recording_id"],
        name="subject_id",
    ).map(subject_lookup)
    subjects = sorted(target["manifest"]["subject_id"].unique())
    splits = pd.read_csv(SPLITS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]

    source_candidates = candidate_rows(
        "mm-ADL",
        source_predictions,
        event_frame,
        DECISION_WAIT_SECONDS,
    )
    source_x = verifier_matrix(source_candidates)
    source_y = source_candidates["label"].to_numpy(int)

    recipe_rows = []
    fold_rows = []
    candidate_rows_all = []
    for test_subject in subjects:
        donors = [value for value in subjects if value != test_subject]
        calibration_ids = []
        donor_validation_ids = []
        for donor in donors:
            donor_ids = (
                target["manifest"]
                .loc[target["manifest"]["subject_id"] == donor, "recording_id"]
                .tolist()
            )
            calibration_id = next(
                recording_id
                for recording_id in donor_ids
                if len(
                    home_events.loc[
                        home_events["recording_id"] == recording_id
                    ]
                )
                >= SHOTS_PER_DONOR
            )
            calibration_ids.append(calibration_id)
            donor_validation_ids.extend(
                [
                    recording_id
                    for recording_id in donor_ids
                    if recording_id != calibration_id
                ]
            )
        calibration_mask = pd.Series(
            target["recording_id"]
        ).isin(calibration_ids).to_numpy()
        validation_mask = pd.Series(
            target["recording_id"]
        ).isin(donor_validation_ids).to_numpy()
        test_ids = list(
            splits.loc[
                (splits["heldout_group"] == test_subject)
                & (splits["assigned_split"] == "test"),
                "recording_id",
            ]
        )
        test_mask = pd.Series(target["recording_id"]).isin(test_ids).to_numpy()

        train_features = np.concatenate(
            [source["features"], target["features"][calibration_mask]],
        )
        train_target = np.concatenate(
            [source["target"], target["target"][calibration_mask]],
        )
        weights = np.ones(len(train_target), dtype=np.float32)
        weights[-int(calibration_mask.sum()) :] = CALIBRATION_WEIGHT
        stage1 = fit_hgb(train_features, train_target, weights)

        validation_predictions = pd.DataFrame(
            {
                "recording_id": target["recording_id"][validation_mask],
                "window_end_time": target["window_end_time"][validation_mask],
                "score": stage1.predict_proba(
                    target["features"][validation_mask]
                )[:, 1],
            }
        )
        test_predictions = pd.DataFrame(
            {
                "recording_id": target["recording_id"][test_mask],
                "window_end_time": target["window_end_time"][test_mask],
                "score": stage1.predict_proba(
                    target["features"][test_mask]
                )[:, 1],
            }
        )
        validation_candidates = candidate_rows(
            "mm-ADL-Home",
            validation_predictions,
            event_frame,
            DECISION_WAIT_SECONDS,
        )
        test_candidates = candidate_rows(
            "mm-ADL-Home",
            test_predictions,
            event_frame,
            DECISION_WAIT_SECONDS,
        )
        validation_subject = validation_candidates["recording_id"].map(
            subject_lookup
        )
        oof_candidates = add_oof_verifier_scores(
            source_candidates,
            validation_candidates,
            validation_subject,
        )
        validation_events = home_events.loc[
            home_events["recording_id"].isin(donor_validation_ids)
        ]
        validation_hours = sum(
            duration_lookup[recording_id]
            for recording_id in donor_validation_ids
        ) / 3600.0
        validation_curve = event_curve(
            oof_candidates,
            validation_events,
            validation_hours,
        )

        final_verifier_train = pd.concat(
            [source_candidates, validation_candidates],
            ignore_index=True,
        )
        final_verifier = fit_verifier(
            verifier_matrix(final_verifier_train),
            final_verifier_train["label"].to_numpy(int),
        )
        if not test_candidates.empty:
            test_candidates = test_candidates.copy()
            test_candidates["verifier_score"] = final_verifier.predict_proba(
                verifier_matrix(test_candidates)
            )[:, 1]
        else:
            test_candidates = test_candidates.assign(verifier_score=[])

        test_events = home_events.loc[
            home_events["recording_id"].isin(test_ids)
        ]
        test_hours = sum(
            duration_lookup[recording_id] for recording_id in test_ids
        ) / 3600.0
        test_curve = event_curve(
            test_candidates,
            test_events,
            test_hours,
        )

        for budget in FALSE_ALARM_BUDGETS:
            selected = select_budget_rule(validation_curve, budget)
            if selected is None:
                recipe_rows.append(
                    {
                        "test_subject": test_subject,
                        "target_false_alarms_per_hour": budget,
                        "available": False,
                    }
                )
                continue
            test_result = test_curve.loc[
                np.isclose(
                    test_curve["verifier_threshold"],
                    selected["verifier_threshold"],
                )
            ].iloc[0]
            recipe_rows.append(
                {
                    "test_subject": test_subject,
                    "target_false_alarms_per_hour": budget,
                    "available": True,
                    "calibration_recordings": ";".join(calibration_ids),
                    "verifier_selection_recordings": ";".join(
                        donor_validation_ids
                    ),
                    "verifier_threshold": float(
                        selected["verifier_threshold"]
                    ),
                    "validation_event_recall": float(
                        selected["event_recall"]
                    ),
                    "validation_false_alarms_per_hour": float(
                        selected["false_alarms_per_hour"]
                    ),
                }
            )
            fold_rows.append(
                {
                    "test_subject": test_subject,
                    "target_false_alarms_per_hour": budget,
                    "test_events": int(len(test_events)),
                    "test_hours": test_hours,
                    **test_result.to_dict(),
                }
            )

        if not test_candidates.empty:
            candidate_rows_all.append(
                test_candidates.drop(columns="context").assign(
                    test_subject=test_subject
                )
            )
        print(
            f"finished {test_subject}: "
            f"{len(validation_candidates)} validation candidates, "
            f"{len(test_candidates)} test candidates",
            flush=True,
        )

    recipes = pd.DataFrame(recipe_rows)
    folds = pd.DataFrame(fold_rows)
    recipes.to_csv(
        OUTPUT_ROOT / "recipes.csv",
        index=False,
        encoding="utf-8-sig",
    )
    folds.to_csv(
        OUTPUT_ROOT / "folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if candidate_rows_all:
        pd.concat(candidate_rows_all, ignore_index=True).to_csv(
            OUTPUT_ROOT / "test_candidates.csv",
            index=False,
            encoding="utf-8-sig",
        )

    pooled = {}
    for budget, group in folds.groupby(
        "target_false_alarms_per_hour"
    ):
        detected = int(group["detected_events"].sum())
        events = int(group["test_events"].sum())
        false_alarms = int(group["false_alarm_episodes"].sum())
        hours = float(group["test_hours"].sum())
        pooled[str(budget)] = {
            "subjects_with_rule": int(len(group)),
            "subjects_total": len(subjects),
            "all_test_subjects_covered": bool(len(group) == len(subjects)),
            "events": events,
            "detected_events": detected,
            "event_recall": detected / events if events else math.nan,
            "event_recall_95ci_wilson": wilson_interval(detected, events),
            "false_alarm_episodes": false_alarms,
            "test_hours": hours,
            "false_alarms_per_hour": false_alarms / hours,
            "event_precision": (
                detected / (detected + false_alarms)
                if detected + false_alarms
                else math.nan
            ),
            "median_detection_delay_s": float(
                group["median_detection_delay_s"].median()
            ),
        }
    report = {
        "protocol": (
            "strict nested two-stage: each test subject is absent from "
            "stage-1 calibration, verifier training, and threshold selection; "
            "verifier threshold is selected on donor-subject out-of-fold "
            "candidate scores"
        ),
        "post_event_seconds": POST_EVENT_SECONDS,
        "decision_wait_seconds": DECISION_WAIT_SECONDS,
        "context_seconds": CONTEXT_SECONDS,
        "stage1": {
            "threshold": STAGE1_THRESHOLD,
            "smooth_windows": STAGE1_SMOOTH,
            "min_alarm_windows": STAGE1_MIN_WINDOWS,
            "note": (
                "fixed candidate-generation rule; the verifier threshold is "
                "the target-domain quantity selected from donor records"
            ),
        },
        "verifier_thresholds": VERIFIER_THRESHOLDS.tolist(),
        "pooled": pooled,
    }
    (OUTPUT_ROOT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
