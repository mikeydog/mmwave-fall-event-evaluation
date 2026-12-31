from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from run_mmadl_hgb_geometry_nested import fit_hgb
from run_mmadl_rf_geometry_delayed import load_delayed_dataset
from run_mmadl_two_stage_nested import (
    CALIBRATION_WEIGHT,
    CONTEXT_SECONDS,
    DECISION_WAIT_SECONDS,
    EVENTS,
    FALSE_ALARM_BUDGETS,
    POST_EVENT_SECONDS,
    RECORDINGS,
    SHOTS_PER_DONOR,
    SOURCE_PREDICTIONS,
    SPLITS,
    STAGE1_MIN_WINDOWS,
    STAGE1_SMOOTH,
    STAGE1_THRESHOLD,
    candidate_rows,
    event_curve,
    fit_verifier,
    select_budget_rule,
    verifier_matrix,
    wilson_interval,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = (
    ROOT / "04_Experiments" / "mmadl_geom_v1" / "two_stage_sourcever_nested"
)
VERIFIER_THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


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
    home_recordings = recording_frame.loc[
        recording_frame["dataset"] == "mm-ADL-Home"
    ]
    duration_lookup = home_recordings.set_index("recording_id")[
        "grid_duration_s"
    ].to_dict()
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
    verifier = fit_verifier(
        verifier_matrix(source_candidates),
        source_candidates["label"].to_numpy(int),
    )

    recipe_rows = []
    fold_rows = []
    validation_curve_rows = []
    test_candidate_rows = []
    for test_subject in subjects:
        donors = [value for value in subjects if value != test_subject]
        calibration_ids = []
        validation_ids = []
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
            validation_ids.extend(
                recording_id
                for recording_id in donor_ids
                if recording_id != calibration_id
            )
        calibration_mask = pd.Series(
            target["recording_id"]
        ).isin(calibration_ids).to_numpy()
        validation_mask = pd.Series(
            target["recording_id"]
        ).isin(validation_ids).to_numpy()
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
        if not validation_candidates.empty:
            validation_candidates = validation_candidates.copy()
            validation_candidates["verifier_score"] = (
                verifier.predict_proba(
                    verifier_matrix(validation_candidates)
                )[:, 1]
            )
        else:
            validation_candidates = validation_candidates.assign(
                verifier_score=[]
            )
        if not test_candidates.empty:
            test_candidates = test_candidates.copy()
            test_candidates["verifier_score"] = verifier.predict_proba(
                verifier_matrix(test_candidates)
            )[:, 1]
        else:
            test_candidates = test_candidates.assign(verifier_score=[])

        validation_events = home_events.loc[
            home_events["recording_id"].isin(validation_ids)
        ]
        validation_hours = sum(
            duration_lookup[recording_id] for recording_id in validation_ids
        ) / 3600.0
        validation_curve = event_curve(
            validation_candidates,
            validation_events,
            validation_hours,
            thresholds=VERIFIER_THRESHOLDS,
        )
        validation_curve.insert(0, "test_subject", test_subject)
        validation_curve_rows.append(validation_curve)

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
            thresholds=VERIFIER_THRESHOLDS,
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
                    "verifier_selection_recordings": ";".join(validation_ids),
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
            test_candidate_rows.append(
                test_candidates.drop(columns="context").assign(
                    test_subject=test_subject
                )
            )
        print(
            f"finished {test_subject}: "
            f"{len(validation_candidates)} validation, "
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
    pd.concat(validation_curve_rows, ignore_index=True).to_csv(
        OUTPUT_ROOT / "validation_curves.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if test_candidate_rows:
        pd.concat(test_candidate_rows, ignore_index=True).to_csv(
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
            "median_of_subject_medians_delay_s": float(
                group["median_detection_delay_s"].median()
            ),
        }
    report = {
        "protocol": (
            "strict nested target calibration with source-only verifier: "
            "stage 1 is calibrated on three donor subjects; the verifier is "
            "trained on mm-ADL only; donor recordings select its threshold; "
            "the fourth Home subject is test-only"
        ),
        "post_event_seconds": POST_EVENT_SECONDS,
        "decision_wait_seconds": DECISION_WAIT_SECONDS,
        "context_seconds": CONTEXT_SECONDS,
        "stage1": {
            "threshold": STAGE1_THRESHOLD,
            "smooth_windows": STAGE1_SMOOTH,
            "min_alarm_windows": STAGE1_MIN_WINDOWS,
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
