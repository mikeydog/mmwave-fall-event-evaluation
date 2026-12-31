from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from evaluate_mmadl_events import extract_alarms
from run_mmadl_rf_baseline import calculate_metrics, load_dataset


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "data_audit_backward"
SPLIT_ASSIGNMENTS = EXPERIMENT_ROOT / "mmadl_split_assignments.csv"
EVENT_SUMMARY = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
RECORDING_SUMMARY = EXPERIMENT_ROOT / "mmadl_recording_summary.csv"
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "rf_nested"

THRESHOLDS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SMOOTH_WINDOWS = [1, 3, 5]
MIN_ALARM_WINDOWS = [1, 2, 3]
TARGET_FALSE_ALARMS_PER_HOUR = [0.5, 1.0, 2.0, 5.0]
SEED = 42


def evaluate_scheme(
    prediction_frame,
    event_lookup,
    total_hours,
    total_events,
    threshold,
    smooth_windows,
    min_alarm_windows,
    duration_lookup,
):
    false_alarms = 0
    detected_events = 0
    delays = []
    event_details = []
    recording_metrics = []
    for recording_id, group in prediction_frame.groupby(
        "recording_id",
        sort=False,
    ):
        group = group.sort_values("window_end_time")
        alarms = extract_alarms(
            group["window_end_time"].to_numpy(float),
            group["score"].to_numpy(float),
            threshold,
            smooth_windows,
            min_alarm_windows,
            1.0,
        )
        ground_truth = event_lookup.get(recording_id)
        if ground_truth is None:
            false_alarms += len(alarms)
            recording_metrics.append(
                {
                    "recording_id": recording_id,
                    "events": 0,
                    "detected_events": 0,
                    "false_alarm_episodes": len(alarms),
                    "hours": float(duration_lookup[recording_id]) / 3600.0,
                }
            )
            continue
        recording_false_alarms = 0
        matched = set()
        for alarm in alarms:
            overlapping = ground_truth[
                (alarm["start_time"] <= ground_truth["end_time_s"])
                & (alarm["end_time"] >= ground_truth["start_time_s"])
            ]
            if overlapping.empty:
                false_alarms += 1
                recording_false_alarms += 1
            else:
                matched.update(overlapping.index)
        for event_index, event in ground_truth.iterrows():
            overlapping_alarms = [
                alarm
                for alarm in alarms
                if alarm["start_time"] <= event["end_time_s"]
                and alarm["end_time"] >= event["start_time_s"]
            ]
            detected = bool(overlapping_alarms)
            detection_delay = (
                min(alarm["start_time"] for alarm in overlapping_alarms)
                - float(event["start_time_s"])
                if detected
                else np.nan
            )
            if detected:
                delays.append(detection_delay)
            event_details.append(
                {
                    "recording_id": recording_id,
                    "event_id": int(event_index),
                    "detected": detected,
                    "detection_delay_s": detection_delay,
                }
            )
        detected_events += len(matched)
        recording_metrics.append(
            {
                "recording_id": recording_id,
                "events": int(len(ground_truth)),
                "detected_events": int(len(matched)),
                "false_alarm_episodes": int(recording_false_alarms),
                "hours": float(duration_lookup[recording_id]) / 3600.0,
            }
        )
    return {
        "events": total_events,
        "detected_events": detected_events,
        "event_recall": detected_events / total_events,
        "false_alarm_episodes": false_alarms,
        "false_alarms_per_hour": false_alarms / total_hours,
        "median_detection_delay_s": float(np.median(delays)) if delays else np.nan,
        "detection_delays": delays,
        "event_details": event_details,
        "recording_metrics": recording_metrics,
    }


def main() -> None:
    run_root = OUTPUT_ROOT / "mm-ADL__LOSO"
    run_root.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset("mm-ADL")
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL")
        & (splits["split_protocol"] == "LOSO")
    ]
    event_frame = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recordings = pd.read_csv(RECORDING_SUMMARY, encoding="utf-8-sig")
    event_frame = event_frame.loc[event_frame["dataset"] == "mm-ADL"]
    recordings = recordings.loc[recordings["dataset"] == "mm-ADL"]
    event_lookup = {
        recording_id: group.sort_values("start_time_s")
        for recording_id, group in event_frame.groupby("recording_id", sort=False)
    }
    duration_lookup = recordings.set_index("recording_id")[
        "grid_duration_s"
    ].to_dict()

    scores = np.full(len(dataset["target"]), np.nan, dtype=np.float64)
    fold_metric_rows = []
    calibration_rows = []
    event_metric_rows = []
    event_detail_rows = []
    event_recording_rows = []

    for fold_id, fold in splits.groupby("fold_id", sort=True):
        train_ids = list(
            fold.loc[fold["assigned_split"] == "train", "recording_id"]
        )
        test_ids = list(
            fold.loc[fold["assigned_split"] == "test", "recording_id"]
        )
        if set(train_ids) & set(test_ids):
            raise ValueError(f"{fold_id}: recording leakage")
        train_mask = np.isin(dataset["recording_id"], train_ids)
        test_mask = np.isin(dataset["recording_id"], test_ids)

        model = RandomForestClassifier(
            n_estimators=200,
            max_features="sqrt",
            min_samples_leaf=3,
            max_depth=24,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=SEED,
            oob_score=True,
        )
        model.fit(dataset["features"][train_mask], dataset["target"][train_mask])
        if model.oob_decision_function_ is None:
            raise ValueError(f"{fold_id}: OOB predictions unavailable")
        calibration_scores = model.oob_decision_function_[:, 1]
        if not np.isfinite(calibration_scores).all():
            raise ValueError(f"{fold_id}: non-finite OOB predictions")
        test_scores = model.predict_proba(dataset["features"][test_mask])[:, 1]
        scores[test_mask] = test_scores

        calibration_frame = pd.DataFrame(
            {
                "recording_id": dataset["recording_id"][train_mask],
                "window_end_time": dataset["window_end_time"][train_mask],
                "score": calibration_scores,
            }
        )
        training_events = event_frame.loc[
            event_frame["recording_id"].isin(train_ids)
        ]
        training_hours = float(
            sum(duration_lookup[recording_id] for recording_id in train_ids)
            / 3600.0
        )

        scheme_rows = []
        for threshold, smooth, minimum in itertools.product(
            THRESHOLDS,
            SMOOTH_WINDOWS,
            MIN_ALARM_WINDOWS,
        ):
            metrics = evaluate_scheme(
                calibration_frame,
                event_lookup,
                training_hours,
                len(training_events),
                threshold,
                smooth,
                minimum,
                duration_lookup,
            )
            scheme_rows.append(
                {
                    "threshold": threshold,
                    "smooth_windows": smooth,
                    "min_alarm_windows": minimum,
                    **metrics,
                }
            )
        scheme_frame = pd.DataFrame(scheme_rows)

        test_frame = pd.DataFrame(
            {
                "recording_id": dataset["recording_id"][test_mask],
                "window_end_time": dataset["window_end_time"][test_mask],
                "score": test_scores,
                "y_true": dataset["target"][test_mask],
            }
        )
        test_events = event_frame.loc[
            event_frame["recording_id"].isin(test_ids)
        ]
        test_hours = float(
            sum(duration_lookup[recording_id] for recording_id in test_ids)
            / 3600.0
        )
        for target_far in TARGET_FALSE_ALARMS_PER_HOUR:
            eligible = scheme_frame.loc[
                scheme_frame["false_alarms_per_hour"] <= target_far
            ]
            if eligible.empty:
                raise ValueError(
                    f"{fold_id}: no OOB scheme below {target_far} false alarms/hour"
                )
            selected = eligible.sort_values(
                ["event_recall", "false_alarms_per_hour"],
                ascending=[False, True],
            ).iloc[0]
            test_metrics = evaluate_scheme(
                test_frame,
                event_lookup,
                test_hours,
                len(test_events),
                selected["threshold"],
                int(selected["smooth_windows"]),
                int(selected["min_alarm_windows"]),
                duration_lookup,
            )
            detection_delays = test_metrics.pop("detection_delays")
            event_details = test_metrics.pop("event_details")
            recording_metrics = test_metrics.pop("recording_metrics")
            calibration_rows.append(
                {
                    "fold_id": fold_id,
                    "target_false_alarms_per_hour": float(target_far),
                    "oob_false_alarms_per_hour": float(
                        selected["false_alarms_per_hour"]
                    ),
                    "oob_event_recall": float(selected["event_recall"]),
                    "threshold": float(selected["threshold"]),
                    "smooth_windows": int(selected["smooth_windows"]),
                    "min_alarm_windows": int(selected["min_alarm_windows"]),
                }
            )
            event_metric_rows.append(
                {
                    "fold_id": fold_id,
                    "target_false_alarms_per_hour": float(target_far),
                    **test_metrics,
                    "test_hours": float(test_hours),
                    "detection_delays": detection_delays,
                }
            )
            for detail in event_details:
                event_detail_rows.append(
                    {
                        "fold_id": fold_id,
                        "target_false_alarms_per_hour": float(target_far),
                        **detail,
                    }
                )
            for recording_metric in recording_metrics:
                event_recording_rows.append(
                    {
                        "fold_id": fold_id,
                        "target_false_alarms_per_hour": float(target_far),
                        **recording_metric,
                    }
                )

        window_metrics = calculate_metrics(
            dataset["target"][test_mask],
            test_scores,
        )
        fold_metric_rows.append(
            {
                "fold_id": fold_id,
                **window_metrics,
                "oob_accuracy": float(model.oob_score_),
            }
        )
        print(
            f"{fold_id}: AUROC={window_metrics['auroc']:.4f} "
            f"AUPRC={window_metrics['auprc']:.4f}",
            flush=True,
        )

    if np.isnan(scores).any():
        raise ValueError("Some test windows were not scored")

    prediction_frame = pd.DataFrame(
        {
            "recording_id": dataset["recording_id"],
            "window_index": dataset["window_index"],
            "window_start": dataset["window_start"],
            "window_end": dataset["window_end"],
            "window_end_time": dataset["window_end_time"],
            "y_true": dataset["target"],
            "score": scores,
        }
    )
    test_fold_lookup = {
        row.recording_id: row.fold_id
        for row in splits.loc[splits["assigned_split"] == "test"].itertuples(
            index=False
        )
    }
    prediction_frame["fold_id"] = prediction_frame["recording_id"].map(
        test_fold_lookup
    )
    prediction_frame.to_csv(
        run_root / "oof_window_predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )

    fold_frame = pd.DataFrame(fold_metric_rows)
    calibration_frame = pd.DataFrame(calibration_rows)
    event_frame_with_delays = pd.DataFrame(event_metric_rows)
    fold_frame.to_csv(
        run_root / "fold_window_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    calibration_frame.to_csv(
        run_root / "selected_oob_recipes.csv",
        index=False,
        encoding="utf-8-sig",
    )
    event_frame_with_delays.drop(columns=["detection_delays"]).to_csv(
        run_root / "fold_event_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(event_detail_rows).to_csv(
        run_root / "event_details.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pd.DataFrame(event_recording_rows).to_csv(
        run_root / "event_recording_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )

    pooled_events = {}
    for target_far, group in event_frame_with_delays.groupby(
        "target_false_alarms_per_hour",
        sort=True,
    ):
        pooled_events[str(target_far)] = {
            "events": int(group["events"].sum()),
            "detected_events": int(group["detected_events"].sum()),
            "event_recall": float(
                group["detected_events"].sum() / group["events"].sum()
            ),
            "false_alarm_episodes": int(group["false_alarm_episodes"].sum()),
            "test_hours": float(group["test_hours"].sum()),
            "false_alarms_per_hour": float(
                group["false_alarm_episodes"].sum() / group["test_hours"].sum()
            ),
            "median_detection_delay_s": float(
                np.median(
                    [
                        delay
                        for delays in group["detection_delays"]
                        for delay in delays
                    ]
                )
            ),
        }
    report = {
        "selection": "per-fold training-subject OOB predictions only",
        "window_pooled": calculate_metrics(dataset["target"], scores),
        "window_fold_mean": {
            column: float(fold_frame[column].mean())
            for column in ("auroc", "auprc", "recall", "fpr")
        },
        "window_fold_std": {
            column: float(fold_frame[column].std(ddof=1))
            for column in ("auroc", "auprc", "recall", "fpr")
        },
        "event_operating_points": pooled_events,
        "selected_recipes": calibration_rows,
    }
    (run_root / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "window_pooled": report["window_pooled"],
                "event_operating_points": pooled_events,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
