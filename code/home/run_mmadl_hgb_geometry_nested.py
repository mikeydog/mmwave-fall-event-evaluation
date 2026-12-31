from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import mmadl_evaluation_protocol_v5 as protocol_v5
from evaluate_mmadl_events import extract_alarms_legacy
from run_mmadl_rf_baseline import EXPERIMENT_ROOT, calculate_metrics
from run_mmadl_rf_geometry_delayed import SEQUENCE_ROOT, load_delayed_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v5_protocol_evaluation_1s_backward"
    / "hgb_nested"
)
EVENT_SUMMARY = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
RECORDING_SUMMARY = EXPERIMENT_ROOT / "mmadl_recording_summary.csv"
SPLIT_ASSIGNMENTS = EXPERIMENT_ROOT / "mmadl_split_assignments.csv"
# Training labels stay frozen at the original 2 s extension.  The v5 evaluation
# window below is a separate quantity and must not silently relabel training data.
MODEL_POST_EVENT_SECONDS = 2.0
POST_EVENT_SECONDS = protocol_v5.POST_EVENT_SECONDS
SHOTS = 10
CALIBRATION_WEIGHT = 10.0
SEED = 42
TARGET_FALSE_ALARMS = [0.5, 1.0, 2.0, 5.0]
GRID_THRESHOLDS = np.round(np.arange(0.10, 0.96, 0.05), 2)


def fit_hgb(train_features, train_target, weights):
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
    return model


def evaluate_grid(predictions, event_lookup, total_hours):
    recording_groups = {
        recording_id: group.sort_values("window_end_time")
        for recording_id, group in predictions.groupby("recording_id")
    }
    rows = []
    for threshold, smooth, minimum in itertools.product(
        GRID_THRESHOLDS,
        [1, 3, 5],
        [1, 2, 3],
    ):
        detected = 0
        false_alarms = 0
        delays = []
        for recording_id, group in recording_groups.items():
            alarms = extract_alarms_legacy(
                group["window_end_time"].to_numpy(float),
                group["score"].to_numpy(float),
                float(threshold),
                smooth,
                minimum,
                1.0,
            )
            ground_truth = event_lookup.get(recording_id)
            if ground_truth is None or ground_truth.empty:
                false_alarms += len(alarms)
                continue
            matched_events = set()
            matched_alarms = set()
            for alarm_index, alarm in enumerate(alarms):
                overlapping = ground_truth[
                    (
                        alarm["start_time"]
                        <= ground_truth["end_time_s"]
                        + MODEL_POST_EVENT_SECONDS
                    )
                    & (alarm["end_time"] >= ground_truth["start_time_s"])
                ]
                if overlapping.empty:
                    continue
                matched_events.update(overlapping.index)
                matched_alarms.add(alarm_index)
                for event_index in overlapping.index:
                    event = ground_truth.loc[event_index]
                    delays.append(
                        alarm["start_time"]
                        - float(event["start_time_s"])
                    )
            detected += len(matched_events)
            false_alarms += len(alarms) - len(matched_alarms)
        rows.append(
            {
                "threshold": float(threshold),
                "smooth_windows": smooth,
                "min_alarm_windows": minimum,
                "detected_events": detected,
                "event_recall": detected / sum(
                    len(group) for group in event_lookup.values()
                ),
                "false_alarm_episodes": false_alarms,
                "false_alarms_per_hour": false_alarms / total_hours,
                "median_detection_delay_s": float(np.median(delays))
                if delays
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    event_frame = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    source = load_delayed_dataset(
        "mm-ADL",
        event_frame,
        post_event_seconds=MODEL_POST_EVENT_SECONDS,
    )
    target = load_delayed_dataset(
        "mm-ADL-Home",
        event_frame,
        post_event_seconds=MODEL_POST_EVENT_SECONDS,
    )
    home_events = event_frame.loc[
        event_frame["dataset"] == "mm-ADL-Home"
    ]
    subject_lookup = target["manifest"].set_index("recording_id")[
        "subject_id"
    ].to_dict()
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
    fold_rows = []
    recipe_rows = []
    pooled_events: dict[float, list[dict]] = {
        value: [] for value in TARGET_FALSE_ALARMS
    }
    pooled_episodes: dict[float, list[dict]] = {
        value: [] for value in TARGET_FALSE_ALARMS
    }

    for subject in subjects:
        donor = donor_for[subject]
        donor_recordings = (
            target["manifest"]
            .loc[target["manifest"]["subject_id"] == donor, "recording_id"]
            .tolist()
        )
        calibration_recording = None
        for recording_id in donor_recordings:
            count = len(
                home_events.loc[
                    home_events["recording_id"] == recording_id
                ]
            )
            if count >= SHOTS:
                calibration_recording = recording_id
                break
        if calibration_recording is None:
            raise ValueError(f"{donor}: no recording with {SHOTS} events")
        validation_recordings = [
            recording_id
            for recording_id in donor_recordings
            if recording_id != calibration_recording
        ]

        calibration_mask = (
            target["recording_id"] == calibration_recording
        )
        validation_mask = np.isin(
            target["recording_id"],
            validation_recordings,
        )
        test_ids = list(
            splits.loc[
                (splits["heldout_group"] == subject)
                & (splits["assigned_split"] == "test"),
                "recording_id",
            ]
        )
        test_mask = np.isin(target["recording_id"], test_ids)
        train_features = np.concatenate(
            [source["features"], target["features"][calibration_mask]],
        )
        train_target = np.concatenate(
            [source["target"], target["target"][calibration_mask]],
        )
        weights = np.ones(len(train_target), dtype=np.float32)
        weights[-int(calibration_mask.sum()) :] = CALIBRATION_WEIGHT
        model = fit_hgb(train_features, train_target, weights)
        validation_score = model.predict_proba(
            target["features"][validation_mask]
        )[:, 1]
        test_score = model.predict_proba(
            target["features"][test_mask]
        )[:, 1]

        validation_predictions = pd.DataFrame(
            {
                "recording_id": target["recording_id"][validation_mask],
                "window_end_time": target["window_end_time"][validation_mask],
                "score": validation_score,
            }
        )
        validation_events = home_events.loc[
            home_events["recording_id"].isin(validation_recordings)
        ]
        validation_event_lookup = {
            recording_id: group.sort_values("start_time_s")
            for recording_id, group in validation_events.groupby("recording_id")
        }
        # The legacy loader keeps radar-missing windows as zero-filled features.
        # Recover their availability from the frozen source, without changing
        # the model inputs or any saved score.
        validation_radar_available = protocol_v5.load_window_radar_availability(
            SEQUENCE_ROOT,
            "mm-ADL-Home",
            target["recording_id"][validation_mask],
            target["window_end_time"][validation_mask],
            post_event_seconds=POST_EVENT_SECONDS,
        )
        grid = protocol_v5.evaluate_grid_v5(
            validation_predictions,
            validation_event_lookup,
            radar_available=validation_radar_available,
            thresholds=GRID_THRESHOLDS,
            smooth_windows=[1, 3, 5],
            min_alarm_windows=[1, 2, 3],
        )
        test_predictions = pd.DataFrame(
            {
                "recording_id": target["recording_id"][test_mask],
                "window_end_time": target["window_end_time"][test_mask],
                "score": test_score,
            }
        )
        test_events = home_events.loc[
            home_events["recording_id"].isin(test_ids)
        ]
        test_event_lookup = {
            recording_id: group.sort_values("start_time_s")
            for recording_id, group in test_events.groupby("recording_id")
        }
        test_radar_available = protocol_v5.load_window_radar_availability(
            SEQUENCE_ROOT,
            "mm-ADL-Home",
            target["recording_id"][test_mask],
            target["window_end_time"][test_mask],
            post_event_seconds=POST_EVENT_SECONDS,
        )
        test_result = protocol_v5.evaluate_grid_v5(
            test_predictions,
            test_event_lookup,
            radar_available=test_radar_available,
            thresholds=GRID_THRESHOLDS,
            smooth_windows=[1, 3, 5],
            min_alarm_windows=[1, 2, 3],
        )
        for target_far in TARGET_FALSE_ALARMS:
            eligible = grid.loc[
                grid["false_alarms_per_hour"] <= target_far
            ]
            if eligible.empty:
                continue
            selected = eligible.sort_values(
                ["event_recall", "false_alarms_per_hour"],
                ascending=[False, True],
            ).iloc[0]
            recipe_rows.append(
                {
                    "test_subject": subject,
                    "donor": donor,
                    "calibration_recording": calibration_recording,
                    "target_false_alarms_per_hour": target_far,
                    "threshold": float(selected["threshold"]),
                    "smooth_windows": int(selected["smooth_windows"]),
                    "min_alarm_windows": int(selected["min_alarm_windows"]),
                    "validation_false_alarms_per_hour": float(
                        selected["false_alarms_per_hour"]
                    ),
                    "validation_event_recall": float(
                        selected["event_recall"]
                    ),
                }
            )
            exact = test_result.loc[
                np.isclose(
                    test_result["threshold"],
                    selected["threshold"],
                )
                & (
                    test_result["smooth_windows"]
                    == selected["smooth_windows"]
                )
                & (
                    test_result["min_alarm_windows"]
                    == selected["min_alarm_windows"]
                )
            ].iloc[0]
            fold_rows.append(
                {
                    "test_subject": subject,
                    "donor": donor,
                    "target_false_alarms_per_hour": target_far,
                    **exact.to_dict(),
                    "fold_events": int(len(test_events)),
                }
            )
            selected_detail = protocol_v5.evaluate_predictions_v5(
                test_predictions,
                test_event_lookup,
                radar_available=test_radar_available,
                threshold=float(selected["threshold"]),
                smooth_windows=int(selected["smooth_windows"]),
                min_alarm_windows=int(selected["min_alarm_windows"]),
                merge_gap_seconds=1.0,
            )
            if (
                selected_detail["summary"]["detected_events"]
                != int(exact["detected_events"])
                or selected_detail["summary"]["timely_detected_events"]
                != int(exact["timely_detected_events"])
                or selected_detail["summary"]["false_alarm_episodes"]
                != int(exact["false_alarm_episodes"])
            ):
                raise RuntimeError(
                    f"{subject}: detailed v5 decoding disagrees with the "
                    "validation-selected test grid row"
                )
            pooled_events[target_far].extend(
                selected_detail["events"].to_dict("records")
            )
            pooled_episodes[target_far].extend(
                selected_detail["episodes"].to_dict("records")
            )
        print(f"finished {subject} with donor {donor}", flush=True)

    folds = pd.DataFrame(fold_rows)
    pooled = {}
    for target_far, group in folds.groupby(
        "target_false_alarms_per_hour"
    ):
        # Pool event-level records before taking medians; a median of fold
        # medians would not be the median delay over all detected events.
        effective_seconds = float(group["effective_monitoring_seconds"].sum())
        pooled[str(target_far)] = {
            **protocol_v5.summarize_detection(
                pooled_events[target_far],
                pooled_episodes[target_far],
                effective_seconds,
            ),
            "folds": int(group["test_subject"].nunique()),
        }
    report = {
        "protocol": (
            "nested 10-shot calibration: donor first recording trains, "
            "other donor recordings select alarm rule, held-out subject tests"
        ),
        "evaluation_protocol_id": protocol_v5.PROTOCOL_ID,
        "post_event_seconds": protocol_v5.POST_EVENT_SECONDS,
        "training_label_post_event_seconds": MODEL_POST_EVENT_SECONDS,
        "recipes": recipe_rows,
        "pooled": pooled,
    }
    (OUTPUT_ROOT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
