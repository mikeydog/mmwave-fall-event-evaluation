from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import run_mmadl_hgb_geometry_nested as nested
from evaluate_mmadl_events import extract_alarms
from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    RECORDING_SUMMARY,
    SPLIT_ASSIGNMENTS,
    fit_hgb,
)
from run_mmadl_rf_geometry_delayed import load_delayed_dataset


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = (
    ROOT / "04_Experiments" / "mmadl_geom_v1" / "v3_main_1s"
)
SEQUENCE_ROOT = (
    ROOT / "02_Data" / "mmadl" / "geometry_sequences_backward" / "mm-ADL-Home"
)
POST_EVENT_SECONDS = 1.0
CALIBRATION_WEIGHT = 10.0
SHOTS_PER_DONOR = 10
TARGET_FALSE_ALARMS = 0.5


def wilson_interval(successes, total, z=1.959963984540054):
    if total == 0:
        return [math.nan, math.nan]
    proportion = successes / total
    denominator = 1.0 + z * z / total
    center = (
        proportion + z * z / (2.0 * total)
    ) / denominator
    half = (
        z
        * math.sqrt(
            proportion * (1.0 - proportion) / total
            + z * z / (4.0 * total * total)
        )
        / denominator
    )
    return [center - half, center + half]


def dominant_activity(recording_id, start, end):
    with np.load(SEQUENCE_ROOT / f"{recording_id}.npz") as data:
        timestamps = data["timestamp"]
        names = data["label_name"]
    mask = (timestamps >= start) & (timestamps <= end)
    values = [
        str(value)
        for value in names[mask]
        if str(value) not in {"", "START", "END", "DELETE"}
    ]
    if not values:
        return "unlabeled_unknown"
    return Counter(values).most_common(1)[0][0]


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    nested.POST_EVENT_SECONDS = POST_EVENT_SECONDS
    event_frame = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recording_frame = pd.read_csv(
        RECORDING_SUMMARY,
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
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]
    subjects = sorted(target["manifest"]["subject_id"].unique())

    fold_rows = []
    event_rows = []
    false_alarm_rows = []
    for subject in subjects:
        donors = [value for value in subjects if value != subject]
        calibration_recordings = []
        validation_recordings = []
        for donor in donors:
            donor_recordings = (
                target["manifest"]
                .loc[target["manifest"]["subject_id"] == donor, "recording_id"]
                .tolist()
            )
            calibration_recording = next(
                recording_id
                for recording_id in donor_recordings
                if len(
                    home_events.loc[
                        home_events["recording_id"] == recording_id
                    ]
                )
                >= SHOTS_PER_DONOR
            )
            calibration_recordings.append(calibration_recording)
            validation_recordings.extend(
                recording_id
                for recording_id in donor_recordings
                if recording_id != calibration_recording
            )
        calibration_mask = np.isin(
            target["recording_id"],
            calibration_recordings,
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
        sample_weight = np.ones(len(train_target), dtype=np.float32)
        sample_weight[-int(calibration_mask.sum()) :] = CALIBRATION_WEIGHT
        model = fit_hgb(train_features, train_target, sample_weight)
        validation_predictions = pd.DataFrame(
            {
                "recording_id": target["recording_id"][validation_mask],
                "window_end_time": target["window_end_time"][validation_mask],
                "score": model.predict_proba(
                    target["features"][validation_mask]
                )[:, 1],
            }
        )
        test_predictions = pd.DataFrame(
            {
                "recording_id": target["recording_id"][test_mask],
                "window_end_time": target["window_end_time"][test_mask],
                "score": model.predict_proba(
                    target["features"][test_mask]
                )[:, 1],
            }
        )
        test_predictions.to_csv(
            OUTPUT_ROOT / f"predictions_{subject}.csv",
            index=False,
            encoding="utf-8-sig",
        )

        validation_events = home_events.loc[
            home_events["recording_id"].isin(validation_recordings)
        ]
        test_events = home_events.loc[
            home_events["recording_id"].isin(test_ids)
        ]
        validation_lookup = {
            recording_id: group.sort_values("start_time_s")
            for recording_id, group in validation_events.groupby("recording_id")
        }
        test_lookup = {
            recording_id: group.sort_values("start_time_s")
            for recording_id, group in test_events.groupby("recording_id")
        }
        validation_hours = sum(
            duration_lookup[recording_id]
            for recording_id in validation_recordings
        ) / 3600.0
        test_hours = sum(
            duration_lookup[recording_id] for recording_id in test_ids
        ) / 3600.0

        validation_grid = nested.evaluate_grid(
            validation_predictions,
            validation_lookup,
            validation_hours,
        )
        eligible = validation_grid.loc[
            validation_grid["false_alarms_per_hour"]
            <= TARGET_FALSE_ALARMS
        ]
        if eligible.empty:
            raise ValueError(f"{subject}: no eligible validation rule")
        selected = eligible.sort_values(
            ["event_recall", "false_alarms_per_hour"],
            ascending=[False, True],
        ).iloc[0]

        detected = set()
        delays = []
        false_alarm_count = 0
        for recording_id, group in test_predictions.groupby("recording_id"):
            group = group.sort_values("window_end_time")
            alarms = extract_alarms(
                group["window_end_time"].to_numpy(float),
                group["score"].to_numpy(float),
                float(selected["threshold"]),
                int(selected["smooth_windows"]),
                int(selected["min_alarm_windows"]),
                1.0,
            )
            ground_truth = test_lookup.get(recording_id)
            if ground_truth is None:
                ground_truth = home_events.iloc[0:0]
            for alarm in alarms:
                overlapping = ground_truth.loc[
                    (
                        alarm["start_time"]
                        <= ground_truth["end_time_s"] + POST_EVENT_SECONDS
                    )
                    & (alarm["end_time"] >= ground_truth["start_time_s"])
                ]
                is_false = overlapping.empty
                if is_false:
                    false_alarm_count += 1
                    false_alarm_rows.append(
                        {
                            "test_subject": subject,
                            "recording_id": recording_id,
                            "alarm_start_time": alarm["start_time"],
                            "alarm_end_time": alarm["end_time"],
                            "alarm_duration_s": (
                                alarm["end_time"] - alarm["start_time"]
                            ),
                            "dominant_activity": dominant_activity(
                                recording_id,
                                alarm["start_time"],
                                alarm["end_time"],
                            ),
                        }
                    )
                else:
                    for event_id, event in overlapping.iterrows():
                        detected.add(event_id)
                        delays.append(
                            alarm["start_time"] - event["start_time_s"]
                        )

            for event_id, event in ground_truth.iterrows():
                matching = [
                    alarm
                    for alarm in alarms
                    if (
                        alarm["start_time"]
                        <= event["end_time_s"] + POST_EVENT_SECONDS
                    )
                    and (alarm["end_time"] >= event["start_time_s"])
                ]
                event_rows.append(
                    {
                        "test_subject": subject,
                        "recording_id": recording_id,
                        "event_id": event_id,
                        "event_start_time": event["start_time_s"],
                        "event_end_time": event["end_time_s"],
                        "detected": bool(matching),
                        "detection_delay_s": (
                            min(a["start_time"] for a in matching)
                            - event["start_time_s"]
                            if matching
                            else np.nan
                        ),
                        "pre_fall_activity": dominant_activity(
                            recording_id,
                            event["start_time_s"] - 3.0,
                            event["start_time_s"] - 0.01,
                        ),
                    }
                )

        fold_rows.append(
            {
                "test_subject": subject,
                "events": int(len(test_events)),
                "detected_events": len(detected),
                "event_recall": len(detected) / len(test_events),
                "false_alarm_episodes": false_alarm_count,
                "test_hours": test_hours,
                "false_alarms_per_hour": false_alarm_count / test_hours,
                "median_detection_delay_s": float(np.median(delays)),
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
        print(f"finished {subject}", flush=True)

    folds = pd.DataFrame(fold_rows)
    event_details = pd.DataFrame(event_rows)
    false_alarms = pd.DataFrame(false_alarm_rows)
    folds.to_csv(
        OUTPUT_ROOT / "folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    event_details.to_csv(
        OUTPUT_ROOT / "events.csv",
        index=False,
        encoding="utf-8-sig",
    )
    false_alarms.to_csv(
        OUTPUT_ROOT / "false_alarms.csv",
        index=False,
        encoding="utf-8-sig",
    )

    detected_events = int(folds["detected_events"].sum())
    total_events = int(folds["events"].sum())
    episodes = int(folds["false_alarm_episodes"].sum())
    hours = float(folds["test_hours"].sum())
    report = {
        "protocol": (
            "1 s delayed-event labels; three-donor calibration; donor "
            "validation records select the alarm rule; held-out subject test"
        ),
        "calibration_weight": CALIBRATION_WEIGHT,
        "target_false_alarms_per_hour": TARGET_FALSE_ALARMS,
        "events": total_events,
        "detected_events": detected_events,
        "event_recall": detected_events / total_events,
        "event_recall_95ci_wilson": wilson_interval(
            detected_events,
            total_events,
        ),
        "false_alarm_episodes": episodes,
        "test_hours": hours,
        "false_alarms_per_hour": episodes / hours,
        "event_precision": detected_events
        / (detected_events + episodes),
        "median_detection_delay_s": float(
            event_details.loc[
                event_details["detected"],
                "detection_delay_s",
            ].median()
        ),
        "folds": folds.to_dict(orient="records"),
    }
    (OUTPUT_ROOT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
