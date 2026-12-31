from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mmadl_hgb_geometry_nested as nested
from evaluate_mmadl_events import extract_alarms
from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    RECORDING_SUMMARY,
    fit_hgb,
)
from run_mmadl_rf_geometry_delayed import load_delayed_dataset


ROOT = Path(__file__).resolve().parents[2]
GEOM_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1"
OUTPUT_ROOT = GEOM_ROOT / "v3_environment_disjoint_1s"
SOURCE_PREDICTIONS = GEOM_ROOT / "hgb_loso_1s" / "predictions.csv"
POST_EVENT_SECONDS = 1.0
CALIBRATION_WEIGHT = 10.0
SOURCE_BUDGET = 2.0
MIN_EVENTS = 10


def select_source_rule(source_grid):
    eligible = source_grid.loc[
        source_grid["false_alarms_per_hour"] <= SOURCE_BUDGET
    ]
    return eligible.sort_values(
        ["event_recall", "false_alarms_per_hour"],
        ascending=[False, True],
    ).iloc[0]


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    nested.POST_EVENT_SECONDS = POST_EVENT_SECONDS
    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recordings = pd.read_csv(
        RECORDING_SUMMARY,
        encoding="utf-8-sig",
    )

    source_events = events.loc[events["dataset"] == "mm-ADL"]
    source_recordings = recordings.loc[
        recordings["dataset"] == "mm-ADL"
    ]
    source_lookup = {
        recording_id: group.sort_values("start_time_s")
        for recording_id, group in source_events.groupby("recording_id")
    }
    source_hours = float(
        source_recordings["grid_duration_s"].sum() / 3600.0
    )
    source_grid = nested.evaluate_grid(
        pd.read_csv(SOURCE_PREDICTIONS, encoding="utf-8-sig"),
        source_lookup,
        source_hours,
    )
    rule = select_source_rule(source_grid)

    source = load_delayed_dataset(
        "mm-ADL",
        events,
        post_event_seconds=POST_EVENT_SECONDS,
    )
    target = load_delayed_dataset(
        "mm-ADL-Home",
        events,
        post_event_seconds=POST_EVENT_SECONDS,
    )
    manifest = target["manifest"].copy()
    home_events = events.loc[
        events["dataset"] == "mm-ADL-Home"
    ]
    home_recordings = recordings.loc[
        recordings["dataset"] == "mm-ADL-Home"
    ]
    duration_lookup = home_recordings.set_index("recording_id")[
        "grid_duration_s"
    ].to_dict()

    rows = []
    total_detected = 0
    total_events = 0
    total_false = 0
    total_hours = 0.0
    delays = []

    for test_row in manifest.itertuples(index=False):
        test_id = test_row.recording_id
        test_subject = test_row.subject_id
        test_room = test_row.room_id
        donor_subjects = [
            value
            for value in sorted(manifest["subject_id"].unique())
            if value != test_subject
        ]
        donor_recordings = []
        for donor in donor_subjects:
            donor_rows = manifest.loc[
                (manifest["subject_id"] == donor)
                & (manifest["room_id"] != test_room)
            ]
            if donor_rows.empty:
                raise ValueError(
                    f"No environment-disjoint donor for {test_id}"
                )
            eligible = [
                row.recording_id
                for row in donor_rows.itertuples(index=False)
                if len(
                    home_events.loc[
                        home_events["recording_id"] == row.recording_id
                    ]
                )
                >= MIN_EVENTS
            ]
            if not eligible:
                raise ValueError(
                    f"Donor {donor} has no eligible recording outside "
                    f"{test_room}"
                )
            donor_recordings.append(eligible[0])

        calibration_mask = np.isin(
            target["recording_id"],
            donor_recordings,
        )
        test_mask = target["recording_id"] == test_id
        train_features = np.concatenate(
            [source["features"], target["features"][calibration_mask]]
        )
        train_target = np.concatenate(
            [source["target"], target["target"][calibration_mask]]
        )
        sample_weight = np.ones(len(train_target), dtype=np.float32)
        sample_weight[-int(calibration_mask.sum()) :] = CALIBRATION_WEIGHT
        model = fit_hgb(train_features, train_target, sample_weight)
        predictions = pd.DataFrame(
            {
                "recording_id": target["recording_id"][test_mask],
                "window_end_time": target["window_end_time"][test_mask],
                "score": model.predict_proba(
                    target["features"][test_mask]
                )[:, 1],
            }
        )
        predictions.to_csv(
            OUTPUT_ROOT / f"predictions_{test_id}.csv",
            index=False,
            encoding="utf-8-sig",
        )
        group = predictions.sort_values("window_end_time")
        alarms = extract_alarms(
            group["window_end_time"].to_numpy(float),
            group["score"].to_numpy(float),
            float(rule["threshold"]),
            int(rule["smooth_windows"]),
            int(rule["min_alarm_windows"]),
            1.0,
        )
        truth = home_events.loc[
            home_events["recording_id"] == test_id
        ].sort_values("start_time_s")
        detected = set()
        false_alarms = 0
        for alarm in alarms:
            overlap = truth.loc[
                (
                    alarm["start_time"]
                    <= truth["end_time_s"] + POST_EVENT_SECONDS
                )
                & (alarm["end_time"] >= truth["start_time_s"])
            ]
            if overlap.empty:
                false_alarms += 1
            else:
                for event_id, event in overlap.iterrows():
                    detected.add(event_id)
                    delays.append(
                        alarm["start_time"] - event["start_time_s"]
                    )
        hours = duration_lookup[test_id] / 3600.0
        rows.append(
            {
                "test_recording": test_id,
                "test_subject": test_subject,
                "test_room": test_room,
                "donor_recordings": ";".join(donor_recordings),
                "events": len(truth),
                "detected_events": len(detected),
                "event_recall": (
                    len(detected) / len(truth) if len(truth) else np.nan
                ),
                "false_alarm_episodes": false_alarms,
                "test_hours": hours,
                "false_alarms_per_hour": false_alarms / hours,
            }
        )
        total_detected += len(detected)
        total_events += len(truth)
        total_false += false_alarms
        total_hours += hours
        print(f"finished {test_id}", flush=True)

    details = pd.DataFrame(rows)
    details.to_csv(
        OUTPUT_ROOT / "recording_details.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = pd.DataFrame(
        [
            {
                "protocol": "donor environments exclude the test environment",
                "test_recordings": len(details),
                "test_subjects": int(details["test_subject"].nunique()),
                "events": total_events,
                "detected_events": total_detected,
                "event_recall": total_detected / total_events,
                "false_alarm_episodes": total_false,
                "test_hours": total_hours,
                "false_alarms_per_hour": total_false / total_hours,
                "median_detection_delay_s": float(np.median(delays)),
                "source_rule_threshold": float(rule["threshold"]),
                "source_rule_smooth": int(rule["smooth_windows"]),
                "source_rule_min": int(rule["min_alarm_windows"]),
            }
        ]
    )
    summary.to_csv(
        OUTPUT_ROOT / "pooled.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
