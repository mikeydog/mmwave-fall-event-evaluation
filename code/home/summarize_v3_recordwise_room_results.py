from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
CONTROL_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_recordwise_shared_1s"
)
ISOLATED_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_room_isolated_nested_1s"
)


def summarize(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(columns, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        events = int(group["events"].sum())
        detected = int(group["detected_events"].sum())
        false_alarms = int(group["false_alarm_episodes"].sum())
        hours = float(group["test_hours"].sum())
        rows.append(
            {
                **dict(zip(columns, keys)),
                "records": int(len(group)),
                "events": events,
                "detected_events": detected,
                "event_recall": detected / events if events else np.nan,
                "false_alarm_episodes": false_alarms,
                "test_hours": hours,
                "false_alarms_per_hour": (
                    false_alarms / hours if hours else np.nan
                ),
                "median_candidate_delay_s": float(
                    group["median_detection_delay_s"].median()
                ),
                "median_decision_delay_s": float(
                    group["median_decision_delay_s"].median()
                ),
            }
        )
    return pd.DataFrame(rows)


def summarize_protocol(root: Path, protocol: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    folds = pd.read_csv(root / "folds.csv", encoding="utf-8-sig")
    by_room = summarize(folds, ["test_room"])
    by_room.insert(0, "protocol", protocol)
    by_subject = summarize(folds, ["test_subject"])
    by_subject.insert(0, "protocol", protocol)
    by_room.to_csv(
        root / "room_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    by_subject.to_csv(
        root / "subject_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return by_room, by_subject


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", type=Path, default=CONTROL_ROOT)
    parser.add_argument("--isolated", type=Path, default=ISOLATED_ROOT)
    parser.add_argument(
        "--output",
        type=Path,
        default=ISOLATED_ROOT / "room_and_subject_comparison.csv",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    shared_rooms, shared_subjects = summarize_protocol(
        args.control,
        "per_record_shared",
    )
    isolated_rooms, isolated_subjects = summarize_protocol(
        args.isolated,
        "per_record_room_isolated",
    )
    rooms = pd.concat([shared_rooms, isolated_rooms], ignore_index=True)
    subjects = pd.concat([shared_subjects, isolated_subjects], ignore_index=True)
    rooms.to_csv(
        args.output,
        index=False,
        encoding="utf-8-sig",
    )
    subjects.to_csv(
        args.output.with_name("subject_comparison.csv"),
        index=False,
        encoding="utf-8-sig",
    )
    print("\nROOM SUMMARY")
    print(rooms.to_string(index=False))
    print("\nSUBJECT SUMMARY")
    print(subjects.to_string(index=False))


if __name__ == "__main__":
    main()
