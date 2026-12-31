from __future__ import annotations

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Paired shared/disjoint analysis for v3 recordwise rooms."
    )
    parser.add_argument("--shared", type=Path, required=True)
    parser.add_argument("--isolated", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_folds(root: Path, prefix: str) -> pd.DataFrame:
    frame = pd.read_csv(root / "folds.csv", encoding="utf-8-sig")
    required = {
        "test_subject",
        "test_recording",
        "test_room",
        "events",
        "detected_events",
        "false_alarm_episodes",
        "test_hours",
        "median_detection_delay_s",
        "median_decision_delay_s",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{root}: missing columns {sorted(missing)}")
    return frame.rename(
        columns={
            column: f"{prefix}_{column}"
            for column in frame.columns
            if column
            not in {"test_subject", "test_recording", "test_room"}
        }
    )


def event_flags(root: Path) -> pd.DataFrame:
    frame = pd.read_csv(root / "events.csv", encoding="utf-8-sig")
    frame["detected"] = (
        frame["detected"]
        .astype(str)
        .str.lower()
        .isin({"true", "1"})
    )
    return frame.loc[:, ["event_key", "test_subject", "recording_id", "detected"]]


def paired_frame(shared: pd.DataFrame, isolated: pd.DataFrame) -> pd.DataFrame:
    keys = ["test_subject", "test_recording", "test_room"]
    frame = shared.merge(isolated, on=keys, how="outer", validate="one_to_one")
    if frame.loc[:, [f"shared_events", f"isolated_events"]].isna().any().any():
        raise ValueError("Shared and isolated folds do not contain the same records")
    for metric in ["events", "test_hours"]:
        if not np.allclose(
            frame[f"shared_{metric}"],
            frame[f"isolated_{metric}"],
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError(f"Record {metric} differs between protocols")
    frame["delta_detected_events"] = (
        frame["shared_detected_events"] - frame["isolated_detected_events"]
    )
    frame["delta_event_recall_pp"] = 100.0 * (
        frame["shared_detected_events"] / frame["shared_events"]
        - frame["isolated_detected_events"] / frame["isolated_events"]
    )
    frame["delta_false_alarm_episodes"] = (
        frame["shared_false_alarm_episodes"]
        - frame["isolated_false_alarm_episodes"]
    )
    frame["delta_false_alarms_per_hour"] = (
        frame["shared_false_alarm_episodes"] / frame["shared_test_hours"]
        - frame["isolated_false_alarm_episodes"] / frame["isolated_test_hours"]
    )
    return frame.sort_values("test_recording").reset_index(drop=True)


def donor_and_recipe_changes(
    shared_root: Path,
    isolated_root: Path,
) -> pd.DataFrame:
    columns = [
        "test_subject",
        "test_recording",
        "test_room",
        "calibration_recordings",
        "validation_recordings",
        "calibration_weight",
        "threshold",
        "smooth_windows",
        "min_alarm_windows",
    ]
    shared = pd.read_csv(
        shared_root / "folds.csv",
        encoding="utf-8-sig",
    ).loc[:, columns]
    isolated = pd.read_csv(
        isolated_root / "folds.csv",
        encoding="utf-8-sig",
    ).loc[:, columns]
    frame = shared.merge(
        isolated,
        on=["test_subject", "test_recording", "test_room"],
        suffixes=("_shared", "_isolated"),
        validate="one_to_one",
    )
    rows = []
    for row in frame.itertuples(index=False):
        shared_calibration = set(
            str(row.calibration_recordings_shared).split(";")
        )
        isolated_calibration = set(
            str(row.calibration_recordings_isolated).split(";")
        )
        shared_validation = set(
            str(row.validation_recordings_shared).split(";")
        )
        isolated_validation = set(
            str(row.validation_recordings_isolated).split(";")
        )
        recipe_changed = (
            float(row.calibration_weight_shared)
            != float(row.calibration_weight_isolated)
            or float(row.threshold_shared) != float(row.threshold_isolated)
            or float(row.smooth_windows_shared)
            != float(row.smooth_windows_isolated)
            or float(row.min_alarm_windows_shared)
            != float(row.min_alarm_windows_isolated)
        )
        rows.append(
            {
                "test_subject": row.test_subject,
                "test_recording": row.test_recording,
                "test_room": row.test_room,
                "shared_calibration_recordings": row.calibration_recordings_shared,
                "isolated_calibration_recordings": row.calibration_recordings_isolated,
                "calibration_set_changed": shared_calibration
                != isolated_calibration,
                "shared_validation_recordings": row.validation_recordings_shared,
                "isolated_validation_recordings": row.validation_recordings_isolated,
                "validation_set_changed": shared_validation
                != isolated_validation,
                "shared_calibration_weight": float(
                    row.calibration_weight_shared
                ),
                "isolated_calibration_weight": float(
                    row.calibration_weight_isolated
                ),
                "shared_threshold": float(row.threshold_shared),
                "isolated_threshold": float(row.threshold_isolated),
                "shared_smooth_windows": int(row.smooth_windows_shared),
                "isolated_smooth_windows": int(row.smooth_windows_isolated),
                "shared_min_alarm_windows": int(
                    row.min_alarm_windows_shared
                ),
                "isolated_min_alarm_windows": int(
                    row.min_alarm_windows_isolated
                ),
                "recipe_changed": recipe_changed,
            }
        )
    return pd.DataFrame(rows).sort_values("test_recording")


def aggregate(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in frame.groupby(columns, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        shared_events = int(group["shared_events"].sum())
        isolated_events = int(group["isolated_events"].sum())
        shared_detected = int(group["shared_detected_events"].sum())
        isolated_detected = int(group["isolated_detected_events"].sum())
        shared_false = int(group["shared_false_alarm_episodes"].sum())
        isolated_false = int(group["isolated_false_alarm_episodes"].sum())
        shared_hours = float(group["shared_test_hours"].sum())
        isolated_hours = float(group["isolated_test_hours"].sum())
        rows.append(
            {
                **dict(zip(columns, keys)),
                "records": int(len(group)),
                "events": shared_events,
                "shared_detected_events": shared_detected,
                "isolated_detected_events": isolated_detected,
                "delta_detected_events": shared_detected - isolated_detected,
                "shared_event_recall": shared_detected / shared_events,
                "isolated_event_recall": isolated_detected / isolated_events,
                "delta_event_recall_pp": 100.0
                * (
                    shared_detected / shared_events
                    - isolated_detected / isolated_events
                ),
                "shared_false_alarm_episodes": shared_false,
                "isolated_false_alarm_episodes": isolated_false,
                "delta_false_alarm_episodes": shared_false - isolated_false,
                "test_hours": shared_hours,
                "shared_false_alarms_per_hour": shared_false / shared_hours,
                "isolated_false_alarms_per_hour": isolated_false / isolated_hours,
                "delta_false_alarms_per_hour": (
                    shared_false / shared_hours
                    - isolated_false / isolated_hours
                ),
                "shared_median_candidate_delay_s": float(
                    group["shared_median_detection_delay_s"].median()
                ),
                "isolated_median_candidate_delay_s": float(
                    group["isolated_median_detection_delay_s"].median()
                ),
                "shared_median_decision_delay_s": float(
                    group["shared_median_decision_delay_s"].median()
                ),
                "isolated_median_decision_delay_s": float(
                    group["isolated_median_decision_delay_s"].median()
                ),
            }
        )
    return pd.DataFrame(rows)


def clustered_difference_intervals(
    subject_metrics: pd.DataFrame,
) -> tuple[tuple[float, float], tuple[float, float]]:
    subjects = subject_metrics.sort_values("test_subject").reset_index(drop=True)
    count = len(subjects)
    recall_differences = []
    false_alarm_differences = []
    for indices in product(range(count), repeat=count):
        sample = subjects.iloc[list(indices)]
        events = float(sample["events"].sum())
        hours = float(sample["test_hours"].sum())
        shared_recall = float(sample["shared_detected_events"].sum()) / events
        isolated_recall = (
            float(sample["isolated_detected_events"].sum()) / events
        )
        shared_false = (
            float(sample["shared_false_alarm_episodes"].sum()) / hours
        )
        isolated_false = (
            float(sample["isolated_false_alarm_episodes"].sum()) / hours
        )
        recall_differences.append(shared_recall - isolated_recall)
        false_alarm_differences.append(shared_false - isolated_false)
    recall_interval = tuple(
        100.0 * float(value)
        for value in np.percentile(recall_differences, [2.5, 97.5])
    )
    false_interval = tuple(
        float(value)
        for value in np.percentile(false_alarm_differences, [2.5, 97.5])
    )
    return recall_interval, false_interval


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    shared_folds = read_folds(args.shared, "shared")
    isolated_folds = read_folds(args.isolated, "isolated")
    records = paired_frame(shared_folds, isolated_folds)
    records.to_csv(
        args.output / "record_paired_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    changes = donor_and_recipe_changes(args.shared, args.isolated)
    changes.to_csv(
        args.output / "donor_and_recipe_changes.csv",
        index=False,
        encoding="utf-8-sig",
    )

    rooms = aggregate(records, ["test_room"])
    subjects = aggregate(records, ["test_subject"])
    rooms.to_csv(
        args.output / "room_paired_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    subjects.to_csv(
        args.output / "subject_paired_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    shared_events = event_flags(args.shared)
    isolated_events = event_flags(args.isolated)
    events = shared_events.merge(
        isolated_events,
        on="event_key",
        suffixes=("_shared", "_isolated"),
        how="outer",
        validate="one_to_one",
    )
    if events.shape[0] != 146 or events["event_key"].isna().any():
        raise ValueError("Event pairing does not contain the same 146 events")
    if not (
        events["test_subject_shared"].eq(events["test_subject_isolated"]).all()
    ):
        raise ValueError("Paired event subject labels differ")
    shared_only = int(
        (
            events["detected_shared"]
            & ~events["detected_isolated"]
        ).sum()
    )
    isolated_only = int(
        (
            ~events["detected_shared"]
            & events["detected_isolated"]
        ).sum()
    )
    both_detected = int(
        (events["detected_shared"] & events["detected_isolated"]).sum()
    )
    neither_detected = int(
        (~events["detected_shared"] & ~events["detected_isolated"]).sum()
    )
    if shared_only + isolated_only + both_detected + neither_detected != 146:
        raise ValueError("Event discordance counts do not sum to 146")
    discordant = shared_only + isolated_only
    mcnemar_p = (
        binomtest(
            min(shared_only, isolated_only),
            discordant,
            0.5,
        ).pvalue
        if discordant
        else 1.0
    )
    discordance = pd.DataFrame(
        [
            {
                "events": 146,
                "both_detected": both_detected,
                "shared_only_detected": shared_only,
                "isolated_only_detected": isolated_only,
                "neither_detected": neither_detected,
                "recall_difference_pp": 100.0
                * (shared_only - isolated_only)
                / 146.0,
                "mcnemar_exact_p": min(1.0, mcnemar_p),
            }
        ]
    )
    discordance.to_csv(
        args.output / "event_discordance.csv",
        index=False,
        encoding="utf-8-sig",
    )

    overall = aggregate(records, ["shared_model", "isolated_model"])
    shared_pooled = pd.read_csv(
        args.shared / "pooled.csv",
        encoding="utf-8-sig",
    ).iloc[0]
    isolated_pooled = pd.read_csv(
        args.isolated / "pooled.csv",
        encoding="utf-8-sig",
    ).iloc[0]
    overall["shared_median_candidate_delay_s"] = float(
        shared_pooled["median_candidate_delay_s"]
    )
    overall["isolated_median_candidate_delay_s"] = float(
        isolated_pooled["median_candidate_delay_s"]
    )
    overall["shared_median_decision_delay_s"] = float(
        shared_pooled["median_decision_delay_s"]
    )
    overall["isolated_median_decision_delay_s"] = float(
        isolated_pooled["median_decision_delay_s"]
    )
    recall_interval, false_interval = clustered_difference_intervals(subjects)
    overall["recall_difference_subject_cluster_pct_low"] = recall_interval[0]
    overall["recall_difference_subject_cluster_pct_high"] = recall_interval[1]
    overall["false_alarm_difference_subject_cluster_pct_low"] = (
        false_interval[0]
    )
    overall["false_alarm_difference_subject_cluster_pct_high"] = (
        false_interval[1]
    )
    overall["shared_only_detected_events"] = shared_only
    overall["isolated_only_detected_events"] = isolated_only
    overall["mcnemar_exact_p"] = min(1.0, mcnemar_p)
    overall["calibration_set_changed_records"] = int(
        changes["calibration_set_changed"].sum()
    )
    overall["validation_set_changed_records"] = int(
        changes["validation_set_changed"].sum()
    )
    overall["recipe_changed_records"] = int(changes["recipe_changed"].sum())
    overall.to_csv(
        args.output / "overall_paired_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (args.output / "overall_paired_comparison.json").write_text(
        json.dumps(overall.iloc[0].to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(overall.to_string(index=False))
    print("\nROOMS")
    print(rooms.to_string(index=False))
    print("\nSUBJECTS")
    print(subjects.to_string(index=False))
    print("\nEVENT DISCORDANCE")
    print(discordance.to_string(index=False))


if __name__ == "__main__":
    main()
