from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "data_audit_backward"
SEQUENCE_MANIFEST = EXPERIMENT_ROOT / "mmadl_sequence_manifest.csv"
SPLIT_ASSIGNMENTS = EXPERIMENT_ROOT / "mmadl_split_assignments.csv"
EVENT_SUMMARY = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
OUTPUT_CSV = EXPERIMENT_ROOT / "mmadl_fold_window_audit.csv"
OUTPUT_JSON = EXPERIMENT_ROOT / "mmadl_fold_window_audit.json"


def main() -> None:
    sequences = pd.read_csv(SEQUENCE_MANIFEST, encoding="utf-8-sig")
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")

    window_columns = ["windows", "positive_windows", "negative_windows"]
    for column in window_columns:
        sequences[column] = pd.to_numeric(sequences[column], errors="raise")
    event_counts = events.groupby("recording_id").size().to_dict()

    records = sequences.merge(
        splits,
        on=[
            "dataset",
            "recording_id",
            "subject_id",
            "room_id",
        ],
        how="inner",
        validate="one_to_many",
    )
    if len(records) != len(splits):
        raise ValueError("Sequence manifest and split assignments do not align")
    records["fall_events"] = records["recording_id"].map(event_counts).fillna(0)

    rows = []
    errors = []
    for (dataset, protocol, fold_id), group in records.groupby(
        ["dataset", "split_protocol", "fold_id"],
        sort=True,
    ):
        train = group[group["assigned_split"] == "train"]
        test = group[group["assigned_split"] == "test"]
        train_ids = set(train["recording_id"])
        test_ids = set(test["recording_id"])
        if not train_ids or not test_ids:
            errors.append(f"{fold_id}: empty train or test split")
        if train_ids & test_ids:
            errors.append(f"{fold_id}: recording leakage")
        if protocol == "LOSO" and set(train["subject_id"]) & set(test["subject_id"]):
            errors.append(f"{fold_id}: subject leakage")
        if protocol == "LORO" and set(train["room_id"]) & set(test["room_id"]):
            errors.append(f"{fold_id}: room leakage")

        row = {
            "dataset": dataset,
            "split_protocol": protocol,
            "fold_id": fold_id,
            "heldout_group": group["heldout_group"].iloc[0],
            "train_recordings": int(train["recording_id"].nunique()),
            "test_recordings": int(test["recording_id"].nunique()),
            "train_subjects": int(train["subject_id"].nunique()),
            "test_subjects": int(test["subject_id"].nunique()),
            "train_windows": int(train["windows"].sum()),
            "test_windows": int(test["windows"].sum()),
            "train_positive_windows": int(train["positive_windows"].sum()),
            "test_positive_windows": int(test["positive_windows"].sum()),
            "train_negative_windows": int(train["negative_windows"].sum()),
            "test_negative_windows": int(test["negative_windows"].sum()),
            "train_fall_events": int(train["fall_events"].sum()),
            "test_fall_events": int(test["fall_events"].sum()),
        }
        if row["train_positive_windows"] == 0 or row["test_positive_windows"] == 0:
            errors.append(f"{fold_id}: missing positive windows")
        if row["train_negative_windows"] == 0 or row["test_negative_windows"] == 0:
            errors.append(f"{fold_id}: missing negative windows")
        if row["train_fall_events"] == 0 or row["test_fall_events"] == 0:
            errors.append(f"{fold_id}: missing fall events")
        rows.append(row)

    frame = pd.DataFrame(rows).sort_values(
        ["dataset", "split_protocol", "fold_id"]
    )
    frame.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    summary = {}
    for (dataset, protocol), group in frame.groupby(
        ["dataset", "split_protocol"],
        sort=True,
    ):
        summary[f"{dataset}/{protocol}"] = {
            "folds": int(len(group)),
            "train_windows_min": int(group["train_windows"].min()),
            "test_windows_min": int(group["test_windows"].min()),
            "train_positive_windows_min": int(
                group["train_positive_windows"].min()
            ),
            "test_positive_windows_min": int(
                group["test_positive_windows"].min()
            ),
            "test_fall_events_min": int(group["test_fall_events"].min()),
        }

    report = {"passed": not errors, "errors": errors, "summary": summary}
    OUTPUT_JSON.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
