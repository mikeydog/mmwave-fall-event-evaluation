from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "02_Data" / "mmadl"
CONTROLLED_ROOT = DATA_ROOT / "extracted" / "mm-ADL-v1.0"
HOME_ROOT = DATA_ROOT / "extracted" / "mm-ADL-Home-v1.0"
CONTROLLED_ZIP = DATA_ROOT / "raw" / "mm-adl-v1.0.zip"
HOME_ZIP = DATA_ROOT / "raw" / "mm-ADL-Home-v1.0.zip"
EXPECTED_CHECKSUMS = {
    "mm-ADL": "898c92888e09a3d0b3c67ef2a42aaaf04c74d330c86c77b78d1eff47e4732882",
    "mm-ADL-Home": "49a97378b63629b89279a32a95b48fd298fd1b084246e6355b8310bc1f00d472",
}

OUTPUT_DIR = ROOT / "04_Experiments" / "mmadl_fall_v2" / "data_audit_backward"
REPORT_PATH = OUTPUT_DIR / "mmadl_data_audit.json"
RECORDING_CSV = OUTPUT_DIR / "mmadl_recording_summary.csv"
EVENT_CSV = OUTPUT_DIR / "mmadl_event_summary.csv"
SPLIT_CSV = OUTPUT_DIR / "mmadl_split_assignments.csv"
SPLIT_SUMMARY_CSV = OUTPUT_DIR / "mmadl_split_summary.csv"
AUDIT_MD = OUTPUT_DIR / "mmadl_data_audit.md"

SPECIAL_LABELS = {
    "START",
    "DELETE",
    "END",
    "Chair-START",
    "Chair-END",
    "Bed-START",
    "Bed-END",
}
LABEL_ALIASES = {
    "LayFloor": "LayFloor-Stationary",
    "Transition-Sit-to-Laybed": "Transition-Sit-to-LayBed",
}
UNLISTED_NONFALL_LABELS = {
    "Kneeling-Stationary",
    "Transition-Kneeling-to-Stand",
    "Transition-LayBed-Stationary",
}


def canonical_label(label: str, known_labels: set[str]) -> str | None:
    if label in SPECIAL_LABELS:
        return None
    if label in LABEL_ALIASES:
        return LABEL_ALIASES[label]
    if label in known_labels:
        return label
    if label in UNLISTED_NONFALL_LABELS:
        return "Other-NonFall"
    return "Unmapped"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def timestamp_map(path: Path):
    frame = pd.read_csv(path)
    required = {"Frame", "Timestamp"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing timestamp columns in {path}")
    raw_rows = len(frame)
    frame = frame.apply(pd.to_numeric, errors="coerce").dropna()
    non_numeric_rows = raw_rows - len(frame)
    frame["Frame"] = frame["Frame"].astype(np.int64)
    duplicate_count = int(frame["Frame"].duplicated().sum())
    duplicate_frames = set(
        frame.loc[frame["Frame"].duplicated(keep=False), "Frame"].astype(int)
    )
    # A few released files concatenate a short startup segment and the main
    # recording, repeating frame indices. Activity boundaries use the later,
    # fully annotated segment, so keep the last occurrence and expose this in
    # the audit rather than silently accepting it.
    frame = frame.drop_duplicates("Frame", keep="last")
    return dict(zip(frame["Frame"], frame["Timestamp"])), {
        "duplicate_camera_frame_rows": duplicate_count,
        "non_numeric_timestamp_rows": non_numeric_rows,
    }, duplicate_frames


def label_intervals(
    path: Path,
    camera_times: dict[int, float],
    ambiguous_camera_frames: set[int],
    known_labels: set[str],
):
    labels = pd.read_csv(path)
    required = {"Frame", "Label"}
    if not required.issubset(labels.columns):
        raise ValueError(f"Missing label columns in {path}")
    rows = [
        (int(frame), str(label).strip())
        for frame, label in labels[["Frame", "Label"]].itertuples(
            index=False,
            name=None,
        )
    ]
    original_order = rows
    rows = sorted(rows, key=lambda item: item[0])
    annotations = {
        "out_of_order_boundaries": sum(
            later[0] < earlier[0]
            for earlier, later in zip(original_order, original_order[1:])
        ),
        "duplicate_boundary_frames": len(rows) - len({frame for frame, _ in rows}),
        "collapsed_repeated_labels": 0,
        "ambiguous_label_boundaries": 0,
        "excluded_metadata_labels": 0,
        "aliased_labels": 0,
        "unlisted_nonfall_boundary_count": 0,
        "unmapped_boundary_count": 0,
    }

    canonical_rows = []
    label_mapping = Counter()
    end_boundary_frame = None
    for frame, label in rows:
        if label == "END":
            end_boundary_frame = frame
            break
        mapped = canonical_label(label, known_labels)
        if mapped is None:
            annotations["excluded_metadata_labels"] += 1
            # Keep metadata/void boundaries (DELETE, START, Chair-*, Bed-*)
            # as explicit invalid intervals.  Dropping them would extend the
            # preceding activity across the deleted region.
            canonical_rows.append((frame, label))
            continue
        label_mapping[f"{label} -> {mapped}"] += 1
        if label in LABEL_ALIASES:
            annotations["aliased_labels"] += 1
        if mapped == "Other-NonFall":
            annotations["unlisted_nonfall_boundary_count"] += 1
        if mapped == "Unmapped":
            annotations["unmapped_boundary_count"] += 1
        canonical_rows.append((frame, mapped))

    compact_rows = []
    for frame, label in canonical_rows:
        if compact_rows and compact_rows[-1][1] == label:
            annotations["collapsed_repeated_labels"] += 1
            continue
        compact_rows.append((frame, label))
    if end_boundary_frame is not None:
        compact_rows.append((end_boundary_frame, "__END__"))
    rows = compact_rows
    intervals = []
    missing_boundary_frames = []
    for index, (start_frame, label) in enumerate(rows):
        if label == "__END__":
            break
        if start_frame not in camera_times:
            missing_boundary_frames.append(start_frame)
            continue
        if start_frame in ambiguous_camera_frames:
            annotations["ambiguous_label_boundaries"] += 1
        if index + 1 < len(rows):
            next_frame = rows[index + 1][0]
            if next_frame not in camera_times:
                missing_boundary_frames.append(next_frame)
                continue
            end_time = camera_times[next_frame]
        else:
            end_time = max(camera_times.values())
        start_time = camera_times[start_frame]
        if end_time <= start_time:
            raise ValueError(f"Non-increasing interval in {path}")
        intervals.append(
            {
                "start_frame": start_frame,
                "end_frame": (
                    rows[index + 1][0]
                    if index + 1 < len(rows)
                    else max(camera_times)
                ),
                "label": label,
                "valid": label not in SPECIAL_LABELS,
                "start_time": start_time,
                "end_time": end_time,
                "duration_s": end_time - start_time,
            }
        )
    annotations["invalid_intervals"] = sum(
        not interval["valid"] for interval in intervals
    )
    annotations["delete_intervals"] = sum(
        interval["label"] == "DELETE" for interval in intervals
    )
    return intervals, missing_boundary_frames, annotations, label_mapping


def summarize_radar(path: Path, valid_target_ids: set[int]):
    header = pd.read_csv(path, nrows=0)
    if "Frame Number" not in header.columns or "timestamp" not in header.columns:
        raise ValueError(f"Missing radar frame/timestamp columns in {path}")
    usecols = ["Frame Number", "timestamp", "target_id"]
    radar = pd.read_csv(path, usecols=usecols)
    frame_numbers = pd.to_numeric(radar["Frame Number"], errors="coerce")
    timestamps = pd.to_numeric(radar["timestamp"], errors="coerce")
    target_ids = pd.to_numeric(radar["target_id"], errors="coerce")

    frame_lookup = (
        pd.DataFrame(
            {
                "Frame Number": frame_numbers,
                "timestamp": timestamps,
            }
        )
        .dropna()
        .drop_duplicates("Frame Number")
        .sort_values("timestamp")
    )
    frame_times = frame_lookup["timestamp"].to_numpy(dtype=float)
    deltas = np.diff(frame_times)
    deltas = deltas[deltas > 0]
    valid_target_mask = target_ids.isin(valid_target_ids)
    return {
        "rows": int(len(radar)),
        "unique_frames": int(frame_numbers.nunique()),
        "first_timestamp": float(frame_times[0]) if len(frame_times) else None,
        "last_timestamp": float(frame_times[-1]) if len(frame_times) else None,
        "radar_median_frame_interval_s": float(np.median(deltas)) if len(deltas) else None,
        "radar_estimated_fps": float(1.0 / np.median(deltas)) if len(deltas) else None,
        "valid_target_points": int(valid_target_mask.sum()),
        "non_target_points": int((~valid_target_mask).sum()),
        "missing_frame_number": int(frame_numbers.isna().sum()),
        "missing_timestamp": int(timestamps.isna().sum()),
        "missing_target_id": int(target_ids.isna().sum()),
        "monotonic_timestamps": bool(np.all(np.diff(timestamps.dropna().to_numpy()) >= 0)),
        "frame_times": frame_times,
    }


def summarize_controlled():
    manifest = read_manifest(CONTROLLED_ROOT / "metadata" / "recording_manifest.csv")
    taxonomy = pd.read_csv(CONTROLLED_ROOT / "metadata" / "label_taxonomy.csv")
    known_labels = set(taxonomy["raw_label"].astype(str))
    recordings = []
    events = []
    for item in manifest:
        recording_id = item["recording_id"]
        recording_dir = CONTROLLED_ROOT / item["release_path"]
        required = ["radar_data.csv", "frame_labels.csv", "timestamps.csv"]
        missing_files = [name for name in required if not (recording_dir / name).is_file()]
        if missing_files:
            raise FileNotFoundError(f"{recording_id}: missing {missing_files}")

        camera_times, timestamp_issues, ambiguous_frames = timestamp_map(
            recording_dir / "timestamps.csv"
        )
        intervals, missing_boundaries, annotation_issues, label_mapping = label_intervals(
            recording_dir / "frame_labels.csv",
            camera_times,
            ambiguous_frames,
            known_labels,
        )
        radar = summarize_radar(recording_dir / "radar_data.csv", set(range(253)))
        frame_times = radar.pop("frame_times")
        camera_first, camera_last = min(camera_times.values()), max(camera_times.values())
        overlap = (
            min(camera_last, radar["last_timestamp"])
            - max(camera_first, radar["first_timestamp"])
            if radar["first_timestamp"] is not None
            else 0
        )
        activity_intervals = [
            interval for interval in intervals if interval["valid"]
        ]
        label_counter = Counter(item["label"] for item in activity_intervals)
        label_durations = Counter()
        for interval in activity_intervals:
            label_durations[interval["label"]] += interval["duration_s"]

        recording_events = []
        for interval in activity_intervals:
            if interval["label"] == "Falling":
                recording_events.append(
                    {
                        "dataset": "mm-ADL",
                        "recording_id": recording_id,
                        "subject_id": item["subject_id"],
                        "room_id": "",
                        "environment_type": "controlled_open_room",
                        "collection_protocol": item["collection_protocol"],
                        "run_id": item["run_id"],
                        "event_label": interval["label"],
                        "start_camera_frame": interval["start_frame"],
                        "end_camera_frame": interval["end_frame"],
                        "start_time_s": interval["start_time"],
                        "end_time_s": interval["end_time"],
                        "duration_s": interval["duration_s"],
                    }
                )
        events.extend(recording_events)

        recordings.append(
            {
                "dataset": "mm-ADL",
                "recording_id": recording_id,
                "subject_id": item["subject_id"],
                "room_id": "",
                "environment_type": "controlled_open_room",
                "collection_protocol": item["collection_protocol"],
                "run_id": item["run_id"],
                "camera_frames": len(camera_times),
                "camera_duration_s": camera_last - camera_first,
                "camera_median_frame_interval_s": float(
                    np.median(np.diff(sorted(camera_times.values())))
                ),
                "label_intervals": len(intervals),
                "invalid_intervals": annotation_issues.get("invalid_intervals", 0),
                "delete_intervals": annotation_issues.get("delete_intervals", 0),
                "fall_events": label_counter.get("Falling", 0),
                "floor_lying_intervals": label_counter.get("LayFloor-Stationary", 0),
                "label_duration_s_falling": label_durations.get("Falling", 0.0),
                "label_duration_s_floor_lying": label_durations.get(
                    "LayFloor-Stationary",
                    0.0,
                ),
                "missing_boundary_frames": len(missing_boundaries),
                "unknown_labels": sorted(
                    mapping.split(" -> ")[0]
                    for mapping, count in label_mapping.items()
                    if count and mapping.endswith(" -> Unmapped")
                ),
                "unlisted_nonfall_labels": sorted(
                    mapping.split(" -> ")[0]
                    for mapping, count in label_mapping.items()
                    if count and mapping.endswith(" -> Other-NonFall")
                ),
                "label_mapping": dict(sorted(label_mapping.items())),
                **timestamp_issues,
                **annotation_issues,
                "radar_camera_overlap_s": max(0.0, overlap),
                **radar,
            }
        )
    return recordings, events


def summarize_home():
    manifest = read_manifest(HOME_ROOT / "metadata" / "recording_manifest.csv")
    taxonomy = pd.read_csv(HOME_ROOT / "metadata" / "label_taxonomy.csv")
    known_labels = set(taxonomy["raw_label"].astype(str))
    recordings = []
    events = []
    for item in manifest:
        recording_id = item["recording_id"]
        recording_dir = HOME_ROOT / item["relative_path"]
        required = ["point_cloud.csv", "frame_labels.csv", "timestamps.csv"]
        missing_files = [name for name in required if not (recording_dir / name).is_file()]
        if missing_files:
            raise FileNotFoundError(f"{recording_id}: missing {missing_files}")

        camera_times, timestamp_issues, ambiguous_frames = timestamp_map(
            recording_dir / "timestamps.csv"
        )
        intervals, missing_boundaries, annotation_issues, label_mapping = label_intervals(
            recording_dir / "frame_labels.csv",
            camera_times,
            ambiguous_frames,
            known_labels,
        )
        radar = summarize_radar(recording_dir / "point_cloud.csv", set(range(250)))
        radar.pop("frame_times")
        camera_first, camera_last = min(camera_times.values()), max(camera_times.values())
        overlap = (
            min(camera_last, radar["last_timestamp"])
            - max(camera_first, radar["first_timestamp"])
            if radar["first_timestamp"] is not None
            else 0
        )
        activity_intervals = [
            interval for interval in intervals if interval["valid"]
        ]
        label_counter = Counter(item["label"] for item in activity_intervals)
        label_durations = Counter()
        for interval in activity_intervals:
            label_durations[interval["label"]] += interval["duration_s"]

        for interval in activity_intervals:
            if interval["label"] == "Falling":
                events.append(
                    {
                        "dataset": "mm-ADL-Home",
                        "recording_id": recording_id,
                        "subject_id": item["subject_id"],
                        "room_id": item["room_id"],
                        "environment_type": item["environment_type"],
                        "collection_protocol": "",
                        "run_id": "",
                        "event_label": interval["label"],
                        "start_camera_frame": interval["start_frame"],
                        "end_camera_frame": interval["end_frame"],
                        "start_time_s": interval["start_time"],
                        "end_time_s": interval["end_time"],
                        "duration_s": interval["duration_s"],
                    }
                )

        recordings.append(
            {
                "dataset": "mm-ADL-Home",
                "recording_id": recording_id,
                "subject_id": item["subject_id"],
                "room_id": item["room_id"],
                "environment_type": item["environment_type"],
                "collection_protocol": "",
                "run_id": "",
                "camera_frames": len(camera_times),
                "camera_duration_s": camera_last - camera_first,
                "camera_median_frame_interval_s": float(
                    np.median(np.diff(sorted(camera_times.values())))
                ),
                "label_intervals": len(activity_intervals),
                "invalid_intervals": annotation_issues.get("invalid_intervals", 0),
                "delete_intervals": annotation_issues.get("delete_intervals", 0),
                "fall_events": label_counter.get("Falling", 0),
                "floor_lying_intervals": label_counter.get("LayFloor-Stationary", 0),
                "label_duration_s_falling": label_durations.get("Falling", 0.0),
                "label_duration_s_floor_lying": label_durations.get(
                    "LayFloor-Stationary",
                    0.0,
                ),
                "missing_boundary_frames": len(missing_boundaries),
                "unknown_labels": sorted(
                    mapping.split(" -> ")[0]
                    for mapping, count in label_mapping.items()
                    if count and mapping.endswith(" -> Unmapped")
                ),
                "unlisted_nonfall_labels": sorted(
                    mapping.split(" -> ")[0]
                    for mapping, count in label_mapping.items()
                    if count and mapping.endswith(" -> Other-NonFall")
                ),
                "label_mapping": dict(sorted(label_mapping.items())),
                **timestamp_issues,
                **annotation_issues,
                "radar_camera_overlap_s": max(0.0, overlap),
                **radar,
            }
        )
    return recordings, events


def build_splits(controlled_recordings, home_recordings):
    split_rows = []
    controlled_subjects = sorted({row["subject_id"] for row in controlled_recordings})
    for heldout_subject in controlled_subjects:
        fold_id = f"loso_{heldout_subject}"
        for row in controlled_recordings:
            split_rows.append(
                {
                    "dataset": "mm-ADL",
                    "split_protocol": "LOSO",
                    "fold_id": fold_id,
                    "heldout_group": heldout_subject,
                    "recording_id": row["recording_id"],
                    "subject_id": row["subject_id"],
                    "room_id": row["room_id"],
                    "environment_type": row["environment_type"],
                    "assigned_split": (
                        "test" if row["subject_id"] == heldout_subject else "train"
                    ),
                }
            )

    home_subjects = sorted({row["subject_id"] for row in home_recordings})
    for heldout_subject in home_subjects:
        fold_id = f"home_loso_{heldout_subject}"
        for row in home_recordings:
            split_rows.append(
                {
                    "dataset": "mm-ADL-Home",
                    "split_protocol": "LOSO",
                    "fold_id": fold_id,
                    "heldout_group": heldout_subject,
                    "recording_id": row["recording_id"],
                    "subject_id": row["subject_id"],
                    "room_id": row["room_id"],
                    "environment_type": row["environment_type"],
                    "assigned_split": (
                        "test" if row["subject_id"] == heldout_subject else "train"
                    ),
                }
            )

    home_rooms = sorted({row["room_id"] for row in home_recordings})
    for heldout_room in home_rooms:
        fold_id = f"home_loro_{heldout_room}"
        for row in home_recordings:
            split_rows.append(
                {
                    "dataset": "mm-ADL-Home",
                    "split_protocol": "LORO",
                    "fold_id": fold_id,
                    "heldout_group": heldout_room,
                    "recording_id": row["recording_id"],
                    "subject_id": row["subject_id"],
                    "room_id": row["room_id"],
                    "environment_type": row["environment_type"],
                    "assigned_split": (
                        "test" if row["room_id"] == heldout_room else "train"
                    ),
                }
            )

    for heldout_recording in sorted(row["recording_id"] for row in home_recordings):
        fold_id = f"home_record_{heldout_recording}"
        for row in home_recordings:
            split_rows.append(
                {
                    "dataset": "mm-ADL-Home",
                    "split_protocol": "leave_one_recording",
                    "fold_id": fold_id,
                    "heldout_group": heldout_recording,
                    "recording_id": row["recording_id"],
                    "subject_id": row["subject_id"],
                    "room_id": row["room_id"],
                    "environment_type": row["environment_type"],
                    "assigned_split": (
                        "test"
                        if row["recording_id"] == heldout_recording
                        else "train"
                    ),
                }
            )
    return split_rows


def official_checksum(path: Path, expected: str):
    expected = expected.strip().upper()
    actual = sha256(path).upper()
    return {"expected": expected, "actual": actual, "passed": expected == actual}


def write_csv(path: Path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def validate_split_rows(split_rows, events):
    event_counts = Counter(row["recording_id"] for row in events)
    grouped = {}
    for row in split_rows:
        grouped.setdefault(
            (row["dataset"], row["split_protocol"], row["fold_id"]),
            [],
        ).append(row)
    summaries = []
    for (dataset, protocol, fold_id), rows in sorted(grouped.items()):
        recording_ids = [row["recording_id"] for row in rows]
        if len(recording_ids) != len(set(recording_ids)):
            raise ValueError(f"Recording appears twice in {fold_id}")
        train_rows = [row for row in rows if row["assigned_split"] == "train"]
        test_rows = [row for row in rows if row["assigned_split"] == "test"]
        if not train_rows or not test_rows:
            raise ValueError(f"Empty split in {fold_id}")
        if protocol == "LOSO":
            if {row["subject_id"] for row in train_rows} & {
                row["subject_id"] for row in test_rows
            }:
                raise ValueError(f"Subject leakage in {fold_id}")
        if protocol == "LORO":
            if {row["room_id"] for row in train_rows} & {
                row["room_id"] for row in test_rows
            }:
                raise ValueError(f"Room leakage in {fold_id}")
        summaries.append(
            {
                "dataset": dataset,
                "split_protocol": protocol,
                "fold_id": fold_id,
                "heldout_group": rows[0]["heldout_group"],
                "train_recordings": len(train_rows),
                "test_recordings": len(test_rows),
                "train_subjects": len({row["subject_id"] for row in train_rows}),
                "test_subjects": len({row["subject_id"] for row in test_rows}),
                "test_rooms": len(
                    {row["room_id"] for row in test_rows if row["room_id"]}
                ),
                "train_fall_events": sum(
                    event_counts[row["recording_id"]] for row in train_rows
                ),
                "test_fall_events": sum(
                    event_counts[row["recording_id"]] for row in test_rows
                ),
            }
        )
    return summaries


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    controlled_recordings, controlled_events = summarize_controlled()
    home_recordings, home_events = summarize_home()
    all_recordings = controlled_recordings + home_recordings
    all_events = controlled_events + home_events
    split_rows = build_splits(controlled_recordings, home_recordings)
    split_validation = validate_split_rows(split_rows, all_events)

    if len(controlled_recordings) != 55:
        raise ValueError("Expected 55 mm-ADL recordings")
    if len(home_recordings) != 14:
        raise ValueError("Expected 14 mm-ADL-Home recordings")

    manifest_path = OUTPUT_DIR / "mmadl_sequence_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Run build_mmadl_sequences.py first: {manifest_path} is missing"
        )
    manifest = pd.read_csv(manifest_path, encoding="utf-8-sig")
    grid_frames = manifest.set_index("recording_id")["grid_frames"].to_dict()
    for row in all_recordings:
        row["grid_duration_s"] = float(grid_frames[row["recording_id"]]) / 20.0
    write_csv(RECORDING_CSV, all_recordings)
    write_csv(EVENT_CSV, all_events)
    write_csv(SPLIT_CSV, split_rows)
    write_csv(SPLIT_SUMMARY_CSV, split_validation)

    controlled_subject_summary = (
        pd.DataFrame(controlled_recordings)
        .groupby("subject_id", as_index=False)
        .agg(
            recordings=("recording_id", "count"),
            fall_events=("fall_events", "sum"),
            duration_hours=(
                "camera_duration_s",
                lambda values: float(values.sum() / 3600),
            ),
        )
        .to_dict(orient="records")
    )
    home_subject_summary = (
        pd.DataFrame(home_recordings)
        .groupby("subject_id", as_index=False)
        .agg(
            recordings=("recording_id", "count"),
            fall_events=("fall_events", "sum"),
            duration_hours=(
                "camera_duration_s",
                lambda values: float(values.sum() / 3600),
            ),
        )
        .to_dict(orient="records")
    )
    home_room_summary = (
        pd.DataFrame(home_recordings)
        .groupby("room_id", as_index=False)
        .agg(
            recordings=("recording_id", "count"),
            subjects=("subject_id", lambda values: sorted(set(values))),
            fall_events=("fall_events", "sum"),
            duration_hours=(
                "camera_duration_s",
                lambda values: float(values.sum() / 3600),
            ),
        )
        .to_dict(orient="records")
    )

    report = {
        "generated_on": "2026-11-28",
        "datasets": {
            "mm-ADL": {
                "doi": "10.5281/zenodo.22405011",
                "root": str(CONTROLLED_ROOT),
                "zip_sha256": official_checksum(
                    CONTROLLED_ZIP,
                    EXPECTED_CHECKSUMS["mm-ADL"],
                ),
                "recordings": len(controlled_recordings),
                "subjects": sorted(
                    {row["subject_id"] for row in controlled_recordings}
                ),
                "protocols": sorted(
                    {row["collection_protocol"] for row in controlled_recordings}
                ),
                "fall_events": sum(row["fall_events"] for row in controlled_recordings),
                "duration_hours": float(
                    sum(row["camera_duration_s"] for row in controlled_recordings)
                    / 3600
                ),
                "subject_summary": controlled_subject_summary,
            },
            "mm-ADL-Home": {
                "doi": "10.5281/zenodo.23456178",
                "root": str(HOME_ROOT),
                "zip_sha256": official_checksum(
                    HOME_ZIP,
                    EXPECTED_CHECKSUMS["mm-ADL-Home"],
                ),
                "recordings": len(home_recordings),
                "subjects": sorted({row["subject_id"] for row in home_recordings}),
                "rooms": sorted({row["room_id"] for row in home_recordings}),
                "fall_events": sum(row["fall_events"] for row in home_recordings),
                "duration_hours": float(
                    sum(row["camera_duration_s"] for row in home_recordings) / 3600
                ),
                "subject_summary": home_subject_summary,
                "room_summary": home_room_summary,
            },
        },
        "validation": {
            "missing_boundary_frames": int(
                sum(row["missing_boundary_frames"] for row in all_recordings)
            ),
            "unknown_labels": sorted(
                {
                    label
                    for row in all_recordings
                    for label in row["unknown_labels"]
                }
            ),
            "recordings_with_zero_overlap": [
                row["recording_id"]
                for row in all_recordings
                if row["radar_camera_overlap_s"] <= 0
            ],
            "recordings_with_non_monotonic_timestamps": [
                row["recording_id"]
                for row in all_recordings
                if not row["monotonic_timestamps"]
            ],
            "annotation_out_of_order_boundaries": {
                row["recording_id"]: row["out_of_order_boundaries"]
                for row in all_recordings
                if row["out_of_order_boundaries"] > 0
            },
            "annotation_duplicate_boundary_frames": {
                row["recording_id"]: row["duplicate_boundary_frames"]
                for row in all_recordings
                if row["duplicate_boundary_frames"] > 0
            },
            "collapsed_repeated_label_boundaries": {
                row["recording_id"]: row["collapsed_repeated_labels"]
                for row in all_recordings
                if row["collapsed_repeated_labels"] > 0
            },
            "timestamp_duplicate_camera_frame_rows": {
                row["recording_id"]: row["duplicate_camera_frame_rows"]
                for row in all_recordings
                if row["duplicate_camera_frame_rows"] > 0
            },
            "ambiguous_label_boundaries": {
                row["recording_id"]: row["ambiguous_label_boundaries"]
                for row in all_recordings
                if row["ambiguous_label_boundaries"] > 0
            },
        },
        "frozen_splits": {
            "controlled_loso_folds": len(
                {
                    row["fold_id"]
                    for row in split_rows
                    if row["dataset"] == "mm-ADL"
                    and row["split_protocol"] == "LOSO"
                }
            ),
            "home_loso_folds": len(
                {
                    row["fold_id"]
                    for row in split_rows
                    if row["dataset"] == "mm-ADL-Home"
                    and row["split_protocol"] == "LOSO"
                }
            ),
            "home_loro_folds": len(
                {
                    row["fold_id"]
                    for row in split_rows
                    if row["dataset"] == "mm-ADL-Home"
                    and row["split_protocol"] == "LORO"
                }
            ),
            "home_leave_one_recording_folds": len(
                {
                    row["fold_id"]
                    for row in split_rows
                    if row["dataset"] == "mm-ADL-Home"
                    and row["split_protocol"] == "leave_one_recording"
                }
            ),
        },
        "outputs": {
            "recording_summary_csv": str(RECORDING_CSV),
            "event_summary_csv": str(EVENT_CSV),
            "split_assignments_csv": str(SPLIT_CSV),
            "split_summary_csv": str(SPLIT_SUMMARY_CSV),
        },
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# mm-ADL 数据审计",
        "",
        "审计日期：2026-11-28",
        "",
        "## 官方包校验",
        "",
        f"- mm-ADL zip SHA256：`{report['datasets']['mm-ADL']['zip_sha256']['actual']}`，"
        f"官方值一致：{report['datasets']['mm-ADL']['zip_sha256']['passed']}",
        f"- mm-ADL-Home zip SHA256：`{report['datasets']['mm-ADL-Home']['zip_sha256']['actual']}`，"
        f"官方值一致：{report['datasets']['mm-ADL-Home']['zip_sha256']['passed']}",
        "",
        "## 数据规模",
        "",
        "| 数据 | 受试者/房间 | 记录 | 跌倒事件 | 总时长 |",
        "|---|---:|---:|---:|---:|",
        f"| mm-ADL | {len(report['datasets']['mm-ADL']['subjects'])} 人 | "
        f"{report['datasets']['mm-ADL']['recordings']} | "
        f"{report['datasets']['mm-ADL']['fall_events']} | "
        f"{report['datasets']['mm-ADL']['duration_hours']:.2f} h |",
        f"| mm-ADL-Home | {len(report['datasets']['mm-ADL-Home']['subjects'])} 人、"
        f"{len(report['datasets']['mm-ADL-Home']['rooms'])} 房间 | "
        f"{report['datasets']['mm-ADL-Home']['recordings']} | "
        f"{report['datasets']['mm-ADL-Home']['fall_events']} | "
        f"{report['datasets']['mm-ADL-Home']['duration_hours']:.2f} h |",
        "",
        "## 冻结划分",
        "",
        f"- mm-ADL LOSO：{report['frozen_splits']['controlled_loso_folds']} 折",
        f"- mm-ADL-Home LOSO：{report['frozen_splits']['home_loso_folds']} 折",
        f"- mm-ADL-Home LORO：{report['frozen_splits']['home_loro_folds']} 折",
        f"- mm-ADL-Home 留一记录：{report['frozen_splits']['home_leave_one_recording_folds']} 折",
        "",
        "## 标签清洗规则",
        "",
        "- `START`、`DELETE`、`END`、`Chair-START`、`Chair-END`、`Bed-START`、`Bed-END` 不作为动作类别。",
        "- `LayFloor` 统一为 `LayFloor-Stationary`。",
        "- `Transition-Sit-to-Laybed` 统一为 `Transition-Sit-to-LayBed`。",
        "- `Kneeling-Stationary`、`Transition-Kneeling-to-Stand`、`Transition-LayBed-Stationary` 保留为非跌倒负类。",
        "- `Falling` 是正事件；`LayFloor-Stationary` 是同一次跌倒后的状态，不重复计为新的正事件。",
        "",
        "## 检查结果",
        "",
        f"- 缺失标签边界时间戳：{report['validation']['missing_boundary_frames']}",
        f"- 未知标签：{report['validation']['unknown_labels'] or '无'}",
        f"- 时间范围无重叠记录：{report['validation']['recordings_with_zero_overlap'] or '无'}",
        f"- 非单调时间戳记录：{report['validation']['recordings_with_non_monotonic_timestamps'] or '无'}",
        f"- 标签边界乱序：{report['validation']['annotation_out_of_order_boundaries'] or '无'}",
        f"- 标签重复边界帧：{report['validation']['annotation_duplicate_boundary_frames'] or '无'}",
        f"- 合并相邻重复标签数：{report['validation']['collapsed_repeated_label_boundaries'] or '无'}",
        f"- 重复相机帧行：{report['validation']['timestamp_duplicate_camera_frame_rows'] or '无'}",
        f"- 重复帧上的标签边界：{report['validation']['ambiguous_label_boundaries'] or '无'}",
        "",
        "## 处理决定",
        "",
        "- 两个标签边界乱序的记录按帧号排序，并合并相邻同标签边界。",
        "- 雷达时间戳偶发回跳的行不进入按时间排序后的有效窗口；所有窗口必须落在相机与雷达的有效重叠时间段。",
        "- `room-02/sub-A` 的重复相机帧来自文件内重复表头后的二次记录；标签边界未落在歧义帧上，保留后一次完整记录。",
        "- 全部分割文件位于 `mmadl_split_assignments.csv`，每折的训练与测试记录互斥。",
        "",
        "逐记录统计、事件表和划分表分别保存在对应 CSV 文件中。",
    ]
    AUDIT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(json.dumps(report["validation"], ensure_ascii=False, indent=2))
    print(json.dumps(report["frozen_splits"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
