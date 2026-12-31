from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import build_mmadl_audit as audit


ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_ROOT = ROOT / "02_Data" / "mmadl" / "sequences_backward"
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "data_audit_backward"
MANIFEST_PATH = EXPERIMENT_ROOT / "mmadl_sequence_manifest.csv"
REPORT_PATH = EXPERIMENT_ROOT / "mmadl_sequence_audit.json"

GRID_FPS = 20
WINDOW_FRAMES = 40
STRIDE_FRAMES = 4

FEATURE_NAMES = [
    "point_count",
    "positive_point_ratio",
    "negative_point_ratio",
    "positive_velocity_mean",
    "negative_velocity_mean_abs",
    "velocity_mean",
    "velocity_std",
    "velocity_min",
    "velocity_max",
    "range_mean",
    "range_std",
    "height_mean",
    "height_std",
    "snr_mean",
]


def read_csv_rows(path: Path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def aggregate_radar(path: Path, valid_target_ids: set[int], camera_times: dict[int, float]):
    required = {
        "Frame Number",
        "X",
        "Y",
        "Z",
        "velocity",
        "snr",
        "timestamp",
        "target_id",
    }
    header = pd.read_csv(path, nrows=0)
    missing = required - set(header.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    frame = pd.read_csv(path, usecols=sorted(required))

    for column in ("X", "Y", "Z", "velocity", "snr", "timestamp", "target_id"):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    camera_start = min(camera_times.values()) - 0.1
    camera_end = max(camera_times.values()) + 0.1
    frame = frame[
        frame["timestamp"].between(camera_start, camera_end)
        & frame["target_id"].isin(valid_target_ids)
    ].copy()

    frame["range"] = np.sqrt(
        frame["X"] ** 2 + frame["Y"] ** 2 + frame["Z"] ** 2
    )
    frame["velocity_abs"] = frame["velocity"].abs()
    frame["positive_velocity"] = frame["velocity"].clip(lower=0)
    frame["negative_velocity_abs"] = (-frame["velocity"]).clip(lower=0)
    frame["positive_point"] = (frame["velocity"] > 0).astype(np.int8)
    frame["negative_point"] = (frame["velocity"] < 0).astype(np.int8)

    grouped = frame.groupby("timestamp", sort=True)
    aggregated = grouped.agg(
        point_count=("velocity", "size"),
        positive_count=("positive_point", "sum"),
        negative_count=("negative_point", "sum"),
        positive_velocity_mean=("positive_velocity", "mean"),
        negative_velocity_mean_abs=("negative_velocity_abs", "mean"),
        velocity_mean=("velocity", "mean"),
        velocity_std=("velocity", "std"),
        velocity_min=("velocity", "min"),
        velocity_max=("velocity", "max"),
        range_mean=("range", "mean"),
        range_std=("range", "std"),
        height_mean=("Z", "mean"),
        height_std=("Z", "std"),
        snr_mean=("snr", "mean"),
    ).reset_index()
    aggregated["positive_point_ratio"] = (
        aggregated["positive_count"] / aggregated["point_count"]
    )
    aggregated["negative_point_ratio"] = (
        aggregated["negative_count"] / aggregated["point_count"]
    )
    return aggregated


def resample_features(aggregated: pd.DataFrame, camera_times: dict[int, float]):
    start = max(min(camera_times.values()), float(aggregated["timestamp"].min()))
    end = min(max(camera_times.values()), float(aggregated["timestamp"].max()))
    start = np.ceil(start * GRID_FPS) / GRID_FPS
    end = np.floor(end * GRID_FPS) / GRID_FPS
    grid_times = np.arange(start, end + (0.5 / GRID_FPS), 1.0 / GRID_FPS)
    grid = pd.DataFrame({"timestamp": grid_times})
    merged = pd.merge_asof(
        grid.sort_values("timestamp"),
        aggregated.sort_values("timestamp"),
        on="timestamp",
        direction="backward",
        tolerance=0.11,
    )
    observed = merged["point_count"].notna().to_numpy()
    merged[FEATURE_NAMES] = merged[FEATURE_NAMES].fillna(0.0)
    return grid_times, merged, observed


def build_fall_context(intervals):
    contexts = []
    event_id = 0
    for index, interval in enumerate(intervals):
        if not interval.get("valid", True):
            continue
        if interval["label"] != "Falling":
            continue
        start = interval["start_time"]
        end = interval["end_time"]
        saw_floor = False
        recovery_end = end
        for following in intervals[index + 1 :]:
            if not following.get("valid", True):
                break
            if following["label"] == "LayFloor-Stationary":
                saw_floor = True
                recovery_end = max(recovery_end, following["end_time"])
            elif following["label"] == "Transition-LayFloor-to-Stand":
                recovery_end = max(recovery_end, following["end_time"])
                break
            elif saw_floor and following["label"] in {
                "Walking",
                "Falling",
                "Transition-Stand-to-Sit",
            }:
                break
        contexts.append(
            {
                "event_id": event_id,
                "start_time": start,
                "end_time": max(end, recovery_end),
            }
        )
        event_id += 1
    return contexts


def process_recording(item, root: Path, dataset_name: str, valid_target_ids, known_labels):
    recording_dir = root / item.get("release_path", item.get("relative_path"))
    camera_times, _, ambiguous_frames = audit.timestamp_map(
        recording_dir / "timestamps.csv"
    )
    intervals, missing_boundaries, _, _ = audit.label_intervals(
        recording_dir / "frame_labels.csv",
        camera_times,
        ambiguous_frames,
        known_labels,
    )
    if missing_boundaries:
        raise ValueError(f"{item['recording_id']}: missing label timestamps")

    radar_file = (
        recording_dir / "radar_data.csv"
        if dataset_name == "mm-ADL"
        else recording_dir / "point_cloud.csv"
    )
    aggregated = aggregate_radar(radar_file, valid_target_ids, camera_times)
    grid_times, sampled, observed = resample_features(aggregated, camera_times)
    features = sampled[FEATURE_NAMES].to_numpy(dtype=np.float32)

    interval_frame = pd.DataFrame(
        [
            {
                "start_time": interval["start_time"],
                "end_time": interval["end_time"],
                "label": interval["label"],
                "valid": bool(interval["valid"]),
            }
            for interval in intervals
        ]
    ).sort_values("start_time")
    sampled = pd.merge_asof(
        pd.DataFrame({"timestamp": grid_times}).sort_values("timestamp"),
        interval_frame,
        left_on="timestamp",
        right_on="start_time",
        direction="backward",
    )
    valid_label = (
        sampled["valid"].fillna(False).astype(bool)
        & sampled["label"].notna()
        & (sampled["timestamp"] < sampled["end_time"])
    )
    label_names = sampled["label"].fillna("").astype(str).to_numpy()
    label_id = np.full(len(grid_times), -1, dtype=np.int16)
    class_ids = {
        row["raw_label"]: int(row["class_id"])
        for _, row in pd.read_csv(root / "metadata" / "label_taxonomy.csv").iterrows()
    }
    class_ids["Other-NonFall"] = 10
    for index, name in enumerate(label_names):
        if valid_label.iloc[index]:
            label_id[index] = class_ids[name]

    fall_context = np.zeros(len(grid_times), dtype=np.uint8)
    event_id_array = np.full(len(grid_times), -1, dtype=np.int32)
    for context in build_fall_context(intervals):
        mask = (grid_times >= context["start_time"]) & (
            grid_times < context["end_time"]
        )
        fall_context[mask] = 1
        event_id_array[mask] = context["event_id"]

    binary_label = np.full(len(grid_times), -1, dtype=np.int8)
    fall_active = label_id == 1
    binary_label[(label_id >= 0) & ~fall_active & (fall_context == 0)] = 0
    binary_label[fall_context == 1] = -1
    binary_label[fall_active] = 1
    frame_valid = (label_id >= 0)

    window_ends = np.arange(WINDOW_FRAMES - 1, len(grid_times), STRIDE_FRAMES)
    window_starts = window_ends - WINDOW_FRAMES + 1
    window_label = binary_label[window_ends]
    invalid_prefix = np.concatenate(
        ([0], np.cumsum(~frame_valid, dtype=np.int64))
    )
    window_invalid = (
        invalid_prefix[window_ends + 1] - invalid_prefix[window_starts]
    )
    # A model window must contain 40 annotated frames from valid activity
    # segments with no DELETE/void interval; natural radar gaps remain allowed
    # and are represented only by observed_mask.
    keep = (window_label >= 0) & (window_invalid == 0)

    output_dir = SEQUENCE_ROOT / dataset_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{item['recording_id']}.npz"
    np.savez_compressed(
        output_path,
        timestamp=grid_times.astype(np.float64),
        features=features,
        observed_mask=observed.astype(np.uint8),
        label_id=label_id,
        label_name=label_names.astype("U32"),
        fall_active=fall_active.astype(np.uint8),
        post_fall_context=fall_context,
        event_id=event_id_array,
        binary_label=binary_label,
        frame_valid=frame_valid.astype(np.uint8),
        window_start=window_starts[keep].astype(np.int32),
        window_end=window_ends[keep].astype(np.int32),
        window_label=window_label[keep].astype(np.int8),
    )
    return {
        "dataset": dataset_name,
        "recording_id": item["recording_id"],
        "subject_id": item["subject_id"],
        "room_id": item.get("room_id", ""),
        "collection_protocol": item.get("collection_protocol", ""),
        "output_path": str(output_path),
        "grid_frames": len(grid_times),
        "observed_frames": int(observed.sum()),
        "observed_fraction": float(observed.mean()),
        "all_candidate_windows": int(len(window_starts)),
        "activity_valid_windows": int((window_invalid == 0).sum()),
        "windows": int(keep.sum()),
        "positive_windows": int((window_label[keep] == 1).sum()),
        "negative_windows": int((window_label[keep] == 0).sum()),
        "label_counts": dict(Counter(label_names[valid_label.to_numpy()])),
    }


def main():
    SEQUENCE_ROOT.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
    controlled_manifest = read_csv_rows(
        audit.CONTROLLED_ROOT / "metadata" / "recording_manifest.csv"
    )
    home_manifest = read_csv_rows(
        audit.HOME_ROOT / "metadata" / "recording_manifest.csv"
    )
    controlled_taxonomy = pd.read_csv(
        audit.CONTROLLED_ROOT / "metadata" / "label_taxonomy.csv"
    )
    home_taxonomy = pd.read_csv(
        audit.HOME_ROOT / "metadata" / "label_taxonomy.csv"
    )

    recordings = []
    total = len(controlled_manifest) + len(home_manifest)
    completed = 0
    for item in controlled_manifest:
        completed += 1
        print(
            f"[{completed}/{total}] {item['recording_id']}",
            flush=True,
        )
        recordings.append(
            process_recording(
                item,
                audit.CONTROLLED_ROOT,
                "mm-ADL",
                set(range(253)),
                set(controlled_taxonomy["raw_label"].astype(str)),
            )
        )
    for item in home_manifest:
        completed += 1
        print(
            f"[{completed}/{total}] {item['recording_id']}",
            flush=True,
        )
        recordings.append(
            process_recording(
                item,
                audit.HOME_ROOT,
                "mm-ADL-Home",
                set(range(250)),
                set(home_taxonomy["raw_label"].astype(str)),
            )
        )

    with MANIFEST_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(recordings[0].keys()))
        writer.writeheader()
        writer.writerows(recordings)

    report = {
        "grid_fps": GRID_FPS,
        "window_frames": WINDOW_FRAMES,
        "window_seconds": WINDOW_FRAMES / GRID_FPS,
        "stride_frames": STRIDE_FRAMES,
        "stride_seconds": STRIDE_FRAMES / GRID_FPS,
        "feature_names": FEATURE_NAMES,
        "datasets": {},
    }
    for dataset_name in ("mm-ADL", "mm-ADL-Home"):
        subset = [row for row in recordings if row["dataset"] == dataset_name]
        report["datasets"][dataset_name] = {
            "recordings": len(subset),
            "grid_frames": sum(row["grid_frames"] for row in subset),
            "observed_frames": sum(row["observed_frames"] for row in subset),
            "windows": sum(row["windows"] for row in subset),
            "positive_windows": sum(row["positive_windows"] for row in subset),
            "negative_windows": sum(row["negative_windows"] for row in subset),
            "observed_fraction": (
                sum(row["observed_frames"] for row in subset)
                / sum(row["grid_frames"] for row in subset)
            ),
        }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
