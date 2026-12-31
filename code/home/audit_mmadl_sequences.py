from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_ROOT = ROOT / "02_Data" / "mmadl" / "sequences_backward"
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "data_audit_backward"
MANIFEST_PATH = EXPERIMENT_ROOT / "mmadl_sequence_manifest.csv"
SPLIT_PATH = EXPERIMENT_ROOT / "mmadl_split_assignments.csv"
REPORT_PATH = EXPERIMENT_ROOT / "mmadl_sequence_validation.json"

GRID_FPS = 20
WINDOW_FRAMES = 40
STRIDE_FRAMES = 4
EXPECTED_RECORDINGS = {"mm-ADL": 55, "mm-ADL-Home": 14}
REQUIRED_ARRAYS = {
    "timestamp",
    "features",
    "observed_mask",
    "label_id",
    "label_name",
    "fall_active",
    "post_fall_context",
    "event_id",
    "binary_label",
    "window_start",
    "window_end",
    "window_label",
}


def check(condition: bool, message: str, errors: list[str]) -> None:
    if not condition:
        errors.append(message)


def main() -> None:
    manifest = pd.read_csv(MANIFEST_PATH, encoding="utf-8-sig")
    splits = pd.read_csv(SPLIT_PATH, encoding="utf-8-sig")
    errors: list[str] = []
    rows = []

    for dataset, expected_count in EXPECTED_RECORDINGS.items():
        files = sorted((SEQUENCE_ROOT / dataset).glob("*.npz"))
        check(
            len(files) == expected_count,
            f"{dataset}: expected {expected_count} NPZ files, found {len(files)}",
            errors,
        )
        dataset_manifest = manifest.loc[manifest["dataset"] == dataset]
        check(
            len(dataset_manifest) == expected_count,
            f"{dataset}: expected {expected_count} manifest rows",
            errors,
        )

        for item in dataset_manifest.itertuples(index=False):
            path = SEQUENCE_ROOT / dataset / f"{item.recording_id}.npz"
            if not path.is_file():
                errors.append(f"{item.recording_id}: missing {path}")
                continue

            with np.load(path) as data:
                missing = REQUIRED_ARRAYS - set(data.files)
                if missing:
                    errors.append(
                        f"{item.recording_id}: missing arrays {sorted(missing)}"
                    )
                    continue

                timestamp = data["timestamp"]
                features = data["features"]
                observed = data["observed_mask"]
                binary = data["binary_label"]
                starts = data["window_start"]
                ends = data["window_end"]
                labels = data["window_label"]
                frame_count = len(timestamp)

                check(
                    features.shape == (frame_count, 14),
                    f"{item.recording_id}: feature shape {features.shape}",
                    errors,
                )
                for name in (
                    "observed_mask",
                    "label_id",
                    "label_name",
                    "fall_active",
                    "post_fall_context",
                    "event_id",
                    "binary_label",
                ):
                    check(
                        len(data[name]) == frame_count,
                        f"{item.recording_id}: {name} length mismatch",
                        errors,
                    )
                check(
                    np.isfinite(features).all(),
                    f"{item.recording_id}: non-finite features",
                    errors,
                )
                check(
                    np.isin(observed, [0, 1]).all(),
                    f"{item.recording_id}: invalid observed_mask values",
                    errors,
                )
                check(
                    np.isin(binary, [-1, 0, 1]).all(),
                    f"{item.recording_id}: invalid binary_label values",
                    errors,
                )
                check(
                    len(timestamp) < 2
                    or np.allclose(np.diff(timestamp), 1.0 / GRID_FPS, atol=1e-6),
                    f"{item.recording_id}: timestamp grid is not 20 FPS",
                    errors,
                )
                check(
                    len(starts) == len(ends) == len(labels),
                    f"{item.recording_id}: window array length mismatch",
                    errors,
                )
                check(
                    len(starts) > 0,
                    f"{item.recording_id}: no windows",
                    errors,
                )
                if len(starts):
                    check(
                        starts.min() >= 0 and ends.max() < frame_count,
                        f"{item.recording_id}: window outside sequence",
                        errors,
                    )
                    check(
                        np.all(ends - starts + 1 == WINDOW_FRAMES),
                        f"{item.recording_id}: invalid window length",
                        errors,
                    )
                    check(
                        np.all((ends - (WINDOW_FRAMES - 1)) % STRIDE_FRAMES == 0),
                        f"{item.recording_id}: invalid window stride",
                        errors,
                    )
                    check(
                        np.all(labels == binary[ends]),
                        f"{item.recording_id}: window label mismatch",
                        errors,
                    )
                    check(
                        np.all(np.diff(starts) > 0),
                        f"{item.recording_id}: window starts not increasing",
                        errors,
                    )

                positives = int((labels == 1).sum())
                negatives = int((labels == 0).sum())
                rows.append(
                    {
                        "dataset": dataset,
                        "recording_id": item.recording_id,
                        "subject_id": item.subject_id,
                        "room_id": getattr(item, "room_id", ""),
                        "grid_frames": int(frame_count),
                        "observed_fraction": float(observed.mean()),
                        "windows": int(len(labels)),
                        "positive_windows": positives,
                        "negative_windows": negatives,
                    }
                )

        expected_ids = set(dataset_manifest["recording_id"])
        split_ids = set(splits.loc[splits["dataset"] == dataset, "recording_id"])
        check(
            split_ids == expected_ids,
            f"{dataset}: split IDs and recording IDs differ",
            errors,
        )

    summary = {}
    frame = pd.DataFrame(rows)
    if not frame.empty:
        for dataset, group in frame.groupby("dataset"):
            positives = int(group["positive_windows"].sum())
            negatives = int(group["negative_windows"].sum())
            check(
                positives > 0 and negatives > 0,
                f"{dataset}: positive or negative windows missing",
                errors,
            )
            summary[dataset] = {
                "recordings": int(len(group)),
                "grid_frames": int(group["grid_frames"].sum()),
                "observed_fraction": float(
                    group["observed_fraction"].mean()
                ),
                "windows": int(group["windows"].sum()),
                "positive_windows": positives,
                "negative_windows": negatives,
                "subjects": int(group["subject_id"].nunique()),
            }

    report = {
        "passed": not errors,
        "errors": errors,
        "settings": {
            "grid_fps": GRID_FPS,
            "window_frames": WINDOW_FRAMES,
            "stride_frames": STRIDE_FRAMES,
            "window_seconds": WINDOW_FRAMES / GRID_FPS,
            "stride_seconds": STRIDE_FRAMES / GRID_FPS,
        },
        "summary": summary,
        "recordings": rows,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"passed": report["passed"], "errors": errors,
                      "summary": summary}, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
