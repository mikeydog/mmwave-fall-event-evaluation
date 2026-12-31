from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_mmadl_audit import HOME_ROOT, CONTROLLED_ROOT


ROOT = Path(__file__).resolve().parents[2]
BASE_SEQUENCE_ROOT = ROOT / "02_Data" / "mmadl" / "sequences_backward"
OUTPUT_ROOT = ROOT / "02_Data" / "mmadl" / "geometry_sequences_backward"
REPORT_PATH = ROOT / "04_Experiments" / "mmadl_geom_v1" / "sequence_manifest_backward.json"
GRID_FPS = 20
TOLERANCE = 0.11


def read_manifest(path):
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def aggregate_geometry(path, valid_target_ids):
    data = pd.read_csv(
        path,
        usecols=[
            "timestamp",
            "target_id",
            "X",
            "Y",
            "Z",
            "velocity",
            "snr",
        ],
    )
    for column in ("timestamp", "target_id", "X", "Y", "Z", "velocity", "snr"):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna()
    data = data.loc[data["target_id"].isin(valid_target_ids)].copy()
    data["range"] = np.sqrt(
        data["X"] ** 2 + data["Y"] ** 2 + data["Z"] ** 2
    )
    data["positive_point"] = (data["velocity"] > 0).astype(np.int8)
    data["negative_point"] = (data["velocity"] < 0).astype(np.int8)
    data["positive_velocity"] = data["velocity"].clip(lower=0)
    data["negative_velocity_abs"] = (-data["velocity"]).clip(lower=0)

    base = data.groupby("timestamp").agg(
        point_count=("velocity", "size"),
        positive_count=("positive_point", "sum"),
        negative_count=("negative_point", "sum"),
        positive_velocity_mean=("positive_velocity", "mean"),
        negative_velocity_mean_abs=("negative_velocity_abs", "mean"),
        velocity_mean=("velocity", "mean"),
        velocity_std=("velocity", "std"),
        velocity_min=("velocity", "min"),
        velocity_max=("velocity", "max"),
        velocity_abs_mean=("velocity", lambda values: values.abs().mean()),
        range_mean=("range", "mean"),
        range_std=("range", "std"),
        x_mean=("X", "mean"),
        x_std=("X", "std"),
        y_mean=("Y", "mean"),
        y_std=("Y", "std"),
        z_mean=("Z", "mean"),
        z_std=("Z", "std"),
        z_min=("Z", "min"),
        z_max=("Z", "max"),
        snr_mean=("snr", "mean"),
        snr_std=("snr", "std"),
    )
    velocity_quantiles = (
        data.groupby("timestamp")["velocity"]
        .quantile([0.1, 0.5, 0.9])
        .unstack()
        .rename(
            columns={
                0.1: "velocity_q10",
                0.5: "velocity_q50",
                0.9: "velocity_q90",
            }
        )
    )
    height_quantiles = (
        data.groupby("timestamp")["Z"]
        .quantile([0.1, 0.25, 0.5, 0.75, 0.9])
        .unstack()
        .rename(
            columns={
                0.1: "z_q10",
                0.25: "z_q25",
                0.5: "z_q50",
                0.75: "z_q75",
                0.9: "z_q90",
            }
        )
    )
    aggregated = base.join(velocity_quantiles).join(height_quantiles).reset_index()
    aggregated["positive_point_ratio"] = (
        aggregated["positive_count"] / aggregated["point_count"]
    )
    aggregated["negative_point_ratio"] = (
        aggregated["negative_count"] / aggregated["point_count"]
    )
    feature_names = [
        "point_count",
        "positive_point_ratio",
        "negative_point_ratio",
        "positive_velocity_mean",
        "negative_velocity_mean_abs",
        "velocity_mean",
        "velocity_std",
        "velocity_min",
        "velocity_max",
        "velocity_q10",
        "velocity_q50",
        "velocity_q90",
        "velocity_abs_mean",
        "range_mean",
        "range_std",
        "x_mean",
        "x_std",
        "y_mean",
        "y_std",
        "z_mean",
        "z_std",
        "z_min",
        "z_max",
        "z_q10",
        "z_q25",
        "z_q50",
        "z_q75",
        "z_q90",
        "snr_mean",
        "snr_std",
    ]
    return aggregated[["timestamp", *feature_names]], feature_names


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    reports = []
    for dataset, root, valid_ids in (
        ("mm-ADL", CONTROLLED_ROOT, set(range(253))),
        ("mm-ADL-Home", HOME_ROOT, set(range(250))),
    ):
        manifest = read_manifest(root / "metadata" / "recording_manifest.csv")
        output_dir = OUTPUT_ROOT / dataset
        output_dir.mkdir(parents=True, exist_ok=True)
        for index, item in enumerate(manifest, start=1):
            recording_id = item["recording_id"]
            recording_dir = root / item.get("release_path", item.get("relative_path"))
            radar_name = (
                "radar_data.csv"
                if dataset == "mm-ADL"
                else "point_cloud.csv"
            )
            aggregated, feature_names = aggregate_geometry(
                recording_dir / radar_name,
                valid_ids,
            )
            with np.load(
                BASE_SEQUENCE_ROOT / dataset / f"{recording_id}.npz"
            ) as base:
                timestamps = base["timestamp"].astype(np.float64)
                arrays = {key: base[key] for key in base.files}
            radar_start = float(aggregated["timestamp"].min()) - TOLERANCE
            radar_end = float(aggregated["timestamp"].max()) + TOLERANCE
            aggregated = aggregated.loc[
                aggregated["timestamp"].between(radar_start, radar_end)
            ]
            merged = pd.merge_asof(
                pd.DataFrame({"timestamp": timestamps}),
                aggregated.sort_values("timestamp"),
                on="timestamp",
                direction="backward",
                tolerance=TOLERANCE,
            )
            observed = merged["point_count"].notna().to_numpy(dtype=np.uint8)
            geometry = (
                merged[feature_names]
                .fillna(0.0)
                .to_numpy(dtype=np.float32)
            )
            arrays["features"] = geometry
            arrays["observed_mask"] = observed
            np.savez_compressed(
                output_dir / f"{recording_id}.npz",
                **arrays,
            )
            reports.append(
                {
                    "dataset": dataset,
                    "recording_id": recording_id,
                    "frames": int(len(geometry)),
                    "observed_frames": int(observed.sum()),
                    "features": len(feature_names),
                }
            )
            print(
                f"{dataset} [{index}/{len(manifest)}] {recording_id}",
                flush=True,
            )
    report = {
        "feature_names": feature_names,
        "feature_count": len(feature_names),
        "grid_fps": GRID_FPS,
        "tolerance_seconds": TOLERANCE,
        "recordings": reports,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps({"feature_count": len(feature_names),
                      "recordings": len(reports)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
