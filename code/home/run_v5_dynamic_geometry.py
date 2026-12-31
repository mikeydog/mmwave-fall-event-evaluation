from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


ROOT = Path(__file__).resolve().parents[2]
GEOMETRY_ROOT = (
    ROOT
    / "02_Data"
    / "mmadl"
    / "geometry_sequences_backward"
)
AUDIT_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_fall_v2"
    / "data_audit_backward"
)
EVENT_SUMMARY = AUDIT_ROOT / "mmadl_event_summary.csv"
MANIFEST = AUDIT_ROOT / "mmadl_sequence_manifest.csv"
BENCHMARK_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_protocol_benchmark_1s_backward"
)
OUTPUT_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v5_dynamic_geometry_1s_backward"
)
GRID_FPS = 20.0
POST_SECONDS = 2.0
STILL_VELOCITY_THRESHOLD = 0.10
STILL_FRAMES = 10
STILL_MIN_OBSERVED = 5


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


def segment_runs(labels: np.ndarray) -> list[tuple[int, int, str]]:
    runs = []
    start = 0
    for index in range(1, len(labels) + 1):
        if index == len(labels) or labels[index] != labels[start]:
            runs.append((start, index - 1, str(labels[start])))
            start = index
    return runs


def window_values(
    timestamps: np.ndarray,
    features: np.ndarray,
    observed: np.ndarray,
    start: float,
    end: float,
) -> dict[str, float]:
    total_frames = int(
        np.count_nonzero(
            (timestamps >= start) & (timestamps <= end)
        )
    )
    mask = (
        (timestamps >= start)
        & (timestamps <= end)
        & observed
    )
    if not mask.any():
        return {
            "duration_s": end - start,
            "observed_fraction": 0.0,
            "point_count_median": np.nan,
            "z_min_frame": np.nan,
            "z_max_frame": np.nan,
            "height_drop_s": np.nan,
            "height_change_s": np.nan,
            "height_slope_mps": np.nan,
            "z_median": np.nan,
            "peak_downward_speed": np.nan,
            "peak_upward_speed": np.nan,
            "peak_abs_speed": np.nan,
            "velocity_abs_median": np.nan,
        }
    values = features[mask]
    point_count = values[:, 0]
    z = values[:, FEATURE_NAMES.index("z_mean")]
    observed_times = timestamps[mask]
    height_change = (
        float(z[0] - z[-1]) if len(z) >= 2 else np.nan
    )
    height_slope = (
        float(-np.polyfit(observed_times, z, 1)[0])
        if len(z) >= 2
        else np.nan
    )
    upward = values[:, FEATURE_NAMES.index("positive_velocity_mean")]
    downward = values[:, FEATURE_NAMES.index("negative_velocity_mean_abs")]
    abs_velocity = values[:, FEATURE_NAMES.index("velocity_abs_mean")]
    return {
        "duration_s": end - start,
        "observed_fraction": float(mask.sum() / max(total_frames, 1)),
        "point_count_median": float(np.median(point_count)),
        "z_min_frame": float(np.min(z)),
        "z_max_frame": float(np.max(z)),
        "height_drop_s": float(np.max(z) - np.min(z)),
        "height_change_s": height_change,
        "height_slope_mps": height_slope,
        "z_median": float(np.median(z)),
        "peak_downward_speed": float(np.max(downward)),
        "peak_upward_speed": float(np.max(upward)),
        "peak_abs_speed": float(np.max(abs_velocity)),
        "velocity_abs_median": float(np.median(abs_velocity)),
    }


def post_values(
    timestamps: np.ndarray,
    features: np.ndarray,
    observed: np.ndarray,
    start: float,
    end: float,
) -> dict[str, float]:
    post_start = end
    post_end = end + POST_SECONDS
    total_frames = int(
        np.count_nonzero(
            (timestamps >= post_start) & (timestamps <= post_end)
        )
    )
    mask = (
        (timestamps >= post_start)
        & (timestamps <= post_end)
        & observed
    )
    if not mask.any():
        return {
            "post_observed_fraction": 0.0,
            "post_point_count_median": np.nan,
            "post_z_std_median": np.nan,
            "post_z_range": np.nan,
            "post_velocity_abs_median": np.nan,
            "post_still_fraction": np.nan,
            "time_to_still_s": np.nan,
            "still_within_2s": False,
        }
    values = features[mask]
    point_count = values[:, 0]
    z = values[:, FEATURE_NAMES.index("z_mean")]
    z_std = values[:, FEATURE_NAMES.index("z_std")]
    velocity = values[:, FEATURE_NAMES.index("velocity_abs_mean")]
    still_fraction = float(
        np.mean(velocity <= STILL_VELOCITY_THRESHOLD)
    )
    observed_indices = np.flatnonzero(
        (timestamps >= post_start)
        & (timestamps <= post_end)
        & observed
    )
    time_to_still = np.nan
    still_within = False
    for offset in range(max(len(observed_indices) - STILL_FRAMES + 1, 0)):
        window = observed_indices[offset : offset + STILL_FRAMES]
        if window[-1] - window[0] < STILL_FRAMES - 1:
            continue
        window_velocity = features[
            window, FEATURE_NAMES.index("velocity_abs_mean")
        ]
        if (
            len(window) >= STILL_MIN_OBSERVED
            and np.all(window_velocity <= STILL_VELOCITY_THRESHOLD)
        ):
            time_to_still = float(
                timestamps[window[0]] - end
            )
            still_within = True
            break
    return {
        "post_observed_fraction": float(mask.sum() / max(total_frames, 1)),
        "post_point_count_median": float(np.median(point_count)),
        "post_z_std_median": float(np.median(z_std)),
        "post_z_range": float(np.max(z) - np.min(z)),
        "post_velocity_abs_median": float(np.median(velocity)),
        "post_still_fraction": still_fraction,
        "time_to_still_s": time_to_still,
        "still_within_2s": still_within,
    }


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    false_alarms = pd.read_csv(
        BENCHMARK_ROOT / "false_alarms.csv",
        encoding="utf-8-sig",
    )
    false_alarms = false_alarms.loc[
        (false_alarms["model"] == "hgb")
        & np.isclose(false_alarms["donor_budget"], 2.0)
    ]
    rows: list[dict[str, object]] = []

    for item in manifest.itertuples(index=False):
        dataset = str(item.dataset)
        recording_id = str(item.recording_id)
        path = GEOMETRY_ROOT / dataset / f"{recording_id}.npz"
        with np.load(path) as data:
            timestamps = data["timestamp"].astype(np.float64)
            features = data["features"].astype(np.float32)
            observed = data["observed_mask"].astype(np.bool_)
            labels = data["label_name"].astype(str)
        runs = segment_runs(labels)
        recording_events = events.loc[
            (events["dataset"] == dataset)
            & (events["recording_id"] == recording_id)
        ]
        for event in recording_events.itertuples(index=False):
            start = float(event.start_time_s)
            end = float(event.end_time_s)
            record = {
                "dataset": dataset,
                "recording_id": recording_id,
                "kind": "fall",
                "dominant_activity": "Falling",
                "start_time_s": start,
                "end_time_s": end,
            }
            record.update(
                window_values(
                    timestamps,
                    features,
                    observed,
                    start,
                    end,
                )
            )
            record.update(
                post_values(
                    timestamps,
                    features,
                    observed,
                    start,
                    end,
                )
            )
            rows.append(record)

        for run_start, run_end, label in runs:
            if label not in {
                "Transition-Sit-to-LayBed",
                "LayBed-Stationary",
                "LayFloor-Stationary",
            }:
                continue
            start = float(timestamps[run_start])
            end = float(timestamps[run_end])
            record = {
                "dataset": dataset,
                "recording_id": recording_id,
                "kind": {
                    "Transition-Sit-to-LayBed": "lie_down",
                    "LayBed-Stationary": "bed_rest",
                    "LayFloor-Stationary": "floor_rest",
                }[label],
                "dominant_activity": label,
                "start_time_s": start,
                "end_time_s": end,
            }
            record.update(
                window_values(
                    timestamps,
                    features,
                    observed,
                    start,
                    end,
                )
            )
            record.update(
                post_values(
                    timestamps,
                    features,
                    observed,
                    start,
                    end,
                )
            )
            rows.append(record)

    for alarm in false_alarms.itertuples(index=False):
        recording_id = str(alarm.recording_id)
        dataset = "mm-ADL-Home"
        path = GEOMETRY_ROOT / dataset / f"{recording_id}.npz"
        with np.load(path) as data:
            timestamps = data["timestamp"].astype(np.float64)
            features = data["features"].astype(np.float32)
            observed = data["observed_mask"].astype(np.bool_)
        start = float(alarm.alarm_start_time)
        end = float(alarm.alarm_end_time)
        record = {
            "dataset": dataset,
            "recording_id": recording_id,
            "kind": "false_alarm",
            "dominant_activity": str(alarm.dominant_activity),
            "start_time_s": start,
            "end_time_s": end,
            "test_subject": str(alarm.test_subject),
        }
        record.update(
            window_values(
                timestamps,
                features,
                observed,
                start,
                end,
            )
        )
        record.update(
            post_values(
                timestamps,
                features,
                observed,
                start,
                end,
            )
        )
        rows.append(record)

    frame = pd.DataFrame(rows)
    frame.to_csv(
        OUTPUT_ROOT / "event_features.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary_rows = []
    numeric_columns = [
        "duration_s",
        "observed_fraction",
        "point_count_median",
        "height_drop_s",
        "height_change_s",
        "height_slope_mps",
        "peak_downward_speed",
        "peak_upward_speed",
        "peak_abs_speed",
        "velocity_abs_median",
        "post_observed_fraction",
        "post_point_count_median",
        "post_z_std_median",
        "post_z_range",
        "post_velocity_abs_median",
        "post_still_fraction",
        "time_to_still_s",
        "still_within_2s",
    ]
    for (dataset, kind), group in frame.groupby(
        ["dataset", "kind"], sort=False
    ):
        row = {
            "dataset": dataset,
            "kind": kind,
            "n": int(len(group)),
        }
        for column in numeric_columns:
            values = pd.to_numeric(
                group[column], errors="coerce"
            ).astype(float).dropna()
            row[f"{column}_median"] = float(values.median())
            row[f"{column}_q25"] = float(values.quantile(0.25))
            row[f"{column}_q75"] = float(values.quantile(0.75))
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        OUTPUT_ROOT / "summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    auc_rows = []
    features = [
        "duration_s",
        "observed_fraction",
        "point_count_median",
        "height_drop_s",
        "height_change_s",
        "height_slope_mps",
        "peak_downward_speed",
        "peak_upward_speed",
        "peak_abs_speed",
        "velocity_abs_median",
        "post_observed_fraction",
        "post_point_count_median",
        "post_z_std_median",
        "post_z_range",
        "post_velocity_abs_median",
        "post_still_fraction",
        "time_to_still_s",
    ]
    for dataset in ["mm-ADL", "mm-ADL-Home", "combined"]:
        subset = frame
        if dataset != "combined":
            subset = frame.loc[frame["dataset"] == dataset]
        subset = subset.loc[
            subset["kind"].isin(["fall", "lie_down"])
        ]
        for feature in features:
            values = pd.to_numeric(
                subset[feature], errors="coerce"
            )
            mask = values.notna()
            if mask.sum() == 0:
                continue
            labels = (
                subset.loc[mask, "kind"] == "fall"
            ).astype(int)
            auc = float(
                roc_auc_score(labels, values[mask])
            )
            auc_rows.append(
                {
                    "dataset": dataset,
                    "feature": feature,
                    "auc_fall_vs_lie_down": auc,
                }
            )
    pd.DataFrame(auc_rows).to_csv(
        OUTPUT_ROOT / "auc_fall_vs_lie_down.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(
        frame.groupby(["dataset", "kind"]).size().to_string()
    )
    print(
        summary.loc[
            summary["kind"].isin(
                ["fall", "lie_down", "false_alarm"]
            ),
            [
                "dataset",
                "kind",
                "n",
                "duration_s_median",
                "height_drop_s_median",
                "peak_downward_speed_median",
                "observed_fraction_median",
                "point_count_median_median",
                "post_velocity_abs_median_median",
                "time_to_still_s_median",
            ],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
