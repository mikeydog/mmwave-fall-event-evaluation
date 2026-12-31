from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_mmadl_hgb_geometry_nested as nested
from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    SPLIT_ASSIGNMENTS,
)
from run_mmadl_rf_baseline import summarize_windows
from run_mmadl_rf_geometry_delayed import (
    MANIFEST,
    SEQUENCE_ROOT,
    STRIDE_FRAMES,
    load_delayed_dataset,
)
from run_v3_classifier_benchmark_1s import (
    EXPECTED_FEATURES,
    POST_EVENT_SECONDS,
    SHOTS_PER_DONOR,
    decode_test_predictions,
    fit_predict_many,
)


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v5_missing_position_1s_backward"
)
BENCHMARK_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_protocol_benchmark_1s_backward"
)
WINDOW_FRAMES = 40
GRID_FPS = 20
BLOCK_INTERVAL_SECONDS = 10.0
OBSERVED_FRAMES_REMOVED = 20  # 1 s at 20 FPS, matched in observed-frame count
POSITION_OFFSETS_SECONDS = (-1.0, 0.0, 1.0, 2.0)
PHASE_OFFSETS_SECONDS = (0.0, 0.1, 0.2)


SCENARIOS: dict[str, tuple[str, object]] = {
    "clean": ("clean", 0.0),
}
for position in POSITION_OFFSETS_SECONDS:
    for phase in PHASE_OFFSETS_SECONDS:
        SCENARIOS[f"pos_{position:+.1f}s_phase_{phase:.1f}s"] = (
            "position",
            (position, phase),
        )


def extra_observed(recording_id: str, n: int, scenario: str) -> np.ndarray:
    kind, value = SCENARIOS[scenario]
    keep = np.ones(n, dtype=np.bool_)
    if kind == "clean":
        return keep
    if kind == "contiguous":
        block = int(round(value * GRID_FPS))
        interval = int(round(BLOCK_INTERVAL_SECONDS * GRID_FPS))
        offset = zlib.crc32(recording_id.encode("utf-8")) % interval
        for start in range(offset, n, interval):
            keep[start : min(start + block, n)] = False
        return keep
    if kind == "random":
        seed = zlib.crc32(
            f"{scenario}:{recording_id}".encode("utf-8")
        )
        rng = np.random.default_rng(seed)
        return rng.random(n) >= value
    if kind == "event":
        raise ValueError("event scenario must be applied with event times")
    raise ValueError(f"Unknown scenario kind: {kind}")


def load_drop_dataset(
    dataset: str,
    events: pd.DataFrame,
    scenario: str,
) -> dict[str, object]:
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == dataset]
    features = []
    targets = []
    recording_ids = []
    window_end_times = []
    for item in manifest.itertuples(index=False):
        with np.load(
            SEQUENCE_ROOT / dataset / f"{item.recording_id}.npz"
        ) as data:
            frame_features = data["features"].astype(np.float32)
            observed = data["observed_mask"].astype(np.bool_)
            base_binary = data["binary_label"].astype(np.int8)
            timestamps = data["timestamp"].astype(np.float64)
            frame_valid = data["frame_valid"].astype(np.bool_)
            starts = np.arange(
                0,
                len(timestamps) - WINDOW_FRAMES + 1,
                STRIDE_FRAMES,
                dtype=np.int64,
            )
            ends = starts + WINDOW_FRAMES - 1
            extended_positive = np.zeros(len(timestamps), dtype=np.bool_)
            recording_events = events.loc[
                events["recording_id"] == item.recording_id
            ]
            for event in recording_events.itertuples(index=False):
                extended_positive |= (
                    (timestamps >= event.start_time_s)
                    & (
                        timestamps
                        < event.end_time_s + POST_EVENT_SECONDS
                    )
                )
            if SCENARIOS[scenario][0] == "event":
                block = int(round(SCENARIOS[scenario][1] * GRID_FPS))
                for event in recording_events.itertuples(index=False):
                    mask = (
                        (timestamps >= event.start_time_s)
                        & (timestamps < event.start_time_s + block / GRID_FPS)
                    )
                    observed[mask] = False
            elif SCENARIOS[scenario][0] == "position":
                position, phase = SCENARIOS[scenario][1]
                for event in recording_events.itertuples(index=False):
                    target_time = (
                        event.start_time_s + position + phase
                    )
                    candidates = np.flatnonzero(
                        observed & (timestamps >= target_time)
                    )
                    observed[candidates[:OBSERVED_FRAMES_REMOVED]] = False
            else:
                observed &= extra_observed(
                    item.recording_id,
                    len(timestamps),
                    scenario,
                )
            extended_binary = np.full(len(timestamps), -1, dtype=np.int8)
            extended_binary[base_binary == 0] = 0
            extended_binary[extended_positive] = 1
            labels = extended_binary[ends]
            invalid_prefix = np.concatenate(
                ([0], np.cumsum(~frame_valid, dtype=np.int64))
            )
            window_invalid = invalid_prefix[ends + 1] - invalid_prefix[starts]
            keep = (labels >= 0) & (window_invalid == 0)
            window_features = summarize_windows(
                frame_features,
                observed,
                starts[keep],
                ends[keep],
            )
            features.append(window_features)
            targets.append(labels[keep])
            recording_ids.extend([item.recording_id] * int(keep.sum()))
            window_end_times.append(timestamps[ends[keep]])
    return {
        "manifest": manifest,
        "features": np.concatenate(features),
        "target": np.concatenate(targets),
        "recording_id": np.asarray(recording_ids, dtype=object),
        "window_end_time": np.concatenate(window_end_times),
    }


def aggregate_metrics(rows: pd.DataFrame) -> dict[str, object]:
    detected = int(rows["detected_events"].sum())
    events = int(rows["events"].sum())
    false_alarms = int(rows["false_alarm_episodes"].sum())
    hours = float(rows["test_hours"].sum())
    return {
        "events": events,
        "detected_events": detected,
        "event_recall": detected / events,
        "false_alarm_episodes": false_alarms,
        "test_hours": hours,
        "false_alarms_per_hour": false_alarms / hours,
    }


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    event_frame = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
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
    if int(np.asarray(source["features"]).shape[1]) != EXPECTED_FEATURES:
        raise ValueError("Source feature dimension mismatch")
    if int(np.asarray(target["features"]).shape[1]) != EXPECTED_FEATURES:
        raise ValueError("Target feature dimension mismatch")

    scenario_targets: dict[str, dict[str, object]] = {"clean": target}
    for scenario in SCENARIOS:
        if scenario == "clean":
            continue
        scenario_targets[scenario] = load_drop_dataset(
            "mm-ADL-Home",
            event_frame,
            scenario,
        )
        if (
            len(scenario_targets[scenario]["features"])
            != len(target["features"])
        ):
            raise ValueError(f"Window count changed in {scenario}")
    if not np.allclose(
        np.asarray(scenario_targets["clean"]["window_end_time"]),
        np.asarray(target["window_end_time"]),
    ):
        raise ValueError("Target window order mismatch")

    home_events = event_frame.loc[
        event_frame["dataset"] == "mm-ADL-Home"
    ]
    duration_lookup = (
        target["manifest"].set_index("recording_id")["grid_frames"] / 20.0
    ).to_dict()
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]
    recipes = pd.read_csv(
        BENCHMARK_ROOT / "recipes.csv",
        encoding="utf-8-sig",
    )
    recipes = recipes.loc[
        (recipes["model"] == "hgb")
        & np.isclose(recipes["budget"], 2.0)
    ]
    subjects = sorted(target["manifest"]["subject_id"].unique())
    target_recording = np.asarray(target["recording_id"])
    target_features = np.asarray(target["features"])
    target_labels = np.asarray(target["target"])
    target_window_end = np.asarray(target["window_end_time"])

    fold_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    false_alarm_rows: list[dict[str, object]] = []

    for subject in subjects:
        donors = [value for value in subjects if value != subject]
        calibration_ids: list[str] = []
        for donor in donors:
            donor_ids = (
                target["manifest"]
                .loc[target["manifest"]["subject_id"] == donor, "recording_id"]
                .tolist()
            )
            calibration_ids.append(
                next(
                    recording
                    for recording in donor_ids
                    if len(
                        home_events.loc[
                            home_events["recording_id"] == recording
                        ]
                    )
                    >= SHOTS_PER_DONOR
                )
            )
        calibration_mask = np.isin(target_recording, calibration_ids)
        test_ids = list(
            splits.loc[
                (splits["heldout_group"] == subject)
                & (splits["assigned_split"] == "test"),
                "recording_id",
            ]
        )
        test_mask = np.isin(target_recording, test_ids)
        test_events = home_events.loc[
            home_events["recording_id"].isin(test_ids)
        ]
        test_hours = sum(
            duration_lookup[recording] for recording in test_ids
        ) / 3600.0
        rule = recipes.loc[
            recipes["test_subject"] == subject
        ].iloc[0]
        calibration_weight = float(rule["calibration_weight"])

        train_features = np.concatenate(
            [
                np.asarray(source["features"]),
                target_features[calibration_mask],
            ]
        )
        train_target = np.concatenate(
            [
                np.asarray(source["target"]),
                target_labels[calibration_mask],
            ]
        )
        sample_weight = np.ones(len(train_target), dtype=np.float32)
        sample_weight[-int(calibration_mask.sum()) :] = calibration_weight
        scenario_names = list(SCENARIOS)
        test_sets = tuple(
            np.asarray(scenario_targets[name]["features"])[test_mask]
            for name in scenario_names
        )
        scores, spec = fit_predict_many(
            "hgb",
            train_features,
            train_target,
            sample_weight,
            test_sets,
            seed=42,
        )
        for scenario, score in zip(scenario_names, scores):
            predictions = pd.DataFrame(
                {
                    "recording_id": target_recording[test_mask],
                    "window_end_time": target_window_end[test_mask],
                    "score": score,
                }
            )
            metrics, rows, false_alarms = decode_test_predictions(
                predictions,
                test_events,
                test_hours,
                rule,
                "hgb",
                subject,
                2.0,
                calibration_weight,
            )
            fold_rows.append(
                {
                    "scenario": scenario,
                    "test_subject": subject,
                    **metrics,
                }
            )
            for row in rows:
                row["scenario"] = scenario
            for row in false_alarms:
                row["scenario"] = scenario
            event_rows.extend(rows)
            false_alarm_rows.extend(false_alarms)

    folds = pd.DataFrame(fold_rows)
    events = pd.DataFrame(event_rows)
    false_alarms = pd.DataFrame(false_alarm_rows)
    summary_rows = []
    for scenario, group in folds.groupby("scenario", sort=False):
        summary = aggregate_metrics(group)
        scenario_events = events.loc[events["scenario"] == scenario]
        summary["scenario"] = scenario
        summary["nominal_kind"] = SCENARIOS[scenario][0]
        summary["nominal_value"] = SCENARIOS[scenario][1]
        if SCENARIOS[scenario][0] == "position":
            summary["position_offset_s"] = SCENARIOS[scenario][1][0]
            summary["phase_offset_s"] = SCENARIOS[scenario][1][1]
        summary["median_subject_delay_s"] = float(
            group["median_detection_delay_s"].median()
        )
        summary["median_subject_decision_delay_s"] = float(
            group["median_decision_delay_s"].median()
        )
        summary["median_pooled_event_delay_s"] = float(
            scenario_events["detection_delay_s"].median()
        )
        summary["median_pooled_event_decision_delay_s"] = float(
            scenario_events["decision_delay_s"].median()
        )
        summary_rows.append(summary)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        OUTPUT_ROOT / "summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    position_rows = summary.loc[
        summary["nominal_kind"] == "position"
    ]
    if len(position_rows):
        position_summary = position_rows.groupby(
            ["position_offset_s"], as_index=False
        ).agg(
            recall_mean=("event_recall", "mean"),
            recall_sd=("event_recall", "std"),
            recall_min=("event_recall", "min"),
            recall_max=("event_recall", "max"),
            false_alarm_mean=("false_alarm_episodes", "mean"),
            false_alarm_min=("false_alarm_episodes", "min"),
            false_alarm_max=("false_alarm_episodes", "max"),
            tests=("event_recall", "count"),
        )
        position_summary.to_csv(
            OUTPUT_ROOT / "position_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )
    folds.to_csv(
        OUTPUT_ROOT / "folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    events.to_csv(
        OUTPUT_ROOT / "events.csv",
        index=False,
        encoding="utf-8-sig",
    )
    false_alarms.to_csv(
        OUTPUT_ROOT / "false_alarms.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metadata = {
        "protocol": "frozen nested main-protocol HGB rules on backward 1 s labels",
        "hgb_spec": spec,
        "block_interval_seconds": BLOCK_INTERVAL_SECONDS,
        "observed_frames_removed": OBSERVED_FRAMES_REMOVED,
        "position_offsets_seconds": list(POSITION_OFFSETS_SECONDS),
        "phase_offsets_seconds": list(PHASE_OFFSETS_SECONDS),
        "scenarios": {
            name: {"kind": kind, "value": value}
            for name, (kind, value) in SCENARIOS.items()
        },
        "recipe_source": str(BENCHMARK_ROOT / "recipes.csv"),
    }
    (OUTPUT_ROOT / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    clean = summary.loc[summary["scenario"] == "clean"].iloc[0]
    print(
        "clean: "
        f"{int(clean['detected_events'])}/{int(clean['events'])} events, "
        f"{int(clean['false_alarm_episodes'])} false alarms, "
        f"{float(clean['false_alarms_per_hour']):.3f}/h"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
