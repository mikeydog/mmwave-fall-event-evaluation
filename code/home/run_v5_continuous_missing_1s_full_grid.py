"""Continuous-missing stress test under the full candidate-window grid."""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    SPLIT_ASSIGNMENTS,
)
from run_mmadl_rf_baseline import summarize_windows
from run_mmadl_rf_geometry_delayed import (
    MANIFEST,
    POST_EVENT_SECONDS,
    SEQUENCE_ROOT,
    STRIDE_FRAMES,
    load_delayed_dataset,
)
from run_v3_classifier_benchmark_1s import (
    EXPECTED_FEATURES,
    SHOTS_PER_DONOR,
    decode_test_predictions,
    fit_predict_many,
)
from run_v3_full_grid_audit_1s import load_all_windows


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v5_continuous_missing_1s_full_grid_backward"
)
BENCHMARK_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_full_grid_benchmark_1s_backward_extended"
)
WINDOW_FRAMES = 40
GRID_FPS = 20.0
BLOCK_INTERVAL_SECONDS = 10.0

SCENARIOS: dict[str, tuple[str, float]] = {
    "clean": ("clean", 0.0),
    "contiguous_0.25s": ("contiguous", 0.25),
    "contiguous_0.5s": ("contiguous", 0.5),
    "contiguous_1.0s": ("contiguous", 1.0),
    "contiguous_2.0s": ("contiguous", 2.0),
    "random_2.5pct": ("random", 0.025),
    "random_5pct": ("random", 0.05),
    "random_10pct": ("random", 0.10),
    "random_20pct": ("random", 0.20),
    "event_0.5s": ("event", 0.5),
    "event_1.0s": ("event", 1.0),
    "event_2.0s": ("event", 2.0),
}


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
        seed = zlib.crc32(f"{scenario}:{recording_id}".encode("utf-8"))
        rng = np.random.default_rng(seed)
        return rng.random(n) >= value
    raise ValueError(f"Unknown scenario kind: {kind}")


def load_drop_all_windows(events: pd.DataFrame, scenario: str) -> dict[str, object]:
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == "mm-ADL-Home"]
    features = []
    labels = []
    recording_ids = []
    ends_all = []
    for item in manifest.itertuples(index=False):
        with np.load(
            SEQUENCE_ROOT / "mm-ADL-Home" / f"{item.recording_id}.npz"
        ) as data:
            frame_features = data["features"].astype(np.float32)
            observed = data["observed_mask"].astype(np.bool_)
            base_binary = data["binary_label"].astype(np.int8)
            timestamps = data["timestamp"].astype(np.float64)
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
            elif SCENARIOS[scenario][0] != "clean":
                observed &= extra_observed(
                    item.recording_id,
                    len(timestamps),
                    scenario,
                )
            extended_binary = np.full(len(timestamps), -1, dtype=np.int8)
            extended_binary[base_binary == 0] = 0
            extended_binary[extended_positive] = 1
            labels.append(extended_binary[ends])
            features.append(
                summarize_windows(
                    frame_features,
                    observed,
                    starts,
                    ends,
                )
            )
            recording_ids.extend([item.recording_id] * len(starts))
            ends_all.append(timestamps[ends])
    return {
        "manifest": manifest,
        "features": np.concatenate(features),
        "target": np.concatenate(labels),
        "recording_id": np.asarray(recording_ids, dtype=object),
        "window_end_time": np.concatenate(ends_all),
    }


def aggregate(rows: pd.DataFrame) -> dict[str, object]:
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
    target_ret = load_delayed_dataset(
        "mm-ADL-Home",
        event_frame,
        post_event_seconds=POST_EVENT_SECONDS,
    )
    home_events = event_frame.loc[
        event_frame["dataset"] == "mm-ADL-Home"
    ]
    clean = load_all_windows("mm-ADL-Home", home_events)
    scenario_targets: dict[str, dict[str, object]] = {"clean": clean}
    for scenario in SCENARIOS:
        if scenario == "clean":
            continue
        scenario_targets[scenario] = load_drop_all_windows(
            home_events,
            scenario,
        )
        if len(scenario_targets[scenario]["features"]) != 71_300:
            raise ValueError(f"Window count changed in {scenario}")
        if not np.allclose(
            np.asarray(scenario_targets[scenario]["window_end_time"]),
            np.asarray(clean["window_end_time"]),
        ):
            raise ValueError(f"Window order changed in {scenario}")
    if int(np.asarray(source["features"]).shape[1]) != EXPECTED_FEATURES:
        raise ValueError("Source feature dimension mismatch")

    duration_lookup = (
        target_ret["manifest"].set_index("recording_id")["grid_frames"]
        / GRID_FPS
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
    subjects = sorted(target_ret["manifest"]["subject_id"].unique())
    ret_recording = np.asarray(target_ret["recording_id"], dtype=object)
    ret_features = np.asarray(target_ret["features"], dtype=np.float32)
    ret_labels = np.asarray(target_ret["target"])
    full_recording = np.asarray(clean["recording_id"], dtype=object)
    full_window_end = np.asarray(clean["window_end_time"], dtype=float)

    fold_rows = []
    event_rows = []
    false_rows = []
    for subject in subjects:
        donors = [value for value in subjects if value != subject]
        calibration_ids = []
        for donor in donors:
            donor_ids = (
                target_ret["manifest"]
                .loc[target_ret["manifest"]["subject_id"] == donor, "recording_id"]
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
        calibration_mask = np.isin(ret_recording, calibration_ids)
        test_ids = list(
            splits.loc[
                (splits["heldout_group"] == subject)
                & (splits["assigned_split"] == "test"),
                "recording_id",
            ]
        )
        test_mask = np.isin(full_recording, test_ids)
        test_events = home_events.loc[
            home_events["recording_id"].isin(test_ids)
        ]
        test_hours = sum(
            duration_lookup[recording] for recording in test_ids
        ) / 3600.0
        rule = recipes.loc[recipes["test_subject"] == subject].iloc[0]
        weight = float(rule["calibration_weight"])
        train_features = np.concatenate(
            [
                np.asarray(source["features"]),
                ret_features[calibration_mask],
            ]
        )
        train_target = np.concatenate(
            [
                np.asarray(source["target"]),
                ret_labels[calibration_mask],
            ]
        )
        sample_weight = np.ones(len(train_target), dtype=np.float32)
        sample_weight[-int(calibration_mask.sum()) :] = weight
        scenario_names = list(SCENARIOS)
        test_sets = tuple(
            np.asarray(scenario_targets[name]["features"])[test_mask]
            for name in scenario_names
        )
        scores, _ = fit_predict_many(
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
                    "recording_id": full_recording[test_mask],
                    "window_end_time": full_window_end[test_mask],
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
                weight,
            )
            fold_rows.append(
                {
                    "scenario": scenario,
                    "test_subject": subject,
                    "setting": "full_grid",
                    **metrics,
                }
            )
            for row in rows:
                row["scenario"] = scenario
            for row in false_alarms:
                row["scenario"] = scenario
            event_rows.extend(rows)
            false_rows.extend(false_alarms)
        print(f"finished full-grid missing {subject}", flush=True)

    folds = pd.DataFrame(fold_rows)
    events = pd.DataFrame(event_rows)
    false_alarms = pd.DataFrame(false_rows)
    summary_rows = []
    for scenario, group in folds.groupby("scenario", sort=False):
        row = aggregate(group)
        row["scenario"] = scenario
        row["nominal_kind"] = SCENARIOS[scenario][0]
        row["nominal_value"] = SCENARIOS[scenario][1]
        row["median_subject_delay_s"] = float(
            group["median_detection_delay_s"].median()
        )
        row["median_subject_decision_delay_s"] = float(
            group["median_decision_delay_s"].median()
        )
        row["median_pooled_event_delay_s"] = float(
            events.loc[events["scenario"] == scenario][
                "detection_delay_s"
            ].median()
        )
        row["median_pooled_event_decision_delay_s"] = float(
            events.loc[events["scenario"] == scenario][
                "decision_delay_s"
            ].median()
        )
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        OUTPUT_ROOT / "summary.csv", index=False, encoding="utf-8-sig"
    )
    folds.to_csv(
        OUTPUT_ROOT / "folds.csv", index=False, encoding="utf-8-sig"
    )
    events.to_csv(
        OUTPUT_ROOT / "events.csv", index=False, encoding="utf-8-sig"
    )
    false_alarms.to_csv(
        OUTPUT_ROOT / "false_alarms.csv", index=False, encoding="utf-8-sig"
    )
    (OUTPUT_ROOT / "metadata.json").write_text(
        json.dumps(
            {
                "protocol": "full-grid continuous decoding; frozen full-grid HGB rules",
                "recipe_source": str(BENCHMARK_ROOT / "recipes.csv"),
                "block_interval_seconds": BLOCK_INTERVAL_SECONDS,
                "scenarios": {
                    name: {"kind": kind, "value": value}
                    for name, (kind, value) in SCENARIOS.items()
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
