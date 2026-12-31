"""Compare fixed 1 s gaps with removing 20 observed frames, on the full grid."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_mmadl_hgb_geometry_nested as nested
from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    SPLIT_ASSIGNMENTS,
    fit_hgb,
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
)
from run_v3_full_grid_audit_1s import load_all_windows


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v5_missing_duration_1s_full_grid_backward"
)
BENCHMARK_ROOT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_full_grid_benchmark_1s_backward_extended"
)
WINDOW_FRAMES = 40
GRID_FPS = 20
POSITION_OFFSETS_SECONDS = (-1.0, 0.0, 1.0, 2.0)
PHASE_OFFSETS_SECONDS = (0.0, 0.1, 0.2)
OBSERVED_FRAMES_REMOVED = 20
MODES = ("fixed1s", "obs20")


def scenarios() -> dict[str, tuple[str, float, float, str]]:
    result = {"clean": ("clean", 0.0, 0.0, "clean")}
    for position in POSITION_OFFSETS_SECONDS:
        for phase in PHASE_OFFSETS_SECONDS:
            for mode in MODES:
                name = (
                    f"pos_{position:+.1f}s_phase_{phase:.1f}s_{mode}"
                )
                result[name] = (mode, position, phase, name)
    return result


def apply_scenario(
    events: pd.DataFrame,
    timestamps: np.ndarray,
    observed: np.ndarray,
    mode: str,
    position: float,
    phase: float,
    recording_id: str,
) -> tuple[np.ndarray, list[dict[str, object]]]:
    rows: list[dict[str, object]] = []
    for event in events.itertuples(index=False):
        event_index = event.event_ref
        target_time = event.start_time_s + position + phase
        if mode == "fixed1s":
            mask = (timestamps >= target_time) & (
                timestamps < target_time + 1.0
            )
            selected = np.flatnonzero(mask)
            span = (
                float(timestamps[selected[-1]] - timestamps[selected[0]])
                if len(selected)
                else 0.0
            )
            removed_observed = int((mask & observed).sum())
            observed[mask] = False
            rows.append(
                {
                    "event_ref": event_index,
                    "mode": mode,
                    "position_s": position,
                    "phase_s": phase,
                    "target_time_s": float(target_time),
                    "removed_grid_frames": int(mask.sum()),
                    "removed_observed_frames": removed_observed,
                    "removal_span_s": span,
                    "requested_observed_frames": None,
                    "available_observed_after_target": int(
                        (observed & (timestamps >= target_time)).sum()
                    ),
                }
            )
        else:
            candidates = np.flatnonzero(
                observed & (timestamps >= target_time)
            )
            selected = candidates[:OBSERVED_FRAMES_REMOVED]
            span = (
                float(timestamps[selected[-1]] - timestamps[selected[0]])
                if len(selected)
                else 0.0
            )
            observed[selected] = False
            rows.append(
                {
                    "event_ref": event_index,
                    "mode": mode,
                    "position_s": position,
                    "phase_s": phase,
                    "target_time_s": float(target_time),
                    "removed_grid_frames": int(len(selected)),
                    "removed_observed_frames": int(len(selected)),
                    "removal_span_s": span,
                    "requested_observed_frames": OBSERVED_FRAMES_REMOVED,
                    "available_observed_after_target": int(len(candidates)),
                }
            )
    return observed, rows


def load_scenario_all_windows(
    events: pd.DataFrame,
    scenario: str,
) -> tuple[dict[str, object], list[dict[str, object]]]:
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == "mm-ADL-Home"]
    features = []
    labels = []
    recording_ids = []
    ends_all = []
    deletion_rows: list[dict[str, object]] = []
    mode, position, phase, _ = scenarios()[scenario]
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
            ].reset_index(drop=True)
            for event in recording_events.itertuples(index=False):
                extended_positive |= (
                    (timestamps >= event.start_time_s)
                    & (
                        timestamps
                        < event.end_time_s + POST_EVENT_SECONDS
                    )
                )
            if mode != "clean":
                _, rows = apply_scenario(
                    recording_events.assign(
                        event_ref=recording_events.index.to_numpy()
                    ),
                    timestamps,
                    observed,
                    mode,
                    position,
                    phase,
                    item.recording_id,
                )
                for row in rows:
                    row["recording_id"] = item.recording_id
                    deletion_rows.append(row)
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
    return (
        {
            "manifest": manifest,
            "features": np.concatenate(features),
            "target": np.concatenate(labels),
            "recording_id": np.asarray(recording_ids, dtype=object),
            "window_end_time": np.concatenate(ends_all),
        },
        deletion_rows,
    )


def aggregate(group: pd.DataFrame) -> dict[str, object]:
    detected = int(group["detected_events"].sum())
    events = int(group["events"].sum())
    false_alarms = int(group["false_alarm_episodes"].sum())
    hours = float(group["test_hours"].sum())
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
    home_events = event_frame.loc[
        event_frame["dataset"] == "mm-ADL-Home"
    ]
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
    clean = load_all_windows("mm-ADL-Home", home_events)
    if len(clean["features"]) != 71_300:
        raise ValueError("Expected 71,300 Home candidate windows")
    recipes = pd.read_csv(
        BENCHMARK_ROOT / "recipes.csv",
        encoding="utf-8-sig",
    )
    recipes = recipes.loc[
        (recipes["model"] == "hgb")
        & np.isclose(recipes["budget"], 2.0)
    ]
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == "mm-ADL-Home")
        & (splits["split_protocol"] == "LOSO")
    ]
    manifest = target_ret["manifest"]
    duration_lookup = (
        manifest.set_index("recording_id")["grid_frames"] / GRID_FPS
    ).to_dict()
    subjects = sorted(manifest["subject_id"].unique())
    ret_recording = np.asarray(target_ret["recording_id"], dtype=object)
    ret_features = np.asarray(
        target_ret["features"], dtype=np.float32
    )
    ret_labels = np.asarray(target_ret["target"])
    full_recording = np.asarray(clean["recording_id"], dtype=object)
    full_window_end = np.asarray(clean["window_end_time"], dtype=float)

    models = {}
    rules = {}
    tests = {}
    for subject in subjects:
        rule = recipes.loc[recipes["test_subject"] == subject].iloc[0]
        weight = float(rule["calibration_weight"])
        calibration_ids = []
        for donor in [value for value in subjects if value != subject]:
            donor_ids = manifest.loc[
                manifest["subject_id"] == donor, "recording_id"
            ].tolist()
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
        models[subject] = fit_hgb(
            train_features, train_target, sample_weight
        )
        rules[subject] = rule
        test_ids = list(
            splits.loc[
                (splits["heldout_group"] == subject)
                & (splits["assigned_split"] == "test"),
                "recording_id",
            ]
        )
        tests[subject] = {
            "ids": test_ids,
            "mask": np.isin(full_recording, test_ids),
            "hours": sum(
                duration_lookup[recording]
                for recording in test_ids
            )
            / 3600.0,
        }

    fold_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    false_rows: list[dict[str, object]] = []
    deletion_rows: list[dict[str, object]] = []
    scenario_defs = scenarios()
    for scenario in scenario_defs:
        mode, position, phase, _ = scenario_defs[scenario]
        features = (
            np.asarray(clean["features"], dtype=np.float32)
            if mode == "clean"
            else None
        )
        rows_for_scenario: list[dict[str, object]] = []
        if mode != "clean":
            loaded, rows_for_scenario = load_scenario_all_windows(
                home_events, scenario
            )
            features = np.asarray(
                loaded["features"], dtype=np.float32
            )
            if len(features) != 71_300:
                raise ValueError(f"Window count changed in {scenario}")
            if not np.allclose(
                np.asarray(loaded["window_end_time"]),
                full_window_end,
            ):
                raise ValueError(f"Window order changed in {scenario}")
            for row in rows_for_scenario:
                row["scenario"] = scenario
                deletion_rows.append(row)
        for subject in subjects:
            test_mask = tests[subject]["mask"]
            scores = models[subject].predict_proba(
                features[test_mask]
            )[:, 1]
            test_prediction_frame = pd.DataFrame(
                {
                    "recording_id": full_recording[test_mask],
                    "window_end_time": full_window_end[test_mask],
                    "score": scores,
                }
            )
            test_events = home_events.loc[
                home_events["recording_id"].isin(tests[subject]["ids"])
            ]
            metrics, rows, false_alarms = decode_test_predictions(
                test_prediction_frame,
                test_events,
                tests[subject]["hours"],
                rules[subject],
                "hgb",
                subject,
                2.0,
                float(rules[subject]["calibration_weight"]),
            )
            fold_rows.append(
                {
                    "scenario": scenario,
                    "mode": mode,
                    "position_s": position,
                    "phase_s": phase,
                    "test_subject": subject,
                    **metrics,
                }
            )
            for row in rows:
                row.update(
                    {
                        "scenario": scenario,
                        "mode": mode,
                        "position_s": position,
                        "phase_s": phase,
                    }
                )
            for row in false_alarms:
                row.update(
                    {
                        "scenario": scenario,
                        "mode": mode,
                        "position_s": position,
                        "phase_s": phase,
                    }
                )
            event_rows.extend(rows)
            false_rows.extend(false_alarms)
        print(f"finished {scenario}", flush=True)

    folds = pd.DataFrame(fold_rows)
    events = pd.DataFrame(event_rows)
    false_alarms = pd.DataFrame(false_rows)
    summary_rows = []
    for scenario, group in folds.groupby("scenario", sort=False):
        row = aggregate(group)
        row.update(
            {
                "scenario": scenario,
                "mode": group["mode"].iloc[0],
                "position_s": float(group["position_s"].iloc[0]),
                "phase_s": float(group["phase_s"].iloc[0]),
                "median_subject_delay_s": float(
                    group["median_detection_delay_s"].median()
                ),
                "median_subject_decision_delay_s": float(
                    group["median_decision_delay_s"].median()
                ),
                "median_pooled_event_delay_s": float(
                    events.loc[
                        events["scenario"] == scenario
                    ]["detection_delay_s"].median()
                ),
                "median_pooled_event_decision_delay_s": float(
                    events.loc[
                        events["scenario"] == scenario
                    ]["decision_delay_s"].median()
                ),
            }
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
        OUTPUT_ROOT / "false_alarms.csv",
        index=False,
        encoding="utf-8-sig",
    )
    deletion = pd.DataFrame(deletion_rows)
    deletion.to_csv(
        OUTPUT_ROOT / "deletion_spans.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (OUTPUT_ROOT / "metadata.json").write_text(
        json.dumps(
            {
                "protocol": "full-grid, frozen full-grid HGB rules",
                "position_offsets_s": POSITION_OFFSETS_SECONDS,
                "phase_offsets_s": PHASE_OFFSETS_SECONDS,
                "observed_frames_removed": OBSERVED_FRAMES_REMOVED,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
