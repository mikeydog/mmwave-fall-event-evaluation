from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from evaluate_mmadl_events import extract_alarms
from run_mmadl_rf_baseline import EXPERIMENT_ROOT, WINDOW_FRAMES, summarize_windows
from run_mmadl_rf_geometry_delayed import load_delayed_dataset


ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_ROOT = ROOT / "02_Data" / "mmadl" / "geometry_sequences_backward"
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1" / "two_stage"
EVENTS = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
RECORDING_SUMMARY = EXPERIMENT_ROOT / "mmadl_recording_summary.csv"
SOURCE_PREDICTIONS = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "hgb_loso"
    / "predictions.csv"
)
TARGET_PREDICTIONS = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "hgb_delayed"
    / "predictions.csv"
)
STAGE1_THRESHOLD = 0.45
STAGE1_SMOOTH = 5
STAGE1_MIN_WINDOWS = 3
EVENT_TOLERANCE = 2.0
CONTEXT_SECONDS = 6.0
CONTEXT_FRAMES = 120
SEED = 42


def load_context(dataset, recording_id, end_time):
    with np.load(
        SEQUENCE_ROOT / dataset / f"{recording_id}.npz"
    ) as data:
        frame_features = data["features"].astype(np.float32)
        observed = data["observed_mask"].astype(np.bool_)
        timestamps = data["timestamp"].astype(np.float64)
    end_index = int(np.argmin(np.abs(timestamps - end_time)))
    start_index = end_index - CONTEXT_FRAMES + 1
    features = np.zeros((CONTEXT_FRAMES, frame_features.shape[1]), dtype=np.float32)
    masks = np.zeros(CONTEXT_FRAMES, dtype=np.bool_)
    src_start = max(0, start_index)
    dst_start = src_start - start_index
    count = min(end_index + 1, len(timestamps)) - src_start
    features[dst_start : dst_start + count] = frame_features[
        src_start : src_start + count
    ]
    masks[dst_start : dst_start + count] = observed[
        src_start : src_start + count
    ]
    return summarize_windows(
        features,
        masks,
        np.array([0], dtype=np.int64),
        np.array([CONTEXT_FRAMES - 1], dtype=np.int64),
        window_frames=CONTEXT_FRAMES,
    )[0]


def candidates(dataset, predictions, events):
    rows = []
    event_lookup = {
        recording_id: group.sort_values("start_time_s")
        for recording_id, group in events.loc[
            events["dataset"] == dataset
        ].groupby("recording_id")
    }
    for recording_id, group in predictions.groupby("recording_id"):
        group = group.sort_values("window_end_time")
        alarms = extract_alarms(
            group["window_end_time"].to_numpy(float),
            group["score"].to_numpy(float),
            STAGE1_THRESHOLD,
            STAGE1_SMOOTH,
            STAGE1_MIN_WINDOWS,
            1.0,
        )
        ground_truth = event_lookup.get(recording_id)
        for alarm in alarms:
            if ground_truth is None:
                matched = False
            else:
                matched = bool(
                    (
                        (
                            alarm["start_time"]
                            <= ground_truth["end_time_s"] + EVENT_TOLERANCE
                        )
                        & (
                            alarm["end_time"]
                            >= ground_truth["start_time_s"]
                        )
                    ).any()
                )
            context = load_context(
                dataset,
                recording_id,
                alarm["start_time"] + EVENT_TOLERANCE,
            )
            rows.append(
                {
                    "recording_id": recording_id,
                    "start_time": alarm["start_time"],
                    "end_time": alarm["end_time"],
                    "label": int(matched),
                    "stage1_score": alarm["max_score"],
                    "candidate_duration": alarm["end_time"] - alarm["start_time"],
                    "context": context,
                }
            )
    return pd.DataFrame(rows)


def event_metrics(candidate_frame, events, recording_frame, threshold):
    event_lookup = {
        recording_id: group.sort_values("start_time_s")
        for recording_id, group in events.groupby("recording_id")
    }
    selected = candidate_frame.loc[
        candidate_frame["verifier_score"] >= threshold
    ]
    detected = set()
    false_alarms = 0
    delays = []
    for row in selected.itertuples(index=False):
        ground_truth = event_lookup.get(row.recording_id)
        if ground_truth is None:
            false_alarms += 1
            continue
        overlapping = ground_truth[
            (
                row.start_time
                <= ground_truth["end_time_s"] + EVENT_TOLERANCE
            )
            & (row.end_time >= ground_truth["start_time_s"])
        ]
        if overlapping.empty:
            false_alarms += 1
        else:
            for event_index, event in overlapping.iterrows():
                detected.add(event_index)
                delays.append(row.start_time - event["start_time_s"])
    hours = float(
        recording_frame.loc[
            recording_frame["dataset"] == "mm-ADL-Home",
            "grid_duration_s",
        ].sum()
        / 3600
    )
    return {
        "threshold": float(threshold),
        "detected_events": len(detected),
        "events": int(
            len(events.loc[events["dataset"] == "mm-ADL-Home"])
        ),
        "event_recall": len(detected)
        / len(events.loc[events["dataset"] == "mm-ADL-Home"]),
        "false_alarm_episodes": false_alarms,
        "false_alarms_per_hour": false_alarms / hours,
        "median_detection_delay_s": float(np.median(delays))
        if delays
        else np.nan,
    }


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(EVENTS, encoding="utf-8-sig")
    recording_frame = pd.read_csv(
        RECORDING_SUMMARY,
        encoding="utf-8-sig",
    )
    source_predictions = pd.read_csv(
        SOURCE_PREDICTIONS,
        encoding="utf-8-sig",
    )
    target_predictions = pd.read_csv(
        TARGET_PREDICTIONS,
        encoding="utf-8-sig",
    )
    source_candidates = candidates(
        "mm-ADL",
        source_predictions,
        events,
    )
    target_candidates = candidates(
        "mm-ADL-Home",
        target_predictions,
        events,
    )
    source_x = np.vstack(source_candidates["context"].to_numpy())
    target_x = np.vstack(target_candidates["context"].to_numpy())
    extra_source = source_candidates[
        ["stage1_score", "candidate_duration"]
    ].to_numpy()
    extra_target = target_candidates[
        ["stage1_score", "candidate_duration"]
    ].to_numpy()
    source_x = np.concatenate([source_x, extra_source], axis=1)
    target_x = np.concatenate([target_x, extra_target], axis=1)

    verifier = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=300,
        max_leaf_nodes=31,
        l2_regularization=2.0,
        class_weight="balanced",
        early_stopping=False,
        random_state=SEED,
    )
    verifier.fit(source_x, source_candidates["label"])
    target_candidates["verifier_score"] = verifier.predict_proba(target_x)[:, 1]
    curve = [
        event_metrics(
            target_candidates,
            events.loc[events["dataset"] == "mm-ADL-Home"],
            recording_frame,
            threshold,
        )
        for threshold in np.round(np.arange(0.1, 1.0, 0.05), 2)
    ]
    frame = pd.DataFrame(curve)
    frame.to_csv(
        OUTPUT_ROOT / "event_curve.csv",
        index=False,
        encoding="utf-8-sig",
    )
    operating = []
    for budget in (0.5, 1.0, 2.0, 5.0):
        eligible = frame.loc[frame["false_alarms_per_hour"] <= budget]
        if eligible.empty:
            continue
        operating.append(
            eligible.sort_values(
                ["event_recall", "false_alarms_per_hour"],
                ascending=[False, True],
            ).iloc[0].to_dict()
        )
    report = {
        "stage1_threshold": STAGE1_THRESHOLD,
        "stage1_smooth_windows": STAGE1_SMOOTH,
        "stage1_min_alarm_windows": STAGE1_MIN_WINDOWS,
        "event_tolerance_seconds": EVENT_TOLERANCE,
        "context_seconds": CONTEXT_SECONDS,
        "source_candidates": int(len(source_candidates)),
        "source_positive_candidates": int(source_candidates["label"].sum()),
        "target_candidates": int(len(target_candidates)),
        "target_positive_candidates": int(target_candidates["label"].sum()),
        "operating_points": operating,
    }
    (OUTPUT_ROOT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
