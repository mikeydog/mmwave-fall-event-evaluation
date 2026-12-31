from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_mmadl_events import extract_alarms
from run_mmadl_hgb_geometry_nested import (
    EVENT_SUMMARY,
    RECORDING_SUMMARY,
)
from run_mmadl_rf_geometry_delayed import SEQUENCE_ROOT


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_risk_controlled_donor_ensemble_1s"
)
DEFAULT_OUTPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_best_false_alarm_diagnostics_1s"
)
POST_EVENT_SECONDS = 1.0
MODEL_VARIANT = "pooled"
HARD_NEGATIVE_WEIGHT = 1.0
BUDGET = 0.5
SELECTION_POLICY = "point"


def load_activity(
    dataset: str,
    recording_id: str,
) -> tuple[np.ndarray, np.ndarray]:
    path = SEQUENCE_ROOT / dataset / f"{recording_id}.npz"
    with np.load(path) as data:
        return (
            data["timestamp"].astype(np.float64),
            data["label_name"].astype(str),
        )


def dominant_activity(
    timestamps: np.ndarray,
    labels: np.ndarray,
    start_time: float,
    end_time: float,
) -> tuple[str, float, str, str]:
    mask = (timestamps >= start_time) & (timestamps <= end_time)
    if not mask.any():
        return "", 0.0, "", ""
    selected = labels[mask]
    counts = Counter(selected.tolist())
    dominant, count = counts.most_common(1)[0]
    return (
        dominant,
        count / len(selected),
        str(selected[0]),
        str(selected[-1]),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    folds = pd.read_csv(args.input / "folds.csv", encoding="utf-8-sig")
    selected = folds.loc[
        (folds["model_variant"] == MODEL_VARIANT)
        & np.isclose(
            folds["hard_negative_weight"].astype(float),
            HARD_NEGATIVE_WEIGHT,
        )
        & np.isclose(folds["budget"].astype(float), BUDGET)
        & (folds["selection_policy"] == SELECTION_POLICY)
    ].copy()
    if selected.empty:
        raise ValueError("No selected configuration in folds.csv")

    events = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recordings = pd.read_csv(RECORDING_SUMMARY, encoding="utf-8-sig")
    home_events = events.loc[events["dataset"] == "mm-ADL-Home"]
    home_recordings = recordings.loc[
        recordings["dataset"] == "mm-ADL-Home"
    ]
    duration_lookup = home_recordings.set_index("recording_id")[
        "grid_duration_s"
    ].to_dict()
    false_alarm_rows = []
    missed_event_rows = []

    for fold in selected.itertuples(index=False):
        prediction_path = (
            args.input
            / "predictions"
            / fold.test_subject
            / MODEL_VARIANT
            / f"hard_{HARD_NEGATIVE_WEIGHT:g}"
            / (
                f"weight_{float(fold.calibration_weight):g}"
                "_test.csv"
            )
        )
        predictions = pd.read_csv(
            prediction_path,
            encoding="utf-8-sig",
        )
        recording_ids = predictions["recording_id"].unique().tolist()
        subject_events = home_events.loc[
            home_events["recording_id"].isin(recording_ids)
        ]
        event_lookup = {
            recording_id: group.sort_values("start_time_s")
            for recording_id, group in subject_events.groupby(
                "recording_id"
            )
        }
        detected_events = set()
        false_alarms = 0
        for recording_id, group in predictions.groupby("recording_id"):
            group = group.sort_values("window_end_time")
            timestamps_npz, labels_npz = load_activity(
                "mm-ADL-Home",
                recording_id,
            )
            alarms = extract_alarms(
                group["window_end_time"].to_numpy(float),
                group["score"].to_numpy(float),
                float(fold.threshold),
                int(fold.smooth_windows),
                int(fold.min_alarm_windows),
                1.0,
            )
            truth = event_lookup.get(recording_id)
            if truth is None:
                truth = subject_events.iloc[0:0]
            for alarm in alarms:
                overlap = truth.loc[
                    (
                        alarm["start_time"]
                        <= truth["end_time_s"] + POST_EVENT_SECONDS
                    )
                    & (alarm["end_time"] >= truth["start_time_s"])
                ]
                if not overlap.empty:
                    for event_index in overlap.index:
                        detected_events.add((recording_id, int(event_index)))
                    continue
                false_alarms += 1
                dominant, fraction, first_label, last_label = (
                    dominant_activity(
                        timestamps_npz,
                        labels_npz,
                        alarm["start_time"],
                        alarm["end_time"],
                    )
                )
                false_alarm_rows.append(
                    {
                        "test_subject": fold.test_subject,
                        "recording_id": recording_id,
                        "alarm_start_time": alarm["start_time"],
                        "alarm_end_time": alarm["end_time"],
                        "alarm_duration_s": (
                            alarm["end_time"] - alarm["start_time"]
                        ),
                        "max_score": alarm["max_score"],
                        "dominant_activity": dominant,
                        "dominant_fraction": fraction,
                        "first_activity": first_label,
                        "last_activity": last_label,
                    }
                )

        for event_index, event in subject_events.iterrows():
            key = (event["recording_id"], int(event_index))
            if key not in detected_events:
                missed_event_rows.append(
                    {
                        "test_subject": fold.test_subject,
                        "recording_id": event["recording_id"],
                        "event_start_time": event["start_time_s"],
                        "event_end_time": event["end_time_s"],
                        "pre_fall_activity": event.get(
                            "pre_fall_activity",
                            "",
                        ),
                    }
                )
        print(
            f"finished {fold.test_subject}: "
            f"false_alarms={false_alarms}, "
            f"missed={len(subject_events) - len(detected_events)}",
            flush=True,
        )

    false_alarm_frame = pd.DataFrame(false_alarm_rows)
    missed_frame = pd.DataFrame(missed_event_rows)
    false_alarm_frame.to_csv(
        args.output / "false_alarms.csv",
        index=False,
        encoding="utf-8-sig",
    )
    missed_frame.to_csv(
        args.output / "missed_events.csv",
        index=False,
        encoding="utf-8-sig",
    )
    if not false_alarm_frame.empty:
        summary = (
            false_alarm_frame.groupby(
                ["test_subject", "dominant_activity"]
            )
            .agg(
                episodes=("start_time", "size")
                if "start_time" in false_alarm_frame.columns
                else ("alarm_start_time", "size"),
                median_duration_s=("alarm_duration_s", "median"),
                median_max_score=("max_score", "median"),
            )
            .reset_index()
        )
    else:
        summary = pd.DataFrame()
    summary.to_csv(
        args.output / "false_alarm_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
