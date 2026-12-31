"""Matched target/donor/validation-room audit at budget 2.0/hour.

For a target room R, a cross donor room S and a third validation room V
(the three rooms are distinct, R,S,V in room-01..room-03), every test
subject in R is evaluated under two calibration conditions:

  same : donor calibration = other subjects' recordings in R
  cross: donor calibration = other subjects' recordings in S

Both conditions use the same three donor validation recordings in V and
the same target recording in R.  Rooms 1-3 each contain all four subjects,
so both calibration sets have three recordings and both validation sets
have three recordings.  Test subject's own recordings are never used.

All six ordered (R,S) pairs are written.  The primary cycle uses one pair
per target room and never repeats a target recording:
  (room-01, room-02, room-03), (room-02, room-03, room-01),
  (room-03, room-01, room-02).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import run_mmadl_hgb_geometry_nested as nested
from run_mmadl_hgb_geometry_nested import EVENT_SUMMARY, RECORDING_SUMMARY
from run_mmadl_rf_geometry_delayed import load_delayed_dataset
from run_v3_classifier_benchmark_1s import (
    decode_test_predictions,
    fit_predict_many,
    select_rule,
)


ROOT = Path(__file__).resolve().parents[2]
MODEL = "hgb"
BUDGET = 2.0
WEIGHTS = (1.0, 3.0, 10.0, 30.0)
POST_EVENT_SECONDS = 1.0
ROOMS = ("room-01", "room-02", "room-03")
PRIMARY = {
    ("room-01", "room-02", "room-03"),
    ("room-02", "room-03", "room-01"),
    ("room-03", "room-01", "room-02"),
}
DEFAULT_OUTPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v3_room_matched_audit_1s_backward"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--weights",
        default="1,3,10,30",
        help="Comma-separated donor calibration weights.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weights = tuple(
        float(value) for value in args.weights.split(",") if value.strip()
    )
    args.output.mkdir(parents=True, exist_ok=True)
    nested.POST_EVENT_SECONDS = POST_EVENT_SECONDS
    events_all = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    home_events = events_all.loc[
        events_all["dataset"] == "mm-ADL-Home"
    ].copy()
    source = load_delayed_dataset(
        "mm-ADL",
        events_all,
        post_event_seconds=POST_EVENT_SECONDS,
    )
    target = load_delayed_dataset(
        "mm-ADL-Home",
        events_all,
        post_event_seconds=POST_EVENT_SECONDS,
    )
    manifest = target["manifest"].copy()
    recording_id = np.asarray(target["recording_id"], dtype=object)
    target_features = np.asarray(target["features"], dtype=np.float32)
    target_labels = np.asarray(target["target"])
    target_window_end = np.asarray(target["window_end_time"], dtype=float)
    source_features = np.asarray(source["features"], dtype=np.float32)
    source_labels = np.asarray(source["target"])
    duration_lookup = (
        manifest.set_index("recording_id")["grid_frames"] / 20.0
    ).to_dict()
    subjects = sorted(manifest["subject_id"].unique())
    lookup = {
        (row.subject_id, row.room_id): row.recording_id
        for row in manifest.itertuples(index=False)
    }
    missing = [
        (subject, room)
        for subject in subjects
        for room in ROOMS
        if (subject, room) not in lookup
    ]
    if missing:
        raise ValueError(f"Missing subject/room recordings: {missing}")

    # Train one model per (calibration room, held-out test subject, weight).
    # It is shared by all target/donor pairs that use the same calibration set.
    score_cache: dict[tuple[str, str, float], np.ndarray] = {}
    for calibration_room in ROOMS:
        for test_subject in subjects:
            calibration_ids = sorted(
                lookup[(donor, calibration_room)]
                for donor in subjects
                if donor != test_subject
            )
            calibration_mask = np.isin(recording_id, calibration_ids)
            train_features = np.concatenate(
                [source_features, target_features[calibration_mask]]
            )
            train_labels = np.concatenate(
                [source_labels, target_labels[calibration_mask]]
            )
            for weight in weights:
                sample_weight = np.ones(
                    len(train_labels), dtype=np.float32
                )
                sample_weight[-int(calibration_mask.sum()) :] = weight
                (scores,), _ = fit_predict_many(
                    MODEL,
                    train_features,
                    train_labels,
                    sample_weight,
                    (target_features,),
                )
                score_cache[(calibration_room, test_subject, weight)] = (
                    np.asarray(scores, dtype=float)
                )
            print(
                f"trained {calibration_room} excluding {test_subject}",
                flush=True,
            )

    fold_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    event_rows: list[dict[str, object]] = []
    false_rows: list[dict[str, object]] = []

    for target_room in ROOMS:
        for donor_room in ROOMS:
            if donor_room == target_room:
                continue
            validation_room = next(
                room
                for room in ROOMS
                if room not in (target_room, donor_room)
            )
            pair_id = (
                f"{target_room}__cal_{donor_room}__val_{validation_room}"
            )
            primary = (
                target_room,
                donor_room,
                validation_room,
            ) in PRIMARY
            for test_subject in subjects:
                test_id = lookup[(test_subject, target_room)]
                validation_ids = sorted(
                    lookup[(donor, validation_room)]
                    for donor in subjects
                    if donor != test_subject
                )
                validation_mask = np.isin(recording_id, validation_ids)
                validation_events = home_events.loc[
                    home_events["recording_id"].isin(validation_ids)
                ].copy()
                validation_lookup = {
                    recording: group.sort_values("start_time_s")
                    for recording, group in validation_events.groupby(
                        "recording_id"
                    )
                }
                validation_hours = sum(
                    duration_lookup[recording]
                    for recording in validation_ids
                ) / 3600.0
                test_events = home_events.loc[
                    home_events["recording_id"] == test_id
                ].sort_values("start_time_s")
                test_hours = duration_lookup[test_id] / 3600.0
                test_mask = recording_id == test_id

                for condition, calibration_room in (
                    ("same", target_room),
                    ("cross", donor_room),
                ):
                    candidates = []
                    for weight in weights:
                        scores = score_cache[
                            (calibration_room, test_subject, weight)
                        ]
                        validation_predictions = pd.DataFrame(
                            {
                                "recording_id": recording_id[
                                    validation_mask
                                ],
                                "window_end_time": target_window_end[
                                    validation_mask
                                ],
                                "score": scores[validation_mask],
                            }
                        )
                        validation_grid = nested.evaluate_grid(
                            validation_predictions,
                            validation_lookup,
                            validation_hours,
                        )
                        validation_grid["calibration_weight"] = weight
                        candidates.append(
                            {
                                "weight": weight,
                                "validation_grid": validation_grid,
                            }
                        )
                    combined_grid = pd.concat(
                        [
                            candidate["validation_grid"]
                            for candidate in candidates
                        ],
                        ignore_index=True,
                    )
                    selected = select_rule(
                        combined_grid,
                        BUDGET,
                        "point",
                        int(len(validation_events)),
                    )
                    if selected is None:
                        raise ValueError(
                            f"{pair_id}/{test_subject}: no eligible rule"
                        )
                    weight = float(selected["calibration_weight"])
                    scores = score_cache[
                        (calibration_room, test_subject, weight)
                    ]
                    test_predictions = pd.DataFrame(
                        {
                            "recording_id": recording_id[test_mask],
                            "window_end_time": target_window_end[
                                test_mask
                            ],
                            "score": scores[test_mask],
                        }
                    )
                    metrics, decoded_events, decoded_false = (
                        decode_test_predictions(
                            test_predictions,
                            test_events,
                            test_hours,
                            selected,
                            MODEL,
                            test_subject,
                            BUDGET,
                            weight,
                        )
                    )
                    calibration_ids = sorted(
                        lookup[(donor, calibration_room)]
                        for donor in subjects
                        if donor != test_subject
                    )
                    row = {
                        "pair_id": pair_id,
                        "primary_cycle": primary,
                        "condition": condition,
                        "test_room": target_room,
                        "donor_room": calibration_room,
                        "validation_room": validation_room,
                        "test_subject": test_subject,
                        "test_recording": test_id,
                        "calibration_recordings": ";".join(
                            calibration_ids
                        ),
                        "validation_recordings": ";".join(
                            validation_ids
                        ),
                        "calibration_weight": weight,
                        "threshold": float(selected["threshold"]),
                        "smooth_windows": int(
                            selected["smooth_windows"]
                        ),
                        "min_alarm_windows": int(
                            selected["min_alarm_windows"]
                        ),
                        **metrics,
                    }
                    fold_rows.append(row)
                    event_rows.extend(decoded_events)
                    false_rows.extend(decoded_false)
                    print(
                        f"finished {pair_id} {test_subject} {condition}",
                        flush=True,
                    )

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(
        args.output / "folds.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(event_rows).to_csv(
        args.output / "events.csv", index=False, encoding="utf-8-sig"
    )
    pd.DataFrame(false_rows).to_csv(
        args.output / "false_alarms.csv",
        index=False,
        encoding="utf-8-sig",
    )

    for primary_only in (True, False):
        subset = folds.loc[
            folds["primary_cycle"] == primary_only
        ] if primary_only else folds
        label = "primary_cycle" if primary_only else "all_six_pairs"
        grouped = (
            subset.groupby(
                [
                    "pair_id",
                    "condition",
                    "test_room",
                    "donor_room",
                    "validation_room",
                ],
                as_index=False,
            )
            .agg(
                events=("events", "sum"),
                detected_events=("detected_events", "sum"),
                false_alarm_episodes=("false_alarm_episodes", "sum"),
                test_hours=("test_hours", "sum"),
            )
        )
        grouped["event_recall"] = (
            grouped["detected_events"] / grouped["events"]
        )
        grouped["false_alarms_per_hour"] = (
            grouped["false_alarm_episodes"] / grouped["test_hours"]
        )
        grouped["design"] = label
        pair_rows.extend(grouped.to_dict("records"))

    pairs = pd.DataFrame(pair_rows)
    pairs.to_csv(
        args.output / "matched_pair_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary_rows = []
    for design, design_frame in pairs.groupby("design"):
        for condition, frame in design_frame.groupby("condition"):
            summary_rows.append(
                {
                    "design": design,
                    "condition": condition,
                    "pairs": int(len(frame)),
                    "events_mean": float(frame["events"].mean()),
                    "detected_mean": float(
                        frame["detected_events"].mean()
                    ),
                    "recall_mean": float(frame["event_recall"].mean()),
                    "recall_min": float(frame["event_recall"].min()),
                    "recall_max": float(frame["event_recall"].max()),
                    "false_events_mean": float(
                        frame["false_alarm_episodes"].mean()
                    ),
                    "hours_mean": float(frame["test_hours"].mean()),
                    "false_per_hour_mean": float(
                        frame["false_alarms_per_hour"].mean()
                    ),
                    "false_per_hour_min": float(
                        frame["false_alarms_per_hour"].min()
                    ),
                    "false_per_hour_max": float(
                        frame["false_alarms_per_hour"].max()
                    ),
                }
            )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        args.output / "matched_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    paired = pairs.pivot_table(
        index=[
            "design",
            "pair_id",
            "test_room",
            "donor_room",
            "validation_room",
        ],
        columns="condition",
        values=["event_recall", "false_alarms_per_hour"],
    )
    paired.to_csv(
        args.output / "matched_paired_cells.csv",
        encoding="utf-8-sig",
    )
    metadata = {
        "model": MODEL,
        "budget": BUDGET,
        "weights": list(weights),
        "rooms": list(ROOMS),
        "primary_cycle": [list(value) for value in sorted(PRIMARY)],
        "design": (
            "Calibration and validation rooms are disjoint; within each "
            "target/donor/validation triple, same and cross conditions share "
            "the same validation recordings and the same test recording."
        ),
        "caveat": (
            "The six-pair sensitivity repeats target recordings; only the "
            "three-pair primary cycle has unique test recordings."
        ),
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
