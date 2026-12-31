from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

import run_mmadl_hgb_geometry_nested as nested
from run_mmadl_hgb_geometry_nested import EVENT_SUMMARY, RECORDING_SUMMARY
from run_mmadl_rf_baseline import EXPERIMENT_ROOT, WINDOW_FRAMES
from run_v3_classifier_benchmark_1s import (
    decode_test_predictions,
    exact_result,
    fit_predict_many,
    select_rule,
)


ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_ROOT = ROOT / "02_Data" / "mmadl" / "geometry_sequences_backward"
MANIFEST = EXPERIMENT_ROOT / "mmadl_sequence_manifest.csv"
POST_EVENT_SECONDS = 1.0
STRIDE_FRAMES = 4
VARIANTS = (
    "zero_fill",
    "masked_no_fraction",
    "masked_plus_fraction",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--calibration-weights", default="1,3,10,30")
    parser.add_argument("--donor-budget", type=float, default=2.0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument("--max-source-windows", type=int)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def summarize_variant(
    windows: np.ndarray,
    masks: np.ndarray,
    variant: str,
) -> np.ndarray:
    count = masks.sum(axis=1, keepdims=True)
    weight = (
        np.ones((len(windows), WINDOW_FRAMES), dtype=np.float32)
        if variant == "zero_fill"
        else masks
    )
    safe = (
        np.full(
            (len(windows), 1),
            WINDOW_FRAMES,
            dtype=np.float32,
        )
        if variant == "zero_fill"
        else np.maximum(count, 1.0)
    )
    mean = (windows * weight[:, :, None]).sum(axis=1) / safe
    centered = (windows - mean[:, None, :]) * weight[:, :, None]
    variance = np.square(centered).sum(axis=1) / safe
    std = np.sqrt(np.maximum(variance, 0.0))
    minimum = np.where(weight[:, :, None] > 0, windows, np.inf).min(axis=1)
    maximum = np.where(weight[:, :, None] > 0, windows, -np.inf).max(axis=1)
    empty = count[:, 0] == 0
    minimum[empty] = 0.0
    maximum[empty] = 0.0
    first_indices = np.argmax(weight, axis=1)
    last_indices = WINDOW_FRAMES - 1 - np.argmax(weight[:, ::-1], axis=1)
    rows = np.arange(len(windows))
    first = windows[rows, first_indices]
    last = windows[rows, last_indices]
    first[empty] = 0.0
    last[empty] = 0.0
    time_axis = np.arange(WINDOW_FRAMES, dtype=np.float32) / 20.0
    time_mean = (time_axis[None, :] * weight).sum(axis=1) / safe[:, 0]
    centered_time = (time_axis[None, :] - time_mean[:, None]) * weight
    numerator = (centered * centered_time[:, :, None]).sum(axis=1)
    denominator = np.square(centered_time).sum(axis=1)
    slope = np.divide(
        numerator,
        denominator[:, None],
        out=np.zeros_like(numerator),
        where=denominator[:, None] > 0,
    )
    summary = np.concatenate(
        [mean, std, minimum, maximum, first, last, slope],
        axis=1,
    ).astype(np.float32)
    if variant == "masked_plus_fraction":
        summary = np.concatenate(
            [summary, count / WINDOW_FRAMES],
            axis=1,
        )
    return summary


def load_variant(
    dataset: str,
    event_frame: pd.DataFrame,
    variant: str,
) -> dict[str, object]:
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == dataset].copy()
    feature_blocks = []
    labels_all = []
    recording_ids = []
    window_end_times = []
    observed_fractions = []
    for item in manifest.itertuples(index=False):
        with np.load(
            SEQUENCE_ROOT / dataset / f"{item.recording_id}.npz"
        ) as data:
            frame_features = data["features"].astype(np.float32)
            observed = data["observed_mask"].astype(np.float32)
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
        event_rows = event_frame.loc[
            event_frame["recording_id"] == item.recording_id
        ]
        for event in event_rows.itertuples(index=False):
            extended_positive |= (
                (timestamps >= event.start_time_s)
                & (timestamps < event.end_time_s + POST_EVENT_SECONDS)
            )
        labels = np.full(len(timestamps), -1, dtype=np.int8)
        labels[base_binary == 0] = 0
        labels[extended_positive] = 1
        invalid_prefix = np.concatenate(
            ([0], np.cumsum(~frame_valid, dtype=np.int64))
        )
        window_invalid = invalid_prefix[ends + 1] - invalid_prefix[starts]
        keep = (labels[ends] >= 0) & (window_invalid == 0)
        indices = starts[keep, None] + np.arange(
            WINDOW_FRAMES,
            dtype=np.int64,
        )[None, :]
        windows = frame_features[indices]
        masks = observed[indices]
        feature_blocks.append(summarize_variant(windows, masks, variant))
        labels_all.append(labels[ends[keep]])
        recording_ids.extend([item.recording_id] * int(keep.sum()))
        window_end_times.append(timestamps[ends[keep]])
        observed_fractions.append(masks.mean(axis=1))
    return {
        "manifest": manifest,
        "features": np.concatenate(feature_blocks, axis=0),
        "target": np.concatenate(labels_all, axis=0),
        "recording_id": np.asarray(recording_ids, dtype=object),
        "window_end_time": np.concatenate(window_end_times, axis=0),
        "observed_fraction": np.concatenate(observed_fractions, axis=0),
    }


def event_observation_fractions(home: dict[str, object], home_events):
    recording_id = np.asarray(home["recording_id"])
    window_end = np.asarray(home["window_end_time"])
    observed_fraction = np.asarray(home["observed_fraction"])
    rows = []
    for event in home_events.itertuples(index=False):
        mask = (
            (recording_id == event.recording_id)
            & (window_end >= event.start_time_s)
            & (window_end < event.end_time_s + POST_EVENT_SECONDS)
        )
        rows.append(
            {
                "event_key": (
                    f"{event.recording_id}@{float(event.start_time_s):.6f}"
                ),
                "event_observed_fraction": float(
                    observed_fraction[mask].mean()
                ),
            }
        )
    frame = pd.DataFrame(rows)
    frame["observation_stratum"] = pd.cut(
        frame["event_observed_fraction"],
        bins=[-np.inf, 0.5, 0.75, np.inf],
        labels=["<50%", "50%-75%", ">75%"],
        right=False,
    )
    return frame


def main() -> None:
    args = parse_args()
    variants = tuple(
        value.strip() for value in args.variants.split(",") if value.strip()
    )
    if set(variants) - set(VARIANTS):
        raise ValueError("Unknown representation variant")
    weights = tuple(
        float(value)
        for value in args.calibration_weights.split(",")
        if value.strip()
    )
    nested.POST_EVENT_SECONDS = POST_EVENT_SECONDS
    event_frame = pd.read_csv(EVENT_SUMMARY, encoding="utf-8-sig")
    recording_frame = pd.read_csv(
        RECORDING_SUMMARY,
        encoding="utf-8-sig",
    )
    home_events = event_frame.loc[
        event_frame["dataset"] == "mm-ADL-Home"
    ]
    if args.dry_run:
        for variant in variants:
            source = load_variant("mm-ADL", event_frame, variant)
            target = load_variant("mm-ADL-Home", event_frame, variant)
            print(
                variant,
                source["features"].shape,
                target["features"].shape,
                flush=True,
            )
        return
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Output directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    fold_rows = []
    event_rows = []
    false_alarm_rows = []
    recipe_rows = []
    window_rows = []
    scores_by_variant = {}
    targets_by_variant = {}
    for variant in variants:
        source = load_variant("mm-ADL", event_frame, variant)
        target = load_variant("mm-ADL-Home", event_frame, variant)
        if args.max_source_windows and len(source["target"]) > args.max_source_windows:
            rng = np.random.default_rng(42)
            selected = np.sort(
                rng.choice(
                    len(source["target"]),
                    args.max_source_windows,
                    replace=False,
                )
            )
            for key in (
                "features",
                "target",
                "recording_id",
                "window_end_time",
                "observed_fraction",
            ):
                source[key] = source[key][selected]
        print(
            variant,
            source["features"].shape,
            target["features"].shape,
            flush=True,
        )
        manifest = target["manifest"].copy()
        durations = (
            manifest.set_index("recording_id")["grid_frames"] / 20.0
        ).to_dict()
        recording_id = np.asarray(target["recording_id"])
        target_features = np.asarray(target["features"])
        target_labels = np.asarray(target["target"])
        target_window_end = np.asarray(target["window_end_time"])
        subjects = sorted(manifest["subject_id"].unique())
        if args.max_folds:
            subjects = subjects[: args.max_folds]
        variant_scores = []
        variant_targets = []
        for subject in subjects:
            test_ids = manifest.loc[
                manifest["subject_id"] == subject,
                "recording_id",
            ].tolist()
            donors = [
                value
                for value in sorted(manifest["subject_id"].unique())
                if value != subject
            ]
            calibration_ids = []
            validation_ids = []
            for donor in donors:
                donor_rows = manifest.loc[
                    manifest["subject_id"] == donor
                ]
                calibration_id = next(
                    row.recording_id
                    for row in donor_rows.itertuples(index=False)
                    if len(
                        home_events.loc[
                            home_events["recording_id"] == row.recording_id
                        ]
                    )
                    >= 10
                )
                calibration_ids.append(calibration_id)
                validation_ids.extend(
                    row.recording_id
                    for row in donor_rows.itertuples(index=False)
                    if row.recording_id != calibration_id
                )
            calibration_mask = np.isin(recording_id, calibration_ids)
            validation_mask = np.isin(recording_id, validation_ids)
            test_mask = np.isin(recording_id, test_ids)
            test_events = home_events.loc[
                home_events["recording_id"].isin(test_ids)
            ].sort_values(["recording_id", "start_time_s"])
            validation_events = home_events.loc[
                home_events["recording_id"].isin(validation_ids)
            ]
            validation_lookup = {
                key: group.sort_values("start_time_s")
                for key, group in validation_events.groupby("recording_id")
            }
            test_lookup = {
                key: group.sort_values("start_time_s")
                for key, group in test_events.groupby("recording_id")
            }
            validation_hours = sum(
                durations[value] for value in validation_ids
            ) / 3600.0
            test_hours = sum(durations[value] for value in test_ids) / 3600.0
            train_features = np.concatenate(
                [source["features"], target_features[calibration_mask]]
            )
            train_target = np.concatenate(
                [source["target"], target_labels[calibration_mask]]
            )
            candidates = []
            for weight in weights:
                sample_weight = np.ones(len(train_target), dtype=np.float32)
                sample_weight[-int(calibration_mask.sum()) :] = weight
                (validation_scores, test_scores), _ = fit_predict_many(
                    "hgb",
                    train_features,
                    train_target,
                    sample_weight,
                    (
                        target_features[validation_mask],
                        target_features[test_mask],
                    ),
                )
                validation_predictions = pd.DataFrame(
                    {
                        "recording_id": recording_id[validation_mask],
                        "window_end_time": target_window_end[validation_mask],
                        "score": validation_scores,
                    }
                )
                test_predictions = pd.DataFrame(
                    {
                        "recording_id": recording_id[test_mask],
                        "window_end_time": target_window_end[test_mask],
                        "score": test_scores,
                    }
                )
                validation_grid = nested.evaluate_grid(
                    validation_predictions,
                    validation_lookup,
                    validation_hours,
                )
                test_grid = nested.evaluate_grid(
                    test_predictions,
                    test_lookup,
                    test_hours,
                )
                validation_grid["calibration_weight"] = weight
                candidates.append(
                    {
                        "weight": weight,
                        "validation_grid": validation_grid,
                        "test_grid": test_grid,
                        "test_predictions": test_predictions,
                    }
                )
            combined = pd.concat(
                [item["validation_grid"] for item in candidates],
                ignore_index=True,
            )
            selected = select_rule(
                combined,
                args.donor_budget,
                "point",
                int(len(validation_events)),
            )
            if selected is None:
                raise ValueError(
                    f"{variant}/{subject}: no rule at "
                    f"{args.donor_budget:g}/hour"
                )
            weight = float(selected["calibration_weight"])
            candidate = next(
                item for item in candidates if item["weight"] == weight
            )
            exact = exact_result(candidate["test_grid"], selected)
            metrics, decoded_events, decoded_false = decode_test_predictions(
                candidate["test_predictions"],
                test_events,
                test_hours,
                selected,
                "hgb",
                subject,
                args.donor_budget,
                weight,
            )
            if (
                metrics["detected_events"] != int(exact["detected_events"])
                or metrics["false_alarm_episodes"]
                != int(exact["false_alarm_episodes"])
            ):
                raise ValueError(f"{variant}/{subject}: decoding mismatch")
            labels = target_labels[test_mask]
            scores = candidate["test_predictions"]["score"].to_numpy()
            window_rows.append(
                {
                    "variant": variant,
                    "test_subject": subject,
                    "window_auroc": roc_auc_score(labels, scores),
                    "window_auprc": average_precision_score(labels, scores),
                    "windows": len(labels),
                }
            )
            variant_scores.append(scores)
            variant_targets.append(labels)
            fold_rows.append(
                {
                    "variant": variant,
                    "test_subject": subject,
                    "calibration_weight": weight,
                    "threshold": float(selected["threshold"]),
                    "smooth_windows": int(selected["smooth_windows"]),
                    "min_alarm_windows": int(selected["min_alarm_windows"]),
                    "events": int(len(test_events)),
                    "test_hours": test_hours,
                    "windows": len(labels),
                    **{
                        key: value
                        for key, value in metrics.items()
                        if key not in {"test_hours", "events"}
                    },
                }
            )
            event_rows.extend(
                {"variant": variant, **row} for row in decoded_events
            )
            false_alarm_rows.extend(
                {"variant": variant, **row} for row in decoded_false
            )
            recipe_rows.append(
                {
                    "variant": variant,
                    "test_subject": subject,
                    "calibration_weight": weight,
                    **selected.to_dict(),
                }
            )
        scores_by_variant[variant] = np.concatenate(variant_scores)
        targets_by_variant[variant] = np.concatenate(variant_targets)

    folds = pd.DataFrame(fold_rows)
    events = pd.DataFrame(event_rows)
    false_alarms = pd.DataFrame(false_alarm_rows)
    recipes = pd.DataFrame(recipe_rows)
    windows = pd.DataFrame(window_rows)
    event_observations = event_observation_fractions(target, home_events)
    events = events.merge(
        event_observations,
        on="event_key",
        how="left",
        validate="many_to_one",
    )
    strata = (
        events.groupby(
            ["variant", "observation_stratum"],
            observed=True,
        )
        .agg(
            events=("event_key", "size"),
            detected_events=("detected", "sum"),
        )
        .reset_index()
    )
    strata["event_recall"] = (
        strata["detected_events"] / strata["events"]
    )
    summary_rows = []
    for variant in variants:
        group = folds.loc[folds["variant"] == variant]
        summary_rows.append(
            {
                "variant": variant,
                "events": int(group["events"].sum()),
                "detected_events": int(group["detected_events"].sum()),
                "event_recall": (
                    group["detected_events"].sum()
                    / group["events"].sum()
                ),
                "false_alarm_episodes": int(
                    group["false_alarm_episodes"].sum()
                ),
                "test_hours": float(group["test_hours"].sum()),
                "false_alarms_per_hour": (
                    group["false_alarm_episodes"].sum()
                    / group["test_hours"].sum()
                ),
                "window_auroc": roc_auc_score(
                    targets_by_variant[variant],
                    scores_by_variant[variant],
                ),
                "window_auprc": average_precision_score(
                    targets_by_variant[variant],
                    scores_by_variant[variant],
                ),
            }
        )
    summary = pd.DataFrame(summary_rows)
    folds.to_csv(args.output / "folds.csv", index=False, encoding="utf-8-sig")
    events.to_csv(args.output / "events.csv", index=False, encoding="utf-8-sig")
    false_alarms.to_csv(
        args.output / "false_alarms.csv",
        index=False,
        encoding="utf-8-sig",
    )
    recipes.to_csv(
        args.output / "recipes.csv",
        index=False,
        encoding="utf-8-sig",
    )
    windows.to_csv(
        args.output / "window_metrics.csv",
        index=False,
        encoding="utf-8-sig",
    )
    strata.to_csv(
        args.output / "observation_stratum_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary.to_csv(
        args.output / "summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    (args.output / "metadata.json").write_text(
        json.dumps(
            {
                "model": "hgb",
                "post_event_seconds": POST_EVENT_SECONDS,
                "window_frames": WINDOW_FRAMES,
                "stride_frames": STRIDE_FRAMES,
                "variants": list(variants),
                "calibration_weights": list(weights),
                "donor_budget": args.donor_budget,
                "observation_strata": ["<50%", "50%-75%", ">75%"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(strata.to_string(index=False))


if __name__ == "__main__":
    main()
