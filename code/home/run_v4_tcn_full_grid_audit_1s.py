"""Audit TCN decoding on all candidate windows versus retained windows.

The TCN model and alarm rules are frozen from the backward main TCN run.
For each held-out Home subject, the model is retrained with the selected
calibration weight, then retained labelled windows and all 40-frame/4-frame
stride Home candidate windows are decoded separately.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import run_v4_tcn_nested_1s as tcn
from run_mmadl_rf_baseline import EXPERIMENT_ROOT, WINDOW_FRAMES
from run_v3_classifier_benchmark_1s import decode_test_predictions


ROOT = Path(__file__).resolve().parents[2]
POST_EVENT_SECONDS = 1.0
STRIDE_FRAMES = 4
SEED = 42
DEFAULT_OUTPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v4_tcn_full_grid_audit_1s_backward"
)
DEFAULT_MAIN = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v4_tcn_nested_1s_backward"
)


def load_all_sequence_windows(dataset: str, event_frame: pd.DataFrame):
    manifest = pd.read_csv(tcn.MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == dataset].copy()
    features = []
    masks = []
    targets = []
    recording_ids = []
    window_end_times = []
    for item in manifest.itertuples(index=False):
        with np.load(
            tcn.SEQUENCE_ROOT / dataset / f"{item.recording_id}.npz"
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
        recording_events = event_frame.loc[
            event_frame["recording_id"] == item.recording_id
        ]
        for event in recording_events.itertuples(index=False):
            extended_positive |= (
                (timestamps >= event.start_time_s)
                & (timestamps < event.end_time_s + POST_EVENT_SECONDS)
            )
        extended_binary = np.full(len(timestamps), -1, dtype=np.int8)
        extended_binary[base_binary == 0] = 0
        extended_binary[extended_positive] = 1
        indices = starts[:, None] + np.arange(
            WINDOW_FRAMES, dtype=np.int64
        )[None, :]
        features.append(
            frame_features[indices].transpose(0, 2, 1)
        )
        masks.append(observed[indices][:, None, :].astype(np.float32))
        targets.append(extended_binary[ends].astype(np.float32))
        recording_ids.extend([item.recording_id] * len(starts))
        window_end_times.append(timestamps[ends])
    return {
        "manifest": manifest,
        "features": np.concatenate(features, axis=0),
        "masks": np.concatenate(masks, axis=0),
        "target": np.concatenate(targets, axis=0),
        "recording_id": np.asarray(recording_ids, dtype=object),
        "window_end_time": np.concatenate(window_end_times, axis=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--main", type=Path, default=DEFAULT_MAIN)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = tcn.choose_device("auto")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    tcn.nested.POST_EVENT_SECONDS = POST_EVENT_SECONDS
    event_frame = pd.read_csv(tcn.EVENT_SUMMARY, encoding="utf-8-sig")
    source = tcn.load_sequence_windows("mm-ADL", event_frame)
    target = tcn.load_sequence_windows("mm-ADL-Home", event_frame)
    target_all = load_all_sequence_windows(
        "mm-ADL-Home", event_frame
    )
    mean, std = tcn.fit_feature_standardizer(
        source["features"], source["masks"]
    )
    source_features = tcn.standardize_features(
        source["features"], source["masks"], mean, std
    )
    target_features = tcn.standardize_features(
        target["features"], target["masks"], mean, std
    )
    target_all_features = tcn.standardize_features(
        target_all["features"], target_all["masks"], mean, std
    )
    source_x = torch.from_numpy(source_features).to(device)
    source_y = torch.from_numpy(source["target"]).to(device)
    home_x = torch.from_numpy(target_features).to(device)
    home_y = torch.from_numpy(target["target"]).to(device)
    home_all_x = torch.from_numpy(target_all_features).to(device)
    recording_id = np.asarray(target["recording_id"], dtype=object)
    all_recording_id = np.asarray(
        target_all["recording_id"], dtype=object
    )
    target_window_end = np.asarray(
        target["window_end_time"], dtype=float
    )
    all_window_end = np.asarray(
        target_all["window_end_time"], dtype=float
    )
    home_events = event_frame.loc[
        event_frame["dataset"] == "mm-ADL-Home"
    ]
    manifest = target["manifest"].copy()
    duration_lookup = (
        manifest.set_index("recording_id")["grid_frames"] / 20.0
    ).to_dict()
    folds = pd.read_csv(
        args.main / "folds.csv", encoding="utf-8-sig"
    )
    train_args = argparse.Namespace(
        seed=SEED,
        channels=32,
        dropout=0.2,
        learning_rate=1.0e-3,
        weight_decay=1.0e-4,
        epochs=6,
        batch_size=512,
    )
    rows = []
    full_rows = []
    retained_rows = []
    for fold in folds.itertuples(index=False):
        fold_values = fold._asdict()
        subject = fold.test_subject
        weight = float(fold.calibration_weight)
        test_ids = manifest.loc[
            manifest["subject_id"] == subject, "recording_id"
        ].tolist()
        calibration_ids = [
            value
            for value in str(fold.calibration_recordings).split(";")
            if value
        ]
        calibration_mask = np.isin(recording_id, calibration_ids)
        test_mask = np.isin(recording_id, test_ids)
        all_test_mask = np.isin(all_recording_id, test_ids)
        test_events = home_events.loc[
            home_events["recording_id"].isin(test_ids)
        ].sort_values(["recording_id", "start_time_s"])
        test_hours = sum(
            duration_lookup[recording] for recording in test_ids
        ) / 3600.0
        calibration_x = home_x[
            torch.from_numpy(calibration_mask).to(device)
        ]
        calibration_y = home_y[
            torch.from_numpy(calibration_mask).to(device)
        ]
        train_x = torch.cat([source_x, calibration_x], dim=0)
        train_y = torch.cat([source_y, calibration_y], dim=0)
        train_weights = torch.ones_like(train_y)
        train_weights[-len(calibration_y) :] = weight
        model, train_seconds, parameter_count, temperature, bias = (
            tcn.train_model(
                train_x,
                train_y,
                train_weights,
                train_args,
                device,
                subject,
            )
        )
        validation_ret_logits = tcn.predict_logits(
            model,
            home_x[torch.from_numpy(test_mask).to(device)],
            512,
        )
        full_logits = tcn.predict_logits(
            model,
            home_all_x[torch.from_numpy(all_test_mask).to(device)],
            512,
        )
        retained_scores = tcn.calibrated_probabilities(
            validation_ret_logits, temperature, bias
        )
        full_scores = tcn.calibrated_probabilities(
            full_logits, temperature, bias
        )
        retained_predictions = pd.DataFrame(
            {
                "recording_id": recording_id[test_mask],
                "window_end_time": target_window_end[test_mask],
                "score": retained_scores,
            }
        )
        full_predictions = pd.DataFrame(
            {
                "recording_id": all_recording_id[all_test_mask],
                "window_end_time": all_window_end[all_test_mask],
                "score": full_scores,
            }
        )
        for label, predictions, store in (
            ("retained", retained_predictions, retained_rows),
            ("full_grid", full_predictions, full_rows),
        ):
            (args.output / label).mkdir(parents=True, exist_ok=True)
            metrics, decoded_events, decoded_false = (
                decode_test_predictions(
                    predictions,
                    test_events,
                    test_hours,
                    fold_values,
                    "tcn",
                    subject,
                    float(fold.donor_budget),
                    weight,
                )
            )
            row = {
                "setting": label,
                "test_subject": subject,
                "calibration_weight": weight,
                "threshold": float(fold.threshold),
                "smooth_windows": int(fold.smooth_windows),
                "min_alarm_windows": int(fold.min_alarm_windows),
                "train_seconds": train_seconds,
                "parameter_count": parameter_count,
                **metrics,
            }
            rows.append(row)
            store.append(row)
            predictions.to_csv(
                args.output / label / f"{subject}.csv",
                index=False,
                encoding="utf-8-sig",
            )
        print(
            f"{subject}: retained={fold.detected_events}/"
            f"{fold.events}, full windows written",
            flush=True,
        )
    folds_out = pd.DataFrame(rows)
    folds_out.to_csv(
        args.output / "folds_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    summary = (
        folds_out.groupby("setting", as_index=False)
        .agg(
            events=("events", "sum"),
            detected_events=("detected_events", "sum"),
            false_alarm_episodes=("false_alarm_episodes", "sum"),
            test_hours=("test_hours", "sum"),
        )
    )
    summary["event_recall"] = (
        summary["detected_events"] / summary["events"]
    )
    summary["false_alarms_per_hour"] = (
        summary["false_alarm_episodes"] / summary["test_hours"]
    )
    summary.to_csv(
        args.output / "summary_audit.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metadata = {
        "model": "tcn",
        "budget": 2.0,
        "selected_rules_from": str(args.main),
        "comparison": ["retained", "full_grid"],
        "device": str(device),
        "seed": SEED,
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
