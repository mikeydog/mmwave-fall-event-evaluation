from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import run_mmadl_hgb_geometry_nested as nested
from run_mmadl_hgb_geometry_nested import EVENT_SUMMARY, RECORDING_SUMMARY
from run_mmadl_rf_baseline import EXPERIMENT_ROOT, WINDOW_FRAMES
from run_v3_classifier_benchmark_1s import (
    decode_test_predictions,
    enumerated_cluster_interval,
    exact_result,
    select_rule,
    wilson_interval,
)


ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_ROOT = ROOT / "02_Data" / "mmadl" / "geometry_sequences_backward"
MANIFEST = EXPERIMENT_ROOT / "mmadl_sequence_manifest.csv"
POST_EVENT_SECONDS = 1.0
STRIDE_FRAMES = 4
SEED = 42


class CausalConv1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int,
    ) -> None:
        super().__init__()
        self.padding = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            dilation=dilation,
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = nn.functional.pad(values, (self.padding, 0))
        return self.conv(values)


class DilatedBlock(nn.Module):
    def __init__(
        self,
        channels: int,
        dilation: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, 3, dilation)
        self.norm1 = nn.GroupNorm(4, channels)
        self.conv2 = CausalConv1d(channels, channels, 3, dilation)
        self.norm2 = nn.GroupNorm(4, channels)
        self.activation = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        residual = values
        values = self.dropout(self.activation(self.norm1(self.conv1(values))))
        values = self.dropout(self.activation(self.norm2(self.conv2(values))))
        return values + residual


class TCNClassifier(nn.Module):
    def __init__(
        self,
        input_channels: int = 31,
        channels: int = 32,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            CausalConv1d(input_channels, channels, 3, 1),
            nn.GroupNorm(4, channels),
            nn.GELU(),
        )
        self.blocks = nn.Sequential(
            *[
                DilatedBlock(channels, dilation, dropout)
                for dilation in (1, 2, 4, 8)
            ]
        )
        self.head = nn.Sequential(
            nn.Linear(channels * 2, channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(channels, 1),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        values = self.blocks(self.stem(values))
        pooled = torch.cat(
            [values.mean(dim=-1), values.amax(dim=-1)],
            dim=1,
        )
        return self.head(pooled).squeeze(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration-weights", default="1,3,10,30")
    parser.add_argument("--donor-budget", type=float, default=2.0)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-folds", type=int)
    parser.add_argument("--max-source-windows", type=int)
    parser.add_argument("--save-diagnostics", action="store_true")
    parser.add_argument("--allow-no-rule", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def load_sequence_windows(dataset: str, event_frame: pd.DataFrame):
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == dataset].copy()
    features = []
    masks = []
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
        labels = extended_binary[ends]
        invalid_prefix = np.concatenate(
            ([0], np.cumsum(~frame_valid, dtype=np.int64))
        )
        window_invalid = invalid_prefix[ends + 1] - invalid_prefix[starts]
        keep = (labels >= 0) & (window_invalid == 0)
        kept_starts = starts[keep]
        indices = kept_starts[:, None] + np.arange(
            WINDOW_FRAMES,
            dtype=np.int64,
        )[None, :]
        windows = frame_features[indices].transpose(0, 2, 1)
        mask_windows = observed[indices][:, None, :].astype(np.float32)
        features.append(windows)
        masks.append(mask_windows)
        targets.append(labels[keep].astype(np.float32))
        recording_ids.extend([item.recording_id] * int(keep.sum()))
        window_end_times.append(timestamps[ends[keep]])
    return {
        "manifest": manifest,
        "features": np.concatenate(features, axis=0),
        "masks": np.concatenate(masks, axis=0),
        "target": np.concatenate(targets, axis=0),
        "recording_id": np.asarray(recording_ids, dtype=object),
        "window_end_time": np.concatenate(window_end_times, axis=0),
    }


def fit_feature_standardizer(features: np.ndarray, masks: np.ndarray):
    count = masks.sum(axis=(0, 2), dtype=np.float64)
    count = np.maximum(count, 1.0)
    total = (features * masks).sum(axis=(0, 2), dtype=np.float64)
    square = (np.square(features) * masks).sum(
        axis=(0, 2),
        dtype=np.float64,
    )
    mean = total / count
    variance = np.maximum(square / count - np.square(mean), 0.0)
    std = np.sqrt(variance)
    std[std < 1e-6] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def standardize_features(
    features: np.ndarray,
    masks: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    result = np.empty(
        (len(features), features.shape[1] + 1, features.shape[2]),
        dtype=np.float32,
    )
    chunk_size = 4096
    for start in range(0, len(features), chunk_size):
        end = min(start + chunk_size, len(features))
        chunk_mask = masks[start:end]
        chunk = (features[start:end] - mean[None, :, None]) / std[
            None, :, None
        ]
        result[start:end, : features.shape[1], :] = chunk * chunk_mask
        result[start:end, -1:, :] = chunk_mask
    return result


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


@torch.inference_mode()
def predict_logits(
    model: nn.Module,
    features: torch.Tensor,
    batch_size: int,
) -> np.ndarray:
    model.eval()
    output = []
    for start in range(0, len(features), batch_size):
        logits = model(features[start : start + batch_size])
        output.append(logits.float().cpu())
    return torch.cat(output).numpy()


def calibrated_probabilities(
    logits: np.ndarray,
    temperature: float,
    bias: float,
) -> np.ndarray:
    values = logits / max(temperature, 1e-4) + bias
    return 1.0 / (1.0 + np.exp(-values))


def fit_train_calibrator(
    model: nn.Module,
    features: torch.Tensor,
    target: torch.Tensor,
    sample_weights: torch.Tensor,
    batch_size: int,
) -> tuple[float, float]:
    logits = torch.from_numpy(
        predict_logits(model, features, batch_size)
    ).to(target.device)
    log_temperature = torch.zeros((), dtype=torch.float32, device=target.device)
    bias = torch.zeros((), dtype=torch.float32, device=target.device)
    log_temperature.requires_grad_(True)
    bias.requires_grad_(True)
    optimizer = torch.optim.LBFGS(
        [log_temperature, bias],
        lr=0.1,
        max_iter=80,
        tolerance_grad=1e-8,
        tolerance_change=1e-10,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        calibrated = logits / torch.exp(log_temperature) + bias
        losses = nn.functional.binary_cross_entropy_with_logits(
            calibrated,
            target,
            reduction="none",
        )
        loss = (losses * sample_weights).sum() / sample_weights.sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return (
        float(torch.exp(log_temperature).item()),
        float(bias.item()),
    )


def train_model(
    train_features: torch.Tensor,
    train_target: torch.Tensor,
    train_weights: torch.Tensor,
    args: argparse.Namespace,
    device: torch.device,
    label: str,
) -> tuple[nn.Module, float, int, float, float]:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = TCNClassifier(
        input_channels=int(train_features.shape[1]),
        channels=args.channels,
        dropout=args.dropout,
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    positives = float(train_target.sum().item())
    negatives = float(len(train_target) - positives)
    pos_weight = torch.tensor(
        max(negatives / max(positives, 1.0), 1.0),
        device=device,
    )
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=pos_weight,
        reduction="none",
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(
            len(train_features),
            device=device,
        )
        running_loss = 0.0
        seen = 0
        for start in range(0, len(permutation), args.batch_size):
            indices = permutation[start : start + args.batch_size]
            batch_features = train_features[indices]
            batch_target = train_target[indices]
            batch_weights = train_weights[indices]
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch_features)
            losses = criterion(logits, batch_target)
            loss = (losses * batch_weights).sum() / batch_weights.sum()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(indices)
            seen += len(indices)
        print(
            f"{label} epoch={epoch}/{args.epochs} "
            f"loss={running_loss / max(seen, 1):.5f}",
            flush=True,
        )
    temperature, bias = fit_train_calibrator(
        model,
        train_features,
        train_target,
        train_weights,
        args.batch_size,
    )
    print(
        f"{label} calibration temperature={temperature:.4f} bias={bias:.4f}",
        flush=True,
    )
    return (
        model,
        time.perf_counter() - started,
        parameter_count,
        temperature,
        bias,
    )


def build_summary(
    folds: pd.DataFrame,
    events: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    subject_folds = (
        folds.groupby("test_subject", as_index=False)
        .agg(
            events=("events", "sum"),
            detected_events=("detected_events", "sum"),
            false_alarm_episodes=("false_alarm_episodes", "sum"),
            test_hours=("test_hours", "sum"),
            median_detection_delay_s=("median_detection_delay_s", "median"),
            median_decision_delay_s=("median_decision_delay_s", "median"),
        )
    )
    subject_folds["event_recall"] = (
        subject_folds["detected_events"] / subject_folds["events"]
    )
    subject_folds["false_alarms_per_hour"] = (
        subject_folds["false_alarm_episodes"]
        / subject_folds["test_hours"]
    )
    recall_interval = enumerated_cluster_interval(
        subject_folds,
        "event_recall",
    )
    false_interval = enumerated_cluster_interval(
        subject_folds,
        "false_alarms_per_hour",
    )
    detected = int(folds["detected_events"].sum())
    total_events = int(folds["events"].sum())
    false_count = int(folds["false_alarm_episodes"].sum())
    total_hours = float(folds["test_hours"].sum())
    reported_events = events.loc[events["detected"]]
    pooled = pd.DataFrame(
        [
            {
                "model": "tcn",
                "test_subjects": int(folds["test_subject"].nunique()),
                "test_recordings": int(folds["test_recordings"].sum()),
                "events": total_events,
                "detected_events": detected,
                "event_recall": detected / total_events,
                "event_recall_wilson_95ci_low": wilson_interval(
                    detected,
                    total_events,
                )[0],
                "event_recall_wilson_95ci_high": wilson_interval(
                    detected,
                    total_events,
                )[1],
                "event_recall_subject_cluster_pct_low": recall_interval[0],
                "event_recall_subject_cluster_pct_high": recall_interval[1],
                "false_alarm_episodes": false_count,
                "test_hours": total_hours,
                "false_alarms_per_hour": false_count / total_hours,
                "false_alarms_per_hour_subject_cluster_pct_low": (
                    false_interval[0]
                ),
                "false_alarms_per_hour_subject_cluster_pct_high": (
                    false_interval[1]
                ),
                "median_candidate_delay_s": float(
                    reported_events["detection_delay_s"].median()
                ),
                "median_decision_delay_s": float(
                    reported_events["decision_delay_s"].median()
                ),
            }
        ]
    )
    return subject_folds, pooled


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = choose_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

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
    source = load_sequence_windows("mm-ADL", event_frame)
    target = load_sequence_windows("mm-ADL-Home", event_frame)
    if args.max_source_windows and len(source["target"]) > args.max_source_windows:
        rng = np.random.default_rng(args.seed)
        selected = np.sort(
            rng.choice(
                len(source["target"]),
                size=args.max_source_windows,
                replace=False,
            )
        )
        for key in (
            "features",
            "masks",
            "target",
            "recording_id",
            "window_end_time",
        ):
            source[key] = source[key][selected]

    mean, std = fit_feature_standardizer(
        source["features"],
        source["masks"],
    )
    source_features = standardize_features(
        source["features"],
        source["masks"],
        mean,
        std,
    )
    target_features = standardize_features(
        target["features"],
        target["masks"],
        mean,
        std,
    )
    print(
        json.dumps(
            {
                "device": str(device),
                "source_windows": len(source["target"]),
                "target_windows": len(target["target"]),
                "input_shape": list(source_features.shape[1:]),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    probe = TCNClassifier(
        input_channels=source_features.shape[1],
        channels=args.channels,
        dropout=args.dropout,
    )
    parameter_count = sum(p.numel() for p in probe.parameters())
    print(f"tcn_parameters={parameter_count}", flush=True)
    if args.dry_run:
        return

    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Output directory is not empty: {args.output}")
    args.output.mkdir(parents=True, exist_ok=True)

    source_x = torch.from_numpy(source_features).to(device)
    home_x = torch.from_numpy(target_features).to(device)
    source_y = torch.from_numpy(source["target"]).to(device)
    home_y = torch.from_numpy(target["target"]).to(device)
    recording_id = np.asarray(target["recording_id"], dtype=object)
    home_events = event_frame.loc[event_frame["dataset"] == "mm-ADL-Home"]
    home_recordings = recording_frame.loc[
        recording_frame["dataset"] == "mm-ADL-Home"
    ]
    duration_lookup = (
        target["manifest"].set_index("recording_id")["grid_frames"] / 20.0
    ).to_dict()
    manifest = target["manifest"].copy()
    subjects = sorted(manifest["subject_id"].unique())
    if args.max_folds:
        subjects = subjects[: args.max_folds]

    fold_rows = []
    event_rows = []
    false_alarm_rows = []
    recipe_rows = []
    calibrator_rows = []
    for subject in subjects:
        test_ids = manifest.loc[
            manifest["subject_id"] == subject,
            "recording_id",
        ].tolist()
        donors = [value for value in sorted(manifest["subject_id"].unique()) if value != subject]
        calibration_ids = []
        validation_ids = []
        for donor in donors:
            donor_rows = manifest.loc[manifest["subject_id"] == donor]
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
        validation_events = home_events.loc[
            home_events["recording_id"].isin(validation_ids)
        ]
        test_events = home_events.loc[
            home_events["recording_id"].isin(test_ids)
        ].sort_values(["recording_id", "start_time_s"])
        validation_lookup = {
            recording: group.sort_values("start_time_s")
            for recording, group in validation_events.groupby("recording_id")
        }
        test_lookup = {
            recording: group.sort_values("start_time_s")
            for recording, group in test_events.groupby("recording_id")
        }
        validation_hours = sum(
            duration_lookup[recording] for recording in validation_ids
        ) / 3600.0
        test_hours = sum(
            duration_lookup[recording] for recording in test_ids
        ) / 3600.0
        calibration_x = home_x[
            torch.from_numpy(calibration_mask).to(device)
        ]
        calibration_y = home_y[
            torch.from_numpy(calibration_mask).to(device)
        ]
        validation_x = home_x[torch.from_numpy(validation_mask).to(device)]
        test_x = home_x[torch.from_numpy(test_mask).to(device)]
        validation_window_end = np.asarray(target["window_end_time"])[
            validation_mask
        ]
        test_window_end = np.asarray(target["window_end_time"])[test_mask]
        candidates = []
        for weight in weights:
            train_x = torch.cat([source_x, calibration_x], dim=0)
            train_y = torch.cat([source_y, calibration_y], dim=0)
            train_weights = torch.ones_like(train_y)
            train_weights[-len(calibration_y) :] = weight
            (
                model,
                train_seconds,
                parameter_count,
                temperature,
                bias,
            ) = train_model(
                train_x,
                train_y,
                train_weights,
                args,
                device,
                f"{subject}/weight={weight:g}",
            )
            validation_logits = predict_logits(
                model,
                validation_x,
                args.batch_size,
            )
            test_logits = predict_logits(
                model,
                test_x,
                args.batch_size,
            )
            validation_scores = calibrated_probabilities(
                validation_logits,
                temperature,
                bias,
            )
            test_scores = calibrated_probabilities(
                test_logits,
                temperature,
                bias,
            )
            validation_predictions = pd.DataFrame(
                {
                    "recording_id": recording_id[validation_mask],
                    "window_end_time": validation_window_end,
                    "score": validation_scores,
                }
            )
            test_predictions = pd.DataFrame(
                {
                    "recording_id": recording_id[test_mask],
                    "window_end_time": test_window_end,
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
            if args.save_diagnostics:
                diagnostic_dir = (
                    args.output / "diagnostics" / subject / f"weight_{weight:g}"
                )
                diagnostic_dir.mkdir(parents=True, exist_ok=True)
                validation_predictions.to_csv(
                    diagnostic_dir / "validation_predictions.csv",
                    index=False,
                    encoding="utf-8-sig",
                )
                validation_grid.to_csv(
                    diagnostic_dir / "validation_grid.csv",
                    index=False,
                    encoding="utf-8-sig",
                )
            candidates.append(
                {
                    "weight": weight,
                    "validation_grid": validation_grid,
                    "test_grid": test_grid,
                    "predictions": test_predictions,
                    "train_seconds": train_seconds,
                    "parameters": parameter_count,
                    "temperature": temperature,
                    "bias": bias,
                }
            )
            calibrator_rows.append(
                {
                    "test_subject": subject,
                    "calibration_weight": weight,
                    "temperature": temperature,
                    "bias": bias,
                }
            )
            del train_x, train_y, train_weights, model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        combined_grid = pd.concat(
            [candidate["validation_grid"] for candidate in candidates],
            ignore_index=True,
        )
        selected = select_rule(
            combined_grid,
            args.donor_budget,
            "point",
            int(len(validation_events)),
        )
        if selected is None:
            diagnostic_dir = args.output / "diagnostics" / subject
            diagnostic_dir.mkdir(parents=True, exist_ok=True)
            combined_grid.to_csv(
                diagnostic_dir / "no_eligible_rule_grid.csv",
                index=False,
                encoding="utf-8-sig",
            )
            lowest = combined_grid.sort_values(
                ["false_alarms_per_hour", "event_recall"],
                ascending=[True, False],
            ).head(20)
            print(
                lowest.to_string(index=False),
                flush=True,
            )
            if args.allow_no_rule:
                print(
                    f"{subject}: no eligible rule at "
                    f"{args.donor_budget:g}/hour; diagnostics saved",
                    flush=True,
                )
                return
            raise ValueError(
                f"{subject}: no TCN rule at {args.donor_budget:g}/hour"
            )
        weight = float(selected["calibration_weight"])
        candidate = next(
            value for value in candidates if value["weight"] == weight
        )
        exact = exact_result(candidate["test_grid"], selected)
        metrics, decoded_events, decoded_false = decode_test_predictions(
            candidate["predictions"],
            test_events,
            test_hours,
            selected,
            "tcn",
            subject,
            args.donor_budget,
            weight,
        )
        if (
            metrics["detected_events"] != int(exact["detected_events"])
            or metrics["false_alarm_episodes"]
            != int(exact["false_alarm_episodes"])
        ):
            raise ValueError(f"{subject}: detailed decoding mismatch")
        prediction_dir = args.output / "predictions" / subject
        prediction_dir.mkdir(parents=True, exist_ok=True)
        candidate["predictions"].to_csv(
            prediction_dir / "test.csv",
            index=False,
            encoding="utf-8-sig",
        )
        fold_rows.append(
            {
                "model": "tcn",
                "test_subject": subject,
                "donor_budget": args.donor_budget,
                "calibration_weight": weight,
                **selected.to_dict(),
                "calibration_recordings": ";".join(calibration_ids),
                "validation_recordings": ";".join(validation_ids),
                "test_recordings": len(test_ids),
                "train_seconds": candidate["train_seconds"],
                "parameter_count": candidate["parameters"],
                **metrics,
            }
        )
        recipe_rows.append(
            {
                "test_subject": subject,
                "donor_budget": args.donor_budget,
                "calibration_weight": weight,
                **selected.to_dict(),
            }
        )
        event_rows.extend(decoded_events)
        false_alarm_rows.extend(decoded_false)
        print(f"finished {subject}", flush=True)
        del candidates
        if device.type == "cuda":
            torch.cuda.empty_cache()

    folds = pd.DataFrame(fold_rows)
    events = pd.DataFrame(event_rows)
    false_alarms = pd.DataFrame(false_alarm_rows)
    recipes = pd.DataFrame(recipe_rows)
    folds.to_csv(
        args.output / "folds.csv",
        index=False,
        encoding="utf-8-sig",
    )
    events.to_csv(
        args.output / "events.csv",
        index=False,
        encoding="utf-8-sig",
    )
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
    pd.DataFrame(calibrator_rows).to_csv(
        args.output / "calibrators.csv",
        index=False,
        encoding="utf-8-sig",
    )
    subject_summary, pooled = build_summary(folds, events)
    subject_summary.to_csv(
        args.output / "subject_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )
    pooled.to_csv(
        args.output / "pooled.csv",
        index=False,
        encoding="utf-8-sig",
    )
    metadata = {
        "model": "tcn",
        "post_event_seconds": POST_EVENT_SECONDS,
        "window_frames": WINDOW_FRAMES,
        "stride_frames": STRIDE_FRAMES,
        "input_channels": 31,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "channels": args.channels,
        "dropout": args.dropout,
        "seed": args.seed,
        "parameter_count": parameter_count,
        "calibration_weights": list(weights),
        "donor_budget": args.donor_budget,
        "device": str(device),
        "warning": (
            "TCN is a temporal baseline under the frozen v3 event protocol. "
            "External real-home validation is not included."
        ),
    }
    (args.output / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(pooled.to_string(index=False))


if __name__ == "__main__":
    main()
