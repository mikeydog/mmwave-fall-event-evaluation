from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn

from run_mmadl_rf_baseline import calculate_metrics


ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_ROOT = ROOT / "02_Data" / "mmadl" / "sequences_backward"
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "data_audit_backward"
SEQUENCE_MANIFEST = EXPERIMENT_ROOT / "mmadl_sequence_manifest.csv"
SPLIT_ASSIGNMENTS = EXPERIMENT_ROOT / "mmadl_split_assignments.csv"
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "cnn"

WINDOW_FRAMES = 40
GRID_FPS = 20
THRESHOLD = 0.5


class TinyFallCNN(nn.Module):
    def __init__(self, feature_channels: int = 14):
        super().__init__()
        self.feature_channels = feature_channels
        self.register_buffer("feature_mean", torch.zeros(1, 1, feature_channels))
        self.register_buffer("feature_std", torch.ones(1, 1, feature_channels))
        self.features = nn.Sequential(
            nn.Conv1d(feature_channels + 1, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.Conv1d(32, 32, kernel_size=5, padding=2, bias=False),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.30),
            nn.Linear(128, 1),
        )

    def set_normalization(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.feature_mean.copy_(
            torch.as_tensor(mean, dtype=torch.float32).view(1, 1, -1)
        )
        self.feature_std.copy_(
            torch.as_tensor(std, dtype=torch.float32).view(1, 1, -1)
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        observed_mask = inputs[:, :, self.feature_channels : self.feature_channels + 1]
        values = inputs[:, :, : self.feature_channels]
        normalized = (values - self.feature_mean) / self.feature_std
        normalized = normalized.clamp(-8.0, 8.0) * observed_mask
        model_inputs = torch.cat([normalized, observed_mask], dim=2)
        encoded = self.features(model_inputs.transpose(1, 2))
        pooled = torch.cat(
            [encoded.mean(dim=2), encoded.amax(dim=2)],
            dim=1,
        )
        return self.classifier(pooled).squeeze(1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="mm-ADL")
    parser.add_argument("--protocol", default="LOSO")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_dataset(dataset: str):
    manifest = pd.read_csv(SEQUENCE_MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == dataset].copy()
    features = []
    targets = []
    record_ids = []
    window_indices = []
    window_starts = []
    window_ends = []
    window_end_times = []
    window_observed_fraction = []

    for item in manifest.itertuples(index=False):
        path = SEQUENCE_ROOT / dataset / f"{item.recording_id}.npz"
        with np.load(path) as data:
            frame_features = data["features"].astype(np.float32, copy=True)
            observed = data["observed_mask"].astype(np.bool_, copy=False)
            starts = data["window_start"].astype(np.int64, copy=False)
            ends = data["window_end"].astype(np.int64, copy=False)
            labels = data["window_label"].astype(np.float32, copy=False)
            timestamps = data["timestamp"].astype(np.float64, copy=False)
            indices = starts[:, None] + np.arange(
                WINDOW_FRAMES,
                dtype=np.int64,
            )[None, :]
            windows = frame_features[indices]
            windows[:, :, 0] = np.log1p(
                np.maximum(windows[:, :, 0], 0.0)
            )
            window_observed = observed[indices]
            features.append(
                np.concatenate(
                    [
                        windows,
                        window_observed[:, :, None].astype(np.float32),
                    ],
                    axis=2,
                )
            )
            targets.append(labels)
            count = len(labels)
            record_ids.extend([item.recording_id] * count)
            window_indices.extend(range(count))
            window_starts.append(starts)
            window_ends.append(ends)
            window_end_times.append(timestamps[ends])
            window_observed_fraction.append(window_observed.mean(axis=1))

    return {
        "manifest": manifest,
        "features": np.concatenate(features, axis=0),
        "target": np.concatenate(targets, axis=0),
        "recording_id": np.asarray(record_ids, dtype=object),
        "window_index": np.asarray(window_indices, dtype=np.int32),
        "window_start": np.concatenate(window_starts).astype(np.int32),
        "window_end": np.concatenate(window_ends).astype(np.int32),
        "window_end_time": np.concatenate(window_end_times),
        "window_observed_fraction": np.concatenate(
            window_observed_fraction
        ),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    run_root = OUTPUT_ROOT / f"{args.dataset}__{args.protocol}"
    model_root = run_root / "models"
    model_root.mkdir(parents=True, exist_ok=True)
    prediction_csv = run_root / "oof_window_predictions.csv"
    fold_metrics_csv = run_root / "fold_metrics.csv"
    history_csv = run_root / "training_history.csv"
    report_json = run_root / "metrics.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"device={device} torch={torch.__version__} "
        f"gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}",
        flush=True,
    )
    dataset = load_dataset(args.dataset)
    splits = pd.read_csv(SPLIT_ASSIGNMENTS, encoding="utf-8-sig")
    splits = splits.loc[
        (splits["dataset"] == args.dataset)
        & (splits["split_protocol"] == args.protocol)
    ]
    if splits.empty:
        raise ValueError(f"No split rows for {args.dataset}/{args.protocol}")

    features = torch.from_numpy(dataset["features"]).to(device)
    targets = torch.from_numpy(dataset["target"]).to(device)
    scores = np.full(len(dataset["target"]), np.nan, dtype=np.float64)
    fold_rows = []
    history_rows = []
    recording_lookup = dataset["manifest"].set_index("recording_id")

    for fold_id, fold in splits.groupby("fold_id", sort=True):
        train_ids = set(fold.loc[fold["assigned_split"] == "train", "recording_id"])
        test_ids = set(fold.loc[fold["assigned_split"] == "test", "recording_id"])
        if train_ids & test_ids:
            raise ValueError(f"{fold_id}: recording leakage")
        train_mask = np.isin(dataset["recording_id"], list(train_ids))
        test_mask = np.isin(dataset["recording_id"], list(test_ids))
        train_indices = torch.as_tensor(
            np.flatnonzero(train_mask),
            dtype=torch.long,
            device=device,
        )
        test_indices = torch.as_tensor(
            np.flatnonzero(test_mask),
            dtype=torch.long,
            device=device,
        )

        train_features = features[train_indices]
        observed = train_features[:, :, 14:15]
        observed_count = observed.sum()
        observed_values = train_features[:, :, :14] * observed
        mean = (observed_values.sum(dim=(0, 1)) / observed_count).cpu().numpy()
        centered = (train_features[:, :, :14] - torch.as_tensor(
            mean,
            dtype=torch.float32,
            device=device,
        )) * observed
        variance = centered.square().sum(dim=(0, 1)) / observed_count
        std = variance.sqrt().cpu().numpy()
        std = np.maximum(std, 1e-6)
        del train_features

        train_targets = targets[train_indices]
        positives = float(train_targets.sum().item())
        negatives = float(len(train_targets) - positives)
        positive_weight = torch.tensor(
            negatives / positives,
            dtype=torch.float32,
            device=device,
        )

        model = TinyFallCNN(feature_channels=14).to(device)
        model.set_normalization(mean, std)
        criterion = nn.BCEWithLogitsLoss(pos_weight=positive_weight)
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
        )
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=device.type == "cuda",
        )

        started = time.perf_counter()
        for epoch in range(1, args.epochs + 1):
            model.train()
            permutation = torch.randperm(
                len(train_indices),
                device=device,
            )
            total_loss = 0.0
            for offset in range(0, len(train_indices), args.batch_size):
                batch_indices = train_indices[
                    permutation[offset : offset + args.batch_size]
                ]
                batch_features = features[batch_indices]
                batch_targets = targets[batch_indices]
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(
                    device_type=device.type,
                    enabled=device.type == "cuda",
                ):
                    logits = model(batch_features)
                    loss = criterion(logits, batch_targets)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total_loss += loss.item() * len(batch_indices)
            scheduler.step()
            epoch_loss = total_loss / len(train_indices)
            history_rows.append(
                {
                    "fold_id": fold_id,
                    "epoch": epoch,
                    "train_loss": epoch_loss,
                    "learning_rate": scheduler.get_last_lr()[0],
                }
            )
            print(
                f"{fold_id} epoch {epoch:02d}/{args.epochs} "
                f"loss={epoch_loss:.4f}",
                flush=True,
            )

        model.eval()
        fold_scores = []
        with torch.inference_mode():
            for offset in range(0, len(test_indices), args.batch_size):
                batch_indices = test_indices[offset : offset + args.batch_size]
                with torch.amp.autocast(
                    device_type=device.type,
                    enabled=device.type == "cuda",
                ):
                    logits = model(features[batch_indices])
                fold_scores.append(torch.sigmoid(logits.float()).cpu())
        fold_scores = torch.cat(fold_scores).numpy()
        if np.any(scores[test_mask] == scores[test_mask]):
            raise ValueError(f"{fold_id}: test windows already assigned")
        scores[test_mask] = fold_scores
        elapsed = time.perf_counter() - started
        metrics = calculate_metrics(dataset["target"][test_mask], fold_scores)
        parameter_count = sum(parameter.numel() for parameter in model.parameters())
        torch.save(model.state_dict(), model_root / f"{fold_id}.pt")
        fold_rows.append(
            {
                "dataset": args.dataset,
                "split_protocol": args.protocol,
                "fold_id": fold_id,
                "heldout_group": fold["heldout_group"].iloc[0],
                **metrics,
                "train_seconds": elapsed,
                "parameters": parameter_count,
                "positive_weight": float(positive_weight.item()),
            }
        )
        print(
            f"{fold_id}: AUROC={metrics['auroc']:.4f} "
            f"AUPRC={metrics['auprc']:.4f} "
            f"recall={metrics['recall']:.4f} "
            f"FPR={metrics['fpr']:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    if np.isnan(scores).any():
        raise ValueError("Some windows were not scored by their test fold")

    fold_frame = pd.DataFrame(fold_rows)
    fold_frame.to_csv(fold_metrics_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(history_rows).to_csv(
        history_csv,
        index=False,
        encoding="utf-8-sig",
    )
    prediction_frame = pd.DataFrame(
        {
            "recording_id": dataset["recording_id"],
            "window_index": dataset["window_index"],
            "window_start": dataset["window_start"],
            "window_end": dataset["window_end"],
            "window_end_time": dataset["window_end_time"],
            "observed_fraction": dataset["window_observed_fraction"],
            "y_true": dataset["target"],
            "score": scores,
        }
    )
    prediction_frame["subject_id"] = prediction_frame["recording_id"].map(
        recording_lookup["subject_id"]
    )
    prediction_frame["room_id"] = prediction_frame["recording_id"].map(
        recording_lookup["room_id"]
    )
    test_fold_lookup = {
        row.recording_id: row.fold_id
        for row in splits.loc[splits["assigned_split"] == "test"].itertuples(
            index=False
        )
    }
    prediction_frame["dataset"] = args.dataset
    prediction_frame["split_protocol"] = args.protocol
    prediction_frame["fold_id"] = prediction_frame["recording_id"].map(
        test_fold_lookup
    )
    prediction_frame.to_csv(prediction_csv, index=False, encoding="utf-8-sig")

    pooled = calculate_metrics(dataset["target"], scores)
    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "fpr",
        "auroc",
        "auprc",
    ]
    report = {
        "dataset": args.dataset,
        "split_protocol": args.protocol,
        "threshold": THRESHOLD,
        "seed": args.seed,
        "model": {
            "name": "TinyFallCNN",
            "parameters": int(fold_rows[0]["parameters"]),
            "input_shape": [WINDOW_FRAMES, 15],
            "input_channels": 15,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "positive_weight": "training negative / positive",
            "normalization": (
                "per-channel mean/std estimated from observed frames only; "
                "missing features are zero-imputed and an observed-mask "
                "channel is supplied to the network"
            ),
            "mean_observed_fraction": float(
                dataset["window_observed_fraction"].mean()
            ),
        },
        "versions": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit_learn": sklearn.__version__,
            "torch": torch.__version__,
        },
        "pooled": pooled,
        "fold_mean": {
            column: float(fold_frame[column].mean()) for column in metric_columns
        },
        "fold_std": {
            column: float(fold_frame[column].std(ddof=1))
            for column in metric_columns
        },
    }
    report_json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "pooled": pooled,
                "fold_mean": report["fold_mean"],
                "fold_std": report["fold_std"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
