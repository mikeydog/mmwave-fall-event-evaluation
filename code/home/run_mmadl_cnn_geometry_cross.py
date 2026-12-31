from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from run_mmadl_cnn import TinyFallCNN, set_seed
from run_mmadl_rf_baseline import EXPERIMENT_ROOT, calculate_metrics


ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_ROOT = ROOT / "02_Data" / "mmadl" / "geometry_sequences_backward"
MANIFEST = EXPERIMENT_ROOT / "mmadl_sequence_manifest.csv"
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1" / "cnn_cross"


def load_dataset(dataset):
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
            starts = data["window_start"].astype(np.int64)
            ends = data["window_end"].astype(np.int64)
            labels = data["window_label"].astype(np.float32)
            timestamps = data["timestamp"].astype(np.float64)
            indices = starts[:, None] + np.arange(
                40,
                dtype=np.int64,
            )[None, :]
            windows = frame_features[indices]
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
            recording_ids.extend([item.recording_id] * len(labels))
            window_end_times.append(timestamps[ends])
    return {
        "manifest": manifest,
        "features": np.concatenate(features),
        "target": np.concatenate(targets),
        "recording_id": np.asarray(recording_ids, dtype=object),
        "window_end_time": np.concatenate(window_end_times),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    set_seed(args.seed)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    source = load_dataset("mm-ADL")
    target = load_dataset("mm-ADL-Home")
    source_features = torch.from_numpy(source["features"]).to(device)
    source_targets = torch.from_numpy(source["target"]).to(device)
    test_features = torch.from_numpy(target["features"]).to(device)

    observed = source_features[:, :, 30:31]
    observed_count = observed.sum()
    observed_values = source_features[:, :, :30] * observed
    mean = (observed_values.sum(dim=(0, 1)) / observed_count).cpu().numpy()
    centered = (
        source_features[:, :, :30]
        - torch.as_tensor(mean, dtype=torch.float32, device=device)
    ) * observed
    variance = centered.square().sum(dim=(0, 1)) / observed_count
    std = variance.sqrt().cpu().numpy()
    std = np.maximum(std, 1e-6)

    model = TinyFallCNN(feature_channels=30).to(device)
    model.set_normalization(mean, std)
    positives = float(source_targets.sum().item())
    negatives = float(len(source_targets) - positives)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            negatives / positives,
            dtype=torch.float32,
            device=device,
        )
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=args.epochs,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        permutation = torch.randperm(len(source_targets), device=device)
        total_loss = 0.0
        for offset in range(0, len(source_targets), args.batch_size):
            indices = permutation[offset : offset + args.batch_size]
            batch_features = source_features[indices].clone()
            time_mask = (
                torch.rand(
                    len(indices),
                    40,
                    1,
                    device=device,
                )
                > 0.05
            )
            batch_features[:, :, 30:31] *= time_mask
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                enabled=device.type == "cuda",
            ):
                logits = model(batch_features)
                loss = criterion(logits, source_targets[indices])
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += loss.item() * len(indices)
        scheduler.step()
        print(
            f"epoch {epoch:02d}/{args.epochs} "
            f"loss={total_loss / len(source_targets):.4f}",
            flush=True,
        )
    model.eval()
    scores = []
    with torch.inference_mode():
        for offset in range(0, len(test_features), args.batch_size):
            with torch.amp.autocast(
                device_type=device.type,
                enabled=device.type == "cuda",
            ):
                logits = model(test_features[offset : offset + args.batch_size])
            scores.append(torch.sigmoid(logits.float()).cpu())
    score = torch.cat(scores).numpy()
    metrics = calculate_metrics(target["target"], score)
    pd.DataFrame(
        {
            "recording_id": target["recording_id"],
            "window_end_time": target["window_end_time"],
            "y_true": target["target"],
            "score": score,
        }
    ).to_csv(
        OUTPUT_ROOT / "predictions.csv",
        index=False,
        encoding="utf-8-sig",
    )
    torch.save(model.state_dict(), OUTPUT_ROOT / "model.pt")
    report = {
        "method": "geometry-aware masked 1D-CNN",
        "input_channels": 31,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "training_seconds": time.perf_counter() - started,
        "cross_environment": metrics,
    }
    (OUTPUT_ROOT / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
