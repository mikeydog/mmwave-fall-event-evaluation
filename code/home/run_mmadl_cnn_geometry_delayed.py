from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from run_mmadl_cnn import TinyFallCNN, set_seed
from run_mmadl_rf_baseline import (
    EXPERIMENT_ROOT,
    WINDOW_FRAMES,
    calculate_metrics,
)


ROOT = Path(__file__).resolve().parents[2]
SEQUENCE_ROOT = ROOT / "02_Data" / "mmadl" / "geometry_sequences_backward"
MANIFEST = EXPERIMENT_ROOT / "mmadl_sequence_manifest.csv"
EVENTS = EXPERIMENT_ROOT / "mmadl_event_summary.csv"
OUTPUT_ROOT = ROOT / "04_Experiments" / "mmadl_geom_v1" / "cnn_delayed"
STRIDE_FRAMES = 4
POST_EVENT_SECONDS = 1.0


def load_dataset(dataset, events):
    manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
    manifest = manifest.loc[manifest["dataset"] == dataset]
    all_features = []
    all_targets = []
    all_recording_ids = []
    all_end_times = []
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
        positive = np.zeros(len(timestamps), dtype=np.bool_)
        for event in events.loc[
            events["recording_id"] == item.recording_id
        ].itertuples(index=False):
            positive |= (
                (timestamps >= event.start_time_s)
                & (
                    timestamps
                    < event.end_time_s + POST_EVENT_SECONDS
                )
            )
        labels = np.full(len(timestamps), -1, dtype=np.int8)
        labels[base_binary == 0] = 0
        labels[positive] = 1
        invalid_prefix = np.concatenate(
            ([0], np.cumsum(~frame_valid, dtype=np.int64))
        )
        window_invalid = invalid_prefix[ends + 1] - invalid_prefix[starts]
        keep = (labels[ends] >= 0) & (window_invalid == 0)
        starts = starts[keep]
        ends = ends[keep]
        indices = starts[:, None] + np.arange(
            WINDOW_FRAMES,
            dtype=np.int64,
        )[None, :]
        windows = frame_features[indices]
        window_observed = observed[indices]
        all_features.append(
            np.concatenate(
                [
                    windows,
                    window_observed[:, :, None].astype(np.float32),
                ],
                axis=2,
            )
        )
        all_targets.append(labels[ends].astype(np.float32))
        all_recording_ids.extend([item.recording_id] * len(ends))
        all_end_times.append(timestamps[ends])
    return {
        "features": np.concatenate(all_features),
        "target": np.concatenate(all_targets),
        "recording_id": np.asarray(all_recording_ids, dtype=object),
        "window_end_time": np.concatenate(all_end_times),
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
    events = pd.read_csv(EVENTS, encoding="utf-8-sig")
    source = load_dataset("mm-ADL", events)
    target = load_dataset("mm-ADL-Home", events)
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
    std = (
        centered.square().sum(dim=(0, 1)) / observed_count
    ).sqrt().cpu().numpy()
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
            batch = source_features[indices].clone()
            keep_time = (
                torch.rand(len(indices), WINDOW_FRAMES, 1, device=device)
                > 0.05
            )
            batch[:, :, 30:31] *= keep_time
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                enabled=device.type == "cuda",
            ):
                logits = model(batch)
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
    report = {
        "method": "geometry-aware delayed 1D-CNN",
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
