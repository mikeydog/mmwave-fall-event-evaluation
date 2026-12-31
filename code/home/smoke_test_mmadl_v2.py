from __future__ import annotations

import numpy as np
import torch

from run_mmadl_cnn import TinyFallCNN
from run_mmadl_rf_baseline import summarize_windows


def main():
    rng = np.random.default_rng(42)
    frame_features = rng.normal(size=(120, 14)).astype(np.float32)
    observed = rng.random(120) > 0.2
    starts = np.arange(0, 80, 4, dtype=np.int64)
    ends = starts + 39
    summaries = summarize_windows(
        frame_features,
        observed,
        starts,
        ends,
    )
    assert summaries.shape == (len(starts), 99), summaries.shape
    assert np.isfinite(summaries).all()
    assert summaries[:, -1].min() >= 0
    assert summaries[:, -1].max() <= 1

    model = TinyFallCNN(feature_channels=14)
    inputs = torch.zeros(8, 40, 15)
    inputs[:, :, :14] = torch.randn(8, 40, 14)
    inputs[:, :, 14] = (torch.rand(8, 40) > 0.2).float()
    output = model(inputs)
    assert output.shape == (8,), output.shape
    print("passed")
    print("rf_features:", summaries.shape)
    print("cnn_output:", tuple(output.shape))
    print("cnn_parameters:", sum(parameter.numel() for parameter in model.parameters()))


if __name__ == "__main__":
    main()
