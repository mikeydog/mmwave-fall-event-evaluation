from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd


matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2"
OUTPUT_ROOT = ROOT / "05_Figures" / "mmadl_fall_v2"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.4,
    }
)


def main():
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    events = pd.read_csv(
        EXPERIMENT_ROOT / "data_audit_backward" / "mmadl_event_summary.csv",
        encoding="utf-8-sig",
    )
    durations = events.loc[events["dataset"] == "mm-ADL", "duration_s"]

    controlled_rf = pd.read_csv(
        EXPERIMENT_ROOT / "rf" / "mm-ADL__LOSO" / "fold_metrics.csv",
        encoding="utf-8-sig",
    )
    controlled_cnn = pd.read_csv(
        EXPERIMENT_ROOT / "cnn" / "mm-ADL__LOSO" / "fold_metrics.csv",
        encoding="utf-8-sig",
    )
    home_rf = pd.read_csv(
        EXPERIMENT_ROOT / "rf" / "mm-ADL-Home__LOSO" / "fold_metrics.csv",
        encoding="utf-8-sig",
    )
    home_cnn = pd.read_csv(
        EXPERIMENT_ROOT / "cnn" / "mm-ADL-Home__LOSO" / "fold_metrics.csv",
        encoding="utf-8-sig",
    )

    figure, axis = plt.subplots(figsize=(3.35, 2.55))
    axis.hist(
        durations,
        bins=np.arange(0.2, 2.6, 0.1),
        color="#A7C4DD",
        edgecolor="#1F4E79",
        linewidth=0.7,
    )
    axis.axvline(
        durations.median(),
        color="#B2182B",
        linestyle="--",
        linewidth=1.2,
        label=f"Median = {durations.median():.2f} s",
    )
    axis.set_xlabel("Falling interval duration (s)")
    axis.set_ylabel("Number of events")
    axis.legend(frameon=False, loc="upper right")
    axis.grid(axis="y", alpha=0.25, linewidth=0.5)
    figure.tight_layout(pad=0.4)
    duration_output = OUTPUT_ROOT / "fig_fall_duration"
    figure.savefig(duration_output.with_suffix(".png"), dpi=600, bbox_inches="tight")
    figure.savefig(duration_output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)

    data = [
        controlled_rf["auroc"].to_numpy(),
        controlled_cnn["auroc"].to_numpy(),
        home_rf["auroc"].to_numpy(),
        home_cnn["auroc"].to_numpy(),
    ]
    labels = [
        "ADL-RF",
        "ADL-CNN",
        "Home-RF",
        "Home-CNN",
    ]
    figure, axis = plt.subplots(figsize=(3.35, 2.55))
    box = axis.boxplot(
        data,
        labels=labels,
        patch_artist=True,
        widths=0.55,
        medianprops={"color": "#111111", "linewidth": 1.1},
        whiskerprops={"linewidth": 0.8},
        capprops={"linewidth": 0.8},
        flierprops={"markersize": 3},
    )
    colors = ["#9EC3E4", "#E6A6A8", "#A8D5B5", "#D2B9E8"]
    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_edgecolor("#333333")
        patch.set_linewidth(0.8)
    axis.set_ylabel("Fold AUROC")
    axis.set_ylim(0.83, 1.0)
    axis.grid(axis="y", alpha=0.25, linewidth=0.5)

    figure.tight_layout(pad=0.5)
    fold_output = OUTPUT_ROOT / "fig_fold_auroc"
    figure.savefig(fold_output.with_suffix(".png"), dpi=600, bbox_inches="tight")
    figure.savefig(fold_output.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)
    print(duration_output.with_suffix(".png"))
    print(fold_output.with_suffix(".png"))


if __name__ == "__main__":
    main()
