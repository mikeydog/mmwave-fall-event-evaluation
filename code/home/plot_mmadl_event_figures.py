from __future__ import annotations

from pathlib import Path

import matplotlib
import pandas as pd


matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = (
    ROOT
    / "04_Experiments"
    / "mmadl_fall_v2"
    / "event_protocols"
    / "event_curves.csv"
)
OUTPUT_ROOT = ROOT / "05_Figures" / "mmadl_fall_v2"
MAX_FALSE_ALARMS_PER_HOUR = 5.0

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.8,
        "lines.linewidth": 1.5,
    }
)


def prepare(frame: pd.DataFrame, setup: str):
    subset = frame.loc[frame["setup"] == setup].copy()
    subset = subset.loc[
        subset["false_alarms_per_hour"] <= MAX_FALSE_ALARMS_PER_HOUR
    ]
    subset = subset.sort_values(
        ["false_alarms_per_hour", "event_recall"],
        ascending=[True, False],
    )
    subset["event_recall"] = subset["event_recall"].cummax()
    subset = subset.drop_duplicates(
        subset=["false_alarms_per_hour"],
        keep="last",
    )
    return subset.sort_values("false_alarms_per_hour")


def save_figure(figure, stem: str) -> None:
    figure.tight_layout(pad=0.4)
    figure.savefig(OUTPUT_ROOT / f"{stem}.pdf", bbox_inches="tight")
    figure.savefig(OUTPUT_ROOT / f"{stem}.png", dpi=600, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    curves = pd.read_csv(DATA_PATH, encoding="utf-8-sig")

    figure, axis = plt.subplots(figsize=(3.35, 2.55))
    styles = {
        "mm-ADL / LOSO / RF": ("RF", "#1f4e79", "-", "o"),
        "mm-ADL / LOSO / 1D-CNN": ("1D-CNN", "#c44e52", "--", "s"),
    }
    for setup, (label, color, linestyle, marker) in styles.items():
        subset = prepare(curves, setup)
        axis.plot(
            subset["false_alarms_per_hour"],
            subset["event_recall"],
            label=label,
            color=color,
            linestyle=linestyle,
            marker=marker,
            markevery=max(1, len(subset) // 7),
            markersize=3,
        )
    axis.set_xlim(0, MAX_FALSE_ALARMS_PER_HOUR)
    axis.set_ylim(0, 1)
    axis.set_xlabel("False alarms per hour")
    axis.set_ylabel("Event recall")
    axis.grid(True, alpha=0.25, linewidth=0.5)
    axis.legend(frameon=False, loc="lower right")
    save_figure(figure, "fig_event_recall_vs_false_alarms")

    figure, axis = plt.subplots(figsize=(3.35, 2.65))
    protocol_styles = {
        "mm-ADL / LOSO / RF": ("Controlled room, LOSO", "#1f4e79", "-"),
        "mm-ADL-Home / LOSO / RF": ("Home, LOSO", "#2e7d32", "--"),
        "mm-ADL-Home / LORO": ("Home, LORO", "#ef6c00", "-."),
        "mm-ADL-Home / leave-one-record": (
            "Home, leave-one-record",
            "#6a3d9a",
            ":",
        ),
        "mm-ADL to mm-ADL-Home / zero-shot": (
            "Controlled to Home, zero-shot",
            "#b2182b",
            (0, (4, 2)),
        ),
        "mm-ADL-Home to mm-ADL / zero-shot": (
            "Home to Controlled, zero-shot",
            "#555555",
            (0, (1, 2)),
        ),
    }
    for setup, (label, color, linestyle) in protocol_styles.items():
        subset = prepare(curves, setup)
        axis.plot(
            subset["false_alarms_per_hour"],
            subset["event_recall"],
            label=label,
            color=color,
            linestyle=linestyle,
        )
    axis.set_xlim(0, MAX_FALSE_ALARMS_PER_HOUR)
    axis.set_ylim(0, 1)
    axis.set_xlabel("False alarms per hour")
    axis.set_ylabel("Event recall")
    axis.grid(True, alpha=0.25, linewidth=0.5)
    axis.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.25),
        ncol=2,
        fontsize=6.2,
        handlelength=2.8,
        columnspacing=1.0,
    )
    save_figure(figure, "fig_cross_protocol_event_recall")

    print(f"Saved figures to {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
