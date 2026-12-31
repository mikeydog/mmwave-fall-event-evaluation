from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = (
    ROOT / "04_Experiments" / "mmadl_geom_v1" / "v3_protocol_benchmark_1s"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_INPUT / "classifier_work_curves.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = pd.read_csv(args.input / "summary.csv", encoding="utf-8-sig")
    frame = frame.sort_values(["model", "donor_budget"])
    labels = {
        "rf": "RF",
        "lr": "LR",
        "hgb": "HGB",
        "xgb": "XGBoost",
    }
    markers = {"rf": "s", "lr": "o", "hgb": "^", "xgb": "D"}
    colors = {
        "rf": "#7A7A7A",
        "lr": "#C47A13",
        "hgb": "#1F6091",
        "xgb": "#2E7D32",
    }
    fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=300)
    for model, group in frame.groupby("model", sort=False):
        group = group.sort_values("false_alarms_per_hour")
        frontier = []
        best_recall = -1.0
        for row in group.itertuples(index=False):
            recall = float(row.event_recall)
            if recall > best_recall + 1e-12:
                frontier.append(row)
                best_recall = recall
        ax.plot(
            [float(row.false_alarms_per_hour) for row in frontier],
            [float(row.event_recall) for row in frontier],
            color=colors.get(model, "black"),
            linewidth=1.8,
            drawstyle="steps-post",
            label=labels.get(model, model.upper()),
        )
        ax.scatter(
            group["false_alarms_per_hour"],
            group["event_recall"],
            marker=markers.get(model, "o"),
            color=colors.get(model, "black"),
            markersize=5,
            zorder=3,
        )
        for row in group.itertuples(index=False):
            coverage = f"{int(row.subjects)}/4"
            ax.annotate(
                f"{coverage}\nB={float(row.donor_budget):g}",
                (
                    float(row.false_alarms_per_hour),
                    float(row.event_recall),
                ),
                xytext=(3, 4),
                textcoords="offset points",
                fontsize=5.5,
                color=colors.get(model, "black"),
            )
    ax.set_xlabel("Actual false alarms per hour on held-out subjects")
    ax.set_ylabel("Event recall")
    ax.set_ylim(0.55, 1.01)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title("Nested-protocol classifier work curves")
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
