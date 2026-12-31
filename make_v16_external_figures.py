"""Render the v16 external-data display figures (Figures 6 and 7).

The script reads only frozen, user-produced evidence. It does not fit a model,
score recordings, reclassify episodes, or change any numerical result.
The explanatory detail is placed in the manuscript captions rather than inside
the figures, so key labels can be printed at a readable size.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
EXT = json.loads((ROOT / "_figure_src" / "v11_replication_evidence.json").read_text(encoding="utf-8"))

BLUE = "#24618B"
ORANGE = "#D17A00"
TEAL = "#117F86"
GREEN = "#2E7D4F"
RED = "#C14848"
PURPLE = "#7965A3"
INK = "#172B43"
MUTED = "#526171"
GRID = "#DCE4EA"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#738393",
    "xtick.color": MUTED,
    "ytick.color": INK,
    "text.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
})


def save(fig, name):
    path = OUT / name
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)
    print(path.name, path.stat().st_size)


def figure6():
    """Three readable summaries of prespecified external results."""
    timing = EXT["timing"]
    attr = EXT["attribution"]
    cond = EXT["derived_measurement_analyses"]["actual_acquisition_conditions"]
    all_p = timing["primary_all_annotated_p02"]
    full_p = timing["sensitivity_fully_monitorable"]
    home = pd.read_csv(ROOT / "_figure_src" / "user_evidence" / "user_decision_tolerance_sensitivity.csv")
    hrows = home[home["模型"] == "HGB"].set_index("跌倒标注结束后允许时长（秒）")
    home05 = float(hrows.loc[0.5, "及时决策召回率（%）"])
    home10 = float(hrows.loc[1.0, "及时决策召回率（%）"])

    fig, axes = plt.subplots(1, 3, figsize=(7.8, 3.25), dpi=300, layout="constrained",
                             gridspec_kw={"width_ratios": [1.05, 1.25, 0.92]})
    fig.suptitle("Independent bathroom radar evaluation", fontsize=13.2, fontweight="bold")

    # (a) Timing under two allowances.
    ax = axes[0]
    rows = [
        ("Home HGB\n(reference)", home05, home10, True),
        ("P02 all\nannotations", all_p["recall_0.5s_percent"], all_p["recall_1s_percent"], False),
        ("P02 fully\nmonitorable", full_p["recall_0.5s_percent"], full_p["recall_1s_percent"], False),
    ]
    yl = [2.08, 1.08, 0.08]
    ax.set_xlim(64.8, 96.2)
    ax.set_ylim(-0.38, 2.55)
    for (lab, a, b, ishome), y in zip(rows, yl):
        ax.plot([a, b], [y, y], color="#AAB7C2", lw=4, zorder=1, solid_capstyle="round")
        ax.scatter([a], [y], s=38, color=ORANGE, zorder=3, edgecolors="white", linewidths=.8)
        ax.scatter([b], [y], s=38, color=BLUE, zorder=3, edgecolors="white", linewidths=.8)
        ax.text(a - 0.25, y + .13, f"{a:.2f}%", ha="right" if ishome else "center", va="bottom",
                fontsize=8.2, color=ORANGE, fontweight="bold")
        ax.text(b + (0.25 if ishome else 0), y - .14, f"{b:.2f}%", ha="center", va="top",
                fontsize=8.1, color=BLUE, fontweight="bold")
        if ishome:
            ax.text((a + b) / 2, y + .23, f"Δ +{b-a:.2f} pp", ha="center", va="bottom", fontsize=8.1)
        else:
            ax.text(87.0, y + .09, f"Δ +{b-a:.2f} pp", ha="left", va="center", fontsize=7.9)
    ax.set_yticks(yl)
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.4, fontweight="bold")
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xticks([70, 80, 90])
    ax.set_xlabel("Timely decision recall (%)", fontsize=9.2, labelpad=5)
    ax.grid(axis="x", color=GRID, lw=.7, zorder=0)
    ax.set_title("(a) Decision-time allowance", loc="left", fontsize=9.5, fontweight="bold", pad=16)
    ax.scatter([], [], s=27, color=ORANGE, label="0.5 s")
    ax.scatter([], [], s=27, color=BLUE, label="1.0 s (primary)")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.01), ncol=2, frameon=False,
              fontsize=8.0, handletextpad=.3, columnspacing=.9, borderaxespad=0)

    # (b) Acquisition conditions.
    ax = axes[1]
    b_rows = [
        ("All P02", all_p["recall_1s_percent"], all_p["H_1s"], all_p["N"], attr["non_event_rate_per_hour"], TEAL),
        ("Shower off", cond["shower_off"]["recall_1s_percent"], cond["shower_off"]["H_1s"], cond["shower_off"]["events"], cond["shower_off"]["non_event_rate_per_hour"], BLUE),
        ("Overhead\nshower on", cond["top_spray_on"]["recall_1s_percent"], cond["top_spray_on"]["H_1s"], cond["top_spray_on"]["events"], cond["top_spray_on"]["non_event_rate_per_hour"], GREEN),
        ("Side spray on", cond["side_spray_on"]["recall_1s_percent"], cond["side_spray_on"]["H_1s"], cond["side_spray_on"]["events"], cond["side_spray_on"]["non_event_rate_per_hour"], ORANGE),
    ]
    yy = [3, 2, 1, 0]
    ax.set_xlim(0, 100)
    ax.set_ylim(-.66, 3.55)
    ax.set_yticks(yy)
    ax.set_yticklabels([r[0] for r in b_rows], fontsize=8.5, fontweight="bold")
    ax.tick_params(axis="y", length=0, pad=5)
    for y, (lab, val, hits, n, rate, color) in zip(yy, b_rows):
        ax.barh(y, val, height=.56, color=color, edgecolor="none", zorder=2)
        if val >= 68:
            ax.text(val / 2, y + .09, f"{hits}/{n} · {val:.2f}%", ha="center", va="center",
                    color="white", fontsize=8.0, fontweight="bold")
            ax.text(val / 2, y - .13, f"Non-event rate {rate:.2f}/h", ha="center", va="center",
                    color="white", fontsize=7.15, fontweight="bold")
        else:
            ax.text(val + 1.6, y + .095, f"{hits}/{n} · {val:.2f}%", ha="left", va="center",
                    color=INK, fontsize=8.15, fontweight="bold")
            ax.text(val + 1.6, y - .13, f"Non-event rate {rate:.2f}/h", ha="left", va="center",
                    color=INK, fontsize=7.65)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Timely recall at 1.0 s (%)\nwith non-event alarm rate", fontsize=9.2, labelpad=4)
    ax.grid(axis="x", color=GRID, lw=.7, zorder=0)
    ax.set_title("(b) Acquisition conditions", loc="left", fontsize=9.5, fontweight="bold", pad=16)

    # (c) Attribution of fixed episodes.
    ax = axes[2]
    conf, rconf = attr["confirmed_false_alarm"], attr["confirmed_false_alarm_rate_per_hour"]
    indet, rindet = attr["annotation_indeterminate"], attr["annotation_indeterminate_rate_per_hour"]
    rtot = attr["non_event_rate_per_hour"]
    xs = [0, 1]
    ax.set_xlim(-.55, 1.55)
    ax.set_ylim(0, 30)
    ax.bar(xs[0], rconf, width=.57, color=RED, zorder=2)
    ax.bar(xs[1], rconf, width=.57, color=RED, zorder=2)
    ax.bar(xs[1], rindet, bottom=rconf, width=.57, color=PURPLE, zorder=2)
    ax.text(0, rconf + .55, f"{rconf:.2f} alarms/h", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=RED)
    ax.text(1, rtot + .55, f"{rtot:.2f} alarms/h", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color=PURPLE)
    ax.text(0, rconf / 2, str(conf), ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    ax.text(1, rconf / 2, str(conf), ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    ax.text(1, rconf + rindet / 2, str(indet), ha="center", va="center", color="white", fontsize=10, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels(["Confirmed\nonly", "All\nnon-event"], fontsize=8.4)
    ax.set_yticks([0, 5, 10, 15])
    ax.set_ylabel("Alarm rate (alarms/h)", fontsize=9.2)
    ax.grid(axis="y", color=GRID, lw=.7, zorder=0)
    ax.set_title("(c) Alarm attribution", loc="left", fontsize=9.5, fontweight="bold", pad=16)
    ax.legend(handles=[Patch(facecolor=RED, label="Confirmed\nfalse alarms"), Patch(facecolor=PURPLE, label="Attribution-\nindeterminate")],
              loc="upper left", bbox_to_anchor=(-.02, 1.0), frameon=False, fontsize=7.2,
              handlelength=1.0, handleheight=.9, labelspacing=.35, borderaxespad=0, columnspacing=.8)
    save(fig, "fig6_external_replication.png")


def figure7():
    """Two large, uncluttered post hoc measurement-boundary panels."""
    d = EXT["derived_measurement_analyses"]
    val = d["validation_resolution"]
    tol = d["annotation_coverage_tolerance"]["tau_rows"]
    fig, axes = plt.subplots(1, 2, figsize=(7.8, 3.05), dpi=300, layout="constrained",
                             gridspec_kw={"width_ratios": [1.02, 1.0]})
    fig.suptitle("External replication: two measurement boundaries", fontsize=13.0, fontweight="bold")

    # (a) Integer alarm counts are the natural resolution of the validation budget.
    ax = axes[0]
    categories = ["0", "1", "2", "≥3"]
    counts = [val["candidates_zero_non_event"], 13, 2, val["candidates_positive_non_event"] - 15]
    rates = ["0", "2.395", "4.789", "≥7.184"]
    cols = [TEAL, ORANGE, MUTED, MUTED]
    bars = ax.bar(range(4), counts, width=.60, color=cols, zorder=2)
    ax.set_ylim(0, 148)
    ax.set_xticks(range(4))
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_xlabel("Actual non-event alarms per candidate rule", fontsize=9.0, labelpad=3)
    ax.set_ylabel("Frozen candidate rules (n)", fontsize=9.0)
    ax.set_title("(a) Validation-budget resolution", loc="left", fontsize=9.7, fontweight="bold", pad=13)
    ax.grid(axis="y", color=GRID, lw=.7, zorder=0)
    for i, (b, c) in enumerate(zip(bars, counts)):
        ax.text(i, c + 3.0, str(c), ha="center", va="bottom", fontsize=9.6, fontweight="bold")
        ax.text(i, c + 15.0, f"rate: {rates[i]}/h", ha="center", va="bottom", fontsize=7.7, color=MUTED)
    ax.axvspan(-.44, .44, color="#E6F2ED", zorder=0)

    # (b) Coverage tolerance reclassifies part of the fixed non-event set.
    ax = axes[1]
    labels = ["0\n(strict)", "10 ms", "50 ms", "100 ms"]
    confs = [int(r["confirmed_false_alarm"]) for r in tol]
    indets = [int(r["annotation_indeterminate"]) for r in tol]
    x = np.arange(len(tol))
    ax.bar(x, confs, width=.58, color=RED, zorder=2, label="Confirmed false alarms")
    ax.bar(x, indets, bottom=confs, width=.58, color=PURPLE, zorder=2, label="Attribution-indeterminate")
    ax.set_ylim(0, 27.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_xlabel("Annotation-coverage tolerance τ", fontsize=9.0, labelpad=3)
    ax.set_ylabel("Frozen non-event episodes (n)", fontsize=9.0)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.set_title("(b) Coverage tolerance", loc="left", fontsize=9.7, fontweight="bold", pad=13)
    ax.grid(axis="y", color=GRID, lw=.7, zorder=0)
    for i, (c, z) in enumerate(zip(confs, indets)):
        ax.text(i, c / 2, str(c), ha="center", va="center", color="white", fontsize=9.8, fontweight="bold")
        ax.text(i, c + z / 2, str(z), ha="center", va="center", color="white", fontsize=8.6, fontweight="bold")
        ax.text(i, c + z + .6, str(c + z), ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(.48, 1.0), frameon=False, ncol=2,
              fontsize=7.6, handlelength=1.0, columnspacing=.9, handletextpad=.4, borderaxespad=0)
    # Keep the legend clear of the total count above the strict bar.
    ax.set_ylim(0, 27.5)
    save(fig, "fig7_budget_resolution_tolerance.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    figure6()
    figure7()
