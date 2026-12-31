"""Render the v11 manuscript figures from the frozen evidence and archived secondary analyses.

This is a plotting script only.  It reads final, user-produced tables and the
raw geometry sequences; it never fits, selects, scores, or re-evaluates a model.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from v5_plot_lib import (
    AMBER, BLUE, GRID, GREEN, INK, MUTED, PALE_AMBER, PALE_BLUE, PALE_GRAY,
    PALE_TEAL, PURPLE, RED, TEAL, WHITE, Axes, Plot, legend_dot, mix,
)


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"
DATA = ROOT / "figure_data"
LEDGER_PATH = ROOT / "v11_evidence_ledger.json"
LEDGER = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
SECTIONS = LEDGER["sections"]
OUT.mkdir(exist_ok=True)
DATA.mkdir(exist_ok=True)

POSITION_COLORS = {-1.0: BLUE, 0.0: RED, 1.0: AMBER, 2.0: TEAL}
POSITION_LABELS = {-1.0: "事件前 −1.0 s", 0.0: "事件起点 0.0 s",
                   1.0: "事件后 +1.0 s", 2.0: "事件后 +2.0 s"}
POSITION_SHORT = {-1.0: "−1.0 s", 0.0: "0.0 s", 1.0: "+1.0 s", 2.0: "+2.0 s"}
MODEL_LABELS = {"hgb": "HGB", "lr": "LR", "rf": "RF", "xgb": "XGBoost"}
MANIFEST = []


def write_csv(name: str, rows: list[dict]) -> None:
    path = DATA / name
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def register(path: Path, number: int, title: str, source_keys: list[str]) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with Image.open(path) as image:
        width, height = image.size
    MANIFEST.append({
        "figure": number, "title": title, "path": str(path),
        "relative_path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size,
        "width_px": width, "height_px": height, "sha256": digest,
        "evidence_sections": source_keys,
    })
    print(f"fig{number}: {path.name} {width}x{height} {path.stat().st_size} bytes", flush=True)


def title(p: Plot, main: str, subtitle: str | None = None) -> None:
    p.text((p.width / 2, 47), main, 52, bold=True, anchor="ma")
    if subtitle:
        p.text((p.width / 2, 122), subtitle, 30, fill=MUTED, anchor="ma")


def footer(p: Plot, text: str, y: int, *, size: int = 29, fill: str = MUTED) -> None:
    for i, line in enumerate(p.wrap(text, p.width - 170, size)):
        p.text((p.width / 2, y + i * int(size * 1.48)), line, size, fill=fill, anchor="ma")


def centered_lines(p: Plot, cx: float, y: float, lines: list[str], size: int, *,
                   fill: str = INK, bold: bool = False, leading: int | None = None) -> None:
    leading = leading or int(size * 1.55)
    for i, line in enumerate(lines):
        p.text((cx, y + i * leading), line, size, bold=bold, fill=fill, anchor="ma", align="center")


def blend(p: Plot, painter) -> None:
    overlay = Image.new("RGBA", p.image.size, (0, 0, 0, 0))
    painter(ImageDraw.Draw(overlay))
    p.image = Image.alpha_composite(p.image.convert("RGBA"), overlay).convert("RGB")
    p.draw = ImageDraw.Draw(p.image)


def rotated_text(p: Plot, center: tuple[int, int], text: str, size: int, fill: str = MUTED) -> None:
    f = p.font(size)
    box = f.getbbox(text)
    w, h = box[2] - box[0] + 16, box[3] - box[1] + 16
    tile = Image.new("RGBA", (w, h), (255, 255, 255, 0))
    ImageDraw.Draw(tile).text((8 - box[0], 8 - box[1]), text, font=f, fill=fill)
    tile = tile.rotate(90, expand=True, resample=Image.Resampling.BICUBIC)
    p.image.paste(tile, (round(center[0] - tile.width / 2), round(center[1] - tile.height / 2)), tile)
    p.draw = ImageDraw.Draw(p.image)


def dashed(draw: ImageDraw.ImageDraw, a: tuple[float, float], b: tuple[float, float],
           fill: str, width: int = 4, dash: float = 16, gap: float = 11) -> None:
    dx, dy = b[0] - a[0], b[1] - a[1]
    length = math.hypot(dx, dy)
    if not length:
        return
    ux, uy = dx / length, dy / length
    at = 0.0
    while at < length:
        e = min(length, at + dash)
        draw.line((a[0] + ux * at, a[1] + uy * at, a[0] + ux * e, a[1] + uy * e),
                  fill=fill, width=width)
        at += dash + gap


def arrowhead(draw: ImageDraw.ImageDraw, a: tuple[float, float], b: tuple[float, float],
              fill: str, width: int = 7, head: int = 22) -> None:
    angle = math.atan2(b[1] - a[1], b[0] - a[0])
    left = (b[0] - head * math.cos(angle - math.pi / 6),
            b[1] - head * math.sin(angle - math.pi / 6))
    right = (b[0] - head * math.cos(angle + math.pi / 6),
             b[1] - head * math.sin(angle + math.pi / 6))
    draw.line((*a, *b), fill=fill, width=width)
    draw.polygon([b, left, right], fill=fill)


def band(ax: Axes, xs: list[float], low: list[float], high: list[float],
         color: str, alpha: int = 48) -> None:
    points_hi = [ax.point(x, y) for x, y in zip(xs, high)]
    points_lo = [ax.point(x, y) for x, y in zip(reversed(xs), reversed(low))]
    blend(ax.p, lambda d: d.polygon(points_hi + points_lo, fill=mix(color, WHITE, 0.15) + (alpha,)))


def trajectory(dataset: str) -> tuple[list[dict], list[dict]]:
    offsets = [round(-2.0 + 0.1 * i, 1) for i in range(61)]
    base = Path(r"E:\跌倒检测\02_Data\mmadl\geometry_sequences_backward") / dataset
    curves: list[list[float]] = []
    for path in sorted(base.glob("*.npz")):
        with np.load(path, allow_pickle=True) as z:
            active = z["fall_active"].astype(bool)
            observed = z["observed_mask"].astype(bool)
            features = z["features"]
            labels = z["label_name"].astype(str)
            timestamps = z["timestamp"].astype(float)
            changes = np.diff(np.r_[0, active.astype(int), 0])
            starts = np.where(changes == 1)[0]
            dt = float(np.median(np.diff(timestamps)))
            for start in starts:
                if labels[start] != "Falling":
                    continue
                values = []
                for offset in offsets:
                    index = int(start) + int(round(offset / dt))
                    ok = 0 <= index < len(features) and observed[index]
                    values.append(float(features[index, 25]) if ok else float("nan"))
                curves.append(values)
    matrix = np.asarray(curves, dtype=float)
    rows, plotted = [], []
    for j, offset in enumerate(offsets):
        values = matrix[:, j]
        values = values[np.isfinite(values)]
        row = {"dataset": dataset, "offset_s": offset, "mean_z_q50_m": float(np.mean(values)),
               "q25_z_q50_m": float(np.percentile(values, 25)),
               "q75_z_q50_m": float(np.percentile(values, 75)), "n_events": int(len(values))}
        rows.append(row)
        plotted.append(row)
    return rows, plotted


def figure1() -> None:
    p = Plot(2400, 1300)
    title(p, "毫米波点云的事件对齐高度与帧内密度",
          "原始几何序列 · 毫米波源域与家庭域 · 均值轨迹、四分位带与全部已观测帧分布")
    raw = {}
    for dataset in ("mm-ADL", "mm-ADL-Home"):
        rows, _ = trajectory(dataset)
        raw[dataset] = rows
    write_csv("fig1_event_aligned_trajectory.csv",
              raw["mm-ADL"] + raw["mm-ADL-Home"])
    counts = {d: max(r["n_events"] for r in raw[d]) for d in raw}
    # These are all labelled falling runs in the full geometry archives, not a
    # single participant.  The evaluation cohort is a separate held-out subset.
    assert counts == {"mm-ADL": 636, "mm-ADL-Home": 145}, counts

    ax = Axes(p, (170, 265, 1120, 1000), (-2.0, 4.0), (-1.35, 0.25))
    xt = [-2, -1, 0, 1, 2, 3, 4]
    yt = [-1.2, -1.0, -0.8, -0.6, -0.4, -0.2, 0.0]
    ax.grid(xt, yt, xfmt=lambda v: f"{int(v)}", yfmt=lambda v: f"{v:.1f}")
    p.panel_title(645, 200, "a", "事件对齐的点云高度轨迹", size=40)
    p.text((920, 245), "实线：事件均值   ·   阴影：P25–P75", 28, fill=MUTED, anchor="ra")
    # The event-start guide is solid with a label so that it is distinct from data.
    zero_x = ax.x(0.0)
    p.draw.line((zero_x, 385, zero_x, ax.B), fill="#788797", width=3)
    p.text((zero_x + 12, ax.B - 32), "事件起点 0 s", 28, fill=MUTED, anchor="la")

    for dataset, color in (("mm-ADL", BLUE), ("mm-ADL-Home", AMBER)):
        rows = raw[dataset]
        xs = [r["offset_s"] for r in rows]
        means = [r["mean_z_q50_m"] for r in rows]
        lows = [r["q25_z_q50_m"] for r in rows]
        highs = [r["q75_z_q50_m"] for r in rows]
        band(ax, xs, lows, highs, color)
        ax.line(xs, means, color, width=7)
    legend_dot(p, 190, 300, BLUE, f"毫米波源域 mm-ADL（{counts['mm-ADL']} 个事件）", size=29)
    legend_dot(p, 190, 345, AMBER, f"家庭域 mm-ADL-Home（{counts['mm-ADL-Home']} 个事件）", size=29)
    p.text((645, 1056), "相对于事件起点的时间（s）", 31, fill=INK, anchor="ma")
    rotated_text(p, (76, 633), "点云高度中位数 Z50（m）", 31)

    # Right panel: frame-level point-cloud density, recomputed from all observed geometry frames.
    density = LEDGER["pointcloud_density"]
    density_rows = []
    for d in ("mm-ADL", "mm-ADL-Home"):
        density_rows.append({"dataset": d, **density[d]})
    write_csv("fig1_frame_point_density.csv", density_rows)
    ax2 = Axes(p, (1365, 265, 2250, 1000), (0.5, 2.5), (0, 112))
    ax2.grid([], list(range(0, 101, 20)), yfmt=lambda v: f"{int(v)}")
    p.panel_title(1808, 200, "b", "每帧点云点数", size=40)
    p.text((2215, 245), "柱：中位数   ·   误差线：P5–P95", 28, fill=MUTED, anchor="ra")
    for x_value, dataset, color, name in ((1.0, "mm-ADL", BLUE, "mm-ADL"),
                                          (2.0, "mm-ADL-Home", AMBER, "mm-ADL-Home")):
        d = density[dataset]
        x = ax2.x(x_value)
        y0, y1 = ax2.y(0), ax2.y(d["median_points"])
        p.draw.rounded_rectangle((x - 111, y1, x + 111, y0 + 1), radius=12, fill=color)
        # Darker vertical whisker with caps and a white centre point.
        yhi, ylo = ax2.y(d["p95"]), ax2.y(d["p05"])
        p.draw.line((x, yhi, x, ylo), fill=INK, width=6)
        for yy in (yhi, ylo):
            p.draw.line((x - 38, yy, x + 38, yy), fill=INK, width=6)
        p.draw.ellipse((x - 10, y1 - 10, x + 10, y1 + 10), fill=WHITE, outline=INK, width=4)
        p.text((x, y1 - 25), f"{d['median_points']:.0f}", 42, bold=True, fill=INK, anchor="mm",
               stroke_width=7, stroke_fill=WHITE)
        p.text((x, ax2.B + 27), name, 32, bold=True, fill=INK, anchor="ma")
        p.text((x, ax2.B + 74), f"P5–P95：{d['p05']:.0f}–{d['p95']:.0f} 点", 28, fill=MUTED, anchor="ma")
    rotated_text(p, (1252, 633), "每帧点云点数", 31)
    footer(p,
           "高度轨迹按跌倒标注起点对齐，仅统计雷达已观测帧，未作插补；右图统计各域全部已观测几何帧。"
           "柱为中位数，误差线为经验 P5–P95，非推断置信区间。",
           1192, size=28)
    path = OUT / "fig1_pointcloud_height_density.png"
    p.save(path)
    register(path, 1, "事件对齐的点云高度与帧内点数", ["pointcloud_density", "geometry_sequences_backward"])


def figure2() -> None:
    p = Plot(2600, 1430)
    title(p, "Nested donor selection and continuous event-level evaluation",
          "Held-out participant per fold; other donors serve separate adaptation and validation roles; validation budget gates rule selection")
    cards = [
        ("Point-cloud frames", ["Synchronized 3D point clouds", "mm-ADL / mm-ADL-Home"], PALE_BLUE, BLUE),
        ("Geometry sequences", ["30 geometric/motion features", "40-frame window · 0.2 s stride"], PALE_TEAL, TEAL),
        ("Candidate classifiers", ["RF / logistic regression / HGB", "XGBoost / TCN"], PALE_AMBER, AMBER),
        ("Causal event decoding", ["Threshold, smoothing, min run", "Merge adjacent alarm episodes"], "#F1EDF6", PURPLE),
        ("Event evaluation", ["Recall on continuous-valid exposure", "Non-event alarm rate", "Decision latency"], PALE_GRAY, INK),
    ]
    xs = [140, 614, 1088, 1562, 2036]
    top, bottom, width = 290, 622, 424
    for i, ((name, lines, fill, accent), x0) in enumerate(zip(cards, xs)):
        p.box((x0, top, x0 + width, bottom), fill, accent, radius=28, width=4)
        cx = x0 + width / 2
        p.draw.ellipse((cx - 25, top + 16, cx + 25, top + 66), fill=accent)
        p.text((cx, top + 41), str(i + 1), 29, bold=True, fill=WHITE, anchor="mm")
        p.text((cx, top + 82), name, 34, bold=True, fill=INK, anchor="ma")
        centered_lines(p, cx, top + 151, lines, 23, fill=INK, leading=43)
        if i < len(cards) - 1:
            arrowhead(p.draw, (x0 + width + 8, (top + bottom) / 2), (xs[i + 1] - 10, (top + bottom) / 2),
                      MUTED, width=8, head=23)

    bottom_cards = [
        (320, 880, "Donor adaptation records", ["One adaptation record per donor", "Train with source-domain windows"], "Train", 600, BLUE),
        (920, 1490, "Donor validation records", ["Other donor records select", "weights and alarm rules", "Validation budget enforced"], "Select", 1185, TEAL),
        (1530, 2100, "Held-out test participant", ["One home participant per fold", "Testing only; never used", "for model or rule selection"], "Evaluate", 1780, AMBER),
    ]
    top_b, bottom_b = 920, 1200
    for left, right, name, lines, action, tx, color in bottom_cards:
        p.box((left, top_b, right, bottom_b), PALE_GRAY, "#AAB6C1", radius=28, width=3)
        cx = (left + right) / 2
        p.text((cx, top_b + 30), name, 32, bold=True, anchor="ma")
        centered_lines(p, cx, top_b + 93, lines, 25, leading=42)
        a = (cx, top_b - 10)
        b = (tx, bottom + 10)
        dashed(p.draw, a, b, color, width=5, dash=16, gap=11)
        arrowhead(p.draw, (b[0] - (b[0] - a[0]) * 0.07, b[1] + (a[1] - b[1]) * 0.07), b, color, width=5, head=24)
        mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
        tw = p.text_width(action, 29, True)
        p.draw.rounded_rectangle((mx - tw / 2 - 13, my - 26, mx + tw / 2 + 13, my + 26),
                                 radius=12, fill=WHITE, outline=color, width=2)
        p.text((mx, my), action, 29, bold=True, fill=color, anchor="mm")

    p.text((1300, 1264), "The held-out test participant does not contribute to model training, target-weight selection, or rule selection.",
           32, bold=True, fill=INK, anchor="ma")
    footer(p, "A donor may contribute separate adaptation and validation recordings; the two sets are disjoint and neither contains a held-out test participant. "
              "TCN is evaluated only for participants with a feasible validation rule; the validation budget selects rules and is not used for test-set tuning.", 1324, size=26)
    path = OUT / "fig2_protocol_flow.png"
    p.save(path)
    register(path, 2, "嵌套供体选择与连续事件评价流程图", ["formal_main", "stats_home_far", "stats_tcn_status"])


def figure3() -> None:
    p = Plot(2600, 1400)
    title(p, "模型性能与 HGB–TCN 配对比较",
          "连续有效事件评价 · HGB 与三种基线覆盖 4 名留出受试者 · TCN 仅纳入验证侧可行的 3 名")
    main = {r["model"]: r for r in SECTIONS["formal_main"]["rows"]}
    order = ["hgb", "rf", "xgb", "lr"]
    assert set(order) <= set(main), list(main)
    shown = [{"model": model, **{k: main[model][k] for k in
              ("evaluable_events", "detected_events", "event_recall", "timely_event_recall",
               "false_alarms_per_hour", "false_alarm_episodes", "effective_monitoring_hours")}}
             for model in order]
    write_csv("fig3_formal_model_performance.csv", shown)

    # (a) Formal four-model rule performance.
    p.panel_title(690, 198, "a", "嵌套评价：命中、及时性与非事件报警", size=36)
    ax = Axes(p, (155, 390, 1225, 922), (-0.52, 3.52), (0, 108))
    ax.grid([], list(range(0, 101, 20)), yfmt=lambda v: f"{int(v)}")
    for i, model in enumerate(order):
        r = main[model]
        ax.bars([i - 0.16], [100 * r["event_recall"]], [BLUE], width=72)
        ax.bars([i + 0.16], [100 * r["timely_event_recall"]], [AMBER], width=72)
        for shift, key, color in ((-0.16, "event_recall", BLUE), (0.16, "timely_event_recall", AMBER)):
            p.text((ax.x(i + shift), ax.y(100 * r[key]) - 12), f"{100 * r[key]:.1f}",
                   28, bold=True, fill=color, anchor="mb", stroke_width=3, stroke_fill=WHITE)
        p.text((ax.x(i), ax.B + 23), MODEL_LABELS[model], 33, bold=True, fill=INK, anchor="ma")
        p.text((ax.x(i), ax.B + 72), f"{r['false_alarms_per_hour']:.2f} 次/h",
               27, fill=MUTED, anchor="ma")
    legend_dot(p, 270, 328, BLUE, "事件命中率（检测到跌倒事件）", size=29)
    legend_dot(p, 270, 369, AMBER, "及时决策召回率（1 s 及时窗内）", size=29)
    p.text((690, 1035), "柱高：事件级百分比（%）；柱下数值：非事件报警率（次/h）", 29, fill=INK, anchor="ma")

    # (b) Complete-case HGB/TCN paired outcomes and cluster-bootstrap contrasts.
    p.panel_title(1930, 198, "b", "HGB–TCN：完全病例的逐事件配对", size=36)
    p.text((1930, 294), "仅 sub-A、sub-C、sub-D；sub-B 在验证侧 2 次/h 预算内无可行规则，整体排除",
           27, fill=MUTED, anchor="ma")
    mcn = SECTIONS["stats_hgb_tcn_mcnemar"]["rows"][0]
    assert mcn["paired_events"] == 106 and mcn["subjects"] == 3
    table_left, table_right, table_top = 1735, 2365, 382
    row_h, gap = 148, 10
    col_w = (table_right - table_left) / 2
    cells = [
        (0, 0, mcn["both_detected"], "两者均命中", "#D9EEE9", TEAL),
        (0, 1, mcn["left_only_detected"], "仅 HGB 命中", "#FFE7CE", AMBER),
        (1, 0, mcn["right_only_detected"], "仅 TCN 命中", "#DCEAF5", BLUE),
        (1, 1, mcn["neither_detected"], "两者均未命中", "#EEF1F4", MUTED),
    ]
    for col, title_text in enumerate(("TCN 命中", "TCN 未命中")):
        p.text((table_left + (col + 0.5) * col_w, 346), title_text, 31, bold=True, fill=INK, anchor="ma")
    for row, title_text in enumerate(("HGB 命中", "HGB 未命中")):
        p.text((table_left - 34, table_top + row * (row_h + gap) + row_h / 2), title_text,
               31, bold=True, fill=INK, anchor="rm")
    for row, col, count, small, fill, accent in cells:
        x0 = table_left + col * col_w + gap / 2
        x1 = table_left + (col + 1) * col_w - gap / 2
        y0 = table_top + row * (row_h + gap)
        y1 = y0 + row_h
        p.box((x0, y0, x1, y1), fill, accent, radius=20, width=3)
        cx = (x0 + x1) / 2
        p.text((cx, y0 + 15), str(count), 50, bold=True, fill=INK, anchor="ma")
        p.text((cx, y0 + 91), small, 26, fill=MUTED, anchor="ma")
    p.text((table_right + 22, table_top + 57), "配对\n事件\n106 例", 28, fill=MUTED, anchor="la")

    diff_recall = [r for r in SECTIONS["stats_hgb_tcn_recall"]["rows"]
                   if r["estimand"] == "paired_difference_left_minus_right"][0]
    diff_far = [r for r in SECTIONS["stats_hgb_tcn_far"]["rows"]
                if r["estimand"] == "paired_difference_left_minus_right"][0]
    write_csv("fig3_hgb_tcn_pair_comparison.csv", [
        {"metric": "event_recall_difference_pp", "observed": diff_recall["observed"],
         "cluster_bootstrap_ci_low": diff_recall["ci_low"], "cluster_bootstrap_ci_high": diff_recall["ci_high"],
         "participants": mcn["subjects"], "paired_events": mcn["paired_events"],
         "mcnemar_left_only": mcn["mcnemar_b_left_only"], "mcnemar_right_only": mcn["mcnemar_c_right_only"],
         "mcnemar_exact_two_sided_p": mcn["mcnemar_exact_two_sided_p"]},
        {"metric": "false_alarms_per_hour_difference", "observed": diff_far["observed"],
         "cluster_bootstrap_ci_low": diff_far["ci_low"], "cluster_bootstrap_ci_high": diff_far["ci_high"],
         "participants": mcn["subjects"], "paired_events": mcn["paired_events"],
         "mcnemar_left_only": "", "mcnemar_right_only": "", "mcnemar_exact_two_sided_p": ""},
    ])

    p.text((1470, 742), "配对差异（HGB − TCN；受试者簇百分位区间）", 29, bold=True, fill=INK)

    def forest(y_line: int, label: str, value: str, value_num: float, low: float, high: float,
               xmin: float, xmax: float, ticks: list[float], color: str) -> None:
        left, right = 1785, 2435
        def fx(v: float) -> float:
            return left + (v - xmin) / (xmax - xmin) * (right - left)
        p.text((1470, y_line - 16), label, 28, fill=INK, anchor="lm")
        p.text((1900, y_line - 54), value, 27, bold=True, fill=color)
        p.draw.line((left, y_line, right, y_line), fill="#D5DEE6", width=2)
        zx = fx(0.0)
        p.draw.line((zx, y_line - 31, zx, y_line + 31), fill="#7F909F", width=3)
        xlo, xhi = fx(low), fx(high)
        p.draw.line((xlo, y_line, xhi, y_line), fill=color, width=7)
        for xx in (xlo, xhi):
            p.draw.line((xx, y_line - 13, xx, y_line + 13), fill=color, width=5)
        ox = fx(value_num)
        rr = 13
        p.draw.polygon([(ox, y_line - rr), (ox + rr, y_line), (ox, y_line + rr), (ox - rr, y_line)],
                       fill=color, outline=WHITE)
        for tick in ticks:
            tx = fx(tick)
            p.text((tx, y_line + 23), f"{tick:+g}" if tick else "0", 26, fill=MUTED, anchor="ma")

    forest(850, "事件命中风险差", f"+{diff_recall['observed']:.2f} pp   [{diff_recall['ci_low']:.2f}, +{diff_recall['ci_high']:.2f}]",
           diff_recall["observed"], diff_recall["ci_low"], diff_recall["ci_high"],
           -15, 15, [-15, -7.5, 0, 7.5, 15], BLUE)
    forest(970, "非事件报警率差", f"{diff_far['observed']:.2f} 次/h   [{diff_far['ci_low']:.2f}, +{diff_far['ci_high']:.2f}]",
           diff_far["observed"], diff_far["ci_low"], diff_far["ci_high"],
           -2, 2, [-2, -1, 0, 1, 2], AMBER)
    p.text((1470, 1066), f"不一致配对：仅 HGB 命中 {mcn['mcnemar_b_left_only']} 例、仅 TCN 命中 {mcn['mcnemar_c_right_only']} 例",
           29, fill=INK)
    p.text((1470, 1112), f"精确双侧 McNemar p = {mcn['mcnemar_exact_two_sided_p']:.3f}（事件级；未校正受试者聚类）",
           29, fill=INK)
    footer(p,
           "左：各模型经嵌套验证选定规则后的留出测试结果。右：三名可行受试者的完全病例配对，不能外推为四人的 TCN 性能。"
           "区间为受试者簇 bootstrap 百分位区间，跨 0 不表示两模型等效；McNemar 为事件级描述检验。",
            1215, size=27)
    path = OUT / "fig3_model_performance_paired.png"
    p.save(path)
    register(path, 3, "模型性能与 HGB–TCN 配对比较",
             ["formal_main", "stats_hgb_tcn_mcnemar", "stats_hgb_tcn_recall", "stats_hgb_tcn_far"])


def stage3_frame() -> pd.DataFrame:
    frame = pd.DataFrame(SECTIONS["stage3_position_phase"]["rows"])
    numeric = ["position_offset_s", "phase_offset_s", "requested_observed_frames",
               "event_recall", "timely_event_recall", "false_alarms_per_hour"]
    for col in numeric:
        frame[col] = pd.to_numeric(frame[col])
    return frame


def figure4_decision_time_english():
    """English rendering of the post hoc home-domain decision-time sensitivity."""
    home_table = pd.read_csv(ROOT / "user_evidence" / "user_decision_tolerance_sensitivity.csv")
    delta_col = "跌倒标注结束后允许时长（秒）"
    recall_col = "及时决策召回率（%）"
    model_names = {"HGB": "HGB", "RF": "RF", "XGBoost": "XGBoost", "逻辑回归": "LR"}
    colors = {"HGB": BLUE, "RF": "#D9772E", "XGBoost": GREEN, "LR": PURPLE}
    curves = {}
    for key, label in model_names.items():
        frame = home_table[home_table["模型"] == key].sort_values(delta_col)
        curves[label] = (frame[delta_col].astype(float).to_numpy(), frame[recall_col].astype(float).to_numpy())

    p = Plot(3000, 1500)
    title(p, "Timely decision recall under the post hoc decision-time sensitivity",
          "Fixed home-domain alarms; each model is evaluated on the same 146 held-out test events. Only the allowable delay after annotated fall end changes.")

    left, right, top_y, bottom = 155, 1835, 370, 1020
    p.panel_title((left + right) / 2, 220, "a", "Recall across the full post hoc grid", size=38)
    a = Axes(p, (left, top_y, right, bottom), (0, 2.05), (15, 100))
    for tick in (20, 40, 60, 80, 100):
        yy = round(a.y(tick))
        p.draw.line((left, yy, right, yy), fill=GRID, width=2)
        p.text((left - 18, yy), str(tick), 30, fill=MUTED, anchor="rm")
    for tick in (0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0):
        xx = round(a.x(tick))
        p.draw.line((xx, bottom, xx, bottom + 14), fill="#71808F", width=3)
        p.text((xx, bottom + 22), f"{tick:g}", 29, fill=MUTED, anchor="ma")
    p.draw.line((left, bottom, right, bottom), fill="#71808F", width=3)
    for xx_value, color, label_text, dx in ((0.5, AMBER, "0.5 s", -10), (1.0, BLUE, "1.0 s (primary)", 12)):
        xx = round(a.x(xx_value))
        dashed(p.draw, (xx, top_y + 8), (xx, bottom), color, width=4, dash=15, gap=9)
        p.text((xx + dx, bottom - 12), label_text, 28, bold=True, fill=color, anchor="lb")
    for label in ("HGB", "RF", "XGBoost", "LR"):
        xs, ys = curves[label]
        color = colors[label]
        pts = [(round(a.x(float(x))), round(a.y(float(y)))) for x, y in zip(xs, ys)]
        p.draw.line(pts, fill=color, width=4, joint="curve")
        for xx, yy in pts:
            p.draw.ellipse((xx - 6, yy - 6, xx + 6, yy + 6), fill=color)
        for target in (0.5, 1.0):
            value = float(ys[abs(xs - target) < 1e-9][0])
            xx, yy = round(a.x(target)), round(a.y(value))
            p.draw.ellipse((xx - 11, yy - 11, xx + 11, yy + 11), fill=color, outline=WHITE, width=3)
    for i, label in enumerate(("HGB", "RF", "XGBoost", "LR")):
        lx = left + 20 + i * 205
        p.draw.line((lx, 316, lx + 48, 316), fill=colors[label], width=5)
        p.draw.ellipse((lx + 18, 310, lx + 30, 322), fill=colors[label])
        p.text((lx + 62, 316), label, 29, bold=True, fill=colors[label], anchor="lm")
    p.text(((left + right) / 2, bottom + 82), "Allowed delay after annotated fall end, δ (s)", 31, fill=INK, anchor="ma")
    p.text(((left + right) / 2, bottom + 145), "Marked values: δ=0.5 s (post hoc) and δ=1.0 s (primary analysis).", 27, fill=MUTED, anchor="ma")

    left_b, right_b, top_b, bottom_b = 2210, 2680, 410, 930
    p.panel_title((left_b + right_b) / 2 + 95, 220, "b", "Change from 1.0 s to 0.5 s", size=38)
    b = Axes(p, (left_b, top_b, right_b, bottom_b), (30, 100), (0, 1))
    for tick in (30, 40, 50, 60, 70, 80, 90, 100):
        xx = round(b.x(tick))
        p.draw.line((xx, top_b, xx, bottom_b), fill=GRID, width=2)
        p.text((xx, bottom_b + 18), str(tick), 28, fill=MUTED, anchor="ma")
    p.draw.line((left_b, bottom_b, right_b, bottom_b), fill="#71808F", width=3)
    p.draw.ellipse((left_b - 2, top_b - 95, left_b + 24, top_b - 69), fill=AMBER)
    p.text((left_b + 34, top_b - 82), "δ=0.5 s", 29, bold=True, fill=INK, anchor="lm")
    p.draw.ellipse((left_b + 264, top_b - 95, left_b + 290, top_b - 69), fill=BLUE)
    p.text((left_b + 300, top_b - 82), "δ=1.0 s (primary)", 29, bold=True, fill=INK, anchor="lm")
    p.text((right_b + 165, top_b - 38), "Recall loss", 30, bold=True, fill=INK, anchor="mb")
    p.text((right_b + 165, top_b + 2), "(1.0 → 0.5 s)", 26, fill=MUTED, anchor="mb")
    order = ("HGB", "RF", "XGBoost", "LR")
    for i, label in enumerate(order):
        yy = 485 + i * 132
        xs, ys = curves[label]
        v05 = float(ys[abs(xs - 0.5) < 1e-9][0])
        v10 = float(ys[abs(xs - 1.0) < 1e-9][0])
        x05, x10 = round(b.x(v05)), round(b.x(v10))
        color = colors[label]
        p.draw.line((x05, yy, x10, yy), fill="#CBD5DF", width=9)
        p.text((left_b - 24, yy), label, 32, bold=True, fill=color, anchor="rm")
        p.text((x05 + (-30 if label == "RF" else 0), yy - 24), f"{v05:.2f}%", 28, bold=True, fill=AMBER, anchor="mb")
        p.text((x10 + (30 if label == "RF" else 0), yy - 24), f"{v10:.2f}%", 28, bold=True, fill=BLUE, anchor="mb")
        p.draw.ellipse((x05 - 16, yy - 16, x05 + 16, yy + 16), fill=AMBER, outline=WHITE, width=3)
        p.draw.ellipse((x10 - 16, yy - 16, x10 + 16, yy + 16), fill=BLUE, outline=WHITE, width=3)
        p.text((2980, yy), f"−{v10 - v05:.2f} pp", 31, bold=True, fill=INK, anchor="rm")
    p.text(((left_b + right_b) / 2, bottom_b + 82), "Timely decision recall (%)", 31, fill=INK, anchor="ma")
    p.text(((left_b + right_b) / 2 + 90, bottom_b + 145), "Same 146 events; not independent measurements.", 27, fill=MUTED, anchor="ma")

    footer(p,
           "H(δ) counts an event when the first output-ready time of any frozen alarm episode lies in [annotated onset, annotated end+δ]. Each event is counted once per δ; alarm output and the 1.0 s primary evaluation remain unchanged. The δ=0.5 s result and full grid are post hoc descriptive sensitivity analyses, not independent validation. By definition, widening the inclusion window cannot reduce hits.",
           1195, size=29)
    path = OUT / "fig4_decision_time_sensitivity.png"
    p.save(path)
    register(path, 4, "Post hoc sensitivity of timely decision recall to the allowed decision delay",
             ["user_evidence/user_decision_tolerance_sensitivity.csv"])


def figure4() -> None:
    frame = stage3_frame()
    hgb = frame[(frame["model"] == "hgb") & (frame["kind"] == "position_count")]
    counts = hgb.groupby(["position_offset_s", "requested_observed_frames"], as_index=False)[
        ["event_recall", "timely_event_recall", "false_alarms_per_hour"]].mean()
    counts["event_recall_pct"] = 100 * counts["event_recall"]
    counts["timely_event_recall_pct"] = 100 * counts["timely_event_recall"]
    counts.to_csv(DATA / "fig4_hgb_count_position_phase_mean.csv", index=False, encoding="utf-8-sig")
    fixed = frame[(frame["model"] == "hgb") & (frame["kind"] == "fixed_time")]
    fixed_rows = fixed.groupby("position_offset_s", as_index=False)[
        ["event_recall", "timely_event_recall", "false_alarms_per_hour"]].mean()
    fixed_rows.to_csv(DATA / "fig4_hgb_fixed_1s_position_phase_mean.csv", index=False, encoding="utf-8-sig")
    k20 = frame[(frame["model"].isin(["hgb", "rf", "xgb"])) & (frame["kind"] == "position_count")
                & (frame["requested_observed_frames"] == 20)]
    k20_rows = k20.groupby(["model", "position_offset_s"], as_index=False)[
        ["event_recall", "timely_event_recall", "false_alarms_per_hour"]].mean()
    k20_rows.to_csv(DATA / "fig4_three_models_k20_position_phase_mean.csv", index=False, encoding="utf-8-sig")
    assert len(counts) == 16 and len(fixed_rows) == 4 and len(k20_rows) == 12

    p = Plot(2700, 1320)
    title(p, "缺帧干预下的事件命中表现：数量、位置与跨模型比较",
          "固定模型与规则 · 仅改变观测掩码，不改时间戳、事件标签或评价窗口 · HGB 为三相位均值")
    order = [-1.0, 0.0, 1.0, 2.0]
    yticks = [30, 40, 50, 60, 70, 80, 90, 100]

    # (a) Equal-phase-average event recall as the requested number of deleted frames grows.
    p.panel_title(580, 200, "a", "固定删除帧数：事件命中随 K 变化", size=33)
    ax = Axes(p, (150, 350, 1010, 920), (2.5, 22.5), (30, 103))
    ax.grid([5, 10, 15, 20], yticks, xfmt=lambda v: f"K={int(v)}", yfmt=lambda v: f"{int(v)}")
    for pos in order:
        sub = counts[counts["position_offset_s"] == pos].sort_values("requested_observed_frames")
        ax.line(sub["requested_observed_frames"], sub["event_recall_pct"], POSITION_COLORS[pos], width=6, marker=True)
        if pos == 0.0:
            for _, r in sub[sub["requested_observed_frames"].isin([15.0, 20.0])].iterrows():
                px, py = ax.point(r["requested_observed_frames"], r["event_recall_pct"])
                p.text((px + 17, py - 24), f"{r['event_recall_pct']:.1f}", 29, bold=True, fill=RED, anchor="lm",
                       stroke_width=3, stroke_fill=WHITE)
    # A compact in-panel legend sits in the unused lower-left region.
    p.draw.rounded_rectangle((177, 668, 500, 886), radius=18, fill="#FBFCFD", outline=GRID, width=2)
    for i, pos in enumerate(order):
        legend_dot(p, 194, 708 + i * 45, POSITION_COLORS[pos], POSITION_LABELS[pos], size=28)
    p.text((580, 999), "请求删除的已观测帧数 K（帧）", 31, fill=INK, anchor="ma")
    rotated_text(p, (76, 635), "事件命中率（%）", 31)

    # (b) Fixed one-second window, each bar is the mean over three phase offsets.
    p.panel_title(1440, 200, "b", "固定 1 s 窗口：缺口位置效应", size=33)
    axb = Axes(p, (1120, 350, 1780, 920), (-0.55, 3.55), (30, 103))
    axb.grid([], yticks, yfmt=lambda v: f"{int(v)}")
    clean = SECTIONS["stage3_clean"]["rows"]
    clean_hgb = [r for r in clean if r["model"] == "hgb"][0]
    clean_recall = 100 * clean_hgb["event_recall"]
    for i, pos in enumerate(order):
        val = float(fixed_rows[fixed_rows["position_offset_s"] == pos]["event_recall"].iloc[0]) * 100
        axb.bars([i], [val], [POSITION_COLORS[pos]], width=92)
        p.text((axb.x(i), axb.y(val) - 15), f"{val:.1f}", 32, bold=True, fill=POSITION_COLORS[pos],
               anchor="mb", stroke_width=4, stroke_fill=WHITE)
        p.text((axb.x(i), axb.B + 23), POSITION_SHORT[pos], 31, bold=True, fill=INK, anchor="ma")
    base_y = round(axb.y(clean_recall))
    dashed(p.draw, (axb.L, base_y), (axb.R, base_y), INK, width=3, dash=15, gap=10)
    p.text((axb.L + 4, base_y - 12), f"无额外缺帧 {clean_recall:.1f}", 27, fill=INK, anchor="lb",
           stroke_width=3, stroke_fill=WHITE)
    p.text((1450, 999), "缺口起点相对事件起点的位置（s）", 31, fill=INK, anchor="ma")

    # (c) Equal K=20 audit across the three tabular models that were actually run.
    p.panel_title(2265, 200, "c", "等量删除 20 帧：跨模型比较", size=33)
    axc = Axes(p, (1930, 350, 2590, 920), (-0.55, 3.55), (30, 103))
    axc.grid([], yticks, yfmt=lambda v: f"{int(v)}")
    model_order = ["hgb", "rf", "xgb"]
    model_colors = {"hgb": BLUE, "rf": TEAL, "xgb": AMBER}
    for i, pos in enumerate(order):
        for j, model in enumerate(model_order):
            rr = k20_rows[(k20_rows["model"] == model) & (k20_rows["position_offset_s"] == pos)].iloc[0]
            val = 100 * float(rr["event_recall"])
            xpos = i + (j - 1) * 0.27
            axc.bars([xpos], [val], [model_colors[model]], width=38)
            p.text((axc.x(xpos), axc.y(val) - 8), f"{val:.1f}", 23, bold=True, fill=model_colors[model],
                   anchor="mb", stroke_width=2, stroke_fill=WHITE)
        p.text((axc.x(i), axc.B + 23), POSITION_SHORT[pos], 31, bold=True, fill=INK, anchor="ma")
    for i, model in enumerate(model_order):
        legend_dot(p, 1952 + i * 205, 300, model_colors[model], MODEL_LABELS[model], size=29)
    p.text((2265, 999), "三相位平均事件命中率（%）", 31, fill=INK, anchor="ma")

    footer(p,
           "每项为四名留出受试者的事件级汇总；固定删除 K 帧与固定 1 s 窗口是两类干预，不能互作替代。"
           "删除事件起点及早期帧时命中下降最明显，删除事件后 +2 s 的窗口影响很小。本图为固定规则的压力测试，不重训模型或重选规则。",
           1113, size=28)
    path = OUT / "fig5_missing_frame_degradation.png"
    p.save(path)
    register(path, 5, "缺帧干预下的事件命中表现", ["stage3_position_phase", "stage3_clean"])


def figure5() -> None:
    frame = stage3_frame()
    hgb_counts = frame[(frame["model"] == "hgb") & (frame["kind"] == "position_count")]
    event_matrix = 100 * hgb_counts.groupby(["position_offset_s", "requested_observed_frames"])[
        "event_recall"].mean().unstack()
    timely_matrix = 100 * hgb_counts.groupby(["position_offset_s", "requested_observed_frames"])[
        "timely_event_recall"].mean().unstack()
    positions, k_values = [-1.0, 0.0, 1.0, 2.0], [5.0, 10.0, 15.0, 20.0]
    event_matrix = event_matrix.reindex(index=positions, columns=k_values)
    timely_matrix = timely_matrix.reindex(index=positions, columns=k_values)
    assert event_matrix.notna().all().all() and timely_matrix.notna().all().all()
    export_rows = []
    for pos in positions:
        for k in k_values:
            export_rows.append({
                "position_offset_s": pos, "requested_observed_frames": k,
                "phase_offsets_averaged_s": "0.0;0.1;0.2",
                "event_recall_pct": float(event_matrix.loc[pos, k]),
                "timely_event_recall_pct": float(timely_matrix.loc[pos, k]),
                "event_recall": float(event_matrix.loc[pos, k] / 100),
                "timely_event_recall": float(timely_matrix.loc[pos, k] / 100),
            })
    write_csv("fig5_hgb_position_count_heatmaps.csv", export_rows)

    p = Plot(2960, 1360)
    title(p, "HGB 选择性删帧的位置与数量效应",
          "固定规则 · 行为缺口位置，列为删除的已观测帧数 K · 三相位均值 · 四名留出受试者的事件级汇总")
    low_color, dark_color = "#EEF5FA", "#083D61"
    vmin, vmax = 35.0, 100.0

    def matrix_panel(left: int, right: int, top: int, bottom: int, data, heading: str) -> None:
        p.panel_title((left + right) / 2, 195, heading.split("|")[0], heading.split("|")[1], size=39)
        cw, ch = (right - left) / 4, (bottom - top) / 4
        for ci, k in enumerate(k_values):
            p.text((left + (ci + 0.5) * cw, top - 42), f"K = {int(k)}", 32, bold=True, fill=INK, anchor="mm")
        for ri, pos in enumerate(positions):
            cy = top + (ri + 0.5) * ch
            p.text((left - 24, cy), POSITION_LABELS[pos], 30, fill=INK, anchor="rm")
            for ci, k in enumerate(k_values):
                val = float(data.loc[pos, k])
                strength = max(0.0, min(1.0, (val - vmin) / (vmax - vmin)))
                fill = mix(low_color, dark_color, strength)
                x0, y0 = left + ci * cw, top + ri * ch
                p.draw.rectangle((x0, y0, x0 + cw, y0 + ch), fill=fill, outline=WHITE, width=5)
                p.text((x0 + cw / 2, y0 + ch / 2), f"{val:.1f}%", 46, bold=True,
                       fill=WHITE if strength > 0.56 else INK, anchor="mm")
        # Vertical gradient and calibrated ticks.
        bar_l, bar_r = right + 36, right + 70
        for yy in range(top, bottom + 1):
            strength = (bottom - yy) / max(1, bottom - top)
            p.draw.line((bar_l, yy, bar_r, yy), fill=mix(low_color, dark_color, strength), width=1)
        p.draw.rectangle((bar_l, top, bar_r, bottom), outline="#8291A0", width=2)
        for tick in (40, 50, 60, 70, 80, 90, 100):
            yy = bottom - (tick - vmin) / (vmax - vmin) * (bottom - top)
            p.draw.line((bar_r, yy, bar_r + 9, yy), fill=MUTED, width=2)
            p.text((bar_r + 16, yy), str(tick), 27, fill=MUTED, anchor="lm")
        bar_label = "及时决策召回率\n（%）" if "及时" in heading else "事件命中率\n（%）"
        p.text(((bar_l + bar_r) / 2, top - 94), bar_label, 26, fill=MUTED, anchor="ma", align="center")
        p.text(((left + right) / 2, bottom + 32), "纵轴：缺口位置（相对事件起点）   ·   横轴：删除帧数 K",
               29, fill=MUTED, anchor="ma")

    matrix_panel(360, 1300, 345, 925, event_matrix, "a|事件命中率")
    matrix_panel(1790, 2730, 345, 925, timely_matrix, "b|及时决策召回率")
    footer(p,
            "颜色越深表示数值越高，两面板共用 35%–100% 色阶。每格先汇总四名留出受试者，再对 0.0、0.1、0.2 s 三相位取均值。"
           "删除事件起点或早期帧是主要敏感区：K 从 5 增至 20 时，事件起点命中率由 93.4% 降至 43.6%，及时决策召回率由 91.3% 降至 38.8%；"
           "删除事件后 +2 s 的窗口则接近无额外缺帧基线。",
           1122, size=26)
    path = OUT / "fig6_position_count_heatmaps.png"
    p.save(path)
    register(path, 6, "HGB 位置×数量缺帧热图", ["stage3_position_phase"])


def figure6() -> None:
    frame = stage3_frame()
    phase = frame[(frame["model"] == "hgb") & (frame["kind"] == "position_count")
                  & (frame["requested_observed_frames"] == 20)].copy()
    event = (100 * phase.pivot(index="phase_offset_s", columns="position_offset_s",
                               values="event_recall")).sort_index()
    timely = (100 * phase.pivot(index="phase_offset_s", columns="position_offset_s",
                                values="timely_event_recall")).sort_index()
    phases, positions = [0.0, 0.1, 0.2], [-1.0, 0.0, 1.0, 2.0]
    event, timely = event.reindex(index=phases, columns=positions), timely.reindex(index=phases, columns=positions)
    assert event.notna().all().all() and timely.notna().all().all() and len(phase) == 12
    rows = []
    for pos in positions:
        for ph in phases:
            rows.append({"position_offset_s": pos, "fixed_requested_frames": 20, "phase_offset_s": ph,
                         "event_recall_pct": float(event.loc[ph, pos]),
                         "timely_event_recall_pct": float(timely.loc[ph, pos]),
                         "event_recall": float(event.loc[ph, pos] / 100),
                         "timely_event_recall": float(timely.loc[ph, pos] / 100)})
    write_csv("fig6_hgb_k20_position_phase.csv", rows)

    p = Plot(2600, 1300)
    title(p, "固定删除 20 帧的位置与相位敏感性：命中与及时决策",
          "HGB · 固定规则 · 每个条件删除 20 个已观测帧 · 各点为四名留出受试者的事件级汇总")
    for i, pos in enumerate(positions):
        legend_dot(p, 270 + i * 565, 186, POSITION_COLORS[pos], POSITION_LABELS[pos], size=29)
    yticks = list(range(30, 101, 10))

    def curve_panel(left: int, right: int, data, number: str, panel_name: str, y_label: str,
                    label_x: int, label_center: int) -> None:
        p.panel_title((left + right) / 2, 258, number, panel_name, size=38)
        ax = Axes(p, (left, 365, right, 935), (-0.022, 0.222), (30, 100))
        ax.grid([0.0, 0.1, 0.2], yticks, xfmt=lambda v: f"{v:.1f}", yfmt=lambda v: f"{int(v)}")
        for pos in positions:
            xs = phases
            ys = [float(data.loc[ph, pos]) for ph in phases]
            color = POSITION_COLORS[pos]
            ax.line(xs, ys, color, width=6, marker=True, marker_radius=10)
            if pos == 0.0:
                for xv, yv in zip(xs, ys):
                    px, py = ax.point(xv, yv)
                    p.text((px + 18, py - 29), f"{yv:.1f}", 29, bold=True, fill=color, anchor="lm",
                           stroke_width=4, stroke_fill=WHITE)
        p.text(((left + right) / 2, 1024), "相位偏移（s）", 31, fill=INK, anchor="ma")
        rotated_text(p, (label_x, (365 + 935) / 2), y_label, 31, fill=INK)

    curve_panel(175, 1170, event, "a", "事件命中率", "事件命中率（%）", 84, 670)
    curve_panel(1500, 2495, timely, "b", "及时决策召回率", "及时决策召回率（%）", 1410, 1997)
    footer(p,
           "“位置”表示缺口相对事件起点的时窗，“相位”表示在该位置继续平移缺口起点。固定删除 20 帧时，事件起点对相位最敏感："
           "相位从 0.0 后移至 0.2 s，命中率由 51.4% 降至 37.0%，及时决策召回率由 45.2% 降至 33.6%；其余位置相对平缓。"
           "本图为固定规则的描述性压力测试，未重训模型或重选规则。",
           1108, size=28)
    path = OUT / "fig7_position_phase_hit_timely.png"
    p.save(path)
    register(path, 7, "等量删帧的位置×相位命中与及时曲线", ["stage3_position_phase"])


def hatched_rect(p: Plot, rect: tuple[int, int, int, int], color: tuple[int, int, int, int],
                 gap: int = 24, width: int = 3) -> None:
    x0, y0, x1, y1 = rect

    def paint(draw: ImageDraw.ImageDraw) -> None:
        # 45-degree diagonal hatch clipped analytically to the cell rectangle.
        for offset in range(int(y0 - x1), int(y1 - x0) + 1, gap):
            xl, xr = max(x0, y0 - offset), min(x1, y1 - offset)
            if xr > xl:
                draw.line((xl, xl + offset, xr, xr + offset), fill=color, width=width)

    blend(p, paint)


def figure7() -> None:
    source = SECTIONS["stats_room_rotation_cells"]["rows"]
    assert len(source) == 16
    rooms = ["room-01", "room-02", "room-03", "room-04"]
    cells = {(r["donor_room_designated"], r["test_room"]): r for r in source}
    assert set(cells) == {(d, t) for d in rooms for t in rooms}
    export_rows = []
    for donor in rooms:
        for test in rooms:
            r = cells[(donor, test)]
            # Two target rooms receive two planned arms; the remaining target
            # rooms receive four.  This is an ex-ante design property, not a
            # post-hoc inference from the number of feasible arms.
            scheduled = 2 if test == "room-04" else 4
            export_rows.append({
                "donor_room_designated": donor, "test_room": test, "evaluated_arms": int(r["arms"]),
                "scheduled_arms": scheduled, "scheduled_two_arms": scheduled == 2,
                "complete_scheduled_arms": int(r["arms"]) == scheduled,
                "incomplete_evaluation": int(r["arms"]) < scheduled,
                "event_recall": r["event_recall"], "event_recall_pct": 100 * r["event_recall"],
                "false_alarms_per_hour": r["false_alarms_per_hour"],
                "evaluable_events": r["evaluable_events"], "detected_events": r["detected_events"],
                "false_alarm_episodes": r["false_alarm_episodes"],
            })
    write_csv("fig7_room_rotation_4x4_cells.csv", export_rows)

    p = Plot(3000, 1360)
    title(p, "4×4 房间轮换：事件召回率与非事件报警率",
          "HGB · 供体固定权重 10 · 行：指定供体房间；列：目标测试房间")
    recall_low, recall_dark = "#EEF5FA", "#073B5C"
    far_low, far_dark = "#FFF5E8", "#8A2E08"

    def room_matrix(left: int, right: int, top: int, bottom: int, number: str, heading: str,
                    far: bool) -> None:
        p.panel_title((left + right) / 2, 195, number, heading, size=39)
        cw, ch = (right - left) / 4, (bottom - top) / 4
        for ci, room in enumerate(rooms):
            p.text((left + (ci + 0.5) * cw, top - 47), room, 32, bold=True, fill=INK, anchor="mm")
        for ri, donor in enumerate(rooms):
            cy = top + (ri + 0.5) * ch
            p.text((left - 25, cy), donor, 32, bold=True, fill=INK, anchor="rm")
            for ci, target in enumerate(rooms):
                r = cells[(donor, target)]
                value = float(r["false_alarms_per_hour"] if far else 100 * r["event_recall"])
                if far:
                    strength = max(0.0, min(1.0, value / 18.0))
                    fill = mix(far_low, far_dark, strength)
                    shown = f"{value:.2f}"
                else:
                    strength = max(0.0, min(1.0, (value - 50.0) / 50.0))
                    fill = mix(recall_low, recall_dark, strength)
                    shown = f"{value:.1f}%"
                x0, y0 = int(round(left + ci * cw)), int(round(top + ri * ch))
                x1, y1 = int(round(left + (ci + 1) * cw)), int(round(top + (ri + 1) * ch))
                p.draw.rectangle((x0, y0, x1, y1), fill=fill, outline=WHITE, width=4)
                dark_text = strength <= 0.47
                ink = INK if dark_text else WHITE
                arms = int(r["arms"])
                scheduled = 2 if target == "room-04" else 4
                if arms < scheduled:
                    hatch_rgb = (30, 45, 61, 115) if dark_text else (255, 255, 255, 135)
                    hatched_rect(p, (x0 + 3, y0 + 3, x1 - 3, y1 - 3), hatch_rgb, gap=25, width=3)
                    p.draw.rectangle((x0 + 3, y0 + 3, x1 - 3, y1 - 3), outline=RED, width=5)
                    p.text(((x0 + x1) / 2, (y0 + y1) / 2 - 24), shown, 47, bold=True, fill=ink, anchor="mm",
                           stroke_width=2, stroke_fill=fill)
                    p.text(((x0 + x1) / 2, (y0 + y1) / 2 + 34), f"仅 {arms}/{scheduled} 可评", 27, bold=True, fill=ink,
                           anchor="mm", stroke_width=2, stroke_fill=fill)
                elif scheduled == 2:
                    p.text(((x0 + x1) / 2, (y0 + y1) / 2 - 24), shown, 47, bold=True, fill=ink, anchor="mm")
                    p.text(((x0 + x1) / 2, (y0 + y1) / 2 + 34), f"{arms}/{scheduled} 可评", 28, bold=True, fill=ink,
                           anchor="mm", stroke_width=2, stroke_fill=fill)
                else:
                    p.text(((x0 + x1) / 2, (y0 + y1) / 2), shown, 48, bold=True, fill=ink, anchor="mm")
        # Calibrated vertical colour bar.
        bar_l, bar_r = right + 36, right + 70
        vmin, vmax = (0.0, 18.0) if far else (50.0, 100.0)
        light, dark = (far_low, far_dark) if far else (recall_low, recall_dark)
        for yy in range(top, bottom + 1):
            strength = (bottom - yy) / max(1, bottom - top)
            p.draw.line((bar_l, yy, bar_r, yy), fill=mix(light, dark, strength), width=1)
        p.draw.rectangle((bar_l, top, bar_r, bottom), outline="#8291A0", width=2)
        ticks = [0, 3, 6, 9, 12, 15, 18] if far else [50, 60, 70, 80, 90, 100]
        for tick in ticks:
            yy = bottom - (tick - vmin) / (vmax - vmin) * (bottom - top)
            p.draw.line((bar_r, yy, bar_r + 9, yy), fill=MUTED, width=2)
            p.text((bar_r + 16, yy), str(tick), 28, fill=MUTED, anchor="lm")
        bar_title = "非事件报警率\n（次/h）" if far else "事件召回率\n（%）"
        p.text(((bar_l + bar_r) / 2, top - 98), bar_title, 26, fill=MUTED, anchor="ma", align="center")
        p.text(((left + right) / 2, bottom + 32),
               "纵轴：指定供体房间   ·   横轴：目标测试房间", 29, fill=MUTED, anchor="ma")

    room_matrix(225, 1280, 345, 925, "a", "事件召回率", far=False)
    room_matrix(1710, 2765, 345, 925, "b", "非事件报警率", far=True)
    footer(p,
           "斜线红框：计划 4 个臂，仅 1 个满足验证预算并可评价；未评价臂不计入数值，也不代表零非事件报警。"
           "room-04→room-04 为计划 2 个臂且均已评价；其余格为 4/4 可评。轮换臂存在重复暴露，仅作描述性汇总。",
           1107, size=28)
    path = OUT / "fig8_room_rotation_4x4.png"
    p.save(path)
    register(path, 8, "4×4 房间轮换矩阵", ["stats_room_rotation_cells", "stage4_room_infeasible"])


def figure9():
    """Plot the independent bathroom replication from frozen outputs only."""
    ext = json.loads((ROOT / "v11_replication_evidence.json").read_text(encoding="utf-8"))
    timing = ext["timing"]
    attr = ext["attribution"]
    cond = ext["derived_measurement_analyses"]["actual_acquisition_conditions"]
    all_p = timing["primary_all_annotated_p02"]
    full_p = timing["sensitivity_fully_monitorable"]
    home_table = pd.read_csv(ROOT / "user_evidence" / "user_decision_tolerance_sensitivity.csv")
    home_rows = home_table[home_table["模型"] == "HGB"].set_index("跌倒标注结束后允许时长（秒）")
    home05 = float(home_rows.loc[0.5, "及时决策召回率（%）"])
    home10 = float(home_rows.loc[1.0, "及时决策召回率（%）"])

    p = Plot(3300, 1640)
    title(p, "Independent bathroom FMCW replication: timing, subgroups, and alarm attribution",
          "Left: home-domain HGB reference; middle/right: independent P02 held-out test (33 recordings, 301 falls). Descriptive protocol re-examination only; no model ranking.")

    # (a) Paired dots: same timing criterion, two allowable delays.
    left, right, top_y, bottom = 490, 1050, 385, 925
    p.panel_title((left + right) / 2, 218, "a", "Decision-time allowance: 0.5 s → 1.0 s", size=37)
    a = Axes(p, (left, top_y, right, bottom), (67.0, 94.5), (0, 1))
    for tick in (70, 75, 80, 85, 90):
        xx = round(a.x(tick))
        p.draw.line((xx, top_y, xx, bottom), fill=GRID, width=2)
        p.text((xx, bottom + 18), str(tick), 29, fill=MUTED, anchor="ma")
    p.draw.line((left, bottom, right, bottom), fill="#71808F", width=3)
    p.text(((left + right) / 2, bottom + 148), "Timely decision recall (%)", 30, fill=INK, anchor="ma")
    p.text(((left + right) / 2, bottom + 76), "Same alarms, two allowances; line length = difference", 24, fill=MUTED, anchor="ma")
    rows = [
        (465, "Home HGB\n(nested held-out)", home05, home10, True),
        (675, "Bathroom P02\nall annotations", all_p["recall_0.5s_percent"], all_p["recall_1s_percent"], False),
        (880, "Bathroom P02\nfully monitorable", full_p["recall_0.5s_percent"], full_p["recall_1s_percent"], False),
    ]
    for yy, label, v05, v10, is_home in rows:
        p.text((left - 26, yy), label, 30, bold=True, fill=INK, anchor="rm", align="right")
        x05, x10 = round(a.x(v05)), round(a.x(v10))
        p.draw.line((x05, yy, x10, yy), fill="#9AA9B6", width=8)
        p.draw.ellipse((x05 - 15, yy - 15, x05 + 15, yy + 15), fill=AMBER, outline=WHITE, width=3)
        p.draw.ellipse((x10 - 15, yy - 15, x10 + 15, yy + 15), fill=BLUE, outline=WHITE, width=3)
        p.text((x05, yy - 30), f"{v05:.2f}%", 30, fill=AMBER, anchor="mb")
        p.text((x10, yy + 29), f"{v10:.2f}%", 30, fill=BLUE, anchor="ma")
        delta = v10 - v05
        if is_home:
            p.text(((x05 + x10) / 2, yy - 55), f"Δ +{delta:.2f} pp", 32, bold=True, fill=INK, anchor="mb")
        else:
            p.text((max(x05, x10) + 36, yy), f"Δ +{delta:.2f} pp", 30, bold=True, fill=INK, anchor="lm")
    p.draw.ellipse((122, 294, 146, 318), fill=AMBER)
    p.text((157, 306), "0.5 s", 29, fill=INK, anchor="lm")
    p.draw.ellipse((282, 294, 306, 318), fill=BLUE)
    p.text((317, 306), "1.0 s (primary evaluation)", 29, fill=INK, anchor="lm")

    # (b) Three actual acquisition conditions in the single held-out participant.
    left_b, right_b, top_b, bottom_b = 1315, 2075, 385, 925
    p.panel_title((left_b + right_b) / 2, 218, "b", "Same 1.0 s allowance: actual acquisition conditions", size=34)
    b = Axes(p, (left_b, top_b, right_b, bottom_b), (0, 100), (0, 1))
    for tick in (0, 25, 50, 75, 100):
        xx = round(b.x(tick))
        p.draw.line((xx, top_b, xx, bottom_b), fill=GRID, width=2)
        p.text((xx, bottom_b + 18), str(tick), 29, fill=MUTED, anchor="ma")
    p.draw.line((left_b, bottom_b, right_b, bottom_b), fill="#71808F", width=3)
    p.text(((left_b + right_b) / 2, bottom_b + 80), "P02 timely recall with non-event alarm rate", 29, fill=INK, anchor="ma")
    p.text(((left_b + right_b) / 2, 314), "Similar recall can mask very different alarm burdens", 27, fill=MUTED, anchor="ma")
    b_rows = [
        (465, "All P02", all_p["recall_1s_percent"], all_p["H_1s"], all_p["N"], attr["non_event_rate_per_hour"], TEAL),
        (605, "Shower off", cond["shower_off"]["recall_1s_percent"], cond["shower_off"]["H_1s"], cond["shower_off"]["events"], cond["shower_off"]["non_event_rate_per_hour"], BLUE),
        (750, "Top spray on", cond["top_spray_on"]["recall_1s_percent"], cond["top_spray_on"]["H_1s"], cond["top_spray_on"]["events"], cond["top_spray_on"]["non_event_rate_per_hour"], GREEN),
        (895, "Side spray on", cond["side_spray_on"]["recall_1s_percent"], cond["side_spray_on"]["H_1s"], cond["side_spray_on"]["events"], cond["side_spray_on"]["non_event_rate_per_hour"], AMBER),
    ]
    for yy, label, value, hits, n, non_event_rate, color in b_rows:
        p.text((left_b - 18, yy), label, 30, bold=True, fill=INK, anchor="rm")
        x0, x1 = round(b.x(0)), round(b.x(value))
        p.draw.rounded_rectangle((x0, yy - 34, x1, yy + 34), radius=8, fill=color)
        if value >= 65:
            cx = (x0 + x1) / 2
            p.text((cx, yy - 14), f"{hits}/{n} · {value:.2f}%", 24, bold=True, fill=WHITE, anchor="mm")
            p.text((cx, yy + 15), f"non-event {non_event_rate:.2f} alarms/h", 23, bold=True, fill=WHITE, anchor="mm")
        else:
            p.text((x1 + 18, yy - 14), f"{hits}/{n} · {value:.2f}%", 24, bold=True, fill=INK, anchor="lm")
            p.text((x1 + 18, yy + 15), f"non-event {non_event_rate:.2f} alarms/h", 23, bold=True, fill=INK, anchor="lm")

    # (c) Same P02 episodes, two attribution definitions sharing exposure T.
    left_c, right_c, top_c, bottom_c = 2300, 2920, 385, 925
    p.panel_title((left_c + right_c) / 2, 218, "c", "Alarm attribution for the same episodes", size=37)
    c = Axes(p, (left_c, top_c, right_c, bottom_c), (0, 2.8), (0, 18.0))
    for tick in (0, 5, 10, 15):
        yy = round(c.y(tick))
        p.draw.line((left_c, yy, right_c, yy), fill=GRID, width=2)
        p.text((left_c - 17, yy), str(tick), 29, fill=MUTED, anchor="rm")
    p.draw.line((left_c, bottom_c, right_c, bottom_c), fill="#71808F", width=3)
    p.text(((left_c + right_c) / 2, bottom_c + 162), "Non-event alarm rate (alarms/h)", 29, fill=INK, anchor="ma")
    indet = attr["annotation_indeterminate"]
    rate_conf = attr["confirmed_false_alarm_rate_per_hour"]
    rate_indet = attr["annotation_indeterminate_rate_per_hour"]
    rate_all = attr["non_event_rate_per_hour"]
    width = 120
    for xv, label in ((0.62, "Confirmed false alarms\n(14 episodes)"), (2.02, "All non-event alarms\n(18 episodes)")):
        x0 = round(c.x(xv) - width / 2)
        x1 = round(c.x(xv) + width / 2)
        if xv < 1:
            y0 = round(c.y(rate_conf))
            p.draw.rounded_rectangle((x0, y0, x1, bottom_c), radius=9, fill=RED)
            p.text(((x0 + x1) / 2, y0 - 18), f"{rate_conf:.2f} alarms/h", 31, bold=True, fill=RED, anchor="mb")
        else:
            y_conf = round(c.y(rate_conf))
            y_all = round(c.y(rate_all))
            p.draw.rounded_rectangle((x0, y_conf, x1, bottom_c), radius=8, fill=RED)
            p.draw.rounded_rectangle((x0, y_all, x1, y_conf + 1), radius=8, fill=PURPLE)
            p.draw.rectangle((x0, y_conf, x1, y_conf + 12), fill=PURPLE)
            p.text(((x0 + x1) / 2, y_all - 18), f"{rate_all:.2f} alarms/h", 31, bold=True, fill=PURPLE, anchor="mb")
            p.draw.line((x1 + 6, (y_all + y_conf) / 2, x1 + 30, (y_all + y_conf) / 2), fill=PURPLE, width=3)
            p.text((x1 + 40, (y_all + y_conf) / 2), f"Attribution-\nindeterminate\n{indet} episodes · {rate_indet:.2f} alarms/h",
                   26, fill=PURPLE, anchor="lm")
        p.text(((x0 + x1) / 2, bottom_c + 38), label, 27, bold=True, fill=INK, anchor="ma", align="center")
    p.text((left_c - 8, 1120), "232 episodes = 214 event-associated + 18 non-event;", 28, fill=INK, anchor="la")
    p.text((left_c - 8, 1172), "0 recovery-associated episodes.", 28, fill=INK, anchor="la")
    p.text((left_c - 8, 1224), "Rate difference = 3.41 alarms/h, entirely from", 28, fill=INK, anchor="la")
    p.text((left_c - 8, 1276), "attribution-indeterminate episodes.", 28, fill=INK, anchor="la")

    footer(p,
           "External data: prespecified roles are P01 top-spray training, P01 side-spray validation, and P02 all held-out recordings. Within TOP_SPRAY, recording-name prefixes separate shower-off from top-spray-on; SIDE_SPRAY is side-spray-on. P02 contains 10 start-boundary events; the fully monitorable sensitivity removes only those 10 from the denominator and reuses the same alarms. Strata are descriptive and do not test causal spray effects or cross-dataset model superiority.",
           1480, size=27)
    path = OUT / "fig9_external_replication.png"
    p.save(path)
    register(path, 9, "Independent bathroom radar replication: timing, subgroups, and alarm attribution",
             ["v11_replication_evidence.json", "timing", "attribution", "strata"])


def figure10():
    """Two post hoc measurement analyses of the frozen external replication."""
    ext = json.loads((ROOT / "v11_replication_evidence.json").read_text(encoding="utf-8"))
    derived = ext["derived_measurement_analyses"]
    val = derived["validation_resolution"]
    tol = derived["annotation_coverage_tolerance"]["tau_rows"]

    p = Plot(2800, 1500)
    title(p, "External replication: budget resolution and annotation-coverage tolerance",
          "Post hoc counting only on frozen candidate rules, alarm episodes, and annotation intervals; no retraining, rule reselection, or alarm regeneration")

    # (a) One non-event alarm is already larger than the entire residual budget.
    left, right, base, top_y = 190, 1230, 880, 380
    p.panel_title(710, 225, "a", "Validation budget limited by integer-count resolution", size=36)
    xmax = 5.3
    def ax_x(value: float) -> float:
        return left + (right - left) * value / xmax
    allowed_right = round(ax_x(val["budget_per_hour"]))
    p.draw.rectangle((left, top_y, allowed_right, base), fill="#EAF4F0")
    p.draw.rectangle((left, top_y, right, base), outline="#D6DDD9", width=2)
    for tick in (0, 1, 2, 3, 4, 5):
        xx = round(ax_x(tick))
        p.draw.line((xx, base, xx, base + 14), fill="#71808F", width=3)
        p.text((xx, base + 24), str(tick), 30, fill=MUTED, anchor="ma")
    p.draw.line((left, base, right, base), fill="#71808F", width=4)
    p.text(((left + right) / 2, base + 90), "Non-event alarm rate (alarms/h; one point per candidate rule)", 29, fill=INK, anchor="ma")
    xb, xq = round(ax_x(val["budget_per_hour"])), round(ax_x(val["one_episode_rate_per_hour"]))
    dashed(p.draw, (xb, top_y + 45), (xb, base), RED, width=5, dash=14, gap=10)
    p.text((xb - 14, top_y + 40), "Budget: 2.00 alarms/h", 29, bold=True, fill=RED, anchor="mb")
    p.text((left + 10, top_y + 52), "Within budget", 33, bold=True, fill=GREEN, anchor="la")
    p.text((left + 10, top_y + 98), "Zero-alarm results only", 29, fill=GREEN, anchor="la")

    markers = [
        (0.0, 124, "0 episodes\n124 candidates", TEAL),
        (val["one_episode_rate_per_hour"], 13, "1 episode = 2.395/h\n13 candidates", AMBER),
        (2.0 * val["one_episode_rate_per_hour"], 2, "2 episodes = 4.789/h\n2 candidates", MUTED),
    ]
    for rate_value, count, label_text, color in markers:
        xx = round(ax_x(rate_value))
        yy = base - 150
        p.draw.ellipse((xx - 30, yy - 30, xx + 30, yy + 30), fill=color, outline=WHITE, width=4)
        label_top = yy - 165
        label_w = max(p.text_width(part, 29, True) for part in label_text.split("\n"))
        p.draw.rounded_rectangle((xx - label_w / 2 - 9, label_top - 5, xx + label_w / 2 + 9, label_top + 83),
                                 radius=9, fill=WHITE)
        p.text((xx, label_top), label_text, 29, bold=True, fill=color, anchor="ma", align="center")
    p.text((right - 18, base - 82), "≥3 episodes: 23 candidates", 29, bold=True, fill=INK, anchor="ra")
    p.text((right - 18, base - 43), "≥7.184 alarms/h, beyond plotted range", 26, fill=MUTED, anchor="ra")

    left_note = (
        f"Validation exposure is only {val['validation_exposure_hours']:.6f} h ({val['validation_decision_scores']:,} valid decision scores). "
        f"One non-event alarm corresponds to {val['one_episode_rate_per_hour']:.4f} alarms/h, already above the 2 alarms/h budget; "
        f"the maximum permitted integer alarm count is {val['max_non_event_episodes_allowed']}. Among the 124 candidates with zero non-event episodes, "
        "117 emitted no alarms at all and seven only event-associated episodes. Every feasible rule therefore has zero non-event alarms; "
        "this is not evidence of high specificity."
    )
    for i, line in enumerate(p.wrap(left_note, right - left, 27)):
        p.text((left, 1028 + i * 40), line, 27, fill=INK, anchor="la")

    # (b) Tolerance changes only the attribution of fixed non-event episodes.
    left_b, right_b, bases, top_b = 1490, 2380, 880, 380
    p.panel_title((left_b + right_b) / 2, 225, "b", "Attribution under annotation-coverage tolerance", size=36)
    b = Axes(p, (left_b, top_b, right_b, bases), (-0.45, 3.45), (0, 20))
    for tick in (0, 5, 10, 15, 20):
        yy = round(b.y(tick))
        p.draw.line((left_b, yy, right_b, yy), fill=GRID, width=2)
        p.text((left_b - 16, yy), str(tick), 30, fill=MUTED, anchor="rm")
    p.draw.line((left_b, bases, right_b, bases), fill="#71808F", width=3)
    p.text(((left_b + right_b) / 2, bases + 90), "Annotation-coverage tolerance τ (ms; 0 = original strict criterion)", 29, fill=INK, anchor="ma")
    for i, row in enumerate(tol):
        xx = round(b.x(i))
        conf, indet = row["confirmed_false_alarm"], row["annotation_indeterminate"]
        yc, yi = round(b.y(conf)), round(b.y(conf + indet))
        p.draw.rounded_rectangle((xx - 64, yc, xx + 64, bases), radius=8, fill=RED)
        p.draw.rounded_rectangle((xx - 64, yi, xx + 64, yc + 1), radius=8, fill=PURPLE)
        p.draw.rectangle((xx - 64, yc, xx + 64, yc + 10), fill=PURPLE)
        p.text((xx, yi - 18), f"{conf + indet} episodes", 29, bold=True, fill=INK, anchor="mb")
        p.text((xx, bases - 18), str(conf), 31, bold=True, fill=WHITE, anchor="mb")
        if indet > 0:
            p.text((xx + 76, (yc + yi) / 2), f"{indet}", 29, bold=True, fill=PURPLE, anchor="lm")
        label = "0 (strict)" if i == 0 else f"{int(row['tolerance_ms'])} ms"
        p.text((xx, bases + 24), label, 31, fill=INK, anchor="ma")
        p.text((xx, bases + 153), f"{row['confirmed_false_alarm_rate_per_hour']:.2f} alarms/h", 27, bold=True, fill=RED, anchor="ma")
        p.text((xx, bases + 193), f"+ {row['annotation_indeterminate_rate_per_hour']:.2f} alarms/h", 26, fill=PURPLE, anchor="ma")

    p.draw.rounded_rectangle((2435, 435, 2465, 465), radius=4, fill=RED)
    p.text((2478, 450), "Confirmed false alarms", 27, fill=INK, anchor="lm")
    p.draw.rounded_rectangle((2435, 486, 2465, 516), radius=4, fill=PURPLE)
    p.text((2478, 501), "Indeterminate", 27, fill=INK, anchor="lm")

    right_note = (
        "Uncovered gaps for the four indeterminate episodes: 1.400 s, 105.56 ms, 9.17 ms, and 0.50 ms. "
        "At τ=10 ms, only the two sub-frame gaps (9.17 and 0.50 ms) become covered: attribution-indeterminate episodes fall from 4 to 2, "
        "and confirmed false alarms rise from 14 to 16. Rates change from 11.93 to 13.64 alarms/h (confirmed) and from 3.41 to 1.70 alarms/h (indeterminate). "
        "τ=50 and 100 ms add nothing. All-non-event alarms stay at 18 episodes and 15.34 alarms/h. The strict criterion remains primary; "
        "τ is a boundary sensitivity, not an annotation-error rate or a clinical-tolerance estimate."
    )
    for i, line in enumerate(p.wrap(right_note, 1270, 26)):
        p.text((left_b, 1118 + i * 38), line, 26, fill=INK, anchor="la")

    footer(p,
           "Left: recount of the 162 frozen validation candidates; each score contributes 0.2 s of exposure. Right: reassessment of annotation coverage for the 18 frozen non-event episodes only; event association, recovery association, total non-event episodes, exposure, and model outputs are unchanged. Both are post hoc measurement analyses and are not used to reselect threshold, smoothing, minimum run length, or public test rules.",
           1380, size=25)
    path = OUT / "fig10_budget_resolution_tolerance.png"
    p.save(path)
    register(path, 10, "Budget resolution and annotation-coverage tolerance in external replication",
             ["derived_measurement_analyses", "validation_resolution", "annotation_coverage_tolerance"])



if __name__ == "__main__":
    figure1()
    figure2()
    figure3()
    register(OUT / "fig4_decision_time_sensitivity.png", 4,
             "决策时限对及时决策召回率的事后敏感性",
             ["user_evidence/user_decision_tolerance_sensitivity.csv"])
    figure4()
    figure5()
    figure6()
    figure7()
    figure9()
    figure10()
    manifest_path = ROOT / "figures_manifest.json"
    manifest_path.write_text(json.dumps({"schema": "v11-figures-2", "evidence_ledger": str(LEDGER_PATH),
                                         "user_supplied_figure": "figures/fig4_decision_time_sensitivity.png",
                                         "figures": MANIFEST}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"manifest: {manifest_path}", flush=True)
