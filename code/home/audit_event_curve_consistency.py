from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EVENT_ROOT = ROOT / "04_Experiments" / "mmadl_fall_v2" / "event_protocols"
CURVE_PATH = EVENT_ROOT / "event_curves.csv"
OPERATING_PATH = EVENT_ROOT / "event_operating_points.csv"
REPORT_PATH = EVENT_ROOT / "event_curve_consistency.json"


def main() -> None:
    curves = pd.read_csv(CURVE_PATH, encoding="utf-8-sig")
    operating = pd.read_csv(OPERATING_PATH, encoding="utf-8-sig")
    errors = []
    warnings = []
    summary = {}

    for setup, group in curves.groupby("setup", sort=True):
        ordered = group.sort_values("threshold", ascending=False)
        recall_differences = np.diff(ordered["event_recall"].to_numpy())
        false_alarm_differences = np.diff(
            ordered["false_alarms_per_hour"].to_numpy()
        )
        if np.any(recall_differences < -1e-12):
            errors.append(
                f"{setup}: detected events decreased when threshold decreased"
            )

        nonmonotonic_count = int(np.sum(false_alarm_differences < -1e-12))
        if nonmonotonic_count:
            warnings.append(
                f"{setup}: {nonmonotonic_count} threshold steps reduced the "
                "number of false-alarm episodes because adjacent episodes merged"
            )

        setup_operating = operating.loc[operating["setup"] == setup]
        for row in setup_operating.itertuples(index=False):
            candidates = group.loc[
                np.isclose(group["threshold"], row.threshold, atol=1e-9)
            ]
            if len(candidates) != 1:
                errors.append(f"{setup}: threshold {row.threshold} not unique")
                continue
            candidate = candidates.iloc[0]
            if not np.isclose(
                candidate["event_recall"],
                row.event_recall,
                atol=1e-12,
            ):
                errors.append(
                    f"{setup}: operating recall mismatch at {row.threshold}"
                )
            if not np.isclose(
                candidate["false_alarms_per_hour"],
                row.actual_false_alarms_per_hour,
                atol=1e-12,
            ):
                errors.append(
                    f"{setup}: operating false-alarm mismatch at {row.threshold}"
                )

        summary[setup] = {
            "thresholds": int(len(group)),
            "recall_monotonic_with_lower_threshold": not bool(
                np.any(recall_differences < -1e-12)
            ),
            "episode_count_nonmonotonic_steps": nonmonotonic_count,
            "max_event_recall": float(group["event_recall"].max()),
            "max_false_alarms_per_hour": float(
                group["false_alarms_per_hour"].max()
            ),
        }

    report = {
        "passed": not errors,
        "errors": errors,
        "warnings": warnings,
        "setups": summary,
    }
    REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
