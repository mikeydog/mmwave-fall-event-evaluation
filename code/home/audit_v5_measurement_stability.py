"""Per-subject and leave-one-subject-out stability of the v5 measurement findings.

This is a read-only secondary analysis of already frozen evaluation tables.
It does not read raw signals, refit a model, select a rule, or change any
existing result.  The two input families have different roles:

* ``frozen_rule_diagnostic/per_person_test.csv`` compares the three evaluation
  scopes under the SAME fixed rule.  It is used for the scope/measurement-range
  stability analysis (including the HGB rate across scopes).
* ``formal_main/per_person_test.csv`` uses each fold's selected rule.  It is
  used for the alarm-attribution ranking analysis.

The unit of resampling is the held-out subject.  Leave-one-subject-out output
is descriptive sensitivity evidence, not a new population-level confidence
interval or a formal equivalence/dominance test.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EVALUATION_DIR = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v5_three_tier_evaluation_1s_backward"
    / "evaluation_from_complete_score_archive_label1s"
)
DEFAULT_FORMAL_DIR = EVALUATION_DIR / "formal_main"
DEFAULT_DIAGNOSTIC_DIR = EVALUATION_DIR / "frozen_rule_diagnostic"
DEFAULT_OUTPUT = (
    ROOT
    / "04_Experiments"
    / "mmadl_geom_v1"
    / "v5_measurement_audits_1s_backward"
    / "stability"
)

MODELS = ("hgb", "rf", "xgb", "lr")
SCOPES = ("label_retained", "continuously_valid", "all_candidates")
SUBJECTS = ("sub-A", "sub-B", "sub-C", "sub-D")
RESIDUAL = "none__all_subjects"
EPS = 1e-12

COUNT_COLUMNS = (
    "events",
    "detected_events",
    "timely_detected_events",
    "false_alarm_episodes",
    "confirmed_false_alarms",
    "recovery_associated_alarms",
    "annotation_indeterminate_alarms",
    "known_non_event_false_alarms",
)
REQUIRED = set(COUNT_COLUMNS) | {
    "model",
    "test_subject",
    "effective_monitoring_hours",
    "false_alarms_per_hour",
    "confirmed_false_alarms_per_hour",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen input: {path}")
    frame = pd.read_csv(path, encoding="utf-8-sig")
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"{path}: missing required columns: {sorted(missing)}")
    return frame


def _validate_counts(frame: pd.DataFrame, label: str) -> None:
    for column in COUNT_COLUMNS:
        values = pd.to_numeric(frame[column], errors="raise").to_numpy(float)
        if not np.all(np.isfinite(values)) or np.any(values < 0) or np.any(values != np.round(values)):
            raise ValueError(f"{label}: {column} must contain finite non-negative integers")
        frame[column] = values.astype(np.int64)
    hours = pd.to_numeric(frame["effective_monitoring_hours"], errors="raise").to_numpy(float)
    if not np.all(np.isfinite(hours)) or np.any(hours <= 0):
        raise ValueError(f"{label}: effective_monitoring_hours must be finite and positive")
    if np.any(frame["detected_events"] > frame["events"]):
        raise ValueError(f"{label}: detected_events exceeds events")
    if np.any(frame["timely_detected_events"] > frame["detected_events"]):
        raise ValueError(f"{label}: timely_detected_events exceeds detected_events")
    if np.any(frame["known_non_event_false_alarms"] != (
        frame["confirmed_false_alarms"] + frame["recovery_associated_alarms"]
    )):
        raise ValueError(f"{label}: known_non_event_false_alarms is inconsistent")
    if np.any(frame["false_alarm_episodes"] != (
        frame["confirmed_false_alarms"]
        + frame["recovery_associated_alarms"]
        + frame["annotation_indeterminate_alarms"]
    )):
        raise ValueError(f"{label}: non-event components do not sum to false_alarm_episodes")
    rate = frame["false_alarm_episodes"].to_numpy(float) / hours
    confirmed_rate = frame["confirmed_false_alarms"].to_numpy(float) / hours
    for column, expected in (
        ("false_alarms_per_hour", rate),
        ("confirmed_false_alarms_per_hour", confirmed_rate),
    ):
        supplied = pd.to_numeric(frame[column], errors="raise").to_numpy(float)
        if not np.allclose(supplied, expected, rtol=1e-10, atol=1e-12):
            raise ValueError(f"{label}: {column} disagrees with count / effective hours")


def validate_inputs(formal: pd.DataFrame, diagnostic: pd.DataFrame) -> None:
    """Fail closed unless inputs match the frozen per-subject output contract."""

    if set(formal["model"].astype(str)) != set(MODELS):
        raise ValueError("formal_main: expected exactly the four frozen models")
    if set(diagnostic["model"].astype(str)) != set(MODELS):
        raise ValueError("frozen_rule_diagnostic: expected exactly the four frozen models")
    if set(formal["test_subject"].astype(str)) != set(SUBJECTS):
        raise ValueError("formal_main: expected exactly sub-A..sub-D")
    if set(diagnostic["test_subject"].astype(str)) != set(SUBJECTS):
        raise ValueError("frozen_rule_diagnostic: expected exactly sub-A..sub-D")
    if len(formal) != 16 or formal.duplicated(["model", "test_subject"]).any():
        raise ValueError("formal_main: expected one row per model x subject")
    if len(diagnostic) != 48 or diagnostic.duplicated(
        ["model", "test_subject", "scope"]
    ).any():
        raise ValueError("frozen_rule_diagnostic: expected one row per model x subject x scope")
    if set(diagnostic["scope"].astype(str)) != set(SCOPES):
        raise ValueError("frozen_rule_diagnostic: unexpected scope labels")
    _validate_counts(formal.copy(), "formal_main")
    _validate_counts(diagnostic.copy(), "frozen_rule_diagnostic")


def _sort_key(model: str, *scope: str) -> tuple[int, ...]:
    out = (MODELS.index(model),)
    out += tuple(SCOPES.index(item) if item in SCOPES else 99 for item in scope)
    return out


def _enrich(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    hours = result["effective_monitoring_hours"].to_numpy(float)
    result["event_recall"] = result["detected_events"].to_numpy(float) / result["events"].to_numpy(float)
    result["timely_recall"] = result["timely_detected_events"].to_numpy(float) / result["events"].to_numpy(float)
    result["total_non_event_alarm_rate_per_hour"] = result["false_alarm_episodes"].to_numpy(float) / hours
    result["confirmed_false_alarm_rate_per_hour"] = result["confirmed_false_alarms"].to_numpy(float) / hours
    return result


def _pool(frame: pd.DataFrame, group: Sequence[str]) -> pd.DataFrame:
    columns = ["model"] + (["scope"] if "scope" in frame else [])
    sums = {column: "sum" for column in COUNT_COLUMNS}
    sums["effective_monitoring_hours"] = "sum"
    pooled = frame.groupby(columns, sort=False, as_index=False).agg(sums)
    return _enrich(pooled)


def _loop_subsets(frame: pd.DataFrame) -> Iterable[tuple[str, str, pd.DataFrame]]:
    for model in MODELS:
        part = frame.loc[frame["model"].astype(str) == model]
        yield model, RESIDUAL, part
        for subject in SUBJECTS:
            yield model, subject, part.loc[part["test_subject"].astype(str) != subject]


def compute_stability(formal_input: pd.DataFrame, diagnostic_input: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Return all stability tables; callable with synthetic frames in unit tests."""

    formal = formal_input.copy()
    diagnostic = diagnostic_input.copy()
    formal["model"] = formal["model"].astype(str)
    diagnostic["model"] = diagnostic["model"].astype(str)
    for frame in (formal, diagnostic):
        frame["test_subject"] = frame["test_subject"].astype(str)
    diagnostic["scope"] = diagnostic["scope"].astype(str)

    # 1. Same fixed rule, three scopes: subject and pooled views.
    range_subject = _enrich(diagnostic)
    range_subject = range_subject.sort_values(
        ["model", "scope", "test_subject"],
        key=lambda s: s.map(lambda x: MODELS.index(x) if s.name == "model"
                            else SCOPES.index(x) if s.name == "scope" else SUBJECTS.index(x)),
        ignore_index=True,
    )
    range_subject = range_subject[
        ["model", "scope", "test_subject", "events", "detected_events", "timely_detected_events",
         "event_recall", "timely_recall", "effective_monitoring_hours", "false_alarm_episodes",
         "total_non_event_alarm_rate_per_hour", "confirmed_false_alarms",
         "confirmed_false_alarm_rate_per_hour", "recovery_associated_alarms",
         "annotation_indeterminate_alarms", "known_non_event_false_alarms"]
    ]
    range_pooled = _pool(diagnostic, ["model", "scope"]).sort_values(
        ["model", "scope"], key=lambda s: s.map(lambda x: MODELS.index(x) if s.name == "model" else SCOPES.index(x)),
        ignore_index=True,
    )
    range_pooled = range_pooled[
        ["model", "scope", "events", "detected_events", "timely_detected_events",
         "event_recall", "timely_recall", "effective_monitoring_hours", "false_alarm_episodes",
         "total_non_event_alarm_rate_per_hour", "confirmed_false_alarms",
         "confirmed_false_alarm_rate_per_hour", "recovery_associated_alarms",
         "annotation_indeterminate_alarms", "known_non_event_false_alarms"]
    ]

    # Leave-one-subject-out rates are recomputed from remaining counts/hours.
    loo_rows: list[dict[str, Any]] = []
    contrast_rows: list[dict[str, Any]] = []
    for model, left_out, part in _loop_subsets(diagnostic):
        pooled = _pool(part, ["model", "scope"])
        for row in pooled.itertuples(index=False):
            loo_rows.append({
                "model": model, "left_out": left_out, "scope": row.scope,
                "events": int(row.events), "detected_events": int(row.detected_events),
                "timely_detected_events": int(row.timely_detected_events),
                "effective_monitoring_hours": float(row.effective_monitoring_hours),
                "non_event_alarms": int(row.false_alarm_episodes),
                "total_non_event_alarm_rate_per_hour": float(row.total_non_event_alarm_rate_per_hour),
                "confirmed_false_alarms": int(row.confirmed_false_alarms),
                "confirmed_false_alarm_rate_per_hour": float(row.confirmed_false_alarm_rate_per_hour),
            })
        indexed = pooled.set_index("scope")
        base = float(indexed.loc["label_retained", "total_non_event_alarm_rate_per_hour"])
        cont = float(indexed.loc["continuously_valid", "total_non_event_alarm_rate_per_hour"])
        allc = float(indexed.loc["all_candidates", "total_non_event_alarm_rate_per_hour"])
        rates = {"label_retained": base, "continuously_valid": cont, "all_candidates": allc}
        highest = max(rates, key=rates.get)
        contrast_rows.append({
            "model": model, "left_out": left_out,
            "label_retained_total_non_event_rate_per_hour": base,
            "continuously_valid_total_non_event_rate_per_hour": cont,
            "all_candidates_total_non_event_rate_per_hour": allc,
            "all_minus_label_retained_rate_per_hour": allc - base,
            "all_over_label_retained_rate_ratio": allc / base if base > 0 else math.nan,
            "continuously_valid_over_label_retained_rate_ratio": cont / base if base > 0 else math.nan,
            "highest_total_non_event_rate_scope": highest,
            "rates_ordered_label_lt_continuous_lt_all": bool(base < cont < allc),
        })
    range_loo = pd.DataFrame(loo_rows)
    range_loo["scope"] = pd.Categorical(range_loo["scope"], SCOPES, ordered=True)
    range_loo = range_loo.sort_values(["model", "left_out", "scope"]).reset_index(drop=True)
    range_loo["scope"] = range_loo["scope"].astype(str)
    range_contrasts = pd.DataFrame(contrast_rows)
    range_contrasts["model"] = pd.Categorical(range_contrasts["model"], MODELS, ordered=True)
    range_contrasts = range_contrasts.sort_values(["model"]).reset_index(drop=True)
    range_contrasts["model"] = range_contrasts["model"].astype(str)

    # 2. Formal selected rules: same alarm records under two accounting meanings.
    attribution_subject = _enrich(formal)
    attribution_subject = attribution_subject.sort_values(
        ["model", "test_subject"], key=lambda s: s.map(lambda x: MODELS.index(x) if s.name == "model" else SUBJECTS.index(x)),
        ignore_index=True,
    )
    attribution_subject = attribution_subject[
        ["model", "test_subject", "events", "detected_events", "timely_detected_events",
         "event_recall", "timely_recall", "effective_monitoring_hours", "false_alarm_episodes",
         "total_non_event_alarm_rate_per_hour", "confirmed_false_alarms",
         "confirmed_false_alarm_rate_per_hour", "recovery_associated_alarms",
         "annotation_indeterminate_alarms", "known_non_event_false_alarms"]
    ]
    attribution_rows: list[dict[str, Any]] = []
    for model, left_out, part in _loop_subsets(formal):
        pooled = _pool(part, ["model"]).iloc[0]
        attribution_rows.append({
            "model": model, "left_out": left_out,
            "events": int(pooled.events), "detected_events": int(pooled.detected_events),
            "timely_detected_events": int(pooled.timely_detected_events),
            "effective_monitoring_hours": float(pooled.effective_monitoring_hours),
            "non_event_alarms": int(pooled.false_alarm_episodes),
            "confirmed_false_alarms": int(pooled.confirmed_false_alarms),
            "recovery_associated_alarms": int(pooled.recovery_associated_alarms),
            "annotation_indeterminate_alarms": int(pooled.annotation_indeterminate_alarms),
            "confirmed_false_alarm_rate_per_hour": float(pooled.confirmed_false_alarm_rate_per_hour),
            "total_non_event_alarm_rate_per_hour": float(pooled.total_non_event_alarm_rate_per_hour),
        })
    attribution_loo = pd.DataFrame(attribution_rows)
    attribution_loo["confirmed_rank_low_is_better"] = attribution_loo.groupby("left_out")[
        "confirmed_false_alarm_rate_per_hour"
    ].rank(method="min").astype(int)
    attribution_loo["total_non_event_rank_low_is_better"] = attribution_loo.groupby("left_out")[
        "total_non_event_alarm_rate_per_hour"
    ].rank(method="min").astype(int)
    attribution_loo["model"] = pd.Categorical(attribution_loo["model"], MODELS, ordered=True)
    attribution_loo = attribution_loo.sort_values(["left_out", "model"]).reset_index(drop=True)
    attribution_loo["model"] = attribution_loo["model"].astype(str)

    pair_rows: list[dict[str, Any]] = []
    for left_out in [RESIDUAL] + list(SUBJECTS):
        pair = attribution_loo.loc[
            (attribution_loo["left_out"] == left_out) & attribution_loo["model"].isin(["hgb", "rf"])
        ].set_index("model")
        if set(pair.index) != {"hgb", "rf"}:
            continue
        row: dict[str, Any] = {"left_out": left_out}
        for model in ("hgb", "rf"):
            for field, short in (
                ("confirmed_false_alarms", "confirmed_count"),
                ("non_event_alarms", "non_event_count"),
                ("effective_monitoring_hours", "hours"),
                ("confirmed_false_alarm_rate_per_hour", "confirmed_rate"),
                ("total_non_event_alarm_rate_per_hour", "non_event_rate"),
            ):
                row[f"{model}_{short}"] = float(pair.loc[model, field])
        for field, short in (("confirmed_rate", "confirmed"), ("non_event_rate", "non_event")):
            hgb = row[f"hgb_{field}"]
            rf = row[f"rf_{field}"]
            if abs(hgb - rf) <= EPS:
                winner = "tie"
            else:
                winner = "hgb" if hgb < rf else "rf"
            row[f"lower_{short}_rate_model"] = winner
        row["hgb_worse_than_rf_for_non_event_rate"] = bool(row["hgb_non_event_rate"] > row["rf_non_event_rate"] + EPS)
        row["hgb_better_than_rf_for_confirmed_rate"] = bool(row["hgb_confirmed_rate"] < row["rf_confirmed_rate"] - EPS)
        row["point_estimate_ranking_reverses_between_two_accountings"] = bool(
            row["hgb_better_than_rf_for_confirmed_rate"]
            and row["hgb_worse_than_rf_for_non_event_rate"]
        )
        pair_rows.append(row)
    pair_contrasts = pd.DataFrame(pair_rows)

    return {
        "stability_range_per_subject.csv": range_subject.reset_index(drop=True),
        "stability_range_pooled.csv": range_pooled.reset_index(drop=True),
        "stability_range_leave_one_subject_out.csv": range_loo,
        "stability_range_contrasts.csv": range_contrasts,
        "stability_attribution_per_subject.csv": attribution_subject.reset_index(drop=True),
        "stability_attribution_leave_one_subject_out.csv": attribution_loo,
        "stability_attribution_hgb_rf_contrasts.csv": pair_contrasts,
    }


def _frame_to_markdown(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for row in frame.itertuples(index=False):
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                cells.append("" if not np.isfinite(value) else f"{float(value):.4f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def run(formal_dir: Path, diagnostic_dir: Path, output: Path, overwrite: bool = False) -> dict[str, Any]:
    formal_path = formal_dir / "per_person_test.csv"
    diagnostic_path = diagnostic_dir / "per_person_test.csv"
    formal = _read(formal_path)
    diagnostic = _read(diagnostic_path)
    validate_inputs(formal, diagnostic)
    tables = compute_stability(formal, diagnostic)
    targets = [output / name for name in tables]
    if not overwrite and any(path.exists() for path in targets):
        raise FileExistsError("Output already exists; use a new --output or pass --overwrite explicitly")
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / name, index=False, encoding="utf-8-sig", float_format="%.12g")

    metadata = {
        "analysis": "v5_measurement_stability_per_subject",
        "execution": "user-run secondary analysis; read-only inputs",
        "unit_of_resampling": "held-out subject; leave-one-subject-out is descriptive",
        "models": list(MODELS), "scopes": list(SCOPES), "subjects": list(SUBJECTS),
        "inputs": {
            "formal_per_person": {"path": str(formal_path), "sha256": _sha256(formal_path)},
            "diagnostic_per_person": {"path": str(diagnostic_path), "sha256": _sha256(diagnostic_path)},
        },
        "no_model_fitting_or_rule_reselection": True,
        "outputs": {name: _sha256(output / name) for name in tables},
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    # Concise, auditable console view.  No values are hard-coded in this script.
    hgb = tables["stability_range_contrasts.csv"].query("model == 'hgb'")
    print("HGB fixed-rule total non-event alarm rate (count/hours), across scopes:")
    for row in hgb.itertuples(index=False):
        print(
            f"  {row.left_out:>17}  LR={row.label_retained_total_non_event_rate_per_hour:.4f}  "
            f"CV={row.continuously_valid_total_non_event_rate_per_hour:.4f}  "
            f"ALL={row.all_candidates_total_non_event_rate_per_hour:.4f}  "
            f"highest={row.highest_total_non_event_rate_scope}"
        )
    print("Formal selected rules: HGB vs RF under the two alarm-accounting definitions:")
    print(_frame_to_markdown(tables["stability_attribution_hgb_rf_contrasts.csv"]))
    print(f"Wrote {len(tables)} CSV tables and metadata.json to {output}")
    return {"tables": {name: len(table) for name, table in tables.items()}, "output": str(output)}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-dir", type=Path, default=DEFAULT_FORMAL_DIR)
    parser.add_argument("--diagnostic-dir", type=Path, default=DEFAULT_DIAGNOSTIC_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        run(args.formal_dir, args.diagnostic_dir, args.output, overwrite=args.overwrite)
    except (FileNotFoundError, ValueError, FileExistsError) as exc:
        print(f"ERROR: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
