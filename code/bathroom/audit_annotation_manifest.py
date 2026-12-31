"""Read-only audit of the supplied record/fall manifests (no radar matrices).

Example after reviewing protocol_v1.json:
python audit_annotation_manifest.py --output-dir /mnt/e/跌倒检测/04_Experiments/bathroom_fall_replication_v1/annotation_audit
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

from bathroom_protocol import (
    QC_EXCLUDED_RECORD,
    ROLE_MAP,
    STEP_FRAMES,
    STEP_S,
    FPS,
    WINDOW_FRAMES,
    build_score_times,
    score_exposure_hours,
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def audit(records: pd.DataFrame, falls: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    need_r = {"记录", "参与者", "建议用途（质控前）", "雷达帧数", "名义时长_s", "跌倒条数"}
    need_f = {"记录", "参与者", "记录内跌倒序号", "起点_s", "终点_s", "跌倒起点超出记录_1是", "1秒截止超出名义时长_1是", "起始2秒内_1是"}
    if not need_r.issubset(records.columns):
        raise ValueError(f"record manifest missing columns: {sorted(need_r - set(records.columns))}")
    if not need_f.issubset(falls.columns):
        raise ValueError(f"fall manifest missing columns: {sorted(need_f - set(falls.columns))}")
    if records["记录"].duplicated().any() or falls.duplicated(["记录", "记录内跌倒序号"]).any():
        raise ValueError("record or fall identifiers are not unique")
    if len(records) != 90 or len(falls) != 750:
        raise ValueError(f"expected 90 records and 750 falls; got {len(records)} and {len(falls)}")
    unknown = set(records["建议用途（质控前）"]) - set(ROLE_MAP)
    if unknown:
        raise ValueError(f"unknown purpose labels: {unknown}")
    if set(falls["记录"]) - set(records["记录"]):
        raise ValueError("fall manifest refers to unknown records")
    counts = falls.groupby("记录").size()
    # Zero-fall rows are blank in the supplied CSV, so read them as zero
    # before integer conversion rather than treating the blank as a failure.
    listed = pd.to_numeric(records.set_index("记录")["跌倒条数"], errors="raise").fillna(0).astype(int)
    rcheck = listed.to_dict()
    bad = [r for r in records["记录"] if int(rcheck[r]) != int(counts.get(r, 0))]
    if bad:
        raise ValueError(f"fall-count mismatch between manifests: {bad[:5]}")
    if QC_EXCLUDED_RECORD not in set(records["记录"]):
        raise ValueError("prespecified QC-excluded record is absent")

    rec = records.copy()
    rec["role_raw"] = rec["建议用途（质控前）"].astype(str)
    rec["role"] = rec["role_raw"].map(ROLE_MAP)
    rec.loc[rec["记录"] == QC_EXCLUDED_RECORD, "role"] = "excluded_qc"
    rec.loc[rec["role"] == "excluded_qc", "role_raw"] = "开发训练（整条QC隔离）"
    rec["included_in_modeling_or_evaluation"] = ~rec["role"].isin(["excluded_qc", "excluded_unlabeled"])
    rec["included_in_supervised_evaluation"] = rec["role"].isin(["train", "validation", "test_p02"])
    rec["used_for_any_model_fit_or_rule_selection"] = rec["role"].isin(["train", "validation"])

    score_counts = []
    times_first, times_last = [], []
    for n in rec["雷达帧数"].astype(int):
        _idx, t = build_score_times(n)
        score_counts.append(len(t))
        times_first.append(float(t[0]) if len(t) else None)
        times_last.append(float(t[-1] + STEP_S) if len(t) else None)
    rec["decision_scores"] = score_counts
    rec["decision_coverage_start_s"] = times_first
    rec["decision_coverage_end_s"] = times_last
    rec["exposure_hours_decision_time"] = np.array(score_counts) * STEP_S / 3600.0

    ff = falls.copy()
    rmap = rec.set_index("记录")["role"].to_dict()
    ff["role"] = ff["记录"].map(rmap)
    ff["excluded_whole_record_qc"] = ff["role"] == "excluded_qc"
    ff["analysis_scope"] = np.where(
        ff["role"].isin(["train", "validation", "test_p02"]),
        ff["role"],
        "excluded_from_supervised",
    )
    for c in ["起点_s", "终点_s", "0.5秒截止_s", "1秒截止_s"]:
        if not np.all(np.isfinite(ff[c].astype(float))) or (ff[c].astype(float) < 0).any():
            raise ValueError(f"non-finite/negative time in {c}")
    if not ((ff["起点_s"] < ff["终点_s"]) & (ff["终点_s"] < ff["1秒截止_s"])).all():
        raise ValueError("invalid fall interval ordering")
    # Explain event-set differences explicitly; never turn out-of-range events into misses.
    ff["exclusion_reason"] = ""
    ff.loc[ff["excluded_whole_record_qc"], "exclusion_reason"] = "whole_record_qc_annotation_outside_radar"
    ff["startup_onset_lt_first_ready"] = ff["起点_s"].astype(float) < (WINDOW_FRAMES / FPS - 1e-9)
    ff["deadline_1s_after_record"] = ff["1秒截止超出名义时长_1是"].astype(int).eq(1)
    ff["analysis_set_all_annotated_in_included_record"] = ~ff["excluded_whole_record_qc"]
    ff["analysis_set_fully_monitorable_sensitivity"] = (
        ff["analysis_set_all_annotated_in_included_record"]
        & ~ff["startup_onset_lt_first_ready"]
        & ~ff["deadline_1s_after_record"]
    )

    roles_order = ["train", "validation", "test_p02", "negative_p03", "negative_empty", "excluded_unlabeled", "excluded_qc"]
    role_summary = (
        rec.groupby("role", sort=False)
        .agg(records=("记录", "size"), radar_frames=("雷达帧数", "sum"), decision_scores=("decision_scores", "sum"), exposure_hours_decision_time=("exposure_hours_decision_time", "sum"))
        .reindex(roles_order)
    )
    role_summary["falls_included"] = [
        int(((ff["role"] == r) & ~ff["excluded_whole_record_qc"]).sum()) for r in roles_order
    ]
    role_summary["falls_excluded_qc"] = [int(((ff["role"] == r) & ff["excluded_whole_record_qc"]).sum()) for r in roles_order]
    role_summary["startup_events"] = [
        int(((ff["role"] == r) & ~ff["excluded_whole_record_qc"] & ff["startup_onset_lt_first_ready"]).sum()) for r in roles_order
    ]
    role_summary = role_summary.reset_index()

    # Hard expectations from the frozen dated manifests; a mismatch stops the audit.
    expect = {
        "train": (24, 92165, 334, 22810, 1.267222222222),
        "validation": (15, 30645, 80, 7517, 0.417611111111),
        "test_p02": (33, 85734, 301, 21117, 1.173166666667),
        "negative_p03": (6, 17786, 0, 4388, 0.243777777778),
        "negative_empty": (5, 6000, 0, 1450, 0.080555555556),
        # Scores/exposure are still audited for these records, but they never
        # enter supervised fitting or evaluation.  The low-level per-record
        # floor means the score counts need not equal total_frames // 4.
        "excluded_unlabeled": (6, 16124, 0, 3971, 0.220611111111),
        "excluded_qc": (1, 1079, 0, 260, 0.014444444444),
    }
    for _, row in role_summary.iterrows():
        e = expect[row["role"]]
        got = (int(row.records), int(row.radar_frames), int(row.falls_included), int(row.decision_scores))
        if got != e[:4] or abs(float(row.exposure_hours_decision_time) - e[4]) > 1e-10:
            raise ValueError(f"frozen manifest expectation failed for {row['role']}: got {got}, expected {e[:4]}")
    bad_rows = ff[ff["excluded_whole_record_qc"]]
    if len(bad_rows) != 35 or int(bad_rows["跌倒起点超出记录_1是"].sum()) != 26:
        raise ValueError("QC-excluded record does not reproduce 35 falls / 26 beyond radar")
    excluded_record = rec[rec["记录"] == QC_EXCLUDED_RECORD].iloc[0]
    if int(excluded_record["雷达帧数"]) != 1079 or abs(float(excluded_record["最晚标签终点_s"]) - 187.23833) > 1e-8:
        raise ValueError("QC frame/label mismatch")
    facts = {
        "audit_only": True,
        "no_radar_matrices_read": True,
        "n_records_source": int(len(records)),
        "n_falls_source": int(len(falls)),
        "n_roles": {str(k): int(v) for k, v in rec["role"].value_counts().items()},
        "role_summary": role_summary.replace({np.nan: None}).to_dict(orient="records"),
        "p02_fully_monitorable_sensitivity_N": int(
            ((ff["role"] == "test_p02") & ff["analysis_set_fully_monitorable_sensitivity"]).sum()
        ),
        "p02_all_annotated_N": int(((ff["role"] == "test_p02") & ff["analysis_set_all_annotated_in_included_record"]).sum()),
        "p02_startup_events": int(((ff["role"] == "test_p02") & ff["startup_onset_lt_first_ready"]).sum()),
        "p02_deadline_after_record_events": int(((ff["role"] == "test_p02") & ff["deadline_1s_after_record"]).sum()),
        "qc_excluded_record": {
            "record": QC_EXCLUDED_RECORD,
            "radar_frames": 1079,
            "radar_nominal_s": 53.95,
            "latest_label_end_s": 187.23833,
            "falls_entire_record_excluded": 35,
            "of_which_start_beyond_radar": 26,
            "disposition": "exclude whole record; do not count as model misses; no time-axis compression",
        },
        "exposure_note": "Decision-time T counts every produced score after warm-up at 0.2 s. It is not raw recording duration or a label-dependent continuously valid window.",
        "warning_counts": {
            "source_rows_with_review_note": int(records["复核提示"].notna().sum()),
            "source_warnings_are_review_flags_not_automatic_exclusions": True,
        },
    }
    return rec, ff, role_summary, bad_rows, facts


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", default=str(here / "protocol" / "inputs" / "01_记录清单.csv"))
    ap.add_argument("--falls", default=str(here / "protocol" / "inputs" / "02_跌倒时限清单.csv"))
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args(argv)
    recp, fallp, out = Path(args.records), Path(args.falls), Path(args.output_dir)
    records = pd.read_csv(recp, encoding="utf-8-sig")
    falls = pd.read_csv(fallp, encoding="utf-8-sig")
    rec, ff, summary, bad, facts = audit(records, falls)
    out.mkdir(parents=True, exist_ok=False)
    rec.to_csv(out / "record_roles_after_qc.csv", index=False, encoding="utf-8-sig")
    ff.to_csv(out / "fall_events_after_qc.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(out / "role_exposure_summary.csv", index=False, encoding="utf-8-sig")
    bad.to_csv(out / "excluded_qc_record_falls.csv", index=False, encoding="utf-8-sig")
    facts["inputs"] = [
        {"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size} for p in (recp, fallp)
    ]
    facts["note"] = "Only manifest arithmetic/QC. No model, score, alarm, threshold or test performance was computed."
    (out / "annotation_audit_summary.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": "annotation_audit_complete", "output_dir": str(out), "roles": facts["n_roles"], "p02_all_N": facts["p02_all_annotated_N"], "p02_fully_monitorable_N": facts["p02_fully_monitorable_sensitivity_N"]}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
