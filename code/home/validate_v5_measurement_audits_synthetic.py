"""Synthetic, offline QA for the two post-hoc measurement audit scripts.

This file creates only in-memory toy records and a temporary directory.  It
never reads a real cohort table, never fits a classifier and never invokes a
real-experiment entry point.  A passing run is software evidence only, not a
scientific result.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pandas as pd

import audit_v5_measurement_stability as stability
import run_v5_annotation_boundary_sensitivity as boundary


SUBJECT_COUNTS = dict(zip(stability.SUBJECTS, (3, 4, 2, 1)))


def _diagnostic_frame() -> pd.DataFrame:
    """A hand-computable weighted count/hours example for all 48 contract rows."""

    rows: list[dict[str, object]] = []
    # HGB has deliberately non-monotone subject counts.  Its all-scope rate is
    # not an average of per-subject rates; pooled and LOO must sum count/hours.
    hgb_counts = {
        "sub-A": (1, 2, 4), "sub-B": (0, 1, 3),
        "sub-C": (2, 2, 2), "sub-D": (1, 1, 1),
    }
    for model in stability.MODELS:
        for subject in stability.SUBJECTS:
            n = 10 + SUBJECT_COUNTS[subject]
            hours = {"sub-A": 0.5, "sub-B": 0.5, "sub-C": 1.0, "sub-D": 2.0}[subject]
            for scope in stability.SCOPES:
                if model == "hgb":
                    non_event = hgb_counts[subject][stability.SCOPES.index(scope)]
                else:
                    # Different stable but arbitrary toy values per model.
                    non_event = (stability.MODELS.index(model) + SUBJECT_COUNTS[subject]
                                 + stability.SCOPES.index(scope)) % 4
                confirmed = min(non_event, 1 if subject in {"sub-A", "sub-D"} else 0)
                recovery = 1 if non_event - confirmed >= 1 else 0
                indeterminate = non_event - confirmed - recovery
                detected = n - 1
                timely = n - 2
                rows.append({
                    "model": model, "scope": scope, "test_subject": subject,
                    "events": n, "detected_events": detected, "timely_detected_events": timely,
                    "false_alarm_episodes": non_event,
                    "confirmed_false_alarms": confirmed,
                    "recovery_associated_alarms": recovery,
                    "annotation_indeterminate_alarms": indeterminate,
                    "known_non_event_false_alarms": confirmed + recovery,
                    "effective_monitoring_hours": hours,
                    "false_alarms_per_hour": non_event / hours,
                    "confirmed_false_alarms_per_hour": confirmed / hours,
                })
    return pd.DataFrame(rows)


def _formal_frame() -> pd.DataFrame:
    """Toy formal table with a clear HGB/RF rank reversal, hours=1 each."""

    # false_alarm_episodes is the total non-event count.  Every component is
    # non-negative and sums back to it.
    values = {
        "hgb": {"sub-A": (2, 1, 1), "sub-B": (1, 0, 1), "sub-C": (2, 1, 1), "sub-D": (1, 0, 1)},
        "rf": {"sub-A": (1, 1, 0), "sub-B": (1, 1, 0), "sub-C": (1, 1, 0), "sub-D": (1, 1, 0)},
        "xgb": {"sub-A": (2, 1, 1), "sub-B": (1, 0, 1), "sub-C": (1, 0, 1), "sub-D": (1, 0, 1)},
        "lr": {"sub-A": (1, 1, 0), "sub-B": (1, 1, 0), "sub-C": (1, 0, 1), "sub-D": (1, 0, 1)},
    }
    rows: list[dict[str, object]] = []
    for model in stability.MODELS:
        for subject in stability.SUBJECTS:
            non_event, confirmed, recovery = values[model][subject]
            n = 20 + SUBJECT_COUNTS[subject]
            rows.append({
                "model": model, "test_subject": subject, "events": n,
                "detected_events": n - 1, "timely_detected_events": n - 2,
                "false_alarm_episodes": non_event, "confirmed_false_alarms": confirmed,
                "recovery_associated_alarms": recovery,
                "annotation_indeterminate_alarms": non_event - confirmed - recovery,
                "known_non_event_false_alarms": confirmed + recovery,
                "effective_monitoring_hours": 1.0,
                "false_alarms_per_hour": float(non_event),
                "confirmed_false_alarms_per_hour": float(confirmed),
            })
    return pd.DataFrame(rows)


def _check_stability() -> int:
    formal = _formal_frame()
    diagnostic = _diagnostic_frame()
    stability.validate_inputs(formal, diagnostic)
    tables = stability.compute_stability(formal, diagnostic)
    assert len(tables) == 7
    pooled = tables["stability_range_pooled.csv"].set_index(["model", "scope"])
    assert len(pooled) == 12
    # HGB toy fixed-rule counts: LR 4, CV 6, ALL 10; total exposure 4 h.
    for scope, count in zip(stability.SCOPES, (4, 6, 10)):
        row = pooled.loc[("hgb", scope)]
        assert int(row["false_alarm_episodes"]) == count
        assert math.isclose(row["effective_monitoring_hours"], 4.0)
        assert math.isclose(row["total_non_event_alarm_rate_per_hour"], count / 4.0)
    hgb = tables["stability_range_contrasts.csv"].query("model == 'hgb'")
    assert len(hgb) == 5
    assert hgb["rates_ordered_label_lt_continuous_lt_all"].all()
    all_row = hgb.loc[hgb["left_out"] == stability.RESIDUAL].iloc[0]
    assert math.isclose(all_row["all_over_label_retained_rate_ratio"], 10 / 4)
    # Remove sub-A: label count=3, hours=3.5 -> 6/7; confirm denominator is
    # recomputed from remaining person rows rather than averaging ratios.
    loo = tables["stability_range_leave_one_subject_out.csv"]
    a_hgb = loo.loc[(loo["model"] == "hgb") & (loo["left_out"] == "sub-A")
                    & (loo["scope"] == "label_retained")].iloc[0]
    assert int(a_hgb["non_event_alarms"]) == 3
    assert math.isclose(a_hgb["effective_monitoring_hours"], 3.5)
    assert math.isclose(a_hgb["total_non_event_alarm_rate_per_hour"], 3 / 3.5)
    contrasts = tables["stability_attribution_hgb_rf_contrasts.csv"]
    assert len(contrasts) == 5
    assert contrasts["point_estimate_ranking_reverses_between_two_accountings"].all()
    all_pair = contrasts.loc[contrasts["left_out"] == stability.RESIDUAL].iloc[0]
    assert math.isclose(all_pair["hgb_confirmed_rate"], 2 / 4)
    assert math.isclose(all_pair["rf_confirmed_rate"], 4 / 4)
    assert math.isclose(all_pair["hgb_non_event_rate"], 6 / 4)
    assert math.isclose(all_pair["rf_non_event_rate"], 4 / 4)
    assert all_pair["lower_confirmed_rate_model"] == "hgb"
    assert all_pair["lower_non_event_rate_model"] == "rf"
    ranks = tables["stability_attribution_leave_one_subject_out.csv"]
    assert len(ranks) == 20
    assert ranks["confirmed_rank_low_is_better"].min() == 1
    assert ranks["total_non_event_rank_low_is_better"].min() == 1
    # Reject a deliberately corrupted component total before any analysis.
    corrupt = diagnostic.copy()
    corrupt.loc[0, "annotation_indeterminate_alarms"] += 1
    try:
        stability.validate_inputs(formal, corrupt)
    except ValueError as exc:
        assert "components do not sum" in str(exc)
    else:
        raise AssertionError("stability validator accepted inconsistent components")
    return 14


def _episode(recording: str, key: str, start: float, end: float, decision: float,
             *, recovery: bool = False, invalid: bool = False) -> dict[str, object]:
    return {
        "episode_id": key, "episode_key": key, "recording_id": recording,
        "start_time": start, "end_time": end, "decision_time": decision,
        "overlaps_recovery": recovery, "overlaps_annotation_invalid": invalid,
        "test_subject": "sub-A",
    }


def _boundary_unit() -> pd.DataFrame:
    """Four isolated one-event records exercising exact association boundaries."""

    events = pd.DataFrame([
        # event, interval, original grace end
        {"event_key": "E_on", "event_id": 1, "recording_id": "r-on", "event_start_time": 10.0, "event_end_time": 12.0, "evaluable": True, "model": "hgb", "test_subject": "sub-A"},
        {"event_key": "E_end_short", "event_id": 2, "recording_id": "r-end-short", "event_start_time": 20.0, "event_end_time": 22.0, "evaluable": True, "model": "hgb", "test_subject": "sub-A"},
        {"event_key": "E_end_long", "event_id": 3, "recording_id": "r-end-long", "event_start_time": 30.0, "event_end_time": 32.0, "evaluable": True, "model": "hgb", "test_subject": "sub-A"},
        {"event_key": "E_on_early", "event_id": 4, "recording_id": "r-on-early", "event_start_time": 40.0, "event_end_time": 42.0, "evaluable": True, "model": "hgb", "test_subject": "sub-A"},
    ])
    alarms = pd.DataFrame([
        # At start+0.2: still associated exactly on the closed onset boundary,
        # but decision 10.15 is before the shifted onset 10.2 -> not timely.
        # At +0.4: end 10.2 < shifted onset 10.4 -> plain non-event alarm.
        _episode("r-on", "P_on", 10.05, 10.2, 10.15),
        # End shifts earlier move grace end: -0.2 is timely loss only; -0.4
        # loses association and the original recovery flag takes over.
        _episode("r-end-short", "P_end_short", 22.8, 22.9, 22.9, recovery=True),
        # End shift later extends grace: rescue at +0.2 (late, not timely),
        # then timely at +0.4.  Original invalid flag only applies unassociated.
        _episode("r-end-long", "P_end_long", 33.2, 33.3, 33.3, invalid=True),
        # Moving onset earlier can rescue a pre-onset alarm at the closed end.
        _episode("r-on-early", "P_on_early", 39.75, 39.8, 39.8),
    ])

    def one(alarm_key: str, axis: str, delta: float) -> tuple[pd.Series, pd.Series]:
        result = boundary.reassociate_model(alarms, events, axis=axis, delta=delta)
        ep = result["episodes"].set_index("episode_key").loc[alarm_key]
        event_key = {"P_on": "E_on", "P_end_short": "E_end_short",
                     "P_end_long": "E_end_long", "P_on_early": "E_on_early"}[alarm_key]
        ev = result["event_rows"].set_index("event_key").loc[event_key]
        return ep, ev

    # Baseline delta zero on both axes is the same primary association.
    for axis in boundary.AXES:
        ep, ev = one("P_on", axis, 0.0)
        assert ep["alarm_class"] == "event_associated"
        assert bool(ep["is_false_alarm"]) is False
        assert bool(ev["detected"]) and bool(ev["timely_detected"])
        ep2, ev2 = one("P_end_short", axis, 0.0)
        assert ep2["alarm_class"] == "event_associated" and bool(ev2["timely_detected"])
        ep3, ev3 = one("P_end_long", axis, 0.0)
        assert ep3["alarm_class"] == "annotation_indeterminate"
        assert bool(ep3["is_false_alarm"]) is True
        assert not bool(ev3["detected"])
        ep4, ev4 = one("P_on_early", axis, 0.0)
        assert ep4["alarm_class"] == "confirmed_false_alarm" and bool(ep4["is_false_alarm"])
        assert not bool(ev4["detected"])

    # Start axis: only the onset and the timely lower bound move.
    ep, ev = one("P_on", "start", -0.2)
    assert ep["alarm_class"] == "event_associated" and bool(ev["timely_detected"])
    ep, ev = one("P_on", "start", 0.2)
    assert math.isclose(float(ev["event_start_time"]), 10.2)
    assert math.isclose(float(ev["event_end_time"]), 12.0)
    assert math.isclose(float(ev["event_timely_end_time"]), 13.0)
    assert ep["alarm_class"] == "event_associated" and bool(ev["detected"])
    assert not bool(ev["timely_detected"])
    ep, ev = one("P_on", "start", 0.4)
    assert ep["alarm_class"] == "confirmed_false_alarm"
    assert bool(ep["is_false_alarm"]) and not bool(ev["detected"])
    ep4, ev4 = one("P_on_early", "start", -0.2)
    assert math.isclose(float(ev4["event_start_time"]), 39.8)
    assert ep4["alarm_class"] == "event_associated" and bool(ev4["detected"]) and bool(ev4["timely_detected"])
    # Start perturbation leaves the original end grace untouched for all rows.
    for ep_key, event_key in [("P_end_long", "E_end_long"), ("P_end_short", "E_end_short")]:
        ep, ev = one(ep_key, "start", -0.4)
        assert math.isclose(float(ev["event_timely_end_time"]),
                            float(events.set_index("event_key").loc[event_key, "event_end_time"]) + 1.0)

    # End axis: the original one-second extension travels with the end.
    ep, ev = one("P_end_short", "end", -0.2)
    assert math.isclose(float(ev["event_timely_end_time"]), 22.8)
    assert ep["alarm_class"] == "event_associated"
    assert bool(ev["detected"]) and not bool(ev["timely_detected"])
    ep, ev = one("P_end_short", "end", -0.4)
    assert math.isclose(float(ev["event_timely_end_time"]), 22.6)
    assert ep["alarm_class"] == "recovery_associated"
    assert bool(ep["is_false_alarm"]) and not bool(ev["detected"])
    ep, ev = one("P_end_long", "end", 0.2)
    assert math.isclose(float(ev["event_timely_end_time"]), 33.2)
    assert ep["alarm_class"] == "event_associated"
    assert bool(ev["detected"]) and not bool(ev["timely_detected"])
    ep, ev = one("P_end_long", "end", 0.4)
    assert math.isclose(float(ev["event_timely_end_time"]), 33.4)
    assert ep["alarm_class"] == "event_associated"
    assert bool(ev["detected"]) and bool(ev["timely_detected"])
    # Start intervals do not move under end perturbations.
    ep, ev = one("P_end_long", "end", 0.4)
    assert math.isclose(float(ev["event_start_time"]), 30.0)
    # Recordings with no alarm episodes must still contribute their missed
    # events to the event-row output and denominator.
    sparse = boundary.reassociate_model(
        alarms.loc[alarms["recording_id"] == "r-on"], events, axis="start", delta=0.0
    )
    assert len(sparse["episodes"]) == 1 and len(sparse["event_rows"]) == 4
    assert int(sparse["event_rows"]["detected"].sum()) == 1
    return alarms.merge(events, on="recording_id")


def _formal_boundary_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """A full 4-model/4-subject, 146-events-per-model temporary contract."""

    alarms: list[dict[str, object]] = []
    events: list[dict[str, object]] = []
    persons: list[dict[str, object]] = []
    for model in boundary.MODELS:
        eid = 0
        for subject in boundary.SUBJECTS:
            n = {"sub-A": 40, "sub-B": 40, "sub-C": 32, "sub-D": 34}[subject]
            rec = f"{subject}-synthetic"
            for index in range(n):
                eid += 1
                start = 10.0 + 5.0 * index
                event_key = f"{model}-{subject}-E{index:02d}"
                events.append({
                    "event_key": event_key, "event_id": eid, "recording_id": rec,
                    "event_start_time": start, "event_end_time": start + 1.0,
                    "evaluable": True, "model": model, "test_subject": subject,
                })
                # Safely interior alarm: detected and timely before/after deltas.
                alarms.append({
                    "episode_key": f"{model}-{subject}-P{index:02d}",
                    "episode_id": f"{model}-{subject}-P{index:02d}",
                    "recording_id": rec, "start_time": start + 0.2,
                    "end_time": start + 0.3, "decision_time": start + 0.25,
                    "overlaps_recovery": False, "overlaps_annotation_invalid": False,
                    "alarm_class": "event_associated", "model": model, "test_subject": subject,
                })
            persons.append({
                "model": model, "test_subject": subject, "events": n,
                "detected_events": n, "timely_detected_events": n,
                "false_alarm_episodes": 0, "confirmed_false_alarms": 0,
                "recovery_associated_alarms": 0, "annotation_indeterminate_alarms": 0,
                "known_non_event_false_alarms": 0, "effective_monitoring_hours": 1.0,
            })
    return pd.DataFrame(alarms), pd.DataFrame(events), pd.DataFrame(persons)


def _check_boundary_run() -> int:
    alarms, events, persons = _formal_boundary_inputs()
    # _baseline_check and run's file writes are exercised through a temp dir.
    with tempfile.TemporaryDirectory(prefix="v5_measurement_audits_synthetic_") as tmp:
        root = Path(tmp)
        alarms.to_csv(root / "alarms_test.csv", index=False)
        events.to_csv(root / "events_test.csv", index=False)
        persons.to_csv(root / "per_person_test.csv", index=False)
        result = boundary.run(root, root / "out", overwrite=False)
        assert result["tables"]["annotation_boundary_summary.csv"] == 40
        assert result["tables"]["annotation_boundary_per_subject.csv"] == 160
        out = root / "out"
        summary = pd.read_csv(out / "annotation_boundary_summary.csv")
        per_subject = pd.read_csv(out / "annotation_boundary_per_subject.csv")
        assert len(summary) == 40 and len(per_subject) == 160
        assert set(summary["axis"]) == {"start", "end"}
        assert set(summary["delta_s"]) == set(boundary.BOUNDARY_DELTAS)
        assert (summary["evaluable_events"] == 146).all()
        zero = summary.loc[summary["delta_s"] == 0.0]
        assert len(zero) == 8
        assert (zero["detected_events"] == 146).all()
        assert (zero["timely_detected_events"] == 146).all()
        assert (zero["false_alarm_episodes"] == 0).all()
        # These alarms sit only 0.2 s after onset: moving onset later by 0.4 s
        # makes every episode precede every event, without touching a score.
        lost = summary.loc[(summary["axis"] == "start") & (summary["delta_s"] == 0.4)]
        assert len(lost) == 4 and (lost["detected_events"] == 0).all()
        assert (lost["false_alarm_episodes"] == 146).all()
        assert (lost["confirmed_false_alarms"] == 146).all()
        unchanged = summary.loc[
            (summary["axis"] == "end") | (summary["delta_s"] != 0.4)
        ]
        assert (unchanged["detected_events"] == 146).all()
        assert (unchanged["timely_detected_events"] == 146).all()
        assert per_subject.groupby("test_subject")["evaluable_events"].first().to_dict() == {
            "sub-A": 40, "sub-B": 40, "sub-C": 32, "sub-D": 34,
        }
        changed = pd.read_csv(out / "annotation_boundary_changed_events.csv")
        changed_alarm = pd.read_csv(out / "annotation_boundary_changed_alarm_attribution.csv")
        assert len(changed) == 4 * 146
        assert set(changed["axis"]) == {"start"} and set(changed["delta_s"]) == {0.4}
        assert (~changed["original_detected"]).sum() == 0
        assert changed["perturbed_detected"].sum() == 0
        assert len(changed_alarm) == 4 * 146
        assert set(changed_alarm["original_alarm_class"]) == {"event_associated"}
        assert set(changed_alarm["perturbed_alarm_class"]) == {"confirmed_false_alarm"}
        try:
            boundary.run(root, out, overwrite=False)
        except FileExistsError:
            pass
        else:
            raise AssertionError("boundary run overwrote an existing output without --overwrite")
        # Corrupt frozen exposure count: delta-zero guard must refuse to run.
        persons_bad = persons.copy()
        persons_bad.loc[0, "timely_detected_events"] = 39
        persons_bad.to_csv(root / "per_person_test.csv", index=False)
        try:
            boundary.run(root, root / "out_bad")
        except ValueError as exc:
            assert "Delta=0 guard failed" in str(exc)
        else:
            raise AssertionError("boundary delta=0 guard accepted a mismatched frozen table")
    return 12


def main() -> int:
    _check_stability()
    _check_boundary_run()
    _boundary_unit()
    print("Synthetic measurement-audit QA passed (no real cohort data read by this validator).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
