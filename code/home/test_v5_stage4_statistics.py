"""Synthetic-only tests for corrected v5 inference and the statistics runner.

No test reads real predictions, fits a model, or overwrites a result directory.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import run_v5_stage4_statistics as runner
import v5_statistics_inference as stats


SUBJECTS = ("sub-A", "sub-B", "sub-C", "sub-D")
KEYS = tuple(f"{subject}@event{index}" for subject in SUBJECTS for index in (0, 1))


def _event_frame() -> pd.DataFrame:
    rows = []
    for key in KEYS:
        subject = key.split("@")[0]
        rows.append(
            {
                "event_key": key,
                "test_subject": subject,
                "evaluable": True,
                "detected": False,
                "timely_detected": False,
                "candidate_delay_s": np.nan,
                "decision_delay_s": np.nan,
            }
        )
    return pd.DataFrame(rows)


def _detect_keys(frame: pd.DataFrame, detected: set[str]) -> None:
    for index, row in frame.iterrows():
        hit = row["event_key"] in detected
        frame.loc[index, "detected"] = hit
        frame.loc[index, "timely_detected"] = hit and int(row["event_key"][-1]) == 0
        if hit:
            frame.loc[index, "candidate_delay_s"] = 0.2 + 0.1 * index
            frame.loc[index, "decision_delay_s"] = 0.6 + 0.05 * index


def _tcn_status(*, infeasible: tuple[str, ...] = ()) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "test_subject": subject,
            "status": (
                runner.TCN_INFEASIBLE_STATUS if subject in infeasible else runner.TCN_ELIGIBLE_STATUS
            ),
            "budget_per_hour": 2.0,
            "validation_eligible_rule_count": 0 if subject in infeasible else 3,
            "lowest_far_rule_false_alarms_per_hour": 4.5 if subject in infeasible else 1.25,
        }
        for subject in SUBJECTS
    ])


def _home_and_tcn() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    patterns = {
        "source_only_source_rule": set(KEYS[:4]),
        "source_only_donor_rule": set(KEYS[:2] + KEYS[4:6]),
        "calibrated_fixed10_source_rule": set(KEYS[:6]),
        "calibrated_fixed10_donor_rule": set(KEYS[:2] + KEYS[4:8]),
        "calibrated_nested_weight_donor_rule": set(KEYS) - {KEYS[7]},
    }
    events_parts = []
    folds_rows = []
    for method_index, (method, detected) in enumerate(patterns.items()):
        frame = _event_frame()
        _detect_keys(frame, detected)
        frame.insert(0, "method", method)
        events_parts.append(frame)
        for subject_index, subject in enumerate(SUBJECTS):
            one = frame.loc[frame["test_subject"].eq(subject)]
            folds_rows.append(
                {
                    "method": method,
                    "test_subject": subject,
                    "evaluable_events": int(one["evaluable"].sum()),
                    "detected_events": int(one["detected"].sum()),
                    "timely_detected_events": int(one["timely_detected"].sum()),
                    "false_alarm_episodes": (subject_index + method_index) % 2,
                    "effective_monitoring_hours": float(subject_index + 1),
                }
            )
    home_events = pd.concat(events_parts, ignore_index=True)
    home_folds = pd.DataFrame(folds_rows)
    tcn_events = _event_frame()
    _detect_keys(tcn_events, set(KEYS[:6]))
    tcn_summary_rows = []
    for subject_index, subject in enumerate(SUBJECTS):
        one = tcn_events.loc[tcn_events["test_subject"].eq(subject)]
        tcn_summary_rows.append(
            {
                "model": "tcn",
                "test_subject": subject,
                "evaluable_events": int(one["evaluable"].sum()),
                "detected_events": int(one["detected"].sum()),
                "false_alarm_episodes": subject_index % 2,
                "effective_monitoring_hours": float(subject_index + 1),
            }
        )
    return home_folds, home_events, tcn_events, pd.DataFrame(tcn_summary_rows)


def _room_folds() -> pd.DataFrame:
    rows = []
    for subject_index, subject in enumerate(SUBJECTS):
        for design in (runner.SHARED, runner.DISJOINT):
            rows.append({
                "design": design, "fold_id": f"{design}:{subject}",
                "test_recording": f"{design}:{subject}", "test_subject": subject,
                "test_room": f"room-0{subject_index + 1}", "donor_room_designated": "",
                "primary_cycle": False, "condition": "",
                "evaluable_events": 2 + (subject_index if design == runner.DISJOINT else 0),
                "detected_events": 1 + (subject_index % 2),
                "timely_detected_events": subject_index % 2,
                "false_alarm_episodes": (subject_index + int(design == runner.DISJOINT)) % 2,
                "effective_monitoring_hours": float(subject_index + 1),
            })
        rows.append({
            "design": runner.ROTATION, "fold_id": f"rotation:{subject}",
            "test_recording": f"rotation:{subject}", "test_subject": subject,
            "test_room": f"room-0{subject_index + 1}", "donor_room_designated": f"room-0{subject_index + 1}",
            "primary_cycle": False, "condition": "",
            "evaluable_events": 2, "detected_events": 1 + (subject_index % 2),
            "timely_detected_events": subject_index % 2,
            "false_alarm_episodes": subject_index % 2,
            "effective_monitoring_hours": float(subject_index + 1),
        })
        for condition in ("same", "cross"):
            rows.append({
                "design": runner.MATCHED, "fold_id": f"matched:{condition}:{subject}",
                "test_recording": f"matched:{subject}", "test_subject": subject,
                "test_room": f"room-0{subject_index + 1}", "donor_room_designated": "",
                "primary_cycle": True, "condition": condition,
                "evaluable_events": 2, "detected_events": 1 + (subject_index % 2),
                "timely_detected_events": subject_index % 2,
                "false_alarm_episodes": subject_index % 2,
                "effective_monitoring_hours": float(subject_index + 1),
            })
    return pd.DataFrame(rows)


def _reference_events(frame: pd.DataFrame, model: str) -> pd.DataFrame:
    out = frame.loc[:, ["event_key", "test_subject", "evaluable", "detected", "candidate_delay_s", "decision_delay_s", "timely_detected"]].copy()
    out["model"] = model
    return out


class InferenceTests(unittest.TestCase):
    def test_exact_mcnemar_uses_both_tails_without_halving_p(self) -> None:
        self.assertEqual(stats.exact_mcnemar_two_sided(0, 0), 1.0)
        self.assertEqual(stats.exact_mcnemar_two_sided(1, 1), 1.0)
        self.assertAlmostEqual(stats.exact_mcnemar_two_sided(0, 5), 0.0625)
        self.assertAlmostEqual(stats.exact_mcnemar_two_sided(2, 7), 0.1796875)
        with self.assertRaises(ValueError):
            stats.exact_mcnemar_two_sided(-1, 2)

    def test_boolean_parser_rejects_missing_and_recognizes_only_explicit_values(self) -> None:
        values = stats.boolean_series(pd.Series(["true", "False", "1", "0"]), label="test")
        self.assertEqual(values.tolist(), [True, False, True, False])
        for invalid in (pd.Series([True, pd.NA], dtype="boolean"), pd.Series(["yes"])):
            with self.assertRaises(ValueError):
                stats.boolean_series(invalid, label="test")

    def test_paired_summary_has_partitioned_counts_and_exact_p(self) -> None:
        pairs = pd.DataFrame({
            "event_key": ["a", "b", "c", "d"], "cluster": ["A", "A", "B", "B"],
            "left_detected": [True, True, True, False], "right_detected": [True, False, False, False],
        })
        summary = stats.paired_event_summary(pairs, left_label="left", right_label="right")
        self.assertEqual(
            (summary["both_detected"], summary["left_only_detected"], summary["right_only_detected"], summary["neither_detected"]),
            (1, 2, 0, 1),
        )
        self.assertEqual(summary["paired_events"], 4)
        self.assertEqual(summary["mcnemar_exact_two_sided_p"], 0.5)
        self.assertFalse(summary["mcnemar_cluster_adjusted"])

    def test_paired_flags_reject_key_mismatch_evaluability_mismatch_and_duplicates(self) -> None:
        left = _event_frame()
        right = _event_frame()
        right.loc[0, "evaluable"] = False
        with self.assertRaisesRegex(ValueError, "evaluability"):
            stats.paired_event_flags(left, right, left_label="left", right_label="right")
        with self.assertRaisesRegex(ValueError, "keys differ"):
            stats.paired_event_flags(left, right.iloc[1:], left_label="left", right_label="right")
        duplicate = pd.concat([left, left.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            stats.paired_event_flags(duplicate, left, left_label="left", right_label="right")

    def test_cluster_bootstrap_enumerates_ordered_resamples_and_keeps_pairing(self) -> None:
        pairs = pd.DataFrame({
            "event_key": ["a", "b", "c", "d"], "cluster": ["A", "B", "C", "D"],
            "left_detected": [True, True, False, False], "right_detected": [True, False, True, False],
        })
        rows, draws = stats.bootstrap_paired_event_recall(pairs, left_label="left", right_label="right", replicates=10_000, seed=99)
        self.assertEqual(len(draws), 4**4)
        self.assertTrue((rows["resampling"] == "exact enumeration").all())
        self.assertEqual(rows["valid_resamples"].tolist(), [256, 256, 256])
        self.assertEqual((rows["seed"] == -1).all(), True)
        self.assertAlmostEqual(float(rows.loc[rows["estimand"].eq("left_absolute"), "observed"].iloc[0]), 50.0)
        self.assertAlmostEqual(float(rows.loc[rows["estimand"].eq("right_absolute"), "observed"].iloc[0]), 50.0)
        self.assertAlmostEqual(float(rows.loc[rows["estimand"].eq("paired_difference_left_minus_right"), "observed"].iloc[0]), 0.0)
        self.assertLess(float(draws["difference"].min()), 0.0)
        self.assertGreater(float(draws["difference"].max()), 0.0)

    def test_room_bootstrap_uses_arm_specific_denominators_and_same_subjects(self) -> None:
        left = pd.DataFrame({
            "test_subject": ["A", "A", "B", "C", "D"], "fold": range(5),
            "detected_events": [1, 1, 1, 0, 0], "evaluable_events": [2, 2, 2, 2, 2],
        })
        right = pd.DataFrame({
            "test_subject": ["A", "B", "C", "D"], "fold": range(4),
            "detected_events": [1, 0, 1, 0], "evaluable_events": [2, 1, 4, 2],
        })
        rows, _ = stats.bootstrap_fold_recall(left, right, left_label="left", right_label="right", replicates=100)
        # A is summed across its two arms: 2/4 detected. B: 1/2; C:0/2; D:0/2 -> left 3/10.
        # Right: A 1/2; B 0/1; C 1/4; D 0/2 -> right 2/9. Denominators are not shared.
        self.assertAlmostEqual(float(rows.loc[rows["estimand"].eq("left_absolute"), "observed"].iloc[0]), 30.0)
        self.assertAlmostEqual(float(rows.loc[rows["estimand"].eq("right_absolute"), "observed"].iloc[0]), 200.0 / 9.0)
        self.assertAlmostEqual(float(rows.loc[rows["estimand"].eq("paired_difference_left_minus_right"), "observed"].iloc[0]), 30.0 - 200.0 / 9.0)
        with self.assertRaisesRegex(ValueError, "same participant"):
            stats.bootstrap_fold_recall(left, right.loc[right["test_subject"].ne("D")], left_label="left", right_label="right")
        with self.assertRaisesRegex(ValueError, "exceed"):
            stats.bootstrap_fold_recall(left.assign(detected_events=3), right, left_label="left", right_label="right")

    def test_garwood_interval_and_far_interval_include_observed_rate(self) -> None:
        low, high = stats.poisson_exact_interval(0, 2.0)
        self.assertEqual(low, 0.0)
        # For zero counts, the exact 95% upper bound is -ln(0.025) / exposure.
        self.assertAlmostEqual(high, -np.log(0.025) / 2.0, places=12)
        low, high = stats.poisson_exact_interval(2, 2.0)
        self.assertAlmostEqual(low, 0.12110463927198215, places=12)
        self.assertAlmostEqual(high, 3.6123438338619785, places=12)
        folds = pd.DataFrame({
            "test_subject": ["A", "B"], "false_alarm_episodes": [1, 1],
            "effective_monitoring_hours": [0.5, 1.5],
        })
        row = stats.false_alarm_interval_row(folds, model="m")
        self.assertAlmostEqual(row["false_alarms_per_hour"], 1.0)
        self.assertLess(row["poisson_exact_ci_low_per_hour"], 1.0)
        self.assertGreater(row["poisson_exact_ci_high_per_hour"], 1.0)
        with self.assertRaises(ValueError):
            stats.poisson_exact_interval(-1, 1.0)

    def test_delay_rule_uses_only_actually_detected_events_and_keeps_definitions_separate(self) -> None:
        frame = pd.DataFrame({
            "model": ["m"] * 4,
            "detected": [True, True, True, False],
            "candidate_delay_s": [0.2, 0.8, 1.4, 99999.0],
            "decision_delay_s": [0.6, 1.0, 2.0, -99999.0],
        })
        result = stats.summarize_detected_delays(frame).iloc[0]
        self.assertEqual(result["detected_events"], 3)
        self.assertAlmostEqual(result["median_candidate_delay_s"], 0.8)
        self.assertAlmostEqual(result["median_decision_delay_s"], 1.0)
        self.assertEqual(result["median_candidate_delay_s"], 0.8)  # not the median of all rows or the other column
        with self.assertRaisesRegex(ValueError, "finite decision"):
            stats.summarize_detected_delays(frame.assign(decision_delay_s=[0.6, np.nan, 2.0, -1.0]))


class StatisticsRunnerTests(unittest.TestCase):
    def test_runner_calculates_frozen_tables_and_writes_separate_output(self) -> None:
        home_folds, home_events, tcn_events, tcn_summary = _home_and_tcn()
        room_folds = _room_folds()
        stage2 = _reference_events(tcn_events, "lr")
        stage3 = pd.concat(
            [
                _reference_events(tcn_events, "rf").assign(kind="clean", condition_id="clean"),
                _reference_events(tcn_events, "xgb").assign(kind="clean", condition_id="clean"),
            ],
            ignore_index=True,
        )
        tables = runner.compute_tables(
            home_folds=home_folds, home_events=home_events, tcn_events=tcn_events,
            tcn_summary=tcn_summary, room_folds=room_folds,
            stage2_events=stage2, stage3_events=stage3, replicates=100, seed=17,
        )
        self.assertEqual(set(tables["delay_summary_all_models.csv"]["model"]), {"hgb", "tcn", "rf", "xgb", "lr"})
        self.assertEqual(len(tables["delay_summary_all_hgb_methods.csv"]), 5)
        mcnemar = tables["main_hgb_vs_tcn_mcnemar.csv"].iloc[0]
        self.assertEqual((mcnemar["left_detected"], mcnemar["right_detected"], mcnemar["paired_events"]), (7, 6, 8))
        self.assertEqual((mcnemar["both_detected"], mcnemar["left_only_detected"], mcnemar["right_only_detected"], mcnemar["neither_detected"]), (6, 1, 0, 1))
        self.assertEqual(mcnemar["mcnemar_exact_two_sided_p"], 1.0)
        main_recall = tables["main_hgb_vs_tcn_bootstrap_recall.csv"]
        diff = main_recall.loc[main_recall["estimand"].eq("paired_difference_left_minus_right")].iloc[0]
        self.assertAlmostEqual(diff["observed"], 12.5)
        self.assertEqual(diff["resampling"], "exact enumeration")
        self.assertEqual(len(tables["main_hgb_vs_tcn_bootstrap_far.csv"]), 3)
        self.assertEqual(len(tables["home_far_intervals.csv"]), 6)
        contrast = tables["shared_minus_disjoint_summary.csv"].iloc[0]
        self.assertEqual((contrast["shared_detected_events"], contrast["shared_evaluable_events"]), (6, 8))
        self.assertEqual((contrast["disjoint_detected_events"], contrast["disjoint_evaluable_events"]), (6, 14))
        self.assertAlmostEqual(contrast["shared_event_recall_pct"], 75.0)
        self.assertAlmostEqual(contrast["disjoint_event_recall_pct"], 300.0 / 7.0)
        self.assertAlmostEqual(contrast["shared_minus_disjoint_recall_pp"], 75.0 - 300.0 / 7.0)
        self.assertEqual(len(tables["room_design_inference.csv"]), 4)
        self.assertEqual(len(tables["room_rotation_cells.csv"]), 4)
        self.assertEqual(len(tables["room_matched_primary_conditions.csv"]), 2)
        self.assertAlmostEqual(float(tables["room_matched_primary_conditions.csv"].iloc[0]["event_recall"]), 0.75)
        # bootstrap_fold_recall returns percentage points, not proportions.
        # Guard against presenting those limits as values such as 7500%.
        for table_name in (
            "room_design_inference.csv", "room_rotation_cells.csv",
            "room_matched_primary_conditions.csv",
        ):
            room_rows = tables[table_name]
            self.assertTrue(room_rows["event_recall_bootstrap_ci_low_pct"].between(0.0, 100.0).all(), table_name)
            self.assertTrue(room_rows["event_recall_bootstrap_ci_high_pct"].between(0.0, 100.0).all(), table_name)
            self.assertTrue(
                room_rows["event_recall_bootstrap_ci_low_pct"].le(room_rows["event_recall_bootstrap_ci_high_pct"]).all(),
                table_name,
            )
        matched = tables["room_matched_primary_conditions.csv"].set_index("condition")
        self.assertAlmostEqual(float(matched.loc["same", "event_recall_bootstrap_ci_low_pct"]), 50.0)
        self.assertAlmostEqual(float(matched.loc["same", "event_recall_bootstrap_ci_high_pct"]), 100.0)
        self.assertAlmostEqual(float(matched.loc["cross", "event_recall_bootstrap_ci_low_pct"]), 50.0)
        self.assertAlmostEqual(float(matched.loc["cross", "event_recall_bootstrap_ci_high_pct"]), 100.0)
        feasibility = tables["room_selection_feasibility.csv"].set_index("design")
        self.assertEqual(feasibility.loc[runner.ROTATION, "evaluated_folds"], 4)
        self.assertEqual(feasibility.loc[runner.ROTATION, "infeasible_at_2_per_hour_folds"], 0)
        self.assertTrue(feasibility["selection_complete"].all())

        # The on-disk synthetic run uses a fresh temporary output directory.
        inputs = {}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            inputs["home"] = root / "home"
            inputs["rooms"] = root / "rooms"
            inputs["tcn"] = root / "tcn"
            inputs["stage2"] = root / "stage2"
            inputs["stage3"] = root / "stage3"
            for key, frame_name, frame in (
                ("home", "folds.csv", home_folds), ("home", "events.csv", home_events),
                ("rooms", "folds.csv", room_folds), ("tcn", "test_events.csv", tcn_events),
                ("tcn", "test_summary.csv", tcn_summary),
                ("tcn", "validation_subject_status.csv", _tcn_status()),
                ("stage2", "events_test.csv", stage2), ("stage3", "events.csv", stage3),
            ):
                inputs[key].mkdir(parents=True, exist_ok=True)
                frame.to_csv(inputs[key] / frame_name, index=False, encoding="utf-8-sig")
            pd.DataFrame(columns=sorted(runner.INFEASIBLE_REQUIRED)).to_csv(
                inputs["rooms"] / "infeasible_rules.csv", index=False, encoding="utf-8-sig"
            )
            (root / "metadata_rooms.json").write_text(
                json.dumps({
                    "design_fold_counts": {
                        design: int(room_folds["design"].eq(design).sum())
                        for design in runner.ROOM_DESIGNS
                    }
                }),
                encoding="utf-8",
            )
            output = root / "statistics_output"
            self.assertEqual(runner.main([
                "--home-dir", str(inputs["home"]), "--rooms-dir", str(inputs["rooms"]),
                "--tcn-dir", str(inputs["tcn"]), "--stage2-dir", str(inputs["stage2"]),
                "--stage3-dir", str(inputs["stage3"]), "--output", str(output),
                "--bootstrap-replicates", "100", "--seed", "17",
            ]), 0)
            self.assertEqual(len(list(output.glob("*.csv"))), len(tables))
            metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
            self.assertFalse(metadata["real_experiment_run_by_agent"])
            self.assertFalse(metadata["paper_modified"])
            self.assertEqual(metadata["settings"]["with_four_home_participants_exact_ordered_resamples"], 256)
            self.assertEqual(len(metadata["output_file_sha256"]), len(tables))
            self.assertTrue(metadata["output_directory"].endswith("statistics_output"))
            self.assertTrue(metadata["room_rule_selection_feasibility"]["selection_complete_all_designs"])
            self.assertEqual(metadata["room_rule_selection_feasibility"]["infeasible_fold_ids"], [])

    def test_infeasible_room_arm_is_audited_and_not_imputed_as_a_negative(self) -> None:
        home_folds, home_events, tcn_events, tcn_summary = _home_and_tcn()
        room_folds = _room_folds()
        scheduled = {
            design: int(room_folds["design"].eq(design).sum())
            for design in runner.ROOM_DESIGNS
        }
        removed = room_folds.loc[
            room_folds["design"].eq(runner.ROTATION)
            & room_folds["test_subject"].eq("sub-C")
        ].iloc[[0]]
        evaluated = room_folds.drop(index=removed.index).reset_index(drop=True)
        infeasible = pd.DataFrame([{
            "design": runner.ROTATION,
            "fold_id": removed.iloc[0]["fold_id"],
            "test_subject": "sub-C",
            "test_recording": removed.iloc[0]["test_recording"],
            "test_room": removed.iloc[0]["test_room"],
            "donor_room_designated": removed.iloc[0]["donor_room_designated"],
            "primary_cycle": False,
            "condition": "",
            "validation_recordings": "room-02_sub-A;room-03_sub-A",
            "selection_status": "infeasible_at_primary_false_alarm_budget",
            "budget_per_hour": 2.0,
            "scheduled_rule_candidates": 327,
            "finite_far_rule_candidates": 327,
            "eligible_rule_candidates": 0,
            "reason": "no_rule_within_budget",
            "minimum_validation_far_per_hour": 3.3333333333333335,
        }])
        feasible = runner.validate_room_selection_feasibility(
            evaluated, infeasible, scheduled_counts=scheduled,
        ).set_index("design")
        self.assertEqual(feasible.loc[runner.ROTATION, "evaluated_folds"], scheduled[runner.ROTATION] - 1)
        self.assertEqual(feasible.loc[runner.ROTATION, "infeasible_at_2_per_hour_folds"], 1)
        self.assertFalse(feasible.loc[runner.ROTATION, "selection_complete"])
        self.assertTrue(feasible.loc[runner.SHARED, "selection_complete"])
        with self.assertRaisesRegex(ValueError, "both evaluated and infeasible"):
            runner.validate_room_selection_feasibility(
                room_folds, infeasible, scheduled_counts=scheduled,
            )
        with self.assertRaisesRegex(ValueError, "accounting differs"):
            runner.validate_room_selection_feasibility(
                evaluated, pd.DataFrame(columns=sorted(runner.INFEASIBLE_REQUIRED)),
                scheduled_counts=scheduled,
            )
        bad = infeasible.assign(eligible_rule_candidates=1)
        with self.assertRaisesRegex(ValueError, "eligible candidate count must be zero"):
            runner.validate_room_selection_feasibility(
                evaluated, bad, scheduled_counts=scheduled,
            )

    def test_rotation_reuses_fold_id_but_donor_completes_the_arm_identity(self) -> None:
        room_folds = _room_folds()
        rotation = room_folds.loc[room_folds["design"].eq(runner.ROTATION)].copy()
        # Producer layout: one working-grid label per test recording is reused
        # for a different designated donor.  Both rows are separate real arms.
        second_donor = rotation.copy()
        second_donor["donor_room_designated"] = second_donor["donor_room_designated"].map(
            {
                "room-01": "room-02", "room-02": "room-03",
                "room-03": "room-04", "room-04": "room-01",
            }
        )
        evaluated = pd.concat([room_folds, second_donor], ignore_index=True)
        self.assertEqual(int(evaluated["fold_id"].duplicated().sum()), len(rotation))
        validated = runner.validate_room_folds(evaluated, expected_subjects=SUBJECTS)
        self.assertEqual(len(validated), len(room_folds) + len(rotation))
        scheduled = {
            design: int(evaluated["design"].eq(design).sum())
            for design in runner.ROOM_DESIGNS
        }
        feasibility = runner.validate_room_selection_feasibility(
            evaluated, scheduled_counts=scheduled,
        ).set_index("design")
        self.assertEqual(feasibility.loc[runner.ROTATION, "evaluated_folds"], len(rotation) * 2)
        self.assertEqual(feasibility.loc[runner.ROTATION, "infeasible_at_2_per_hour_folds"], 0)
        duplicated_arm = pd.concat([evaluated, evaluated.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate room arm"):
            runner.validate_room_folds(duplicated_arm, expected_subjects=SUBJECTS)

    def test_rotation_infeasible_audit_matches_donor_and_fold_not_fold_id_alone(self) -> None:
        room_folds = _room_folds()
        scheduled = {
            design: int(room_folds["design"].eq(design).sum())
            for design in runner.ROOM_DESIGNS
        }
        removed = room_folds.loc[
            room_folds["design"].eq(runner.ROTATION)
            & room_folds["test_subject"].eq("sub-C")
        ].iloc[[0]]
        evaluated = room_folds.drop(index=removed.index).reset_index(drop=True)
        infeasible = pd.DataFrame([{
            "design": runner.ROTATION,
            "fold_id": removed.iloc[0]["fold_id"],
            "test_recording": removed.iloc[0]["test_recording"],
            "test_subject": "sub-C",
            "test_room": removed.iloc[0]["test_room"],
            "donor_room_designated": removed.iloc[0]["donor_room_designated"],
            "primary_cycle": False,
            "condition": "",
            "validation_recordings": "room-02_sub-A;room-03_sub-A",
            "selection_status": "infeasible_at_primary_false_alarm_budget",
            "budget_per_hour": 2.0,
            "scheduled_rule_candidates": 327,
            "finite_far_rule_candidates": 327,
            "eligible_rule_candidates": 0,
            "reason": "no_rule_within_budget",
            "minimum_validation_far_per_hour": 3.3333333333333335,
        }])
        # Same fold_id/test_recording label, different designated donor: this
        # is another rotation arm and is NOT the evaluated row's duplicate.
        other_donor = infeasible.assign(donor_room_designated="room-04")
        other_schedule = dict(scheduled)
        other_schedule[runner.ROTATION] += 1
        result = runner.validate_room_selection_feasibility(
            room_folds, other_donor, scheduled_counts=other_schedule,
        ).set_index("design")
        self.assertEqual(result.loc[runner.ROTATION, "evaluated_folds"], len(room_folds.loc[room_folds["design"].eq(runner.ROTATION)]))
        self.assertEqual(result.loc[runner.ROTATION, "infeasible_at_2_per_hour_folds"], 1)
        with self.assertRaisesRegex(ValueError, "both evaluated and infeasible"):
            runner.validate_room_selection_feasibility(room_folds, infeasible, scheduled_counts=other_schedule)
        with self.assertRaisesRegex(ValueError, "duplicate room arm"):
            runner.validate_room_selection_feasibility(
                evaluated, pd.concat([infeasible, infeasible], ignore_index=True),
                scheduled_counts=scheduled,
            )

    def test_audited_tcn_infeasibility_is_disclosed_and_contrast_uses_feasible_participants(self) -> None:
        home_folds, home_events, tcn_events, tcn_summary = _home_and_tcn()
        room_folds = _room_folds()
        tcn_events = tcn_events.loc[tcn_events["test_subject"].ne("sub-B")].reset_index(drop=True)
        tcn_summary = tcn_summary.loc[tcn_summary["test_subject"].ne("sub-B")].reset_index(drop=True)
        status = _tcn_status(infeasible=("sub-B",))
        checked_events, checked_summary = runner.validate_tcn(
            tcn_events, tcn_summary, expected_subjects=SUBJECTS, validation_status=status,
        )
        self.assertEqual(checked_summary["test_subject"].tolist(), ["sub-A", "sub-C", "sub-D"])
        self.assertNotIn("sub-B", set(checked_events["test_subject"]))
        stage2 = _reference_events(tcn_events, "lr")
        stage3 = pd.concat(
            [
                _reference_events(tcn_events, "rf").assign(kind="clean", condition_id="clean"),
                _reference_events(tcn_events, "xgb").assign(kind="clean", condition_id="clean"),
            ],
            ignore_index=True,
        )
        tables = runner.compute_tables(
            home_folds=home_folds, home_events=home_events,
            tcn_events=tcn_events, tcn_summary=tcn_summary,
            tcn_validation_status=status, room_folds=room_folds,
            stage2_events=stage2, stage3_events=stage3,
            replicates=100, seed=17,
        )
        selection = tables["tcn_selection_feasibility.csv"].set_index("test_subject")
        self.assertFalse(selection.loc["sub-B", "included_in_test_evaluation"])
        self.assertTrue(selection.loc[["sub-A", "sub-C", "sub-D"], "included_in_test_evaluation"].all())
        self.assertIn("missing by feasibility, not a negative", selection.loc["sub-B", "exclusion_reason"])
        mcnemar = tables["main_hgb_vs_tcn_mcnemar.csv"].iloc[0]
        self.assertEqual(
            (mcnemar["subjects"], mcnemar["paired_events"], mcnemar["both_detected"],
             mcnemar["left_only_detected"], mcnemar["right_only_detected"], mcnemar["neither_detected"]),
            (3, 6, 4, 1, 0, 1),
        )
        self.assertEqual(mcnemar["tcn_infeasible_subjects_excluded"], "sub-B")
        self.assertIn("not a negative test outcome", mcnemar["coverage_note"])
        recall = tables["main_hgb_vs_tcn_bootstrap_recall.csv"]
        self.assertTrue(recall["clusters"].eq(3).all())
        self.assertTrue(recall["resampling"].eq("exact enumeration").all())
        far = tables["main_hgb_vs_tcn_bootstrap_far.csv"]
        self.assertTrue(far["clusters"].eq(3).all())
        delay = tables["delay_summary_all_models.csv"].set_index("model")
        self.assertIn("sub-B", delay.loc["tcn", "coverage_note"])
        # Never impute the infeasible subject as an evaluated TCN miss.
        self.assertNotIn("sub-B", set(tables["main_hgb_vs_tcn_paired_events.csv"]["cluster"]))

    def test_tcn_audit_fails_closed_on_inconsistent_or_missing_evidence(self) -> None:
        _, _, tcn_events, tcn_summary = _home_and_tcn()
        absent = tcn_summary.loc[tcn_summary["test_subject"].ne("sub-B")]
        with self.assertRaisesRegex(runner.StatisticsNotReady, "missing \\['sub-B'\\]"):
            runner.validate_tcn(tcn_events, absent, expected_subjects=SUBJECTS)
        status = _tcn_status(infeasible=("sub-B",))
        with self.assertRaisesRegex(ValueError, "marks an evaluated participant as infeasible"):
            runner.validate_tcn(tcn_events, tcn_summary, expected_subjects=SUBJECTS, validation_status=status)
        with self.assertRaisesRegex(runner.StatisticsNotReady, "missing eligible outputs"):
            runner.validate_tcn(tcn_events, absent, expected_subjects=SUBJECTS, validation_status=_tcn_status())
        inconsistent = status.copy()
        inconsistent.loc[inconsistent["test_subject"].eq("sub-B"), "lowest_far_rule_false_alarms_per_hour"] = 1.5
        with self.assertRaisesRegex(ValueError, "infeasibility disagrees"):
            runner.validate_tcn(tcn_events, absent, expected_subjects=SUBJECTS, validation_status=inconsistent)

    def test_runner_records_audited_tcn_coverage_without_treating_it_as_incomplete(self) -> None:
        home_folds, home_events, all_tcn_events, all_tcn_summary = _home_and_tcn()
        room_folds = _room_folds()
        tcn_events = all_tcn_events.loc[all_tcn_events["test_subject"].ne("sub-B")].reset_index(drop=True)
        tcn_summary = all_tcn_summary.loc[all_tcn_summary["test_subject"].ne("sub-B")].reset_index(drop=True)
        stage2 = _reference_events(all_tcn_events, "lr")
        stage3 = pd.concat(
            [
                _reference_events(all_tcn_events, "rf").assign(kind="clean", condition_id="clean"),
                _reference_events(all_tcn_events, "xgb").assign(kind="clean", condition_id="clean"),
            ],
            ignore_index=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dirs = {
                "home": root / "home",
                "rooms": root / "rooms",
                # Mirror the producer on disk: tcn_v5_fit/evaluation/*.csv,
                # with tcn_v5_fit/diagnostics/ as a SIBLING directory.
                "tcn": root / "tcn" / "evaluation",
                "stage2": root / "stage2",
                "stage3": root / "stage3",
            }
            for path in dirs.values():
                path.mkdir(parents=True)
            home_folds.to_csv(dirs["home"] / "folds.csv", index=False, encoding="utf-8-sig")
            home_events.to_csv(dirs["home"] / "events.csv", index=False, encoding="utf-8-sig")
            room_folds.to_csv(dirs["rooms"] / "folds.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(columns=sorted(runner.INFEASIBLE_REQUIRED)).to_csv(
                dirs["rooms"] / "infeasible_rules.csv", index=False, encoding="utf-8-sig"
            )
            tcn_events.to_csv(dirs["tcn"] / "test_events.csv", index=False, encoding="utf-8-sig")
            tcn_summary.to_csv(dirs["tcn"] / "test_summary.csv", index=False, encoding="utf-8-sig")
            _tcn_status(infeasible=("sub-B",)).to_csv(
                dirs["tcn"] / "validation_subject_status.csv", index=False, encoding="utf-8-sig"
            )
            tcn_diagnostics = dirs["tcn"].parent / "diagnostics"
            tcn_diagnostics.mkdir()
            (root / "metadata_rooms.json").write_text(
                json.dumps({"design_fold_counts": {
                    design: int(room_folds["design"].eq(design).sum())
                    for design in runner.ROOM_DESIGNS
                }}),
                encoding="utf-8",
            )
            stage2.to_csv(dirs["stage2"] / "events_test.csv", index=False, encoding="utf-8-sig")
            stage3.to_csv(dirs["stage3"] / "events.csv", index=False, encoding="utf-8-sig")
            # Missing audit JSON must still stop: status alone is not sufficient evidence.
            self.assertEqual(runner.main([
                "--home-dir", str(dirs["home"]), "--rooms-dir", str(dirs["rooms"]),
                "--tcn-dir", str(dirs["tcn"]), "--stage2-dir", str(dirs["stage2"]),
                "--stage3-dir", str(dirs["stage3"]), "--output", str(root / "rejected_output"),
                "--bootstrap-replicates", "100", "--seed", "17",
            ]), 2)
            self.assertFalse((root / "rejected_output").exists())
            # The real loader path accepts only an explicit completed infeasibility diagnostic.
            diagnostic = {"subject": "sub-B", "budget": 2.0, "scope": "continuously_valid"}
            (tcn_diagnostics / "sub-B_no_eligible_rule.json").write_text(
                json.dumps(diagnostic), encoding="utf-8",
            )
            output = root / "accepted_output"
            self.assertEqual(runner.main([
                "--home-dir", str(dirs["home"]), "--rooms-dir", str(dirs["rooms"]),
                "--tcn-dir", str(dirs["tcn"]), "--stage2-dir", str(dirs["stage2"]),
                "--stage3-dir", str(dirs["stage3"]), "--output", str(output),
                "--bootstrap-replicates", "100", "--seed", "17",
            ]), 0)
            metadata = json.loads((output / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["settings"]["hgb_vs_tcn_complete_case_participants"], 3)
            self.assertEqual(metadata["settings"]["hgb_vs_tcn_exact_ordered_resamples"], 27)
            self.assertEqual(metadata["tcn_validation_feasibility"]["no_eligible_rule_subjects"], ["sub-B"])
            self.assertFalse(metadata["tcn_validation_feasibility"]["selection_complete_for_all_participants"])
            self.assertTrue(any("sub-B" in text for text in metadata["limitations"]))
            self.assertIn("tcn_infeasible_audit_sub-B", metadata["inputs_sha256"])
            self.assertTrue((output / "tcn_selection_feasibility.csv").is_file())

    def test_incomplete_tcn_errors_before_any_inference(self) -> None:
        home_folds, home_events, tcn_events, tcn_summary = _home_and_tcn()
        incomplete = tcn_events.loc[tcn_events["test_subject"].ne("sub-B")]
        incomplete_summary = tcn_summary.loc[tcn_summary["test_subject"].ne("sub-B")]
        with self.assertRaisesRegex(runner.StatisticsNotReady, "missing \\['sub-B'\\]"):
            runner.validate_tcn(incomplete, incomplete_summary, expected_subjects=SUBJECTS)

    def test_annotation_and_home_accounting_fail_closed(self) -> None:
        home_folds, home_events, _, _ = _home_and_tcn()
        with self.assertRaisesRegex(ValueError, "duplicate event_key"):
            runner.validate_home_tables(home_folds, pd.concat([home_events, home_events.iloc[[0]]], ignore_index=True))
        bad = home_events.copy()
        bad.loc[0, "timely_detected"] = True
        bad.loc[0, "detected"] = False
        with self.assertRaisesRegex(ValueError, "timely detection"):
            runner.validate_home_tables(home_folds, bad)
        bad_folds = home_folds.copy()
        bad_folds.loc[0, "false_alarm_episodes"] = -1
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            runner.validate_home_tables(bad_folds, home_events)

    def test_default_real_inputs_are_not_modified_or_created_by_tests(self) -> None:
        # This is only a path contract; it deliberately does not read real input.
        defaults = runner._default_paths()
        self.assertEqual(defaults["output"].name, "statistics_from_complete_tables")
        self.assertNotEqual(defaults["output"].resolve(), defaults["home_dir"].resolve())
        self.assertNotEqual(defaults["output"].resolve(), defaults["rooms_dir"].resolve())


if __name__ == "__main__":
    unittest.main(verbosity=2)
