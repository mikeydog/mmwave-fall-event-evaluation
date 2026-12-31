"""Pure-helper and read-only schedule checks for the stage-4 HGB workflow."""

from __future__ import annotations

import unittest
import json
from collections import Counter

import numpy as np
import pandas as pd

import run_v5_stage4_room_environment_hgb as rooms
import v5_stage4_environment_core as core


class CoreHelperTests(unittest.TestCase):
    def test_training_label_matches_frozen_donor_archive_and_benchmark(self) -> None:
        import json

        archive_metadata = json.loads(
            (core.STAGE2 / "metadata.json").read_text(encoding="utf-8")
        )
        self.assertEqual(core.TRAINING_LABEL_POST_EVENT_SECONDS, 1.0)
        self.assertEqual(
            archive_metadata["training_post_event_seconds"],
            core.TRAINING_LABEL_POST_EVENT_SECONDS,
        )
        source = (
            core.ROOT / "03_Code" / "mmadl_fall_detection_v2"
            / "run_v3_classifier_benchmark_1s.py"
        ).read_text(encoding="utf-8")
        self.assertIn(
            "POST_EVENT_SECONDS = protocol_v5.POST_EVENT_SECONDS", source
        )
        self.assertEqual(core.protocol.POST_EVENT_SECONDS, 1.0)

    def test_point_rule_selection_respects_budget_then_recall_then_far(self) -> None:
        grid = pd.DataFrame(
            {
                "threshold": [0.5, 0.6, 0.7, 0.8],
                "smooth_windows": [1, 3, 5, 3],
                "min_alarm_windows": [1, 1, 2, 1],
                "event_recall": [0.95, 0.90, 0.90, 0.99],
                "false_alarms_per_hour": [1.5, 2.1, 1.0, 1.9],
            }
        )
        chosen = core.select_rule(grid)
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["threshold"], 0.8)
        chosen_same_recall = core.select_rule(grid.assign(event_recall=[0.90, 0.90, 0.90, 0.90]))
        self.assertEqual(chosen_same_recall["threshold"], 0.7)
        self.assertIsNone(core.select_rule(grid.assign(false_alarms_per_hour=3.0)))

    def test_one_se_policy_uses_validation_event_count(self) -> None:
        grid = pd.DataFrame(
            {
                "threshold": [0.5, 0.6],
                "smooth_windows": [3, 3],
                "min_alarm_windows": [1, 1],
                "event_recall": [0.99, 0.985],
                "false_alarms_per_hour": [1.9, 1.0],
            }
        )
        chosen = core.select_rule(grid, policy="one_se", validation_event_count=100)
        self.assertEqual(chosen["threshold"], 0.6)

    def test_nested_weight_selection_lexicographic_and_skips_infeasible(self) -> None:
        grids = {}
        for weight, rec, far in ((1.0, 0.8, 1.0), (3.0, 0.9, 2.0), (10.0, 0.9, 1.5)):
            grids[weight] = pd.DataFrame(
                {
                    "threshold": [0.5],
                    "smooth_windows": [3],
                    "min_alarm_windows": [1],
                    "event_recall": [rec],
                    "false_alarms_per_hour": [far],
                }
            )
        winner, rule, table = core.nested_weight_select(grids)
        self.assertEqual(winner, 10.0)
        self.assertEqual(rule["threshold"], 0.5)
        self.assertEqual(len(table), 3)
        infeasible = {1.0: grids[1.0].assign(false_alarms_per_hour=3.0)}
        self.assertIsNone(core.nested_weight_select(infeasible))

    def test_infeasible_selection_is_reported_without_weakening_budget(self) -> None:
        grid = pd.DataFrame(
            {
                "threshold": [0.80, 0.85, 0.95],
                "smooth_windows": [1, 3, 5],
                "min_alarm_windows": [1, 2, 3],
                "event_recall": [0.80, 0.75, 0.40],
                "false_alarms_per_hour": [3.5, 3.0, 4.0],
            }
        )
        self.assertIsNone(core.select_rule(grid))
        diag = core.infeasible_selection_diagnostics(grid)
        self.assertEqual(diag["reason"], "no_rule_within_budget")
        self.assertEqual(diag["eligible_rule_candidates"], 0)
        self.assertEqual(diag["finite_far_rule_candidates"], 3)
        self.assertEqual(diag["minimum_validation_far_per_hour"], 3.0)
        self.assertEqual(diag["diagnostic_event_recall_at_minimum_far"], 0.75)
        self.assertEqual(diag["diagnostic_threshold_at_minimum_far"], 0.85)
        all_nonfinite = core.infeasible_selection_diagnostics(
            grid.assign(false_alarms_per_hour=[np.nan, np.inf, np.nan])
        )
        self.assertEqual(all_nonfinite["reason"], "no_finite_validation_false_alarm_rate")
        self.assertEqual(all_nonfinite["eligible_rule_candidates"], 0)
        self.assertTrue(np.isnan(all_nonfinite["minimum_validation_far_per_hour"]))
        with self.assertRaisesRegex(ValueError, "feasible"):
            core.infeasible_selection_diagnostics(
                grid.assign(false_alarms_per_hour=[3.5, 2.0, 4.0])
            )

    def test_infeasible_record_keeps_fixed_and_nested_weights_distinct(self) -> None:
        annotation = {
            "design": "rotation_matrix_fixed10", "fold_id": "rotation:01",
            "test_recording": "room-01_sub-B", "test_subject": "sub-B",
            "test_room": "room-01", "calibration_room": "room-04",
            "validation_room": "", "donor_room_designated": "room-04",
            "pair_id": "", "primary_cycle": False, "condition": "",
            "calibration_weight": 10.0,
        }
        def grid(far: float) -> pd.DataFrame:
            return pd.DataFrame({
                "threshold": [0.9], "smooth_windows": [3], "min_alarm_windows": [1],
                "event_recall": [0.8], "false_alarms_per_hour": [far],
            })
        fixed = rooms._infeasible_rule_record(annotation, {}, ["room-02_sub-A"], {10.0: grid(3.0)})
        self.assertEqual(fixed["eligible_rule_candidates"], 0)
        self.assertEqual(fixed["calibration_weight"], 10.0)
        self.assertEqual(fixed["diagnostic_weight_at_minimum_far"], 10.0)
        self.assertEqual(fixed["validation_recordings"], "room-02_sub-A")
        self.assertEqual(fixed["minimum_validation_far_per_hour"], 3.0)
        self.assertEqual(fixed["nested_weight_diagnostics_json"], "")
        nested = rooms._infeasible_rule_record(
            {**annotation, "design": "matched_room_nested_weight"},
            {}, ["room-01_sub-A"],
            {1.0: grid(4.0), 3.0: grid(2.5), 10.0: grid(4.0), 30.0: grid(5.0)},
        )
        self.assertTrue(np.isnan(nested["calibration_weight"]))
        self.assertEqual(nested["diagnostic_weight_at_minimum_far"], 3.0)
        self.assertEqual(nested["scheduled_rule_candidates"], 4)
        self.assertEqual(nested["minimum_validation_far_per_hour"], 2.5)
        self.assertEqual(len(json.loads(nested["nested_weight_diagnostics_json"])), 4)

    def test_prediction_validation_rejects_duplicate_or_nonfinite(self) -> None:
        valid = pd.DataFrame(
            {"recording_id": ["r1", "r1"], "window_end_time": [0.2, 0.4], "score": [0.1, 0.9]}
        )
        self.assertEqual(len(core.validate_predictions(valid)), 2)
        duplicate = pd.concat([valid.iloc[[0]], valid], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            core.validate_predictions(duplicate)
        with self.assertRaisesRegex(ValueError, "finite"):
            core.validate_predictions(valid.assign(score=[0.1, np.inf]))

    def test_annotation_adds_labels_without_altering_measurements(self) -> None:
        raw = {
            "summary": {"events": 2, "detected_events": 1},
            "events": pd.DataFrame({"event_key": ["a", "b"], "detected": [True, False]}),
            "episodes": pd.DataFrame({"episode_id": []}),
            "recording_audit": pd.DataFrame({"recording_id": ["r1"]}),
        }
        out = core.annotate_result(raw, method="m", calibration_weight=10.0)
        self.assertTrue(out["events"]["detected"].tolist() == [True, False])
        self.assertTrue((out["events"]["method"] == "m").all())
        self.assertEqual(out["summary"]["calibration_weight"], 10.0)
        self.assertEqual(out["summary"]["detected_events"], 1)
        self.assertEqual(raw["summary"], {"events": 2, "detected_events": 1})
        self.assertNotIn("method", raw["events"].columns)

    def test_pooling_by_subject_sums_counts_not_rates(self) -> None:
        subjects = pd.DataFrame(
            {
                "method": ["m", "m"],
                "test_subject": ["A", "B"],
                "evaluable_events": [2, 3],
                "detected_events": [2, 1],
                "timely_detected_events": [2, 0],
                "effective_monitoring_hours": [1.0, 4.0],
                "false_alarm_episodes": [1, 1],
            }
        )
        row = core.pool_subject_results(subjects).iloc[0]
        self.assertAlmostEqual(row["event_recall"], 3 / 5)
        self.assertAlmostEqual(row["timely_event_recall"], 2 / 5)
        self.assertAlmostEqual(row["false_alarms_per_hour"], 2 / 5)
        self.assertAlmostEqual(row["event_recall"], 3 / 5)
        self.assertEqual(row["events"], 5.0)


class FrozenScheduleTests(unittest.TestCase):
    def test_schedule_counts_weights_and_matched_design_are_not_duplicated(self) -> None:
        rows, counts = rooms._schedule()
        tasks = rooms._assign_tasks(rows)
        self.assertEqual(
            counts,
            {
                "room_shared_fixed10": 14,
                "room_disjoint_fixed10": 14,
                "rotation_matrix_fixed10": 56,
                "matched_room_nested_weight": 48,
            },
        )
        self.assertEqual(len(rows), 132)
        self.assertEqual(len(tasks), 114)
        self.assertEqual(
            Counter(task["calibration_weight"] for task in tasks),
            {10.0: 78, 1.0: 12, 3.0: 12, 30.0: 12},
        )
        matched = [row for row in rows if row["design"] == "matched_room_nested_weight"]
        self.assertEqual(len({tuple(row["task_by_weight"]) for row in matched}), 1)
        self.assertTrue(all(set(row["task_by_weight"]) == {1.0, 3.0, 10.0, 30.0} for row in matched))
        # All 48 matched rows are distinct room-allocation/test-recording arms.
        allocation_keys = {
            (row["test_recording"], tuple(row["calibration_ids"]), tuple(row["validation_ids"]), row["condition"])
            for row in matched
        }
        self.assertEqual(len(allocation_keys), 48)
        for row in rows:
            if row["design"] != "matched_room_nested_weight":
                self.assertEqual(row["condition"], "")
                self.assertFalse(row["primary_cycle"])
                self.assertNotEqual(row["pair_id"], "nan")


if __name__ == "__main__":
    unittest.main(verbosity=2)
