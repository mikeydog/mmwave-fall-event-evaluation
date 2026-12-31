from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mmadl_three_tier_evaluation_v5 as tier

def _optional_dependency_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        # Earlier synthetic tests may have installed a module stub here.
        return False


HAS_FULL_MODEL_ENV = all(
    _optional_dependency_available(name) for name in ("sklearn", "xgboost")
)


class ThreeTierSyntheticTests(unittest.TestCase):
    def setUp(self) -> None:
        self.n = 40
        self.ts = np.arange(self.n, dtype=float) * 0.2
        self.frame_all = np.ones(self.n, dtype=bool)
        self.label_valid = np.ones(self.n, dtype=bool)
        self.frame_all[12] = False
        self.label_valid[18] = False
        self.radar = np.ones(self.n, dtype=bool)
        self.recovery = np.zeros(self.n, dtype=bool)
        self.recovery[6] = True
        self.evidence = {
            "r1": pd.DataFrame(
                {
                    "recording_id": "r1",
                    "window_end_time": self.ts,
                    "frame_valid_all": self.frame_all,
                    "label_valid": self.label_valid,
                    "radar_available": self.radar,
                    "is_recovery": self.recovery,
                }
            )
        }
        self.high = [0, 6, 12, 18, 24, 30, 36]
        self.predictions = pd.DataFrame(
            {
                "recording_id": "r1",
                "window_end_time": self.ts,
                "score": np.isin(np.arange(self.n), self.high).astype(float),
            }
        )
        self.events = {
            "r1": [
                {
                    "event_id": 714,
                    "start_time": float(self.ts[0]),
                    "end_time": float(self.ts[0]),
                    "evaluable": True,
                }
            ]
        }

    def evaluate(self, scope: str) -> dict:
        return tier.evaluate_scope_v5(
            self.predictions,
            self.events,
            self.evidence,
            scope=scope,
            threshold=0.5,
            smooth_windows=1,
            min_alarm_windows=1,
        )

    def test_scope_masks_are_nested_and_keep_radar_separate(self) -> None:
        frame = np.array([True, True, True, True, True, False, False])
        label = np.array([True, False, True, False, True, True, False])
        retained = tier.annotation_mask_for_scope("label_retained", frame, label)
        continuous = tier.annotation_mask_for_scope("continuously_valid", frame, label)
        candidates = tier.annotation_mask_for_scope("all_candidates", frame, label)
        np.testing.assert_array_equal(retained, [True, False, True, False, True, False, False])
        np.testing.assert_array_equal(continuous, [True, True, True, True, True, False, False])
        np.testing.assert_array_equal(candidates, np.ones(7, dtype=bool))
        self.assertTrue(np.all(candidates >= continuous))
        self.assertTrue(np.all(continuous >= retained))
        with self.assertRaises(ValueError):
            tier.annotation_mask_for_scope("unknown", frame, label)

    def test_alarm_classes_and_effective_time_by_scope(self) -> None:
        expected = {
            "label_retained": {
                "alarms": 5,
                "confirmed": 3,
                "indeterminate": 0,
                "seconds": 7.6,
            },
            "continuously_valid": {
                "alarms": 6,
                "confirmed": 3,
                "indeterminate": 1,
                "seconds": 7.8,
            },
            "all_candidates": {
                "alarms": 7,
                "confirmed": 3,
                "indeterminate": 2,
                "seconds": 8.0,
            },
        }
        for scope, values in expected.items():
            with self.subTest(scope=scope):
                result = self.evaluate(scope)
                summary = result["summary"]
                self.assertEqual(summary["scope"], scope)
                self.assertEqual(summary["tier_protocol_id"], tier.TIER_PROTOCOL_ID)
                self.assertEqual(summary["all_alarm_episodes"], values["alarms"])
                self.assertEqual(summary["confirmed_false_alarms"], values["confirmed"])
                self.assertEqual(summary["annotation_indeterminate_alarms"], values["indeterminate"])
                self.assertEqual(summary["event_associated_episodes"], 1)
                self.assertEqual(summary["recovery_associated_alarms"], 1)
                non_event = values["alarms"] - 1
                self.assertEqual(summary["false_alarm_episodes"], non_event)
                self.assertAlmostEqual(summary["effective_monitoring_seconds"], values["seconds"])
                self.assertAlmostEqual(
                    summary["false_alarms_per_hour"],
                    non_event / (values["seconds"] / 3600.0),
                )
                self.assertAlmostEqual(
                    summary["confirmed_false_alarms_per_hour"],
                    values["confirmed"] / (values["seconds"] / 3600.0),
                )
                self.assertAlmostEqual(
                    summary["known_non_event_false_alarms_per_hour"],
                    (values["confirmed"] + 1) / (values["seconds"] / 3600.0),
                )
                self.assertEqual(summary["detected_events"], 1)
                self.assertEqual(summary["timely_detected_events"], 1)
                event = result["events"].iloc[0]
                self.assertEqual(event["event_id"], 714)
                self.assertTrue(event["detected"])
                self.assertTrue(event["timely_detected"])

    def test_conservative_far_keeps_confirmed_recovery_and_indeterminate_separate(self) -> None:
        result = self.evaluate("all_candidates")
        episodes = result["episodes"].set_index("alarm_class")
        self.assertEqual(
            episodes.index.value_counts().to_dict(),
            {
                "confirmed_false_alarm": 3,
                "annotation_indeterminate": 2,
                "recovery_associated": 1,
                "event_associated": 1,
            },
        )
        self.assertFalse(bool(episodes.loc["event_associated", "is_confirmed_false_alarm"]))
        # is_false_alarm in exported episodes retains the base v5 meaning:
        # any alarm not associated with a known fall event.
        self.assertFalse(bool(episodes.loc["event_associated", "is_false_alarm"]))
        self.assertTrue(bool(episodes.loc["recovery_associated", "is_false_alarm"]))
        self.assertTrue(
            episodes.loc["annotation_indeterminate", "is_false_alarm"].astype(bool).all()
        )
        self.assertEqual(result["summary"]["episodes_overlapping_recovery"], 1)
        self.assertEqual(result["summary"]["episodes_overlapping_annotation_invalid"], 2)
        summary = result["summary"]
        self.assertEqual(summary["false_alarm_episodes"], 6)
        self.assertEqual(summary["confirmed_false_alarms"], 3)
        self.assertEqual(summary["annotation_indeterminate_alarms"], 2)
        self.assertEqual(summary["known_non_event_false_alarms"], 4)
        self.assertAlmostEqual(summary["false_alarms_per_hour"], 6 / (8.0 / 3600))
        self.assertAlmostEqual(
            summary["confirmed_false_alarms_per_hour"], 3 / (8.0 / 3600)
        )
        self.assertAlmostEqual(summary["indeterminate_share_of_non_event_alarms"], 2 / 6)

    def test_recovery_overlap_starts_at_confirmed_decision_not_candidate_lead(self) -> None:
        n = 8
        ts = np.arange(n, dtype=float) * 0.2
        scores = np.zeros(n, dtype=float)
        scores[[4, 5]] = 1.0
        recovery = np.zeros(n, dtype=bool)
        evidence = {
            "r": pd.DataFrame(
                {
                    "recording_id": "r",
                    "window_end_time": ts,
                    "frame_valid_all": True,
                    "label_valid": True,
                    "radar_available": True,
                    "is_recovery": recovery,
                }
            )
        }
        predictions = pd.DataFrame(
            {"recording_id": "r", "window_end_time": ts, "score": scores}
        )
        # The candidate lead-in starts in recovery at index 4, but the rule
        # only confirms one window later at index 5, outside recovery.
        recovery[4] = True
        result = tier.evaluate_scope_v5(
            predictions,
            {},
            evidence,
            scope="label_retained",
            threshold=0.5,
            smooth_windows=1,
            min_alarm_windows=2,
        )
        episode = result["episodes"].iloc[0]
        self.assertEqual(episode["start_time"], ts[4])
        self.assertEqual(episode["decision_time"], ts[5])
        self.assertEqual(episode["alarm_class"], "confirmed_false_alarm")
        self.assertFalse(episode["overlaps_recovery"])

        # Shift recovery one window later to the actual confirmed decision.
        recovery[4] = False
        recovery[5] = True
        evidence["r"]["is_recovery"] = recovery
        confirmed_in_recovery = tier.evaluate_scope_v5(
            predictions,
            {},
            evidence,
            scope="label_retained",
            threshold=0.5,
            smooth_windows=1,
            min_alarm_windows=2,
        )
        episode = confirmed_in_recovery["episodes"].iloc[0]
        self.assertEqual(episode["alarm_class"], "recovery_associated")
        self.assertTrue(episode["overlaps_recovery"])

    def test_radar_and_nonfinite_scores_reduce_exposure_and_split_alarms(self) -> None:
        n = 10
        ts = np.arange(n, dtype=float) * 0.2
        radar = np.ones(n, dtype=bool)
        radar[3] = False
        scores = np.full(n, 0.9)
        scores[7] = np.inf
        evidence = {
            "r": pd.DataFrame(
                {
                    "recording_id": "r",
                    "window_end_time": ts,
                    "frame_valid_all": True,
                    "label_valid": True,
                    "radar_available": radar,
                    "is_recovery": False,
                }
            )
        }
        pred = pd.DataFrame({"recording_id": "r", "window_end_time": ts, "score": scores})
        result = tier.evaluate_scope_v5(
            pred,
            {},
            evidence,
            scope="label_retained",
            threshold=0.5,
            smooth_windows=1,
            min_alarm_windows=1,
        )
        # Three score runs are separated by radar loss (index 3) and a
        # non-finite score (index 7); none may be joined across the gap.
        self.assertEqual(result["summary"]["all_alarm_episodes"], 3)
        self.assertEqual(result["summary"]["confirmed_false_alarms"], 3)
        audit = result["recording_audit"].iloc[0]
        self.assertEqual(audit["eligible_windows"], 8)
        self.assertEqual(audit["radar_unavailable_scope_windows"], 1)
        self.assertEqual(audit["nonfinite_score_windows"], 1)
        self.assertAlmostEqual(audit["effective_monitoring_seconds"], 1.6)

    def test_predictions_must_cover_every_candidate_time(self) -> None:
        missing = self.predictions.iloc[:-1]
        with self.assertRaisesRegex(ValueError, "cover every source-grid candidate"):
            tier.evaluate_scope_v5(
                missing,
                self.events,
                self.evidence,
                scope="all_candidates",
                threshold=0.5,
                smooth_windows=1,
                min_alarm_windows=1,
            )
        absent_recording = self.evidence | {"r2": self.evidence["r1"].assign(recording_id="r2")}
        with self.assertRaisesRegex(ValueError, "do not cover every evidence recording"):
            tier.evaluate_scope_v5(
                self.predictions,
                self.events,
                absent_recording,
                scope="all_candidates",
                threshold=0.5,
                smooth_windows=1,
                min_alarm_windows=1,
            )


class AllCandidateGridTests(unittest.TestCase):
    def test_sparse_stored_labels_do_not_remove_unlabelled_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "mm-ADL-Home"
            folder.mkdir()
            n = 6
            observed = np.zeros(n, dtype=np.uint8)
            observed[[0, 4]] = 1
            frame_valid = np.ones(n, dtype=np.uint8)
            frame_valid[3] = 0
            post_context = np.zeros(n, dtype=np.uint8)
            post_context[[2, 4, 5]] = 1
            fall_active = np.zeros(n, dtype=np.uint8)
            fall_active[5] = 1
            binary_label = np.array([0, 0, 0, -1, -1, -1], dtype=np.int8)
            np.savez(
                folder / "r1.npz",
                timestamp=np.arange(n, dtype=float) * 0.05,
                binary_label=binary_label,
                observed_mask=observed,
                frame_valid=frame_valid,
                # The NPZ stores only the strict-label subset, not the evidence
                # used by label_retained.  Stored windows must stay on the grid.
                window_start=np.array([0]),
                window_end=np.array([2]),
                window_label=np.array([0], dtype=np.int8),
                post_fall_context=post_context,
                fall_active=fall_active,
            )
            events = pd.DataFrame(
                {
                    "recording_id": ["r1"],
                    "start_time_s": [0.10],
                    "end_time_s": [0.15],
                }
            )
            evidence = tier.load_window_evidence(
                root,
                "mm-ADL-Home",
                ["r1", "r1"],
                events=events,
                window_frames=3,
                stride_frames=1,
            )
            frame = evidence["r1"]
            self.assertEqual(len(frame), 4)
            np.testing.assert_allclose(frame["window_end_time"], [0.10, 0.15, 0.20, 0.25])
            np.testing.assert_array_equal(frame["radar_available"], [True, False, True, True])
            np.testing.assert_array_equal(frame["frame_valid_all"], [True, False, False, False])
            # The old implementation copied strict NPZ labels here and got
            # [True, False, True, False]. With the 1 s event extension, all
            # four terminal frames lie in [0.10, 1.15), even though only one
            # strict-label window was serialized in the NPZ.
            np.testing.assert_array_equal(frame["label_valid"], [True, True, True, True])
            np.testing.assert_array_equal(
                tier.annotation_mask_for_scope(
                    "label_retained", frame["frame_valid_all"], frame["label_valid"]
                ),
                [True, False, False, False],
            )
            np.testing.assert_array_equal(frame["is_recovery"], [True, False, True, False])
            # Shortening the extension moves the exclusive upper bound to
            # 0.20 s: endpoints 0.20 and 0.25 must be outside the support.
            boundary = tier.load_window_evidence(
                root,
                "mm-ADL-Home",
                ["r1"],
                events=events,
                post_event_seconds=0.05,
                window_frames=3,
                stride_frames=1,
            )["r1"]
            np.testing.assert_array_equal(boundary["label_valid"], [True, True, False, False])

    @unittest.skipUnless(HAS_FULL_MODEL_ENV, "full sklearn/xgboost environment required")
    def test_builder_scores_every_full_grid_candidate_not_only_training_rows(self) -> None:
        import build_v5_three_tier_score_archive as builder
        import run_mmadl_rf_geometry_delayed as delayed

        n = 45
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "mm-ADL-Home"
            folder.mkdir()
            np.savez(
                folder / "r1.npz",
                timestamp=np.arange(n, dtype=float) * 0.05,
                features=np.zeros((n, 30), dtype=np.float32),
                observed_mask=np.zeros(n, dtype=np.uint8),
            )
            manifest = pd.DataFrame({"recording_id": ["r1"]})
            with patch.object(delayed, "SEQUENCE_ROOT", root):
                grid = builder.load_home_all_candidate_grid(manifest)
            # starts are 0 and 4 for a 45-frame recording, stride 4, window 40.
            self.assertEqual(grid["features"].shape, (2, 211))
            self.assertTrue(np.all(np.isfinite(grid["features"])))
            np.testing.assert_allclose(grid["window_end_time"], [1.95, 2.15])
            self.assertEqual(list(grid["recording_id"]), ["r1", "r1"])


class ArchiveGateTests(unittest.TestCase):
    def test_incomplete_or_foreign_archive_is_refused_before_any_metric(self) -> None:
        import evaluate_v5_three_tier_from_score_archive as evaluator

        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp)
            with self.assertRaisesRegex(ValueError, "Not a stage-2"):
                evaluator.validate_archive(archive, {"archive_version": "legacy"}, ["s1"])
            with self.assertRaisesRegex(ValueError, "did not finish"):
                evaluator.validate_archive(
                    archive,
                    {
                        "archive_version": "v5_three_tier.raw_scores.1",
                        "fit_inventory_complete": False,
                    },
                    ["s1"],
                )
            with self.assertRaisesRegex(ValueError, "All four classifiers"):
                evaluator.validate_archive(
                    archive,
                    {
                        "archive_version": "v5_three_tier.raw_scores.1",
                        "fit_inventory_complete": True,
                        "models": ["rf"],
                    },
                    ["s1"],
                )
            with self.assertRaisesRegex(ValueError, "71,300"):
                evaluator.validate_archive(
                    archive,
                    {
                        "archive_version": "v5_three_tier.raw_scores.1",
                        "fit_inventory_complete": True,
                        "models": list(evaluator.MODELS),
                        "calibration_weights": [1.0],
                        "candidate_windows": 100,
                    },
                    ["s1"],
                )
            with self.assertRaisesRegex(FileNotFoundError, "Missing score file"):
                evaluator.validate_archive(
                    archive,
                    {
                        "archive_version": "v5_three_tier.raw_scores.1",
                        "fit_inventory_complete": True,
                        "models": list(evaluator.MODELS),
                        "calibration_weights": [1.0],
                        "candidate_windows": 71300,
                    },
                    ["s1"],
                )


class ReportAggregationTests(unittest.TestCase):
    def test_pooled_test_counts_and_delays_use_events_not_fold_medians(self) -> None:
        import evaluate_v5_three_tier_from_score_archive as evaluator

        common = {
            "evidence_stream": "frozen_label_retained_rule",
            "split": "test",
            "model": "hgb",
            "scope": "label_retained",
            "confirmed_false_alarms": 0,
            "recovery_associated_alarms": 0,
            "annotation_indeterminate_alarms": 0,
            "episodes_overlapping_recovery": 0,
            "episodes_overlapping_annotation_invalid": 0,
            "all_alarm_episodes": 1,
        }
        folds = pd.DataFrame(
            [
                {**common, "test_subject": "s1", "evaluable_events": 2, "false_alarm_episodes": 1,
                 "effective_monitoring_hours": 0.5, "effective_monitoring_seconds": 1800.0},
                {**common, "test_subject": "s2", "evaluable_events": 1, "false_alarm_episodes": 2,
                 "effective_monitoring_hours": 0.25, "effective_monitoring_seconds": 900.0},
            ]
        )
        event_common = {
            "evidence_stream": "frozen_label_retained_rule", "split": "test",
            "model": "hgb", "scope": "label_retained",
        }
        events = pd.DataFrame(
            [
                {**event_common, "test_subject": "s1", "evaluable": True, "detected": True,
                 "timely_detected": True, "candidate_delay_s": 0.4, "decision_delay_s": 0.4,
                 "timely_decision_delay_s": 0.4},
                {**event_common, "test_subject": "s1", "evaluable": True, "detected": True,
                 "timely_detected": False, "candidate_delay_s": 0.2, "decision_delay_s": 0.4,
                 "timely_decision_delay_s": np.nan},
                {**event_common, "test_subject": "s2", "evaluable": True, "detected": False,
                 "timely_detected": False, "candidate_delay_s": np.nan,
                 "decision_delay_s": np.nan, "timely_decision_delay_s": np.nan},
            ]
        )
        pooled = evaluator._pool_test(folds, events).iloc[0]
        self.assertEqual(pooled["folds"], 2)
        self.assertEqual(pooled["evaluable_events"], 3)
        self.assertEqual(pooled["detected_events"], 2)
        self.assertEqual(pooled["timely_detected_events"], 1)
        self.assertAlmostEqual(pooled["event_recall"], 2 / 3)
        self.assertAlmostEqual(pooled["timely_event_recall"], 1 / 3)
        self.assertEqual(pooled["false_alarm_episodes"], 3)
        self.assertAlmostEqual(pooled["false_alarms_per_hour"], 4.0)
        self.assertAlmostEqual(pooled["median_candidate_delay_s"], 0.3)
        self.assertAlmostEqual(pooled["median_decision_delay_s"], 0.4)
        self.assertAlmostEqual(pooled["median_timely_decision_delay_s"], 0.4)

    def test_scope_expansion_links_same_alarm_and_flags_truly_new_ones(self) -> None:
        import evaluate_v5_three_tier_from_score_archive as evaluator

        def rows(scope: str, intervals: list[tuple[float, float]]) -> list[dict]:
            return [
                {
                    "model": "hgb", "test_subject": "s1", "split": "test",
                    "scope": scope, "recording_id": "r1", "room_id": "kitchen",
                    "episode_id": index, "start_time": start, "end_time": end,
                }
                for index, (start, end) in enumerate(intervals)
            ]

        frame = pd.DataFrame(
            rows("label_retained", [(1.0, 1.8)])
            + rows("continuously_valid", [(1.0, 2.0), (3.6, 4.0)])
            + rows("all_candidates", [(3.6, 4.0), (6.0, 6.4)])
        )
        result = evaluator.annotate_scope_expansion(frame)
        retained = result.loc[result["scope"] == "label_retained"].iloc[0]
        continuous = result.loc[result["scope"] == "continuously_valid"].set_index("episode_id")
        all_candidates = result.loc[result["scope"] == "all_candidates"].set_index("episode_id")
        self.assertFalse(retained["new_vs_label_retained"])
        self.assertEqual(retained["matched_label_retained_episode_ids"], "")
        self.assertFalse(continuous.loc[0, "new_vs_label_retained"])
        self.assertEqual(continuous.loc[0, "matched_label_retained_episode_ids"], "0")
        self.assertTrue(continuous.loc[1, "new_vs_label_retained"])
        self.assertFalse(all_candidates.loc[0, "new_vs_continuously_valid"])
        self.assertEqual(all_candidates.loc[0, "matched_continuously_valid_episode_ids"], "1")
        self.assertTrue(all_candidates.loc[1, "new_vs_continuously_valid"])
        self.assertEqual(all_candidates.loc[1, "room_id"], "kitchen")
        empty = evaluator.annotate_scope_expansion(pd.DataFrame())
        self.assertTrue(empty.empty)
        self.assertIn("new_vs_continuously_valid", empty.columns)


class ScoreCsvRoundTripTests(unittest.TestCase):
    def test_epoch_timestamps_and_scores_survive_archive_csv_exactly(self) -> None:
        # Values from the completed archive for which pandas' legacy default
        # C parser moves the least significant bit. A one-ULP change must not
        # be mistaken for a missing candidate window.
        import evaluate_v5_three_tier_from_score_archive as evaluation

        timestamps = np.array(
            [
                1742236582.3499982,
                1742236582.549998,
                1742236582.7499979,
                1742236583.1499975,
            ],
            dtype=float,
        )
        scores = np.array(
            [
                0.022851216412121705,
                0.021255173154799575,
                0.06266239692255365,
                0.011648550932701073,
            ],
            dtype=float,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weight_1_validation.csv"
            pd.DataFrame(
                {
                    "recording_id": "room-02_sub-B",
                    "window_end_time": timestamps,
                    "score": scores,
                }
            ).to_csv(path, index=False, encoding="utf-8-sig")
            restored = evaluation._read_scores(path)
        np.testing.assert_array_equal(restored["window_end_time"].to_numpy(float), timestamps)
        np.testing.assert_array_equal(restored["score"].to_numpy(float), scores)


if __name__ == "__main__":
    unittest.main()
