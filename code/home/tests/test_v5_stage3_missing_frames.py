"""Synthetic QA for stage 3.  No source NPZ, archived score, or model is read."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluate_v5_stage3_missing_frames as evaluator
import run_v5_stage3_missing_frames_tabular as tabular
import run_v5_stage3_tcn_v5 as tcn
import stage3_missing_frame_design_v5 as design


class DesignTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ts = np.arange(100, dtype=float) * 0.1
        self.observed = np.ones(100, dtype=bool)
        self.observed[[34, 35]] = False  # gaps do not count as observed-frame deletions
        self.events = pd.DataFrame({"start_time_s": [3.0], "end_time_s": [4.0], "subject_id": ["S"], "room_id": ["R"]})

    def test_canonical_design_has_61_unique_conditions_and_alias_is_not_duplicated(self) -> None:
        all_rows = design.canonical_conditions()
        catalog = pd.DataFrame(design.catalog_rows())
        self.assertEqual(len(all_rows), 61)
        self.assertEqual(catalog["condition_id"].nunique(), 61)
        self.assertEqual(catalog["kind"].value_counts().to_dict(), {"position_count": 48, "fixed_time": 12, "clean": 1})
        self.assertEqual(len(design.conditions_for_model("hgb")), 61)
        rf, xgb = design.conditions_for_model("rf"), design.conditions_for_model("xgb")
        self.assertEqual(len(rf), 13)
        self.assertEqual(len(xgb), 13)
        self.assertEqual([c.condition_id for c in rf], [c.condition_id for c in xgb])
        self.assertEqual(set(c.condition_id for c in rf), set(c.condition_id for c in xgb))
        self.assertTrue(all(c.kind == "clean" or c.requested_observed_frames == 20 for c in rf))
        self.assertEqual(sum(v == "xgb" for v in catalog["executed_for_models"].str.split(";").explode()), 13)
        # RF/XGB's "fixed 20" is the canonical position_count k=20, not 12 extra scores.
        self.assertEqual(sum("fixed_count_alias" in v for v in catalog["families"]), 12)

    def test_position_count_uses_only_currently_observed_frames(self) -> None:
        condition = design.Condition("p_k5", "position_count", 0.0, 0.0, 5, None)
        before = self.observed.copy()
        masked, audit = design.apply_condition_to_recording(
            self.ts, self.observed, self.events, condition,
            recording_id="r", subject_id="S", room_id="R",
        )
        np.testing.assert_array_equal(self.observed, before)
        removed = self.ts[before & ~masked]
        np.testing.assert_allclose(removed, [3.0, 3.1, 3.2, 3.3, 3.6])
        self.assertEqual(int((before & ~masked).sum()), 5)
        self.assertEqual(int((before & masked).sum()), int(before.sum()) - 5)
        row = audit[0]
        self.assertTrue(row["requested_count_met"])
        self.assertEqual(row["removed_observed_frames"], 5)
        self.assertAlmostEqual(row["removed_time_span_s"], 0.6)
        self.assertEqual(row["removed_during_fall_frames"], 5)
        self.assertEqual(row["removed_after_fall_frames"], 0)
        self.assertAlmostEqual(row["removed_support_overlap_with_fall_s"], 0.65)
        self.assertAlmostEqual(row["overlap_fraction_of_removed"], 1.0)

    def test_position_and_phase_shift_define_the_inclusive_timestamp_start(self) -> None:
        condition = design.Condition("p_k3", "position_count", -1.0, 0.1, 3, None)
        self.assertAlmostEqual(condition.target_offset_s, -0.9)
        masked, audit = design.apply_condition_to_recording(
            self.ts, self.observed, self.events, condition, recording_id="r",
        )
        # Target 2.1 s; all three frames are before the fall and before the inserted gap.
        # Compare against the baseline mask: pre-existing missing frames remain false
        # in the returned mask as well and are not deletions caused by this condition.
        removed = self.observed & ~masked
        np.testing.assert_allclose(self.ts[removed], [2.1, 2.2, 2.3])
        self.assertEqual(int(removed.sum()), 3)
        self.assertEqual(audit[0]["target_time_s"], 2.1)
        self.assertEqual(audit[0]["removed_before_fall_frames"], 3)
        self.assertEqual(audit[0]["removed_during_fall_frames"], 0)
        self.assertEqual(audit[0]["removed_support_overlap_with_fall_s"], 0.0)

    def test_fixed_time_uses_half_open_one_second_interval(self) -> None:
        condition = design.Condition("fixed", "fixed_time", 0.0, 0.0, None, 1.0)
        masked, audit = design.apply_condition_to_recording(
            self.ts, self.observed, self.events, condition, recording_id="r",
        )
        selected = np.flatnonzero(self.observed & ~masked)
        self.assertEqual(len(selected), 8)  # ten grid frames minus two already missing
        self.assertTrue(np.all((self.ts[selected] >= 3.0) & (self.ts[selected] < 4.0)))
        self.assertTrue(masked[40])  # the frame at the excluded right boundary remains
        self.assertEqual(audit[0]["removed_observed_frames"], 8)
        self.assertEqual(audit[0]["grid_frames_in_requested_fixed_window"], 10)
        self.assertTrue(audit[0]["requested_count_met"])
        # Span is last minus first removed timestamp, not count times the grid step.
        self.assertAlmostEqual(audit[0]["removed_time_span_s"], 0.9)

    def test_near_end_shortfall_is_exposed_not_silently_treated_as_20_deletions(self) -> None:
        condition = design.Condition("p_k20", "position_count", 0.0, 0.2, 20, None)
        events = pd.DataFrame({"start_time_s": [8.0], "end_time_s": [8.5]})
        masked, audit = design.apply_condition_to_recording(
            self.ts, self.observed, events, condition, recording_id="r",
        )
        self.assertEqual(audit[0]["removed_observed_frames"], 18)
        self.assertFalse(audit[0]["requested_count_met"])
        summary = design.summarize_deletions(pd.DataFrame(audit), condition)
        self.assertEqual(summary["events_with_count_shortfall"], 1)
        self.assertEqual(summary["removed_observed_frames_min"], 18)
        self.assertEqual(int((self.observed & ~masked).sum()), 18)

    def test_overlapping_targets_are_one_union_intervention(self) -> None:
        events = pd.DataFrame({"start_time_s": [3.0, 3.3], "end_time_s": [4.0, 4.3]})
        condition = design.Condition("p_k10", "position_count", 0.0, 0.0, 10, None)
        masked, audit = design.apply_condition_to_recording(
            self.ts, self.observed, events, condition, recording_id="r",
        )
        self.assertEqual(len(audit), 2)
        self.assertEqual([r["removed_observed_frames"] for r in audit], [10, 10])
        self.assertEqual(int((self.observed & ~masked).sum()), 13)
        # Per-event totals overlap; the union deletion count is the physical count.
        self.assertEqual(sum(r["removed_observed_frames"] for r in audit), 20)
        # Union removes 13 distinct observed frames; four targets are shared
        # between the two event-level deletion ranges.
        np.testing.assert_allclose(
            self.ts[self.observed & ~masked],
            [3.0, 3.1, 3.2, 3.3, 3.6, 3.7, 3.8, 3.9, 4.0, 4.1, 4.2, 4.3, 4.4],
        )

    def test_fixed_interval_empty_at_recording_end_has_explicit_zero_audit(self) -> None:
        condition = design.Condition("fixed", "fixed_time", 0.0, 0.2, None, 1.0)
        events = pd.DataFrame({"start_time_s": [10.0], "end_time_s": [10.5]})
        masked, audit = design.apply_condition_to_recording(
            self.ts, self.observed, events, condition, recording_id="r",
        )
        np.testing.assert_array_equal(masked, self.observed)
        self.assertEqual(audit[0]["removed_observed_frames"], 0)
        self.assertTrue(np.isnan(audit[0]["removed_time_span_s"]))
        self.assertTrue(audit[0]["requested_count_met"])

    def test_bad_masks_or_non_monotonic_time_fail_closed(self) -> None:
        condition = design.Condition("p_k5", "position_count", 0.0, 0.0, 5, None)
        with self.assertRaises(ValueError):
            design.apply_condition_to_recording(self.ts[::-1], self.observed, self.events, condition, recording_id="r")
        with self.assertRaises(ValueError):
            design.apply_condition_to_recording(self.ts, self.observed[:-1], self.events, condition, recording_id="r")
        with self.assertRaises(ValueError):
            design.conditions_for_model("lr")


class FrozenArchiveTests(unittest.TestCase):
    def test_weight_table_checks_complete_cartesian_coverage_and_subject_filter(self) -> None:
        rows = [
            {
                "model": m, "test_subject": s, "calibration_weight": w,
                "threshold": 0.9, "smooth_windows": 5, "min_alarm_windows": 2,
            }
            for m in ("lr", "rf", "hgb", "xgb")
            for s, w in zip(("A", "B"), (1.0, 30.0))
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rules.csv"
            pd.DataFrame(rows).to_csv(path, index=False)
            weights = tabular.load_frozen_weights(path)
            self.assertEqual(set(weights), {(m, s) for m in ("rf", "hgb", "xgb") for s in ("A", "B")})
            self.assertEqual(weights[("hgb", "B")], 30.0)
            self.assertEqual(tabular.load_frozen_weights(path, ["B"]), {(m, "B"): 30.0 for m in ("rf", "hgb", "xgb")})
            with self.assertRaises(ValueError):
                tabular.load_frozen_weights(path, ["C"])
            broken = pd.DataFrame([r for r in rows if not (r["model"] == "xgb" and r["test_subject"] == "B")])
            broken.to_csv(path, index=False)
            with self.assertRaises(ValueError):
                tabular.load_frozen_weights(path)

    def test_score_roundtrip_and_clean_refit_reproduction(self) -> None:
        expected = pd.DataFrame({"recording_id": ["r", "r", "r"], "window_end_time": [1.0, 1.2, 1.4]})
        frame = tabular.score_frame(expected["recording_id"].to_numpy(), expected["window_end_time"].to_numpy(), np.array([0.1, 0.2, 0.9]))
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            path = directory / "score.csv"
            frame.to_csv(path, index=False)
            self.assertTrue(tabular.verify_score_file(path, expected))
            drifted = expected.assign(window_end_time=[1.0, 1.2, 1.6])
            self.assertFalse(tabular.verify_score_file(path, drifted))
            archive = directory / "archive.csv"
            frame.iloc[::-1].to_csv(archive, index=False)
            self.assertEqual(tabular.check_clean_matches_stage2(frame, archive), 0.0)
            changed = frame.copy()
            changed.loc[1, "score"] += 0.001
            with self.assertRaises(ValueError):
                tabular.check_clean_matches_stage2(changed, archive)
            with self.assertRaises(ValueError):
                tabular.score_frame(np.array(["r"]), np.array([1.0]), np.array([np.nan]))


class TrainingPreparationTests(unittest.TestCase):
    def test_numpy_recording_ids_select_only_donor_calibration_rows_and_keep_order(self) -> None:
        """Regression for ndarray.isin: delayed loader returns a NumPy array."""
        fake_benchmark = SimpleNamespace(
            POST_EVENT_SECONDS=1.0,
            SHOTS_PER_DONOR=2,
            EXPECTED_FEATURES=3,
        )
        home_manifest = pd.DataFrame({
            "subject_id": ["A", "A", "B", "B", "C", "C"],
            "recording_id": ["A1", "A2", "B1", "B2", "C1", "C2"],
        })
        home_recording_id = np.asarray(
            ["A1", "A1", "B1", "B1", "B2", "C1", "C1", "C2"], dtype=object
        )
        home_features = np.arange(len(home_recording_id) * 3, dtype=np.float32).reshape(-1, 3)
        home_target = np.asarray([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int8)
        source_features = np.full((2, 3), -1.0, dtype=np.float32)
        source_target = np.asarray([0, 1], dtype=np.int8)

        def fake_loader(dataset: str, events: pd.DataFrame, post_event_seconds: float):
            self.assertEqual(post_event_seconds, 1.0)
            if dataset == "mm-ADL-Home":
                return {
                    "manifest": home_manifest,
                    "features": home_features,
                    "target": home_target,
                    "recording_id": home_recording_id,
                }
            self.assertEqual(dataset, "mm-ADL")
            return {"features": source_features, "target": source_target}

        fake_benchmark.load_delayed_dataset = fake_loader
        event_frame = pd.DataFrame({
            "dataset": ["mm-ADL-Home"] * 6,
            "recording_id": ["B1", "B1", "B2", "C1", "C1", "C2"],
        })
        splits = pd.DataFrame({
            "heldout_group": ["A", "A"],
            "assigned_split": ["train", "test"],
            "recording_id": ["A1", "A2"],
        })
        with mock.patch.dict(sys.modules, {"run_v3_classifier_benchmark_1s": fake_benchmark}):
            features, target, calibration_n, test_ids = tabular.prepare_training(event_frame, splits, "A")
        # Source rows come first; donor calibration rows are B1,B1,C1,C1 in
        # their original retained order, never the target test rows A* or B2/C2.
        np.testing.assert_array_equal(features, np.concatenate([source_features, home_features[[2, 3, 5, 6]]]))
        np.testing.assert_array_equal(target, np.concatenate([source_target, home_target[[2, 3, 5, 6]]]))
        self.assertEqual(calibration_n, 4)
        self.assertEqual(test_ids, ["A2"])


def _metrics_row(subject: str, phase: float, evaluable: int, detected: int, timely: int, fa: int, hours: float) -> dict:
    key_common = {
        "model": "hgb", "condition_id": "p_k5", "kind": "position_count",
        "position_offset_s": 0.0, "requested_observed_frames": 5,
        "fixed_duration_s": np.nan, "phase_offset_s": phase,
        "test_subject": subject,
    }
    return {
        **key_common, "evaluable_events": evaluable, "detected_events": detected,
        "timely_detected_events": timely, "confirmed_false_alarms": fa,
        "false_alarm_episodes": fa, "recovery_associated_alarms": 0,
        "annotation_indeterminate_alarms": 0, "all_alarm_episodes": fa,
        "effective_monitoring_seconds": hours * 3600, "effective_monitoring_hours": hours,
        "event_recall": detected / evaluable, "timely_event_recall": timely / evaluable,
        "false_alarms_per_hour": fa / hours, "confirmed_false_alarms_per_hour": fa / hours,
        "median_candidate_delay_s": 0.2, "median_decision_delay_s": 0.4,
        "median_timely_decision_delay_s": 0.3,
    }


class AggregationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.rows = [
            _metrics_row("A", 0.0, 3, 2, 1, 1, 1.0), _metrics_row("B", 0.0, 2, 2, 2, 1, 3.0),
            _metrics_row("A", 0.1, 3, 3, 3, 2, 2.0), _metrics_row("B", 0.1, 2, 1, 1, 0, 1.0),
            _metrics_row("A", 0.2, 3, 1, 0, 0, 1.0), _metrics_row("B", 0.2, 2, 0, 0, 1, 3.0),
        ]
        self.metrics = pd.DataFrame(self.rows)
        events = []
        for phase in (0.0, 0.1, 0.2):
            for subject in ("A", "B"):
                values = [1.0, 3.0] if (phase, subject) == (0.0, "A") else [2.0]
                for value in values:
                    events.append({
                        "model": "hgb", "condition_id": "p_k5", "kind": "position_count",
                        "position_offset_s": 0.0, "requested_observed_frames": 5,
                        "fixed_duration_s": np.nan, "phase_offset_s": phase,
                        "test_subject": subject, "candidate_delay_s": value,
                        "decision_delay_s": value + 1, "timely_decision_delay_s": value + 0.5,
                    })
                if (phase, subject) == (0.0, "B"):
                    events.append({**events[-1], "candidate_delay_s": 10.0, "decision_delay_s": 20.0, "timely_decision_delay_s": 30.0})
                if (phase, subject) == (0.0, "A"):
                    events.append({**events[-1], "candidate_delay_s": np.nan, "decision_delay_s": np.nan, "timely_decision_delay_s": np.nan})
        self.events = pd.DataFrame(events)

    def test_pooled_ratio_uses_counts_and_exposure_not_mean_of_fold_percentages(self) -> None:
        pooled = evaluator.pool_folds_by_condition_phase(self.metrics, self.events)
        p0 = pooled.loc[pooled["phase_offset_s"] == 0.0].iloc[0]
        self.assertEqual(p0["n_folds"], 2)
        self.assertEqual(p0["evaluable_events"], 5)
        self.assertEqual(p0["detected_events"], 4)
        self.assertAlmostEqual(p0["event_recall"], 0.8)  # not mean(2/3, 1)
        self.assertAlmostEqual(p0["timely_event_recall"], 0.6)
        self.assertAlmostEqual(p0["false_alarms_per_hour"], 0.5)
        p1 = pooled.loc[pooled["phase_offset_s"] == 0.1].iloc[0]
        self.assertAlmostEqual(p1["false_alarms_per_hour"], 2 / 3)
        self.assertAlmostEqual(p1["event_recall"], 0.8)

    def test_pooled_delays_are_event_medians_not_means_of_fold_medians(self) -> None:
        pooled = evaluator.pool_folds_by_condition_phase(self.metrics, self.events)
        p0 = pooled.loc[pooled["phase_offset_s"] == 0.0].iloc[0]
        # All pooled candidate values: [1, 3, 2, 10]; decision [2, 4, 3, 20].
        self.assertAlmostEqual(p0["median_candidate_delay_s"], 2.5)
        self.assertAlmostEqual(p0["median_decision_delay_s"], 3.5)
        without_nan = evaluator._finite_median(pd.Series([np.nan, 5.0, 1.0, np.inf]))
        self.assertEqual(without_nan, 3.0)
        self.assertTrue(np.isnan(evaluator._finite_median(pd.Series([np.nan]))))

    def test_pooled_primary_false_alarm_rate_keeps_recovery_and_indeterminate_episodes(self) -> None:
        metrics = self.metrics.copy()
        # A is phase 0: add one recovery-associated episode to the existing one
        # confirmed false alarm.  The conservative operating numerator is 2.
        metrics.loc[0, ["false_alarm_episodes", "recovery_associated_alarms", "all_alarm_episodes"]] = [2, 1, 2]
        pooled = evaluator.pool_folds_by_condition_phase(metrics, self.events)
        p0 = pooled.loc[pooled["phase_offset_s"] == 0.0].iloc[0]
        self.assertEqual(p0["confirmed_false_alarms"], 2)
        self.assertEqual(p0["false_alarm_episodes"], 3)
        self.assertEqual(p0["recovery_associated_alarms"], 1)
        self.assertAlmostEqual(p0["confirmed_false_alarms_per_hour"], 2 / 4)
        self.assertAlmostEqual(p0["false_alarms_per_hour"], 3 / 4)
        over = evaluator.aggregate_over_phases(pooled).iloc[0]
        self.assertAlmostEqual(over["false_alarms_per_hour__mean"], (0.75 + 2 / 3 + 0.25) / 3)

    def test_phase_summary_equal_weights_three_phase_specific_pooled_values(self) -> None:
        pooled = evaluator.pool_folds_by_condition_phase(self.metrics, self.events)
        over = evaluator.aggregate_over_phases(pooled)
        self.assertEqual(len(over), 1)
        row = over.iloc[0]
        self.assertEqual(row["n_phases"], 3)
        self.assertEqual(row["n_folds_per_phase"], 2)
        self.assertAlmostEqual(row["event_recall__mean"], 0.6)
        self.assertAlmostEqual(row["timely_event_recall__mean"], (0.6 + 0.8 + 0.0) / 3)
        self.assertAlmostEqual(row["false_alarms_per_hour__mean"], (0.5 + 2 / 3 + 0.25) / 3)
        self.assertAlmostEqual(row["event_recall__min"], 0.2)
        self.assertAlmostEqual(row["event_recall__max"], 0.8)

    def test_macro_view_is_explicitly_participant_phase_equal_weight(self) -> None:
        macro = evaluator.aggregate_folds_and_phases(self.metrics)
        self.assertEqual(len(macro), 1)
        row = macro.iloc[0]
        self.assertEqual(row["n_rows"], 6)
        self.assertAlmostEqual(row["event_recall__mean"], (2 / 3 + 1 + 1 + 0.5 + 1 / 3) / 6)
        self.assertNotAlmostEqual(row["event_recall__mean"], 0.6)

    def test_svg_heatmap_is_valid_standalone_xml_with_na_and_escaped_caption(self) -> None:
        table = pd.DataFrame([[0.25, np.nan, 0.75, 1.0], [0.0, 0.1, 0.2, 0.3]], index=["fall start 0.0 s", "fall start +1.0 s"], columns=["5 frames", "10 frames", "15 frames", "20 frames"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plots" / "map.svg"
            evaluator.write_heatmap_svg(table, path, "HGB <recall> & timely", "risk", "caption with & and <bounds>")
            text = path.read_text(encoding="utf-8")
            root = ET.fromstring(text)
            self.assertTrue(root.tag.endswith("svg"))
            for token in ("HGB &lt;recall&gt; &amp; timely", "caption with &amp; and &lt;bounds&gt;", ">NA<", ">0.250<", ">1.000<", "delete 20 frames", "fall start +1.0 s"):
                self.assertIn(token, text)


class TCNSyntheticTests(unittest.TestCase):
    def test_retained_training_arrays_normalize_numpy_ids_and_target_without_reordering(self) -> None:
        """Regression: v4 loader returns NumPy arrays with no ndarray.to_numpy()."""
        same_recording = np.asarray(["r1", "r2", "r1"], dtype=object)
        original_target = np.asarray([1, 0, 1], dtype=np.int8)
        ids, target = tcn.retained_training_arrays({
            "recording_id": same_recording,
            "target": original_target,
        })
        self.assertIsInstance(ids, np.ndarray)
        self.assertIsInstance(target, np.ndarray)
        np.testing.assert_array_equal(ids, ["r1", "r2", "r1"])
        np.testing.assert_array_equal(target, [1.0, 0.0, 1.0])
        self.assertEqual(target.dtype, np.float32)
        # Normalisation must not mutate the loader's arrays in place.
        self.assertEqual(original_target.dtype, np.int8)
        with self.assertRaises(ValueError):
            tcn.retained_training_arrays({
                "recording_id": np.asarray(["r1", "r2"], dtype=object),
                "target": np.asarray([1], dtype=np.float32),
            })

    def test_full_grid_loader_keeps_all_starts_and_orientation_masks_and_end_times(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec_dir = root / "mm-ADL-Home"
            rec_dir.mkdir()
            # Real geometry NPZ inputs are (frames, 30); v4 adds the mask
            # channel later, so the fitted TCN expects 31 input channels.
            raw = np.arange(50 * 30, dtype=np.float32).reshape(50, 30)
            observed = np.ones(50, dtype=bool)
            observed[2] = False
            ts = 10.0 + 0.05 * np.arange(50)
            np.savez(rec_dir / "r1.npz", timestamp=ts, features=raw, observed_mask=observed)
            manifest = pd.DataFrame({"dataset": ["mm-ADL-Home"], "recording_id": ["r1"]})
            manifest.attrs["sequence_root"] = str(root)
            loaded = tcn.load_all_candidates(manifest, expected_candidates=3)
            self.assertEqual(loaded["features"].shape, (3, 30, 40))
            self.assertEqual(loaded["masks"].shape, (3, 1, 40))
            np.testing.assert_array_equal(loaded["features"][0], raw[0:40].T)
            np.testing.assert_array_equal(loaded["features"][2], raw[8:48].T)
            self.assertFalse(bool(loaded["masks"][0, 0, 2]))
            np.testing.assert_allclose(loaded["window_end_time"], ts[[39, 43, 47]])
            self.assertEqual(list(loaded["recording_id"]), ["r1", "r1", "r1"])
            # An old synthetic fixture wrongly supplied 31 raw channels.
            # It must fail rather than train a channel-count-mismatched model.
            np.savez(rec_dir / "r1.npz", timestamp=ts, features=np.zeros((50, 31), dtype=np.float32), observed_mask=observed)
            with self.assertRaisesRegex(ValueError, "frame-level raw features"):
                tcn.load_all_candidates(manifest, expected_candidates=3)
            with self.assertRaises(ValueError):
                tcn.load_all_candidates(manifest, expected_candidates=71300)

    def test_prediction_verifier_rejects_truncation_reordering_nan_out_of_range_and_time_drift(self) -> None:
        expected = pd.DataFrame({"recording_id": ["r", "r", "r"], "window_end_time": [0.65, 0.85, 1.05]})
        frame = expected.assign(score=[0.1, 0.5, 0.9])
        tcn.validate_prediction_frame(frame, expected)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "pred.csv"
            frame.to_csv(path, index=False)
            saved = tcn.read_verified_predictions(path, expected)
            np.testing.assert_array_equal(saved["window_end_time"], expected["window_end_time"])
        for mutated in (
            frame.iloc[:-1],
            frame.loc[[1, 0, 2]].reset_index(drop=True),
            frame.assign(window_end_time=[0.65, 0.85, 1.25]),
            frame.assign(score=[0.1, np.nan, 0.9]),
            frame.assign(score=[0.1, 0.5, 1.1]),
            frame.rename(columns={"score": "probability"}),
        ):
            with self.assertRaises(ValueError):
                tcn.validate_prediction_frame(mutated, expected)

    def test_calibration_split_uses_first_eligible_recording_of_each_donor_only(self) -> None:
        manifest = pd.DataFrame({"dataset": ["mm-ADL-Home"] * 6, "subject_id": ["A", "A", "B", "B", "C", "C"], "recording_id": ["A1", "A2", "B1", "B2", "C1", "C2"]})
        home_events = pd.DataFrame({"recording_id": ["B1"] * 2 + ["B2"] * 1 + ["C1"] * 3 + ["C2"] * 3 + ["A1"] * 10})
        calibration, validation, tests = tcn.calibration_split("A", ["A", "B", "C"], manifest, home_events, min_events=2)
        self.assertEqual(calibration, ["B1", "C1"])
        self.assertEqual(validation, ["B2", "C2"])
        self.assertEqual(tests, ["A1", "A2"])
        with self.assertRaises(ValueError):
            tcn.calibration_split("A", ["A", "B", "C"], manifest, home_events.iloc[:2], min_events=2)

    def test_validation_summary_reports_feasible_and_infeasible_subjects_without_reselecting(self) -> None:
        grid = pd.DataFrame({
            "calibration_weight": [1.0, 1.0, 10.0, 10.0],
            "threshold": [0.50, 0.75, 0.50, 0.75],
            "smooth_windows": [1, 1, 3, 3],
            "min_alarm_windows": [1, 1, 2, 2],
            "event_recall": [0.90, 0.95, 0.85, 0.98],
            "timely_event_recall": [0.80, 0.85, 0.75, 0.90],
            "false_alarms_per_hour": [1.50, 1.80, 2.00, 4.00],
            "effective_monitoring_hours": [1.50, 1.50, 1.50, 1.50],
            "unrelated_metric": [7, 8, 9, 10],
        })
        # Pretend the existing selector chose the highest-recall feasible row.
        selected = grid.loc[1].copy()
        feasible = tcn.summarize_validation_subject(
            "sub-A", grid, selected, budget=2.0, validation_event_count=71,
        )
        self.assertEqual(feasible["status"], tcn.STATUS_RULE_SELECTED)
        self.assertEqual(feasible["validation_eligible_rule_count"], 3)
        self.assertEqual(feasible["validation_rule_count"], 4)
        self.assertEqual(feasible["selected_threshold"], 0.75)
        self.assertAlmostEqual(feasible["selected_validation_event_recall"], 0.95)
        self.assertAlmostEqual(feasible["lowest_far_rule_event_recall"], 0.90)
        self.assertAlmostEqual(feasible["lowest_far_rule_false_alarms_per_hour"], 1.50)

        over_budget = grid.assign(false_alarms_per_hour=[3.20, 4.10, 5.00, 6.00])
        infeasible = tcn.summarize_validation_subject(
            "sub-B", over_budget, None, budget=2.0, validation_event_count=71,
        )
        self.assertEqual(infeasible["status"], tcn.STATUS_NO_ELIGIBLE_RULE)
        self.assertEqual(infeasible["validation_eligible_rule_count"], 0)
        self.assertIsNone(infeasible["selected_threshold"])
        self.assertAlmostEqual(infeasible["lowest_far_rule_false_alarms_per_hour"], 3.20)
        # The descriptive lowest-FAR row is not promoted to a selected rule.
        self.assertIsNone(infeasible["selected_calibration_weight"])
        with self.assertRaisesRegex(ValueError, "selector returned no rule"):
            tcn.summarize_validation_subject("sub-A", grid, None, budget=2.0, validation_event_count=71)
        with self.assertRaisesRegex(ValueError, "exceeds the validation budget"):
            tcn.summarize_validation_subject("sub-A", grid, grid.loc[3], budget=2.0, validation_event_count=71)
        with self.assertRaisesRegex(ValueError, "no grid row meets the budget"):
            tcn.summarize_validation_subject("sub-B", over_budget, selected, budget=2.0, validation_event_count=71)

    def test_validation_summary_rejects_incomplete_or_inconsistent_grid_fields(self) -> None:
        grid = pd.DataFrame({
            "calibration_weight": [1.0], "threshold": [0.5], "smooth_windows": [1],
            "min_alarm_windows": [1], "event_recall": [0.9], "timely_event_recall": [0.8],
            "false_alarms_per_hour": [1.0], "effective_monitoring_hours": [1.5],
        })
        with self.assertRaisesRegex(ValueError, "incomplete validation grid"):
            tcn.summarize_validation_subject("sub-A", grid.drop(columns=["false_alarms_per_hour"]), None, budget=2.0, validation_event_count=71)
        with self.assertRaisesRegex(ValueError, "non-finite validation grid column"):
            tcn.summarize_validation_subject("sub-A", grid.assign(false_alarms_per_hour=[np.nan]), None, budget=2.0, validation_event_count=71)
        with self.assertRaisesRegex(ValueError, "constant across rules"):
            tcn.summarize_validation_subject("sub-A", pd.concat([grid, grid], ignore_index=True).assign(effective_monitoring_hours=[1.5, 1.6]), None, budget=2.0, validation_event_count=71)
        # A chosen Series copied from another grid must not describe this grid.
        wrong = grid.loc[0].copy()
        wrong["threshold"] = 0.8
        with self.assertRaisesRegex(ValueError, "does not resolve uniquely"):
            tcn.summarize_validation_subject("sub-A", grid, wrong, budget=2.0, validation_event_count=71)

    def test_json_writer_serialises_numpy_scalars_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "record.json"
            tcn.write_json(path, {"rows": np.int64(71300), "seconds": np.float32(1.25)})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["rows"], 71300)
            self.assertFalse(path.with_suffix(".json.tmp").exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
