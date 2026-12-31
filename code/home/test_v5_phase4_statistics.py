"""Synthetic tests for statistical helpers; never reads real forecasts."""

from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

import v5_statistics_inference as stats


class InferenceTests(unittest.TestCase):
    def test_exact_mcnemar_known_values(self) -> None:
        self.assertEqual(stats.exact_mcnemar_two_sided(0, 0), 1.0)
        self.assertAlmostEqual(stats.exact_mcnemar_two_sided(0, 5), 0.0625)
        # With one discordant pair in each direction the exact two-sided
        # binomial p for 1 of 2 successes under p=0.5 is one, not 0.21875.
        self.assertEqual(stats.exact_mcnemar_two_sided(1, 1), 1.0)
        self.assertAlmostEqual(
            stats.exact_mcnemar_two_sided(2, 3),
            stats.exact_mcnemar_two_sided(3, 2),
        )

    def test_pairing_filters_only_jointly_evaluable_and_keeps_order_independent_keys(self) -> None:
        left = pd.DataFrame(
            {
                "event_key": ["b", "a", "c"],
                "test_subject": ["S2", "S1", "S1"],
                "detected": [True, False, True],
                "evaluable": [True, True, False],
            }
        )
        right = pd.DataFrame(
            {
                "event_key": ["a", "c", "b"],
                "test_subject": ["S1", "S1", "S2"],
                "detected": [True, False, False],
                "evaluable": [True, False, True],
            }
        )
        pairs = stats.paired_event_flags(left, right, left_label="L", right_label="R")
        self.assertEqual(pairs["event_key"].tolist(), ["a", "b"])
        summary = stats.paired_event_summary(pairs, left_label="L", right_label="R")
        self.assertEqual(summary["paired_events"], 2)
        self.assertEqual(summary["left_only_detected"], 1)
        self.assertEqual(summary["right_only_detected"], 1)
        self.assertEqual(summary["neither_detected"], 0)
        self.assertEqual(summary["both_detected"], 0)
        self.assertAlmostEqual(summary["difference_recall_pp"], 0.0)
        self.assertAlmostEqual(summary["mcnemar_exact_two_sided_p"], 1.0)
        self.assertFalse(summary["mcnemar_cluster_adjusted"])

    def test_pairing_rejects_missing_events_duplicates_or_changed_cluster(self) -> None:
        base = {"event_key": ["a", "b"], "test_subject": ["S1", "S2"], "detected": [True, False]}
        left = pd.DataFrame(base)
        missing = pd.DataFrame({**base, "event_key": ["a", "c"]})
        with self.assertRaisesRegex(ValueError, "keys differ"):
            stats.paired_event_flags(left, missing, left_label="L", right_label="R")
        duplicate = pd.concat([left, left.iloc[[0]]], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate event_key"):
            stats.paired_event_flags(duplicate, left, left_label="L", right_label="R")
        moved = left.copy()
        moved.loc[0, "test_subject"] = "S9"
        with self.assertRaisesRegex(ValueError, "cluster differs"):
            stats.paired_event_flags(left, moved, left_label="L", right_label="R")

    def test_strict_boolean_parser(self) -> None:
        self.assertEqual(
            stats.boolean_series(pd.Series(["TRUE", "0", "1", "false"]), label="x").tolist(),
            [True, False, True, False],
        )
        with self.assertRaises(ValueError):
            stats.boolean_series(pd.Series([True, None]), label="x")
        with self.assertRaises(ValueError):
            stats.boolean_series(pd.Series(["yes"]), label="x")

    def test_exact_subject_cluster_bootstrap_retains_within_person_pairs(self) -> None:
        pairs = pd.DataFrame(
            {
                "event_key": ["a1", "a2", "b1"],
                "cluster": ["A", "A", "B"],
                "left_detected": [True, True, False],
                "right_detected": [True, False, True],
            }
        )
        intervals, draws = stats.bootstrap_paired_event_recall(
            pairs, left_label="L", right_label="R", replicates=999
        )
        # Two clusters give 2**2 ordered resamples: AA, AB, BA, BB.
        self.assertEqual(len(draws), 4)
        self.assertTrue(intervals["exact_ordered_resamples"].all())
        self.assertEqual(set(draws["difference"].round(8)), {-100.0, 0.0, 50.0})
        difference = intervals.loc[intervals["estimand"].str.startswith("paired_difference")].iloc[0]
        self.assertEqual(difference["observed"], 0.0)
        self.assertEqual(difference["unit"], "percentage_points")
        self.assertAlmostEqual(difference["ci_low"], -92.5)
        self.assertAlmostEqual(difference["ci_high"], 46.25)

    def test_bootstrap_far_uses_summed_counts_and_exposure(self) -> None:
        folds_l = pd.DataFrame(
            {
                "test_subject": ["A", "A", "B"],
                "false_alarm_episodes": [0, 1, 2],
                "effective_monitoring_hours": [0.4, 0.6, 1.0],
            }
        )
        folds_r = folds_l.assign(false_alarm_episodes=[0, 0, 4])
        intervals, draws = stats.bootstrap_false_alarm_rate(
            folds_l, folds_r, left_label="L", right_label="R", replicates=100
        )
        difference = intervals.loc[intervals["estimand"].str.startswith("paired_difference")].iloc[0]
        self.assertAlmostEqual(difference["observed"], 1.5 - 2.0)
        self.assertEqual(difference["clusters"], 2)
        self.assertEqual(len(draws), 4)
        right = intervals.loc[intervals["estimand"].eq("right_absolute")].iloc[0]
        self.assertAlmostEqual(right["observed"], 2.0)
        self.assertEqual(right["unit"], "episodes_per_hour")

    def test_garwood_poisson_intervals_match_closed_forms(self) -> None:
        lower0, upper0 = stats.poisson_exact_interval(0, 1.0)
        self.assertEqual(lower0, 0.0)
        self.assertAlmostEqual(upper0, -math.log(0.025), places=8)
        lower1, upper1 = stats.poisson_exact_interval(1, 1.0)
        self.assertAlmostEqual(lower1, 0.02531780798, places=8)
        self.assertAlmostEqual(upper1, 5.571643412, places=6)
        lower2, upper2 = stats.poisson_exact_interval(2, 2.0)
        # Independent closed-form Poisson probabilities for counts 0, 1, 2
        # give 0.2422092785439643 / 7.224687667723957 at exposure 2.
        self.assertAlmostEqual(lower2, 0.12110463927198215, places=10)
        self.assertAlmostEqual(upper2, 3.6123438338619785, places=9)

    def test_false_alarm_interval_reports_both_uncertainty_sources(self) -> None:
        folds_l = pd.DataFrame(
            {"test_subject": ["A", "B"], "false_alarm_episodes": [1, 3], "effective_monitoring_hours": [1.0, 2.0]}
        )
        folds_r = folds_l.assign(false_alarm_episodes=[0, 1])
        intervals, _ = stats.bootstrap_false_alarm_rate(
            folds_l, folds_r, left_label="L", right_label="R", replicates=100
        )
        lrow = stats.false_alarm_interval_row(folds_l, model="L", cluster_bootstrap_rows=intervals)
        rrow = stats.false_alarm_interval_row(folds_r, model="R", cluster_bootstrap_rows=intervals)
        self.assertEqual(lrow["false_alarm_episodes"], 4)
        self.assertAlmostEqual(lrow["false_alarms_per_hour"], 4.0 / 3.0)
        self.assertLess(lrow["poisson_exact_ci_low_per_hour"], 4.0 / 3.0)
        self.assertGreater(lrow["poisson_exact_ci_high_per_hour"], 4.0 / 3.0)
        self.assertTrue(np.isfinite(lrow["cluster_bootstrap_ci_low_per_hour"]))
        self.assertTrue(np.isfinite(rrow["cluster_bootstrap_ci_high_per_hour"]))
        self.assertIn("left_absolute", lrow["cluster_bootstrap_estimand"])
        self.assertIn("right_absolute", rrow["cluster_bootstrap_estimand"])

    def test_delay_summary_uses_detected_events_only_and_keeps_models_separate(self) -> None:
        events = pd.DataFrame(
            {
                "model": ["hgb", "hgb", "hgb", "tcn", "tcn"],
                "detected": [True, True, False, True, False],
                "candidate_delay_s": [0.2, 0.4, np.nan, 0.1, np.nan],
                "decision_delay_s": [0.6, 1.0, np.nan, 0.8, np.nan],
            }
        )
        summary = stats.summarize_detected_delays(events).set_index("model")
        self.assertAlmostEqual(summary.loc["hgb", "median_candidate_delay_s"], 0.3)
        self.assertAlmostEqual(summary.loc["hgb", "median_decision_delay_s"], 0.8)
        self.assertEqual(summary.loc["hgb", "detected_events"], 2)
        self.assertAlmostEqual(summary.loc["tcn", "median_decision_delay_s"], 0.8)
        self.assertEqual(summary.loc["tcn", "detected_events"], 1)

    def test_delays_raise_when_a_detected_event_has_no_finite_decision_delay(self) -> None:
        events = pd.DataFrame(
            {"model": ["hgb"], "detected": [True], "candidate_delay_s": [0.2], "decision_delay_s": [np.nan]}
        )
        with self.assertRaisesRegex(ValueError, "lacks finite decision_delay_s"):
            stats.summarize_detected_delays(events)


if __name__ == "__main__":
    unittest.main(verbosity=2)
