from __future__ import annotations

import sys
import types
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# These tests exercise saved-score decoding only.  A minimal pure-Python test
# environment may not have sklearn installed; import-only placeholders let the
# benchmark module load without pretending that fitting is available.
try:
    import sklearn  # noqa: F401
except ModuleNotFoundError:
    def _not_available(*args, **kwargs):
        raise RuntimeError("sklearn is not installed in this test environment")

    sklearn = types.ModuleType("sklearn")
    for module_name, names in {
        "ensemble": ["HistGradientBoostingClassifier", "RandomForestClassifier"],
        "linear_model": ["LogisticRegression"],
        "preprocessing": ["StandardScaler"],
        "metrics": [
            "accuracy_score",
            "average_precision_score",
            "confusion_matrix",
            "f1_score",
            "precision_score",
            "recall_score",
            "roc_auc_score",
        ],
    }.items():
        module = types.ModuleType(f"sklearn.{module_name}")
        for name in names:
            setattr(module, name, type(name, (), {"__init__": _not_available}))
        sys.modules[f"sklearn.{module_name}"] = module
    sys.modules["sklearn"] = sklearn

import run_mmadl_hgb_geometry_nested as nested
import run_v3_classifier_benchmark_1s as benchmark


class FrozenScoreWrapperTests(unittest.TestCase):
    def setUp(self) -> None:
        self.times = 0.2 * np.arange(1, 9, dtype=float)
        self.events = pd.DataFrame(
            {
                "recording_id": ["r"],
                "start_time_s": [1.0],
                "end_time_s": [1.2],
                "evaluable": [True],
            }
        )
        self.rule = pd.Series(
            {"threshold": 0.5, "smooth_windows": 1, "min_alarm_windows": 2}
        )

    def test_timely_decision_is_kept_separate_from_first_candidate(self) -> None:
        predictions = pd.DataFrame(
            {
                "recording_id": ["r"] * 8,
                "window_end_time": self.times,
                "score": [0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.1],
            }
        )
        summary, events, false_alarms = benchmark.decode_test_predictions_v5(
            predictions,
            self.events,
            np.ones(8, dtype=bool),
            self.rule,
            "hgb",
            "sub-A",
            0.5,
            10.0,
        )
        self.assertEqual(summary["detected_events"], 1)
        self.assertEqual(summary["timely_detected_events"], 1)
        self.assertEqual(summary["false_alarm_episodes"], 0)
        self.assertAlmostEqual(summary["effective_monitoring_hours"], 1.6 / 3600)
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event["model"], "hgb")
        self.assertEqual(event["test_subject"], "sub-A")
        self.assertEqual(event["donor_budget"], 0.5)
        self.assertEqual(event["calibration_weight"], 10.0)
        self.assertAlmostEqual(event["candidate_delay_s"], 0.0)
        self.assertAlmostEqual(event["decision_delay_s"], 0.2)
        self.assertAlmostEqual(event["timely_decision_delay_s"], 0.2)
        self.assertEqual(false_alarms, [])

    def test_pre_event_episode_may_hit_but_miss_timely_after_merging(self) -> None:
        predictions = pd.DataFrame(
            {
                "recording_id": ["r"] * 8,
                "window_end_time": self.times,
                "score": [0.1, 0.9, 0.9, 0.1, 0.1, 0.1, 0.9, 0.9],
            }
        )
        rule = pd.Series(
            {"threshold": 0.5, "smooth_windows": 1, "min_alarm_windows": 2}
        )
        summary, events, _ = benchmark.decode_test_predictions_v5(
            predictions,
            self.events,
            np.ones(8, dtype=bool),
            rule,
            "hgb",
            "sub-A",
            0.5,
            10.0,
        )
        self.assertEqual(summary["detected_events"], 1)
        self.assertEqual(summary["timely_detected_events"], 0)
        self.assertAlmostEqual(events[0]["decision_delay_s"], -0.4)
        self.assertAlmostEqual(events[0]["candidate_delay_s"], -0.6)

    def test_radar_missing_never_continues_an_alarm(self) -> None:
        predictions = pd.DataFrame(
            {
                "recording_id": ["r"] * 8,
                "window_end_time": self.times,
                "score": [0.1, 0.1, 0.1, 0.1, 0.9, 0.9, 0.9, 0.1],
            }
        )
        radar = np.array([True] * 5 + [False, False] + [True])
        summary, events, false_alarms = benchmark.decode_test_predictions_v5(
            predictions,
            self.events,
            radar,
            self.rule,
            "hgb",
            "sub-A",
            0.5,
            10.0,
        )
        self.assertEqual(summary["false_alarm_episodes"], 0)
        self.assertEqual(summary["effective_monitoring_seconds"], 6 * 0.2)
        self.assertFalse(events[0]["detected"])
        self.assertEqual(false_alarms, [])

    def test_nested_default_uses_shared_one_second_grace(self) -> None:
        self.assertEqual(nested.POST_EVENT_SECONDS, 1.0)
        self.assertEqual(benchmark.POST_EVENT_SECONDS, 1.0)
        # Evaluation is revised, but nested-HGB training labels remain frozen.
        self.assertEqual(nested.MODEL_POST_EVENT_SECONDS, 2.0)

    def test_cluster_recall_uses_evaluable_event_denominator(self) -> None:
        folds = pd.DataFrame(
            {
                "test_subject": ["s1", "s2", "s3", "s4"],
                "events": [100, 100, 100, 100],
                "evaluable_events": [1, 1, 1, 1],
                "detected_events": [1, 0, 0, 0],
                "effective_monitoring_hours": [1.0] * 4,
                "false_alarm_episodes": [0] * 4,
            }
        )
        low, high = benchmark.enumerated_cluster_interval(folds, "event_recall")
        # Four donor clusters, one positive. With recall = successes / 4,
        # the enumerated 2.5th and 97.5th percentiles are 0 and 3/4.
        self.assertAlmostEqual(low, 0.0)
        self.assertAlmostEqual(high, 0.75)


if __name__ == "__main__":
    unittest.main()
