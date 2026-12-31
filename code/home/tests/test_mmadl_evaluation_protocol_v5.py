from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mmadl_evaluation_protocol_v5 as p


def times(n: int, start: float = 0.0) -> np.ndarray:
    return start + np.arange(n, dtype=float) * 0.2


class ContinuityTests(unittest.TestCase):
    def test_candidate_and_decision_are_distinct(self) -> None:
        ts = times(6)
        scores = np.array([0.1, 0.6, 0.7, 0.8, 0.2, 0.9])
        episodes, audit = p.detect_alarm_episodes(
            ts, scores, threshold=0.5, smooth_windows=1, min_alarm_windows=3
        )
        self.assertEqual(len(episodes), 1)
        episode = episodes[0]
        self.assertEqual(episode["start_index"], 1)
        self.assertEqual(episode["decision_index"], 3)
        self.assertEqual(episode["end_index"], 3)
        self.assertAlmostEqual(episode["start_time"], 0.2)
        self.assertAlmostEqual(episode["decision_time"], 0.6)
        self.assertAlmostEqual(episode["end_time"], 0.6)
        self.assertGreater(episode["decision_time"], episode["start_time"])
        self.assertEqual(audit["eligible_windows"], 6)
        self.assertEqual(audit["segments"], 1)
        self.assertAlmostEqual(audit["effective_monitoring_seconds"], 1.2)

    def test_short_run_is_not_an_alarm_episode(self) -> None:
        ts = times(5)
        scores = np.array([0.9, 0.9, 0.0, 0.9, 0.0])
        episodes, _ = p.detect_alarm_episodes(
            ts, scores, threshold=0.5, smooth_windows=1, min_alarm_windows=3
        )
        self.assertEqual(episodes, [])

    def test_time_gap_resets_smoothing_and_count(self) -> None:
        # A normal 0.2 s cadence would put the last four rows at 0.6..1.2.
        ts = np.array([0.0, 0.2, 0.4, 1.0, 1.2, 1.4, 1.6])
        scores = np.ones(len(ts))
        episodes, audit = p.detect_alarm_episodes(
            ts, scores, threshold=0.5, smooth_windows=3, min_alarm_windows=2
        )
        self.assertEqual(len(episodes), 1)
        ep = episodes[0]
        self.assertEqual(ep["segment_id"], 2)
        # A complete 3-window smoother is available again only at 1.4 s.
        self.assertAlmostEqual(ep["start_time"], 1.4)
        self.assertAlmostEqual(ep["decision_time"], 1.6)
        self.assertEqual(audit["nonnormal_steps"], 1)
        self.assertEqual(audit["eligible_nonnormal_steps"], 1)
        self.assertEqual(audit["segments"], 2)

    def test_invalid_annotation_breaks_but_does_not_add_exposure(self) -> None:
        ts = times(7)
        annotation = np.ones(7, dtype=bool)
        annotation[3] = False
        scores = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        episodes, audit = p.detect_alarm_episodes(
            ts,
            scores,
            threshold=0.5,
            smooth_windows=2,
            min_alarm_windows=2,
            annotation_valid=annotation,
            radar_available=np.ones(7, dtype=bool),
        )
        self.assertEqual(len(episodes), 1)
        ep = episodes[0]
        self.assertEqual(ep["segment_id"], 2)
        self.assertAlmostEqual(ep["start_time"], 1.0)
        self.assertAlmostEqual(ep["decision_time"], 1.2)
        self.assertEqual(audit["annotation_invalid_windows"], 1)
        self.assertEqual(audit["radar_unavailable_windows"], 0)
        self.assertEqual(audit["eligible_windows"], 6)
        self.assertAlmostEqual(audit["effective_monitoring_seconds"], 1.2)

    def test_radar_unavailable_breaks_without_being_called_invalid_annotation(self) -> None:
        ts = times(7)
        radar = np.ones(7, dtype=bool)
        radar[3] = False
        scores = np.array([1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
        episodes, audit = p.detect_alarm_episodes(
            ts,
            scores,
            threshold=0.5,
            smooth_windows=2,
            min_alarm_windows=2,
            annotation_valid=np.ones(7, dtype=bool),
            radar_available=radar,
        )
        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0]["segment_id"], 2)
        self.assertAlmostEqual(episodes[0]["start_time"], 1.0)
        self.assertAlmostEqual(episodes[0]["decision_time"], 1.2)
        self.assertEqual(audit["radar_unavailable_windows"], 1)
        self.assertEqual(audit["annotation_invalid_windows"], 0)
        self.assertEqual(audit["radar_unavailable_with_valid_annotation_windows"], 1)
        self.assertEqual(audit["eligible_windows"], 6)

    def test_nonfinite_score_resets_and_is_not_exposure(self) -> None:
        ts = times(6)
        # The run before the NaN is too short; the first post-reset episode
        # starts at the reset boundary rather than continuing that old run.
        scores = np.array([0.0, 1.0, np.nan, 1.0, 1.0, 1.0])
        episodes, audit = p.detect_alarm_episodes(
            ts, scores, threshold=0.5, smooth_windows=1, min_alarm_windows=2
        )
        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0]["start_index"], 3)
        self.assertEqual(episodes[0]["decision_index"], 4)
        self.assertEqual(audit["nonfinite_score_windows"], 1)
        self.assertEqual(audit["eligible_windows"], 5)

    def test_merge_inside_segment_keeps_first_decision(self) -> None:
        ts = times(4)
        scores = np.array([1.0, 0.0, 1.0, 0.0])
        episodes, _ = p.detect_alarm_episodes(
            ts,
            scores,
            threshold=0.5,
            smooth_windows=1,
            min_alarm_windows=1,
            merge_gap_seconds=1.0,
        )
        self.assertEqual(len(episodes), 1)
        ep = episodes[0]
        self.assertEqual(ep["merged_components"], 2)
        self.assertAlmostEqual(ep["start_time"], 0.0)
        self.assertAlmostEqual(ep["decision_time"], 0.0)
        self.assertAlmostEqual(ep["end_time"], 0.4)

    def test_no_merge_across_reset_even_if_clock_times_are_close(self) -> None:
        ts = times(5)
        scores = np.array([1.0, 0.0, 1.0, 0.0, 1.0])
        annotation = np.ones(5, dtype=bool)
        annotation[3] = False
        episodes, _ = p.detect_alarm_episodes(
            ts,
            scores,
            threshold=0.5,
            smooth_windows=1,
            min_alarm_windows=1,
            merge_gap_seconds=1.0,
            annotation_valid=annotation,
        )
        self.assertEqual(len(episodes), 2)
        self.assertEqual([ep["segment_id"] for ep in episodes], [1, 2])
        # Clock gap is only 0.4 s, yet the invalid row prevents merging.
        self.assertAlmostEqual(episodes[1]["start_time"] - episodes[0]["end_time"], 0.4)


class EventMetricTests(unittest.TestCase):
    def test_grace_period_timely_existence_and_late_confirmation(self) -> None:
        episodes = [
            # Candidate before onset, output-ready inside the timely window.
            {"episode_id": 0, "start_time": 9.6, "decision_time": 10.2, "end_time": 10.8},
            # Already alarming at onset: overlap counts, but no new decision.
            {"episode_id": 1, "start_time": 28.0, "decision_time": 29.0, "end_time": 31.0},
            # Candidate overlaps grace period, confirmation is too late.
            {"episode_id": 2, "start_time": 61.8, "decision_time": 62.2, "end_time": 62.4},
            # Decision exactly on the grace boundary is timely.
            {"episode_id": 3, "start_time": 81.8, "decision_time": 82.0, "end_time": 82.2},
            # Starts after grace end: false alarm for this event.
            {"episode_id": 4, "start_time": 102.0, "decision_time": 102.6, "end_time": 102.6},
        ]
        events = [
            {"event_key": "e0", "event_id": 0, "start_time": 10.0, "end_time": 11.0},
            {"event_key": "e1", "event_id": 1, "start_time": 30.0, "end_time": 31.0},
            {"event_key": "e2", "event_id": 2, "start_time": 60.0, "end_time": 61.0},
            {"event_key": "e3", "event_id": 3, "start_time": 80.0, "end_time": 81.0},
        ]
        event_rows, annotated = p.associate_events(episodes, events)
        by_id = {row["event_key"]: row for row in event_rows}
        self.assertTrue(by_id["e0"]["detected"])
        self.assertTrue(by_id["e0"]["timely_detected"])
        self.assertAlmostEqual(by_id["e0"]["candidate_delay_s"], -0.4)
        self.assertAlmostEqual(by_id["e0"]["decision_delay_s"], 0.2)
        self.assertAlmostEqual(by_id["e0"]["timely_decision_delay_s"], 0.2)
        self.assertTrue(by_id["e1"]["detected"])
        self.assertFalse(by_id["e1"]["timely_detected"])
        self.assertAlmostEqual(by_id["e1"]["decision_delay_s"], -1.0)
        self.assertTrue(math.isnan(by_id["e1"]["timely_decision_delay_s"]))
        self.assertTrue(by_id["e2"]["detected"])
        self.assertFalse(by_id["e2"]["timely_detected"])
        self.assertAlmostEqual(by_id["e2"]["candidate_delay_s"], 1.8)
        self.assertAlmostEqual(by_id["e2"]["decision_delay_s"], 2.2)
        self.assertTrue(by_id["e3"]["detected"])
        self.assertTrue(by_id["e3"]["timely_detected"])
        self.assertAlmostEqual(by_id["e3"]["timely_decision_delay_s"], 2.0)
        # The first four episodes each hit one event; the fifth hits none.
        self.assertFalse(annotated[0]["is_false_alarm"])
        self.assertFalse(annotated[1]["is_false_alarm"])
        self.assertTrue(annotated[4]["is_false_alarm"])

    def test_grace_end_is_inclusive_but_late_confirmation_is_not_timely(self) -> None:
        # Event is [1.0, 2.0], so the frozen grace end is 3.0 s.  The first
        # episode's candidate touches that boundary, but its decision is later.
        episodes = [
            {"episode_id": 0, "start_time": 3.0, "decision_time": 3.2, "end_time": 3.2},
            {"episode_id": 1, "start_time": 3.201, "decision_time": 3.201, "end_time": 3.201},
        ]
        events = [{"event_key": "e", "start_time": 1.0, "end_time": 2.0}]
        rows, annotated = p.associate_events(episodes, events)
        self.assertTrue(rows[0]["detected"])
        self.assertFalse(rows[0]["timely_detected"])
        self.assertEqual(rows[0]["matched_episode_ids"], "0")
        self.assertTrue(annotated[1]["is_false_alarm"])

    def test_event_recall_and_timely_recall_use_same_evaluable_denominator(self) -> None:
        episodes = [
            {"episode_id": 0, "start_time": 1.6, "decision_time": 2.0, "end_time": 2.0},
            {"episode_id": 1, "start_time": 20.0, "decision_time": 20.4, "end_time": 20.4},
        ]
        events = [
            {"event_key": "714-like", "start_time": 0.0, "end_time": 1.100744},
            {"event_key": "invalid", "start_time": 19.0, "end_time": 20.0, "evaluable": False},
            {"event_key": "missed", "start_time": 40.0, "end_time": 41.0},
        ]
        event_rows, episode_rows = p.associate_events(episodes, events)
        summary = p.summarize_detection(event_rows, episode_rows, 36.0)
        self.assertEqual(summary["events"], 3)
        self.assertEqual(summary["evaluable_events"], 2)
        self.assertEqual(summary["not_evaluable_events"], 1)
        self.assertEqual(summary["detected_events"], 1)
        self.assertEqual(summary["timely_detected_events"], 1)
        self.assertAlmostEqual(summary["event_recall"], 0.5)
        self.assertAlmostEqual(summary["timely_event_recall"], 0.5)
        # Episode 1 hits a non-evaluable event, so it is not called a false alarm.
        self.assertEqual(summary["false_alarm_episodes"], 0)
        self.assertAlmostEqual(summary["median_decision_delay_s"], 2.0)
        self.assertAlmostEqual(summary["median_timely_decision_delay_s"], 2.0)
        self.assertAlmostEqual(summary["effective_monitoring_hours"], 0.01)
        self.assertEqual(summary["false_alarms_per_hour"], 0.0)

    def test_false_alarm_rate_uses_effective_time_and_zero_is_nan(self) -> None:
        episodes = [
            {"episode_id": 0, "start_time": 1.0, "decision_time": 1.0, "end_time": 1.0}
        ]
        event_rows, episode_rows = p.associate_events(episodes, [])
        summary = p.summarize_detection(event_rows, episode_rows, 36.0)
        self.assertEqual(summary["false_alarm_episodes"], 1)
        self.assertAlmostEqual(summary["effective_monitoring_hours"], 0.01)
        self.assertAlmostEqual(summary["false_alarms_per_hour"], 100.0)
        self.assertTrue(math.isnan(p.summarize_detection([], [], 0.0)["false_alarms_per_hour"]))
        self.assertTrue(math.isnan(p.summarize_detection([], [], 36.0)["event_recall"]))

    def test_explicit_radar_flag_required_for_dataframe_evaluation(self) -> None:
        predictions = pd.DataFrame(
            {"recording_id": ["r"] * 4, "window_end_time": times(4), "score": np.ones(4)}
        )
        with self.assertRaisesRegex(ValueError, "radar_available is required"):
            p.evaluate_predictions_v5(
                predictions,
                {},
                threshold=0.5,
                smooth_windows=1,
                min_alarm_windows=2,
            )

    def test_radar_availability_loader_keeps_sparse_windows(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "dataset").mkdir()
            n = 50
            timestamps = np.arange(n, dtype=float) * 0.05
            observed = np.zeros((n, 2), dtype=bool)
            observed[0, 0] = True  # only the first 40-frame window is available
            np.savez(
                root / "dataset" / "r.npz",
                timestamp=timestamps,
                observed_mask=observed,
                frame_valid=np.ones(n, dtype=bool),
                binary_label=np.zeros(n, dtype=np.int8),
            )
            ends = np.array([timestamps[39], timestamps[43], timestamps[47]])
            available = p.load_window_radar_availability(
                root, "dataset", ["r", "r", "r"], ends
            )
            self.assertEqual(available.tolist(), [True, False, False])


if __name__ == "__main__":
    unittest.main(verbosity=2)
