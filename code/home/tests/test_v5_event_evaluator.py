from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluate_mmadl_events as evaluator


class EventEvaluatorV5Tests(unittest.TestCase):
    def test_cli_defaults_to_v5_and_keeps_explicit_legacy_path(self) -> None:
        with mock.patch.object(sys, "argv", ["evaluate_mmadl_events.py"]):
            args = evaluator.parse_args()
        self.assertEqual(args.evaluation_protocol, "v5")
        self.assertIsNone(args.output_root)
        with mock.patch.object(
            sys,
            "argv",
            ["evaluate_mmadl_events.py", "--evaluation-protocol", "legacy"],
        ):
            legacy_args = evaluator.parse_args()
        self.assertEqual(legacy_args.evaluation_protocol, "legacy")
        self.assertTrue(callable(evaluator.extract_alarms_legacy))
        self.assertIs(evaluator.extract_alarms, evaluator.extract_alarms_legacy)

    def test_saved_scores_use_v5_and_recover_radar_without_touching_source(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sequence_root = root / "sequences"
            recording_dir = sequence_root / "toy-dataset"
            recording_dir.mkdir(parents=True)
            event_file = root / "events.csv"
            predictions_file = root / "saved_predictions.csv"
            output_root = root / "v5_output"

            frame_count = 84
            timestamps = 0.05 * np.arange(1, frame_count + 1, dtype=float)
            observed = np.ones((frame_count, 1), dtype=bool)
            np.savez(
                recording_dir / "r.npz",
                timestamp=timestamps,
                observed_mask=observed,
                frame_valid=np.ones(frame_count, dtype=bool),
                binary_label=np.zeros(frame_count, dtype=np.int8),
            )
            npz_before = (recording_dir / "r.npz").read_bytes()

            starts = np.arange(0, frame_count - 40 + 1, 4)
            window_ends = timestamps[starts + 39]
            scores = np.full(len(starts), 0.1, dtype=float)
            scores[1] = 0.9
            predictions = pd.DataFrame(
                {
                    "fold_id": ["fold-A"] * len(starts),
                    "recording_id": ["r"] * len(starts),
                    "window_end_time": window_ends,
                    "score": scores,
                }
            )
            predictions.to_csv(predictions_file, index=False)
            pd.DataFrame(
                {
                    "dataset": ["toy-dataset"],
                    "recording_id": ["r"],
                    "start_time_s": [float(window_ends[1])],
                    "end_time_s": [float(window_ends[1])],
                }
            ).to_csv(event_file, index=False)
            predictions_before = predictions_file.read_bytes()

            args = argparse_namespace()
            with (
                mock.patch.object(evaluator, "SEQUENCE_ROOT", sequence_root),
                mock.patch.object(evaluator, "EVENT_SUMMARY", event_file),
                mock.patch.object(evaluator, "V5_RESULT_ROOT", output_root),
                mock.patch.object(evaluator, "_prediction_inputs",
                                  return_value=(root, predictions_file)),
                mock.patch.object(
                    evaluator.protocol_v5,
                    "evaluate_predictions_v5",
                    wraps=evaluator.protocol_v5.evaluate_predictions_v5,
                ) as spy,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                report = evaluator.run_v5(args)

            self.assertEqual(spy.call_count, 1)
            self.assertEqual(predictions_file.read_bytes(), predictions_before)
            self.assertEqual((recording_dir / "r.npz").read_bytes(), npz_before)
            result_dir = (
                output_root
                / "rf"
                / "toy-dataset__LOSO"
                / "threshold_0.50__smooth_1__persist_1__merge_1s"
            )
            self.assertTrue((result_dir / "event_metrics.json").is_file())
            saved = json.loads(
                (result_dir / "event_metrics.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved["protocol_id"], "v5.timely_event_eval.1")
            self.assertEqual(saved["evaluation_protocol"], "v5")
            self.assertEqual(saved["pooled"]["detected_events"], 1)
            self.assertEqual(saved["pooled"]["timely_detected_events"], 1)
            self.assertEqual(saved["pooled"]["detected_events"], report["pooled"]["detected_events"])
            self.assertEqual(saved["pooled"]["false_alarm_episodes"], 0)
            self.assertAlmostEqual(
                saved["pooled"]["effective_monitoring_seconds"],
                len(starts) * 0.2,
            )
            events = pd.read_csv(result_dir / "event_matches.csv")
            self.assertEqual(events["fold_id"].tolist(), ["fold-A"])
            self.assertAlmostEqual(events.loc[0, "decision_delay_s"], 0.0)
            audit = pd.read_csv(result_dir / "audit_by_fold.csv")
            self.assertEqual(int(audit.loc[0, "input_windows"]), len(starts))
            self.assertEqual(int(audit.loc[0, "radar_unavailable_windows"]), 0)
            metric_bytes = (result_dir / "event_metrics.json").read_bytes()
            with (
                mock.patch.object(evaluator, "SEQUENCE_ROOT", sequence_root),
                mock.patch.object(evaluator, "EVENT_SUMMARY", event_file),
                mock.patch.object(evaluator, "V5_RESULT_ROOT", output_root),
                mock.patch.object(
                    evaluator,
                    "_prediction_inputs",
                    return_value=(root, predictions_file),
                ),
                self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"),
            ):
                evaluator.run_v5(args)
            self.assertEqual(
                (result_dir / "event_metrics.json").read_bytes(), metric_bytes
            )


def argparse_namespace():
    from argparse import Namespace

    return Namespace(
        dataset="toy-dataset",
        protocol="LOSO",
        method="rf",
        threshold=0.5,
        smooth_windows=1,
        min_alarm_windows=1,
        merge_gap=1.0,
        evaluation_protocol="v5",
    )


if __name__ == "__main__":
    unittest.main()
