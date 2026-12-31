"""CPU-only synthetic unit tests.  No RD.mat, no training, no real evaluation."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_annotation_manifest import audit  # noqa: E402
from bathroom_labels import canonical_action, read_action_intervals  # noqa: E402
from bathroom_protocol import (  # noqa: E402
    ACTION_FALL, ACTION_GETUP, ACTION_LYING, ACTION_STANDING,
    AlarmEpisode, FallEvent, attribute_alarm_episodes, attribution_counts,
    build_score_times, decode_alarm_episodes, event_is_timely, extract_window_features,
    frozen_protocol_dict, paired_timing_sensitivity, pool_rd_magnitude,
    post_fall_recovery_intervals, score_exposure_hours, trailing_mean,
)


def ep(record, no, ready, end):
    return AlarmEpisode(record, no, 0, 0, 0, ready, end - 0.2, end, 1)


class TestAxisAndFeatures(unittest.TestCase):
    def test_axis_merging(self):
        for n, count, last in [(0, 0, None), (40, 0, None), (41, 1, 2.0), (45, 2, 2.2), (2892, 713, None)]:
            idx, t = build_score_times(n)
            self.assertEqual(len(idx), count)
            self.assertEqual(len(t), count)
            if last is not None:
                self.assertAlmostEqual(float(t[-1]), last)
        self.assertEqual(build_score_times(41)[0].tolist(), [40])
        self.assertAlmostEqual(build_score_times(2892)[1][-1], 2888 / 20.0)

    def test_pooling_constant_and_shape(self):
        x = np.ones((5, 51, 128), dtype=np.float32)
        z = pool_rd_magnitude(x)
        self.assertEqual(z.shape, (5, 6, 8))
        np.testing.assert_allclose(z, np.log1p(1.0), rtol=0, atol=1e-6)
        mixed = np.arange(9, dtype=np.float32).reshape(1, 3, 3)
        # Manual groups by np.array_split: [0,1,2], [4,5], [6,7,8].
        with self.assertRaises(ValueError):
            pool_rd_magnitude(mixed)

    def test_temporal_window_exact_and_causal(self):
        rng = np.random.default_rng(123)
        p = rng.normal(size=(50, 6, 8)).astype(np.float32)
        X, idx, t = extract_window_features(p)
        self.assertEqual(X.shape, (3, 96))
        self.assertEqual(idx.tolist(), [40, 44, 48])
        np.testing.assert_allclose(t, [2.0, 2.2, 2.4])
        flat = p.reshape(50, 48)
        w = flat[5:45].astype(np.float64)  # zero-based frame 44 is 1-based frame45
        np.testing.assert_allclose(X[1, :48], w.mean(0), rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(X[1, 48:], w.std(0, ddof=0), rtol=1e-6, atol=1e-6)
        p2 = p.copy()
        p2[48] += 999.0  # future frame for score index44
        X2, _, _ = extract_window_features(p2)
        np.testing.assert_allclose(X[:2], X2[:2], rtol=0, atol=0)
        self.assertFalse(np.array_equal(X[2], X2[2]))
        p3 = p.copy()
        p3[44] += 1.0
        X3, _, _ = extract_window_features(p3)
        self.assertFalse(np.array_equal(X[1], X3[1]))
        self.assertTrue(np.array_equal(X[0], X3[0]))


class TestAlarmDecoderAndMetrics(unittest.TestCase):
    def test_trailing_and_isolation(self):
        x = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
        sm = trailing_mean(x, 3)
        self.assertTrue(np.isnan(sm[:2]).all())
        np.testing.assert_allclose(sm[2:], [0.4, 0.6, 0.8])
        ts = build_score_times(41 + 4 * 5)[1]
        scores = np.array([.9, .8, .1, .9, .9, .7])
        eps = decode_alarm_episodes(scores, ts, .5, 1, 2, "synthetic")
        self.assertEqual(len(eps), 2)
        self.assertAlmostEqual(eps[0].ready_time, ts[1])
        self.assertAlmostEqual(eps[0].coverage_end, ts[1] + .2)
        self.assertAlmostEqual(eps[1].ready_time, ts[4])
        self.assertAlmostEqual(eps[1].coverage_end, ts[5] + .2)
        self.assertTrue(all(len(e.record) > 0 for e in eps))
        self.assertEqual(decode_alarm_episodes(scores[:3], ts[:3], .85, 1, 2), [])

    def test_exact_boundaries_and_paired_same_denominator(self):
        evs = [
            FallEvent("r", "P02", 1, 2.2, 2.4),
            FallEvent("r", "P02", 2, 3.0, 3.2),
            FallEvent("r", "P02", 3, 5.0, 5.2),
        ]
        eps = [ep("r", 1, 2.4 + .5, 2.4 + .5 + .2), ep("r", 2, 3.2 + .75, 3.2 + .75 + .2), ep("r", 3, 4.9, 5.0)]
        p = paired_timing_sensitivity(evs, eps, 1.0, .5)
        self.assertEqual((p["N"], p["H_short"], p["H_main"]), (3, 1, 2))
        self.assertAlmostEqual(p["difference_main_minus_short_pp"], 100 / 3)
        self.assertTrue(event_is_timely(evs[0], eps, 1.0))   # exact end+0.5 boundary is included
        self.assertFalse(event_is_timely(evs[2], eps, 1.0))  # first-ready 4.9 < onset5.0
        self.assertAlmostEqual(score_exposure_hours([1, 2, 3]), 6 * .2 / 3600)

    def test_attribution_priority_and_two_recovery_sets(self):
        intervals = [
            {"start_s": 10.0, "end_s": 10.5, "action": ACTION_FALL},
            {"start_s": 10.5, "end_s": 12.5, "action": ACTION_LYING},
            {"start_s": 12.0, "end_s": 12.5, "action": ACTION_GETUP},
            {"start_s": 12.5, "end_s": 14.0, "action": ACTION_STANDING},
        ]
        self.assertEqual(post_fall_recovery_intervals(intervals, True), [(10.5, 12.5)])
        self.assertEqual(post_fall_recovery_intervals(intervals, False), [(12.0, 12.5)])
        ev = [FallEvent("r", "P02", 1, 10.0, 10.5)]
        eps = [
            ep("r", 1, 9.8, 10.1),    # event-associated by coverage, not timely
            ep("r", 2, 11.6, 11.8),   # lying-only recovery, after event+1s
            ep("r", 3, 12.1, 12.4),   # get-up recovery, outside event+1s
            ep("r", 4, 13.0, 13.2),   # wholly annotated, unmatched -> confirmed
            ep("r", 5, 14.5, 14.7),   # unannotated gap -> indeterminate
        ]
        rows, assoc = attribute_alarm_episodes(eps, ev, intervals, 1.0)
        self.assertEqual(assoc, {0})
        self.assertEqual(
            [r["category"] for r in rows],
            ["event_associated", "recovery_associated", "recovery_associated", "confirmed_false_alarm", "annotation_indeterminate"],
        )
        self.assertFalse(rows[1]["overlaps_getup_recovery"])
        self.assertTrue(rows[2]["overlaps_getup_recovery"])
        c = attribution_counts(rows)
        self.assertEqual(c, {"all_episodes": 5, "event_associated": 1, "non_event_all": 4, "confirmed_false_alarm": 1, "recovery_associated_primary": 2, "annotation_indeterminate": 1, "non_event_overlapping_getup_recovery": 1})


class TestLabelParser(unittest.TestCase):
    def test_simple_and_via_exact_fall_vs_getup(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "simple.csv"
            p.write_text("start_s,end_s,action\n1.0,2.0,Fall down\n2.0,3.0,Fall down and get up\n3.0,4.0,Standing posture\n", encoding="utf-8")
            z = read_action_intervals(p)
            self.assertEqual([q["action"] for q in z], [ACTION_FALL, ACTION_GETUP, ACTION_STANDING])
            q = Path(d) / "via.csv"
            with q.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["file", "temporal_coordinates", "temporal_attributes", "type"])
                w.writerow(["x", "{'start': 1.25, 'end': 2.75}", "{'Action': 'Fall down'}", "temporal"])
                w.writerow(["x", "{'start': 2.75, 'end': 4.0}", "{'Action': 'Fall down and get up'}", "temporal"])
            z2 = read_action_intervals(q)
            self.assertEqual(z2[0], {"start_s": 1.25, "end_s": 2.75, "action": ACTION_FALL})
            self.assertEqual(z2[1]["action"], ACTION_GETUP)

    def test_json_via_variant(self):
        with tempfile.TemporaryDirectory() as d:
            q = Path(d) / "via_json.csv"
            q.write_text('file,temporal_coordinates,temporal_attributes\nx,"{""start"": 0.05, ""end"": 0.4}","{""Action"": ""Fall down""}"\n', encoding="utf-8")
            z = read_action_intervals(q)
            self.assertEqual(len(z), 1)
            self.assertEqual(z[0]["action"], ACTION_FALL)
            self.assertAlmostEqual(z[0]["start_s"], .05)

    def test_official_metadata_schema_header_legacy_and_no_header(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "official.csv"
            meta1 = json.dumps({"Activity": ACTION_FALL})
            meta2 = json.dumps({"TEMPORAL-SEGMENTS": ACTION_GETUP})
            meta3 = json.dumps({"Activity": "No perosn"})
            p.write_text(
                "metadata_id,file_list,temporal_segment_start,temporal_segment_end,metadata\n"
                f'1,file,"1.0","2.0","{meta1.replace(chr(34), chr(34)*2)}"\n'
                f'2,file,"2.0","3.0","{meta2.replace(chr(34), chr(34)*2)}"\n'
                f'3,file,"3.0","4.0","{meta3.replace(chr(34), chr(34)*2)}"\n',
                encoding="utf-8",
            )
            z = read_action_intervals(p)
            self.assertEqual([x["action"] for x in z], [ACTION_FALL, ACTION_GETUP, "No person"])
            self.assertEqual(canonical_action("bend posture"), "Bend posture")
            q = Path(d) / "official_no_header.csv"
            with q.open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(["# exported by VIA"])
                w.writerow(["7", "file", "0.10", "0.35", meta1])
            self.assertEqual([x["action"] for x in read_action_intervals(q)], [ACTION_FALL])

    def test_headerless_via_six_column_action_mapping(self):
        # Regression fixture for the real public-release layout that first
        # reached the model-free logic check: VIA comments followed by rows
        # without a header.  The action lives in the final one-key metadata
        # mapping, while temporal_attributes is an empty list.
        with tempfile.TemporaryDirectory() as d:
            q = Path(d) / "headerless_via.csv"
            with q.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["# Exported using VGG Image Annotator"])
                w.writerow(["# Notes:"])
                w.writerow(["# - temporal coordinate [1.3", "2.7] means a segment"])
                w.writerow(["1_a", '["video.mp4"]', "0", "[0,1.0]", "[]", '{"1":"Standing posture"}'])
                w.writerow(["1_b", '["video.mp4"]', "0", "[1.0,2.5]", "[]", '{"1":"Fall down"}'])
                w.writerow(["1_c", '["video.mp4"]', "0", "[2.5,3.0]", "[]", '{"1":"Fall down and get up"}'])
                w.writerow(["1_d", '["video.mp4"]', "0", "[3.0,4.0]", "[]", '{"1":"Lying posture"}'])
            z = read_action_intervals(q)
            self.assertEqual([r["action"] for r in z],
                             ["Standing posture", ACTION_FALL, ACTION_GETUP, ACTION_LYING])
            self.assertEqual([r["start_s"] for r in z], [0.0, 1.0, 2.5, 3.0])
            self.assertEqual([r["end_s"] for r in z], [1.0, 2.5, 3.0, 4.0])


class TestManifestAuditReadOnly(unittest.TestCase):
    def test_dated_manifest_assertions(self):
        inp = ROOT / "protocol" / "inputs"
        rec = pd.read_csv(inp / "01_记录清单.csv", encoding="utf-8-sig")
        falls = pd.read_csv(inp / "02_跌倒时限清单.csv", encoding="utf-8-sig")
        r, ff, summary, bad, facts = audit(rec, falls)
        self.assertEqual(len(rec), 90)
        self.assertEqual(len(falls), 750)
        self.assertEqual(facts["n_roles"]["train"], 24)
        self.assertEqual(facts["n_roles"]["validation"], 15)
        self.assertEqual(facts["p02_all_annotated_N"], 301)
        self.assertEqual(facts["p02_startup_events"], 10)
        self.assertEqual(facts["p02_deadline_after_record_events"], 0)
        self.assertEqual(facts["p02_fully_monitorable_sensitivity_N"], 291)  # 301 minus 10 startup onsets
        self.assertEqual(facts["qc_excluded_record"]["falls_entire_record_excluded"], 35)
        self.assertEqual(facts["qc_excluded_record"]["of_which_start_beyond_radar"], 26)
        tr = summary.set_index("role")
        self.assertEqual(int(tr.at["train", "falls_included"]), 334)
        self.assertAlmostEqual(float(tr.at["test_p02", "exposure_hours_decision_time"]), 1.173166666667, places=10)

    def test_protocol_json_has_no_numpy_objects(self):
        s = json.dumps(frozen_protocol_dict(), ensure_ascii=False)
        self.assertIn("mean", s)
        self.assertNotIn("NaN", s)

    def test_runner_json_accepts_numpy_scalars_and_empty_alarm_columns(self):
        from run_hgb_replication import _json_dump, _score_one_record
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "x.json"
            _json_dump(p, {"an_int": np.int64(3), "a_bool": np.bool_(True), "a_float": np.float64(1.5)})
            self.assertEqual(json.loads(p.read_text(encoding="utf-8")), {"an_int": 3, "a_bool": True, "a_float": 1.5})
            frame = _score_one_record("TOP_SPRAY/a", "P02", "test_p02", np.array([.1]), np.array([2.0]))
            self.assertEqual(frame["participant"].tolist(), ["P02"])

    def test_runner_role_filter_uses_audited_record_schema(self):
        # Regression test: the record table has role=="excluded_qc" for the
        # quarantined record; only the fall-event table has the boolean
        # excluded_whole_record_qc column.  The real-data run failed at this
        # join before any model fit, so exercise the actual audit schema here.
        from run_hgb_replication import _events_for_role, _training_target
        inp = ROOT / "protocol" / "inputs"
        rec_in = pd.read_csv(inp / "01_记录清单.csv", encoding="utf-8-sig")
        falls_in = pd.read_csv(inp / "02_跌倒时限清单.csv", encoding="utf-8-sig")
        rec, ff, _summary, _bad, _facts = audit(rec_in, falls_in)
        self.assertNotIn("excluded_whole_record_qc", rec.columns)
        self.assertIn("excluded_whole_record_qc", ff.columns)
        by_role = {
            role: _events_for_role(ff, rec, role)
            for role in ("train", "validation", "test_p02")
        }
        self.assertEqual(len(by_role["train"]), 24)
        self.assertEqual(sum(len(v) for v in by_role["train"].values()), 334)
        self.assertEqual(len(by_role["validation"]), 15)
        self.assertEqual(sum(len(v) for v in by_role["validation"].values()), 80)
        self.assertEqual(len(by_role["test_p02"]), 33)
        self.assertEqual(sum(len(v) for v in by_role["test_p02"].values()), 301)
        self.assertNotIn("TOP_SPRAY/0shower_fall_front_p01_run01", by_role["train"])
        # Check target construction on a tiny synthetic time axis for both classes.
        ev = FallEvent("r", "P01", 1, 2.0, 2.4)
        y = _training_target(np.array([1.8, 2.0, 2.2, 2.4, 2.6]), [ev])
        self.assertEqual(y.tolist(), [0, 1, 1, 0, 0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
