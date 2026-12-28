import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from veritaslab.pair_audit import SCHEMA, aggregate, compare_pair, within_caliper


def fixture():
    # Entirely synthetic opaque digests and intervals.
    a = {
        "clip_sha256": "a" * 64, "source_key": "c" * 64,
        "source_span_us": [0, 10000000], "clip_duration_us": 10000000,
        "draft_word_count": 40, "language": "en", "target_span_us": [1000000, 5000000],
        "original_word_count": 40, "source_interval_reviewed": True,
        "target_interval_reviewed": True, "original_text_reviewed": True,
        "comparability_key": "d" * 64, "comparability_reviewed": True,
    }
    b = {
        **a, "clip_sha256": "b" * 64, "source_span_us": [10000000, 22500000],
        "clip_duration_us": 12500000, "draft_word_count": 50,
        "target_span_us": [11000000, 16000000], "original_word_count": 50,
    }
    return a, b


class PairAuditTest(unittest.TestCase):
    def assert_symmetric(self, a, b):
        result = compare_pair(a, b)
        self.assertEqual(result, compare_pair(b, a))
        return result

    def test_exact_ratio_boundary_and_one_unit_over(self):
        for low in (4, 4000000, 4 * (2**60)):
            high = 5 * low // 4
            self.assertTrue(within_caliper(low, high))
            self.assertTrue(within_caliper(high, low))
            self.assertFalse(within_caliper(low, high + 1))
            self.assertFalse(within_caliper(high + 1, low))
        self.assertIsNone(within_caliper(None, 1))
        for bad in (0, -1, True, 4.0, "4"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                within_caliper(bad, 5)

    def test_exact_boundary_and_touching_interval(self):
        a, b = fixture()
        r = self.assert_symmetric(a, b)
        self.assertEqual(r["preliminary_screen"], "both")
        self.assertTrue(r["reviewed_comparability"])
        self.assertEqual(r["blockers"], [])
        b["target_span_us"][1] += 1
        self.assertIn("verified_duration_caliper", self.assert_symmetric(a, b)["blockers"])
        b["target_span_us"][1] -= 1
        b["original_word_count"] += 1
        self.assertIn("verified_words_caliper", self.assert_symmetric(a, b)["blockers"])

    def test_unknown_fields_fail_closed(self):
        a, b = fixture()
        for field in ("clip_sha256", "source_key", "source_span_us", "target_span_us",
                      "language", "original_word_count", "comparability_key",
                      "source_interval_reviewed", "target_interval_reviewed",
                      "original_text_reviewed", "comparability_reviewed"):
            for deleted in (True, False):
                with self.subTest(field=field, deleted=deleted):
                    candidate = copy.deepcopy(b)
                    if deleted:
                        del candidate[field]
                    else:
                        candidate[field] = None
                    r = self.assert_symmetric(a, candidate)
                    self.assertFalse(r["reviewed_comparability"])
        b["language"] = "unknown"
        self.assertIn("language_unknown", self.assert_symmetric(a, b)["blockers"])
        b["clip_duration_us"] = None
        self.assertEqual(self.assert_symmetric(a, b)["preliminary_screen"], "unknown")

    def test_same_context_and_language_required(self):
        a, b = fixture()
        b["comparability_key"] = "e" * 64
        b["language"] = "es"
        r = self.assert_symmetric(a, b)
        self.assertIn("different_comparability_key", r["blockers"])
        self.assertIn("different_language", r["blockers"])

    def test_different_source_cannot_match_same_numeric_timestamps(self):
        a, b = fixture()
        b["source_key"] = "e" * 64
        b["source_span_us"] = [0, 12500000]
        b["target_span_us"] = [1000000, 6000000]
        r = self.assert_symmetric(a, b)
        self.assertIn("different_source", r["blockers"])
        self.assertNotIn("overlapping_source_intervals", r["blockers"])

    def test_overlap_duplicate_and_target_containment(self):
        a, b = fixture()
        b["source_span_us"][0] -= 1
        r = self.assert_symmetric(a, b)
        self.assertIn("overlapping_source_intervals", r["blockers"])
        b["source_span_us"][0] += 1
        b["clip_sha256"] = a["clip_sha256"]
        self.assertIn("duplicate_clip", self.assert_symmetric(a, b)["blockers"])
        b["clip_sha256"] = "b" * 64
        b["target_span_us"][0] = 9999999
        self.assertIn("target_outside_source_interval", self.assert_symmetric(a, b)["blockers"])

    def test_draft_does_not_substitute_for_reviewed_original(self):
        a, b = fixture()
        b["original_text_reviewed"] = False  # even supplied count must not be used
        b["target_interval_reviewed"] = False
        r = self.assert_symmetric(a, b)
        self.assertEqual(r["preliminary_screen"], "both")
        self.assertIsNone(r["verified_words"])
        self.assertIsNone(r["verified_duration"])
        self.assertFalse(r["reviewed_comparability"])
        a, b = fixture()
        b["draft_word_count"] = 100
        b["clip_duration_us"] = 40000000
        r = self.assert_symmetric(a, b)
        self.assertEqual(r["preliminary_screen"], "neither")
        self.assertTrue(r["reviewed_comparability"])
        self.assertTrue(r["verified_words"])
        self.assertTrue(r["verified_duration"])

    def test_aggregate_privacy_and_duplicate_pair(self):
        a, b = fixture()
        c = dict(b, clip_sha256="e"*64, source_span_us=[22500000,35000000],
                 target_span_us=[23500000,28500000])
        report = aggregate({"schema": SCHEMA, "pairs": [[a,b], [a,c]]})
        self.assertEqual(report["candidate_pairs"], 2)
        self.assertEqual(report["reviewed_comparability_pairs"], 2)
        self.assertEqual(report["clips_in_multiple_candidate_pairs"], 1)
        self.assertFalse(report["admission_evaluated"])
        self.assertFalse(report["independence_evaluated"])
        self.assertFalse(report["scored"])
        rendered = json.dumps(report)
        for digest in ("a"*64, "b"*64, "c"*64, "d"*64, "e"*64):
            self.assertNotIn(digest, rendered)
        with self.assertRaisesRegex(ValueError, "repeated unordered pair"):
            aggregate({"schema": SCHEMA, "pairs": [[a,b],[b,a]]})
        unknown = aggregate({"schema": SCHEMA, "pairs": [[{},{}]]})
        self.assertEqual(unknown["preliminary_screen_counts"]["unknown"],1)
        self.assertEqual(unknown["reviewed_comparability_pairs"],0)

    def test_bad_input_and_label_leak_rejected(self):
        a, b = fixture()
        for field, value in (
            ("draft_word_count", True), ("original_word_count", 1.5),
            ("clip_duration_us", 0), ("source_span_us", [1,1]),
            ("target_span_us", [2,1]), ("source_span_us", [False,1]),
            ("source_key","private-url"), ("source_interval_reviewed", 1),
            ("label","secret"), ("text","secret"),
        ):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    compare_pair(a, dict(b, **{field:value}))

    def test_cli_no_real_rows_and_sanitized_errors(self):
        a, b = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "private-case.json"
            path.write_text(json.dumps({"schema":SCHEMA,"pairs":[[a,b]]}))
            run = subprocess.run([sys.executable,"-m","veritaslab.pair_audit",str(path)],
                                 check=True,capture_output=True,text=True)
            self.assertEqual(json.loads(run.stdout)["reviewed_comparability_pairs"], 1)
            for raw in ('{"schema": "wrong", "pairs": []}',
                        '{"schema": "' + SCHEMA + '", "schema": "' + SCHEMA + '", "pairs": []}',
                        json.dumps({"schema":SCHEMA,"pairs":[[a,dict(b,label="SECRET")]]})):
                path.write_text(raw)
                run = subprocess.run([sys.executable,"-m","veritaslab.pair_audit",str(path)],
                                     capture_output=True,text=True)
                self.assertNotEqual(run.returncode,0)
                self.assertEqual(run.stdout,"")
                self.assertEqual(run.stderr.strip(),"invalid private pair audit input")
                self.assertNotIn("SECRET",run.stderr)


if __name__ == "__main__":
    unittest.main()
