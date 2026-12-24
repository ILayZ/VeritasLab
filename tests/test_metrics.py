import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from veritaslab import __main__ as lab
from veritaslab.metrics import clustered_intervals, paired_intervals, score


def predictions(**probs):
    return {name: {"p_true": p} for name, p in probs.items()}


class Metrics(unittest.TestCase):
    def test_ties_and_false_class(self):
        key = {"a": 0, "b": 0, "c": 1, "d": 1}
        r = score(key, predictions(a=.1, b=.5, c=.5, d=.9))
        self.assertAlmostEqual(r["brier"], .13)
        self.assertEqual(r["roc_auc"], .875)
        self.assertEqual(r["coverage"], .5)
        self.assertEqual(r["valid_coverage"], 1)
        self.assertEqual(r["precision"], 1)
        self.assertEqual(r["recall"], .5)
        self.assertEqual(r["false_positive_rate"], 0)
        self.assertEqual(r["accuracy_decided"], 1)
        self.assertEqual(r["confusion_decided"], {"tp": 1, "fp": 0, "tn": 1, "fn": 0})

    def test_missing_and_invalid_count_not_dropped(self):
        key = {"a": 0, "b": 0, "c": 1, "d": 1, "e": 0, "f": 1}
        r = score(key, predictions(a=.1, b=.5, c=.5, d=.9, f=None), allow_incomplete=True)
        self.assertEqual((r["n"], r["valid"], r["missing"], r["invalid"], r["abstain"]), (6, 4, 1, 1, 2))
        self.assertEqual(r["coverage"], 2/6)
        self.assertEqual(r["valid_coverage"], 4/6)
        self.assertEqual(r["recall"], 1/3)
        self.assertAlmostEqual(r["brier_bounds_all_cases"][0], .52/6)
        self.assertAlmostEqual(r["brier_bounds_all_cases"][1], 2.52/6)
        with self.assertRaises(ValueError):
            score(key, predictions(g=.5), allow_incomplete=True)
        failed = {"a": {"p_true": 1, "status": "error"}}
        self.assertEqual(score({"a": 0}, failed, allow_incomplete=True)["invalid"], 1)
        for p in (True, None, "1", -1, 2, math.nan, math.inf):
            self.assertEqual(score({"a": 0}, predictions(a=p), allow_incomplete=True)["invalid"], 1)

    def test_single_class_and_empty_probability_support(self):
        r = score({"a": 0}, predictions(a=0))
        self.assertIsNone(r["roc_auc"])
        self.assertIsNone(r["false_positive_rate"])
        self.assertEqual(r["precision"], 1)
        self.assertEqual(r["recall"], 1)
        r = score({"a": 1}, predictions(a=0))
        self.assertIsNone(r["recall"])
        self.assertIsNone(r["roc_auc"])
        self.assertEqual(r["false_positive_rate"], 1)
        self.assertEqual(r["precision"], 0)
        r = score({"a": 0, "b": 1}, predictions(a=.5,b=.5))
        self.assertEqual(r["roc_auc"], .5)
        self.assertEqual(r["coverage"], 0)
        self.assertIsNone(r["precision"])
        self.assertIsNone(r["accuracy_decided"])
        r = score({"a": 0, "b": 1}, {}, allow_incomplete=True)
        self.assertIsNone(r["brier"])
        self.assertIsNone(r["roc_auc"])
        self.assertEqual(r["brier_bounds_all_cases"], [0, 1])

    def test_paired_speaker_clusters_and_determinism(self):
        key = {"a": 0, "b": 0, "c": 1}
        groups = {"a": "S1", "b": "S1", "c": "S2"}
        p = predictions(a=1, b=1, c=1)
        q = predictions(a=0, b=0, c=0)
        opts = dict(resamples=100, seed=17)
        r = paired_intervals(key,p,q,groups,**opts)
        self.assertEqual(r, paired_intervals(key,p,q,groups,**opts))
        self.assertEqual(r["clusters"], 2)
        self.assertEqual(r["n_common_valid"], 3)
        self.assertAlmostEqual(r["point_estimates"]["brier"], 1/3)
        self.assertEqual(r["metrics"]["brier"]["interval"], [-1, 1])
        # Single-class cluster-only resamples have undefined AUC, not a coerced zero.
        self.assertLess(r["metrics"]["roc_auc"]["defined_resamples"], r["resamples"])
        self.assertEqual(r["point_estimates"]["roc_auc"], 0)
        self.assertEqual(r, paired_intervals(dict(reversed(list(key.items()))),p,q,groups,**opts))
        equal = paired_intervals(key,p,p,groups,**opts)
        self.assertEqual(equal["point_estimates"]["brier"], 0)
        self.assertEqual(equal["metrics"]["brier"]["interval"], [0, 0])

    def test_paired_incomplete_common_support(self):
        key = {"a": 0, "b": 0, "c": 1}
        groups = {"a": "S1", "b": "S1", "c": "S2"}
        r = paired_intervals(key,predictions(a=0,b=None,c=1), predictions(a=1,b=1,c=0), groups,
                             resamples=50)
        self.assertEqual(r["n_common_valid"], 2)
        self.assertEqual(r["point_estimates"]["brier"], -1)
        self.assertAlmostEqual(r["point_estimates"]["coverage"], -1/3)
        limited = paired_intervals(key, predictions(a=0,b=0), predictions(a=1,b=1), groups, resamples=20)
        self.assertEqual(limited["probability_clusters"], 1)
        self.assertIsNone(limited["metrics"]["brier"]["interval"])
        one_speaker = dict.fromkeys(key,"S1")
        ci = clustered_intervals(key, predictions(a=0,b=0,c=1), one_speaker, resamples=10)
        self.assertIsNone(ci["metrics"]["brier"]["interval"])
        with self.assertRaises(ValueError):
            clustered_intervals(key, predictions(a=0,b=0,c=1), {"a":"S1"}, resamples=10)


    def test_numeric_real_subclasses(self):
        class FloatSubclass(float):
            pass

        class IntSubclass(int):
            pass

        key = {"a": 0, "b": 1}
        for allow_incomplete in (False, True):
            with self.subTest(allow_incomplete=allow_incomplete):
                actual = score(key, predictions(a=FloatSubclass(.1), b=IntSubclass(1)),
                               allow_incomplete=allow_incomplete)
                self.assertEqual(actual, score(key, predictions(a=.1, b=1)))
                json.dumps(actual, allow_nan=False)
        self.assertEqual(score({"a": 0}, predictions(a=True), allow_incomplete=True)["invalid"], 1)
        self.assertEqual(score({"a": 0}, predictions(a=10**1000), allow_incomplete=True)["invalid"], 1)

    def test_jsonl_blank_and_malformed_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            path.write_text('{"id":"K09","p_true":0.2}\n \t\n')
            self.assertEqual(lab.read_rows(path), {"K09": {"id": "K09", "p_true": .2}})
            cmd = [sys.executable, "-m", "veritaslab", "score", str(path), "--resamples", "5"]
            proc = subprocess.run(cmd, cwd=lab.ROOT, capture_output=True, text=True)
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(json.loads(proc.stdout)["missing"], 9)
            for malformed in ("null", "[]", "123", "{}", '{"id":""}', "{"):
                path.write_text('{"id":"K09","p_true":0.2}\n' + malformed)
                with self.subTest(malformed=malformed), self.assertRaisesRegex(ValueError, r":2:"):
                    lab.read_rows(path)
                proc = subprocess.run(cmd, cwd=lab.ROOT, capture_output=True, text=True)
                self.assertNotEqual(proc.returncode, 0)
                self.assertIn(":2:", proc.stderr)
                self.assertNotIn("Traceback", proc.stderr)

    def test_degenerate_support_warnings(self):
        key = {"a": 0, "b": 1}
        with self.assertWarnsRegex(RuntimeWarning, "Fewer than two speaker clusters:"):
            result = clustered_intervals(key, predictions(a=0, b=1),
                                         {"a": "S1", "b": "S1"}, resamples=5)
        self.assertTrue(all(v["interval"] is None for v in result["metrics"].values()))
        with self.assertWarnsRegex(RuntimeWarning, "Fewer than two speaker clusters with eligible forecasts"):
            result = clustered_intervals(key, predictions(a=0),
                                         {"a": "S1", "b": "S2"}, resamples=5)
        self.assertIsNone(result["metrics"]["brier"]["interval"])
        with self.assertWarnsRegex(RuntimeWarning, "No common valid forecasts"):
            result = paired_intervals(key, predictions(a=0), {}, {"a": "S1", "b": "S2"}, resamples=5)
        self.assertEqual(result["n_common_valid"], 0)
        self.assertIsNone(result["point_estimates"]["brier"])

    def test_cli_partial_and_baseline_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            path.write_text('{"id":"K09","p_true":null,"status":"error"}\n')
            cmd = [sys.executable,"-m","veritaslab","score",str(path),"--compare",
                   str(lab.ROOT / "reports/constant.jsonl"),"--resamples","20"]
            proc = subprocess.run(cmd, cwd=lab.ROOT, capture_output=True, text=True, check=True)
            self.assertIn("No common valid forecasts", proc.stderr)
            r = json.loads(proc.stdout)
            self.assertEqual((r["n"],r["invalid"],r["missing"]),(10,1,9))
            self.assertEqual(r["bootstrap"]["clusters"],5)
            self.assertEqual(r["comparisons"][0]["n_common_valid"],0)
            self.assertIsNone(r["comparisons"][0]["point_estimates"]["brier"])
            self.assertEqual(r["comparisons"][0]["baseline_sha256"],lab.digest(lab.ROOT / "reports/constant.jsonl"))
            path.write_text("")
            r = json.loads(subprocess.check_output(cmd,cwd=lab.ROOT,text=True))
            self.assertEqual((r["n"],r["valid"],r["missing"]),(10,0,10))
