"""Public aggregate integrity and independent audit helpers; numeric fixtures local."""
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1] / "experiments/i3d/q4-audit"
SPEC = importlib.util.spec_from_file_location("q4_audit", ROOT / "analysis.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


class Q4AuditTests(unittest.TestCase):
    def test_whitelist_and_direction_contract(self):
        self.assertEqual((len(audit.TEXT), len(audit.ACOUSTIC), len(audit.PAUSE)), (16, 94, 17))
        self.assertEqual(len(set(audit.FEATURES)), 127)
        self.assertEqual(audit.MEASUREMENTS[-1], "audio_duration")
        self.assertEqual(audit.directions([.1, .2, .4, .9], .5), "---+")
        self.assertTrue(audit.q4_reversal("---+"))
        self.assertFalse(audit.q4_reversal("--++"))
        self.assertTrue(audit.consistent("++++"))
        self.assertFalse(audit.consistent("0000"))
        self.assertEqual(audit.sign_p(5, 0), .0625)
        self.assertEqual(audit.sign_p(0, 0), 1.)
        self.assertEqual(audit.sign_p(4, 4), 1.)

    def test_source_label_and_original_threshold(self):
        self.assertEqual(audit.source_condition("LIE_synthetic"), 1)
        self.assertEqual(audit.source_condition("TRUTH_synthetic"), 0)
        with self.assertRaises(ValueError):
            audit.source_condition("mixed")
        self.assertEqual(audit.pair_credit(1, .9), 1.)
        self.assertEqual(audit.pair_credit(0, .9), 0.)
        self.assertEqual(audit.pair_credit(0, .5), .5)
        self.assertEqual(audit.pair_credit(1, .5000000000001), .5)
        with self.assertRaises(ValueError):
            audit.pair_credit(1, math.nan)

    def test_pair_attrition_asymmetry(self):
        pairs = {}
        for i, (pos, neg) in enumerate([(False, False), (True, False), (True, False), (False, True), (True, True)]):
            pairs[str(i)] = {"split": "fit", "question": 1, "side": "A",
                            "positive": {"exclusions": ["synthetic"] if pos else []},
                            "negative": {"exclusions": ["synthetic"] if neg else []}}
        x = audit.attrition(pairs)[0]
        self.assertEqual((x["planned_pairs"], x["complete"], x["positive_only_missing"],
                          x["negative_only_missing"], x["both_missing"]), (5, 1, 2, 1, 1))
        self.assertEqual((x["positive_eligible_rows"], x["negative_eligible_rows"]), (2, 3))
        self.assertEqual(x["paired_missingness_difference_positive_minus_negative"], .2)
        self.assertEqual(x["exclusion_reasons_by_condition"]["positive"], {"synthetic": 3})

    def test_suppress_small_side_statistics(self):
        keys = dict(split="fit", question=1, feature="synthetic", mean_delta=1., median_delta=1.,
                    positive=1, negative=1, ties=1, positive_direction_frequency=.5)
        rows = [dict(keys, side="all", pairs=13), dict(keys, side="A", pairs=10), dict(keys, side="B", pairs=3)]
        got = audit.suppress_small_side_cells(rows, ("split", "question", "feature"))
        self.assertEqual(got[0]["mean_delta"], 1.)
        self.assertIsNone(got[1]["median_delta"])
        self.assertIsNone(got[2]["positive"])
        self.assertEqual(got[2]["pairs"], 3)

    @unittest.skipUnless(HAS_NUMPY, "Local numerical audit requires NumPy")
    def test_weighted_paired_statistics_and_constant_dz(self):
        # Samples [1,3], [1,1], [3,3] and empty, each a participant multiset.
        x = audit.summarize_deltas([1., 3.], [[1,1], [2,0], [0,2], [0,0]])
        self.assertEqual(x["n"], 2)
        self.assertAlmostEqual(x["mean"], 2.)
        self.assertAlmostEqual(x["sd"], math.sqrt(2))
        self.assertAlmostEqual(x["dz"], math.sqrt(2))
        self.assertEqual(x["direction"], 1.)
        self.assertEqual(x["dz_valid_draws"], 1)
        self.assertAlmostEqual(x["median_ci95"][0], 1.05)
        self.assertAlmostEqual(x["median_ci95"][1], 2.95)
        self.assertEqual(x["sd_ci95"][0], 0.)
        c = audit.summarize_deltas([.1, .1, .1], [[1,1,1], [0,3,0], [0,1,2]])
        self.assertEqual(c["sd"], 0.)
        self.assertIsNone(c["dz"])
        self.assertEqual(c["dz_ci95"], [None, None])
        self.assertEqual(c["dz_valid_draws"], 0)

    @unittest.skipUnless(HAS_NUMPY, "Local numerical audit requires NumPy")
    def test_undefined_support_and_ties(self):
        x = audit.summarize_deltas([math.nan, -1., 0., 1.], [[1,1,1,1], [4,0,0,0]])
        self.assertEqual((x["n"], x["positive"], x["negative"], x["ties"]), (3,1,1,1))
        self.assertEqual(x["direction"], .5)
        self.assertEqual(x["p_sign"], 1.)
        y = audit.summarize_deltas([math.nan], [[1], [2]])
        self.assertEqual(y["n"], 0)
        self.assertEqual(y["mean_ci95"], [None, None])

    def test_public_artifacts_and_denominators(self):
        p = ROOT / "aggregate"
        r = json.loads((p / "report.aggregate.json").read_text())
        self.assertEqual(r["protocol_sha256"], hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest())
        self.assertEqual(r["input_artifacts_sha256"], audit.PINS)
        self.assertEqual((r["verified_original_case_joins"], r["verified_pair_manifest_joins"]), (1568, 784))
        self.assertEqual(r["prior_question_shift_fit_direction_crosscheck"]["feature_question_direction_and_sign_p_cells_matched"], 508)
        self.assertEqual(r["source_validation"]["aggregate_exclusions_recomputed"],
                         {"cross_speaker_exact_transcript": 169, "identical_feature_vector": 14})
        self.assertEqual(r["new_model_fits"], 0)
        self.assertEqual(r["strict_raw_media_eligible"], 0)
        for f, digest in r["aggregate_csv_sha256"].items():
            self.assertEqual(hashlib.sha256((p/f).read_bytes()).hexdigest(), digest)
        for name in ("fit_eligible", "fit_all", "test_eligible", "test_all"):
            with (p / (name + ".effects.aggregate.csv")).open(newline="") as stream:
                effects = list(csv.DictReader(stream))
            self.assertEqual(len(effects), 128 * 4)
            self.assertEqual({(v["feature"], int(v["question"])) for v in effects},
                             {(f, q) for f in audit.MEASUREMENTS for q in audit.QUESTIONS})
            for row in effects:
                self.assertEqual(int(row["n"]), sum(int(row[k]) for k in ("positive", "negative", "ties")))
                self.assertAlmostEqual(float(row["direction"]), (int(row["positive"]) + .5*int(row["ties"])) / int(row["n"]))
                if row["feature"] == "audio_duration":
                    self.assertEqual(row["p_sign"], "")
                else:
                    self.assertAlmostEqual(float(row["p_sign_bonferroni"]), min(1., float(row["p_sign"]) * 508))
            with (p / (name + ".interaction.aggregate.csv")).open(newline="") as stream:
                inter = list(csv.DictReader(stream))
            self.assertEqual(len(inter), 128)
            self.assertEqual({row["feature"] for row in inter}, set(audit.MEASUREMENTS))
            for row in inter:
                if row["feature"] != "audio_duration":
                    self.assertAlmostEqual(float(row["p_sign_bonferroni"]), min(1., float(row["p_sign"])*254))
                    self.assertAlmostEqual(float(row["friedman_p_bonferroni"]), min(1., float(row["friedman_p"])*254))
        fit = r["effect_summary"]["fit_eligible"]
        self.assertEqual((fit["all_questions_same_sign"], fit["same_sign_and_all_significant"], fit["q4_sign_reversal"]), (13,0,69))
        self.assertEqual((fit["significant_q4_contrast"], fit["significant_friedman"]), (19,42))
        for row in r["attrition"]:
            self.assertEqual(row["planned_pairs"], sum(row[k] for k in ("complete", "positive_only_missing", "negative_only_missing", "both_missing")))
            self.assertEqual(row["positive_eligible_rows"], row["complete"]+row["negative_only_missing"])
            self.assertEqual(row["negative_eligible_rows"], row["complete"]+row["positive_only_missing"])
        q4 = r["length_forecast_replay"]["4"]
        self.assertEqual((q4["wins"], q4["losses"], q4["ties"], q4["eligible"], q4["planned"]), (2,40,0,42,66))
        self.assertGreater(q4["calibration_slope"], 0)

if __name__ == "__main__":
    unittest.main()
