"""Public aggregate integrity and independent audit helpers; numeric fixtures local."""
import csv
import hashlib
import importlib.util
import json
import math
import os
import stat
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "experiments/i3d/q4-audit"
SPEC = importlib.util.spec_from_file_location("q4_audit", ROOT / "analysis.py")
audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(audit)
HAS_NUMPY = importlib.util.find_spec("numpy") is not None


def synthetic_attrition(missing_by_question):
    """Invented pooled fit counts with full planned support for projection tests."""
    planned = sum(counts[0] for counts in audit.SPLITS.values())
    rows = []
    for q, (positive_only, negative_only, both) in zip(audit.QUESTIONS, missing_by_question):
        complete = planned - positive_only - negative_only - both
        rows.append({"split": "fit", "question": q, "side": "all",
                     "planned_pairs": planned, "complete": complete,
                     "positive_only_missing": positive_only, "negative_only_missing": negative_only,
                     "both_missing": both, "positive_eligible_rows": complete + negative_only,
                     "negative_eligible_rows": complete + positive_only,
                     "paired_missingness_difference_positive_minus_negative":
                         (positive_only - negative_only) / planned,
                     "private": "SYNTHETIC_PRIVATE_CANARY"})
    return rows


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

    def test_private_destination_outside_git_tree(self):
        with self.assertRaisesRegex(ValueError, "outside the repository"):
            audit.private_destination(ROOT / "detailed")
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            marker = base / ".git"
            marker.mkdir()
            # Some managed execution environments install an empty .git
            # sentinel in the temp ancestor; it is not repository metadata.
            self.assertEqual(audit.private_destination(base / "nested/detailed"), base.resolve() / "nested/detailed")
            (marker / "HEAD").write_text("ref: refs/heads/main\n")
            with self.assertRaisesRegex(ValueError, "outside any Git working tree"):
                audit.private_destination(base / "nested" / "detailed")
            link = base / "linked"
            link.symlink_to(base, target_is_directory=True)
            with self.assertRaisesRegex(ValueError, "outside any Git working tree"):
                audit.private_destination(link / "detailed")
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            marker = base / ".git"
            marker.touch()
            self.assertEqual(audit.private_destination(base / "detailed"), base.resolve() / "detailed")
            marker.write_text("gitdir: /synthetic/worktree-metadata\n")
            with self.assertRaisesRegex(ValueError, "outside any Git working tree"):
                audit.private_destination(base / "nested/detailed")

    def test_private_destination_refuses_git_environment_overrides(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            metadata, work = base / "metadata", base / "work"
            metadata.mkdir()
            work.mkdir()
            self.assertFalse((work / ".git").exists())
            with patch.dict(os.environ, {"GIT_DIR": str(metadata), "GIT_WORK_TREE": str(work)}):
                with self.assertRaisesRegex(ValueError, "environment overrides"):
                    audit.private_destination(work / "detailed")
            for name in ("GIT_COMMON_DIR", "GIT_INDEX_FILE", "GIT_CONFIG_COUNT",
                         "GIT_CONFIG_KEY_0", "GIT_CONFIG_VALUE_0", "GIT_CONFIG_GLOBAL"):
                with self.subTest(name=name), patch.dict(os.environ, {name: "synthetic"}):
                    with self.assertRaisesRegex(ValueError, "environment overrides"):
                        audit.private_destination(base / "detailed")

    @unittest.skipUnless(os.name == "posix", "POSIX ownership permissions")
    def test_exclusive_owner_only_output_writers(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            old_umask = os.umask(0o022)
            try:
                audit.write_json(base / "private.json", {"synthetic": True})
                audit.write_csv(base / "private.csv", [{"synthetic": 1}])
            finally:
                os.umask(old_umask)
            for name in ("private.json", "private.csv"):
                self.assertEqual(stat.S_IMODE((base / name).stat().st_mode), 0o600)
            with self.assertRaises(FileExistsError):
                audit.write_json(base / "private.json", {"synthetic": False})
            self.assertEqual(json.loads((base / "private.json").read_text()), {"synthetic": True})

    def test_fit_attrition_requires_condition_and_question_difference(self):
        asymmetric = synthetic_attrition([(7, 2, 1), (2, 6, 1), (3, 3, 0), (0, 0, 2)])
        audit.verify_fit_attrition(asymmetric)
        for contrast_missingness in (
            [(0, 0, 0)] * 4,                           # no missingness
            [(2, 2, 0), (1, 1, 1), (0, 0, 4), (0, 0, 0)], # equal condition rates
            [(7, 2, 1)] * 4,                           # same signed difference across questions
        ):
            with self.subTest(pattern=contrast_missingness):
                with self.assertRaisesRegex(ValueError, "asymmetry varying by question"):
                    audit.verify_fit_attrition(synthetic_attrition(contrast_missingness))
        with self.assertRaisesRegex(ValueError, "inventory"):
            audit.verify_fit_attrition(None)
        with self.assertRaisesRegex(ValueError, "Incomplete or duplicate"):
            audit.verify_fit_attrition(asymmetric[:-1] + [asymmetric[0]])
        with self.assertRaisesRegex(ValueError, "partition"):
            audit.verify_fit_attrition([dict(asymmetric[0], complete=0), *asymmetric[1:]])
        with self.assertRaisesRegex(ValueError, "eligibility"):
            audit.verify_fit_attrition([dict(asymmetric[0], positive_eligible_rows=0), *asymmetric[1:]])
        with self.assertRaisesRegex(ValueError, "missingness difference"):
            audit.verify_fit_attrition([dict(asymmetric[0], paired_missingness_difference_positive_minus_negative=0),
                                       *asymmetric[1:]])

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

    def test_closed_public_release_and_protocol_erratum(self):
        p = ROOT / "aggregate"
        self.assertEqual([x.name for x in p.iterdir()], ["report.aggregate.json"])
        r = json.loads((p / "report.aggregate.json").read_text())
        self.assertEqual(set(r), {"schema_version", "public_release", "scope", "protocol_sha256",
                                  "privacy_erratum_sha256", "integrity", "primary_fit_feature_family",
                                  "conclusions", "new_model_fits", "strict_independent_raw_media_gate_met",
                                  "detailed_results"})
        self.assertEqual(r["schema_version"], 2)
        self.assertEqual(r["public_release"], "coarse_summary_v2")
        self.assertEqual(r["protocol_sha256"], "eb161529fe149c363af60394586440d860999f60883736ced53e084678b597e8")
        self.assertEqual(r["protocol_sha256"], hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest())
        self.assertEqual(r["privacy_erratum_sha256"], hashlib.sha256((ROOT / "protocol.erratum.json").read_bytes()).hexdigest())
        self.assertEqual(set(r["integrity"]), {"source_tables_verified", "source_case_joins_verified",
            "source_participants_verified", "pair_manifest_joins_verified", "distinct_table_feature_checks_verified",
            "prior_direction_and_sign_p_cells_verified", "prior_direction_and_significance_flags_verified",
            "frozen_exclusion_masks_verified"})
        self.assertEqual(r["primary_fit_feature_family"], {"selected_features":127, "all_questions_same_sign":13,
            "q4_sign_reversal":69, "same_sign_and_all_significant":0,
            "significant_q4_contrast":19, "significant_friedman":42})
        self.assertEqual(set(r["conclusions"]), {"historical_length_arm_replay_verified",
            "negative_calibration_not_explanation", "source_length_reversal_present_before_exclusion_in_both_observed_sides",
            "condition_question_related_selection_observed", "actual_recording_order_and_prompt_wording_unresolved",
            "exposed_test_descriptive_not_model_selection"})
        self.assertTrue(all(type(v) is bool for v in r["conclusions"].values()))
        self.assertEqual(r["new_model_fits"], 0)
        self.assertIs(r["strict_independent_raw_media_gate_met"], False)

    def test_allowlist_ignores_nested_sensitive_inputs_and_rejects_bad_counts(self):
        marker = "SYNTHETIC_PRIVATE_CANARY"
        synthetic = {
            "protocol_sha256": hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest(),
            "private_rows": [{"id": marker, "delta": 123.456}],
            "source_validation": {"tables": {str(i): {"private": marker} for i in range(7)},
                                  "source_rows":1568, "source_speakers":196, "source_pairs":784,
                                  "all_127_features_cross_checked":True, "secret":marker},
            "verified_original_case_joins":1568, "verified_pair_manifest_joins":784,
            "prior_question_shift_fit_direction_crosscheck": {
                "feature_question_direction_and_sign_p_cells_matched":508,
                "feature_direction_and_significance_flags_matched":127,
                "full":marker},
            "effect_summary": {"fit_eligible": {"all_questions_same_sign":13,"q4_sign_reversal":69,
                "same_sign_and_all_significant":0,"significant_q4_contrast":19,"significant_friedman":42,
                "selection_descriptive_comparison":{"1":{"non_nuisance_sign_class_changes_vs_all": 1}},
                "sensitive_stats":marker}, "test_all":{"sensitive_stats":marker}},
            "length_forecast_replay":{"4":{"wins":2,"losses":40,"ties":0,"eligible":42,"planned":66,
                "calibration_slope":.7,"negative_slope_neutral":False,"by_side":marker}},
            "new_model_fits":0,"strict_raw_media_eligible":0,
            "attrition": synthetic_attrition([(7, 2, 1), (2, 6, 1), (3, 3, 0), (0, 0, 2)]),
        }
        sides = [{"side": side, "question": q, "feature": feature, "split": "all_partitions",
                  "support": "all_source", "median_delta": -10 if q == 1 else 10, "private": marker}
                 for side in ("A","B") for q in (1,4) for feature in ("word_count_id","audio_duration")]
        digest = hashlib.sha256((ROOT / "protocol.erratum.json").read_bytes()).hexdigest()
        got = audit.project_public(synthetic, sides, digest)
        expected = json.loads((ROOT / "aggregate/report.aggregate.json").read_text())
        self.assertEqual(got, expected)
        self.assertNotIn(marker, json.dumps(got))
        self.assertNotIn("123.456", json.dumps(got))
        self.assertEqual((json.dumps(got, sort_keys=True, indent=2) + "\n").encode(),
                         (ROOT / "aggregate/report.aggregate.json").read_bytes())
        attrition_rows = synthetic.pop("attrition")
        with self.assertRaisesRegex(ValueError, "inventory"):
            audit.project_public(synthetic, sides, digest)
        synthetic["attrition"] = synthetic_attrition([(0, 0, 0)] * 4)
        with self.assertRaisesRegex(ValueError, "asymmetry varying by question"):
            audit.project_public(synthetic, sides, digest)
        synthetic["attrition"] = attrition_rows
        synthetic["effect_summary"]["fit_eligible"]["q4_sign_reversal"] = True
        with self.assertRaisesRegex(ValueError, "Invalid public feature-family count"):
            audit.project_public(synthetic, sides, digest)

if __name__ == "__main__":
    unittest.main()
