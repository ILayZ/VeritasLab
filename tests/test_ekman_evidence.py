import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from veritaslab.ekman_evidence import (
    DEFAULT_CATALOG, DEFAULT_MATRIX, coverage, load_matrix, strict_loads,
    validate_matrix,
)


class EvidenceMatrixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = DEFAULT_CATALOG.read_bytes()
        cls.base = load_matrix()

    def changed(self):
        return copy.deepcopy(self.base)

    def rejected(self, changes, message=None):
        value = self.changed()
        changes(value)
        with self.assertRaisesRegex(ValueError, message or r".+"):
            validate_matrix(value, self.raw)

    def test_exact_frozen_coverage(self):
        expected = json.loads(DEFAULT_MATRIX.with_name("evidence-coverage.json").read_text())
        self.assertEqual(coverage(self.base), expected)
        self.assertEqual(expected["techniques"], 14)
        self.assertEqual(expected["validated_deception_rules"], 0)
        self.assertEqual(expected["real_data_evaluated"], 0)
        for ratings in expected["axis_ratings"].values():
            self.assertEqual(sum(ratings.values()), expected["techniques"])

    def test_catalog_edit_even_whitespace_rejected(self):
        with self.assertRaisesRegex(ValueError, "catalog bytes mismatch"):
            validate_matrix(self.base, self.raw + b"\n")

    def test_schema_version_bool_rejected(self):
        self.rejected(lambda d: d.update(schema_version=True), "schema")

    def test_missing_technique(self):
        self.rejected(lambda d: d["assessments"].pop(), "every catalog ID")

    def test_duplicate_technique(self):
        self.rejected(lambda d: d["assessments"].append(d["assessments"][0]), "duplicate technique")

    def test_unknown_reference(self):
        self.rejected(lambda d: d["rubric"]["context_findings"][0].update(ref_id="FAKE2026"),
                      "unknown reference")

    def test_duplicate_reference(self):
        self.rejected(lambda d: d["references"].append(d["references"][0]), "duplicate")

    def test_extra_truth_score_field(self):
        self.rejected(lambda d: d["assessments"][0].update(p_true=.2), "malformed fields")

    def test_context_is_required(self):
        self.rejected(lambda d: d["assessments"][0]["emotion"].update(gap=""), "endpoint gap")

    def test_cannot_promote_catalog_exclusion(self):
        self.rejected(lambda d: next(r for r in d["assessments"] if r["technique_id"] ==
                      "EK-LOW-EXPRESSION").update(disposition="testable_measurement"),
                      "promote excluded")

    def test_cannot_promote_to_direct_deception(self):
        self.rejected(lambda d: d["assessments"][0]["deception"].update(rating="direct_support"),
                      "does not establish")

    def test_reference_needs_population(self):
        self.rejected(lambda d: d["references"][0].update(population=" "), "study metadata")

    def test_unsupported_numeric_effect(self):
        self.rejected(lambda d: d["rubric"]["context_findings"][0]["effect"].update(value=True),
                      "invalid effect")
        self.rejected(lambda d: d["rubric"]["context_findings"][0]["effect"].update(value=1.5),
                      "outside")

    def test_interval_direction_cannot_be_reversed(self):
        def change(d):
            entry = next(r for r in d["assessments"] if r["technique_id"] == "EK-LIP-PRESS")
            entry["deception"]["findings"][0]["effect_direction"] = "decrease"
        self.rejected(change, "direction contradicts interval")

    def test_strict_json(self):
        for raw in ('{"x":1,"x":2}', '{"x":NaN}', '{"x":Infinity}'):
            with self.subTest(raw=raw):
                with self.assertRaises(ValueError):
                    strict_loads(raw)

    def test_cli_byte_replay_and_unknown_technique(self):
        module = [sys.executable, "-m", "veritaslab.ekman_evidence"]
        result = subprocess.run([*module,"coverage"], check=True, capture_output=True)
        self.assertEqual(result.stdout, DEFAULT_MATRIX.with_name("evidence-coverage.json").read_bytes())
        result = subprocess.run([*module,"technique","EK-FAKE"], capture_output=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn(b"unknown technique", result.stderr)

    def test_invalid_cli_fails_under_optimized_python(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"matrix.json"
            value = self.changed()
            value["assessments"].pop()
            path.write_text(json.dumps(value))
            result = subprocess.run([sys.executable, "-O", "-m", "veritaslab.ekman_evidence",
                                     "--matrix", str(path), "validate"], capture_output=True)
            self.assertEqual(result.returncode, 2)


if __name__ == "__main__":
    unittest.main()
