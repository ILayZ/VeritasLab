"""Public archive integrity and synthetic reproduction checks; no private data in CI."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1] / "experiments/i3d/question-shift"


def load_module(name):
    spec = importlib.util.spec_from_file_location("question_" + name, ROOT / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    # Other experiment suites contain a module also named policy. Loading this
    # script by spec (rather than as its own CLI process) must not use that cache
    # or leave a conflicting module behind for other suites.
    previous = sys.modules.pop("policy", None)
    try:
        with patch.object(sys, "path", [str(ROOT), *sys.path]):
            spec.loader.exec_module(module)
    finally:
        sys.modules.pop("policy", None)
        if previous is not None:
            sys.modules["policy"] = previous
    return module


class QuestionShiftArchiveTests(unittest.TestCase):
    def test_calibration_erratum_preserves_original_protocol_hash(self):
        protocol_path = ROOT / "protocol.json"
        original = json.loads(protocol_path.read_text())
        correction = json.loads((ROOT / "protocol.errata.json").read_text())
        self.assertEqual(correction["historical_protocol_sha256"],
                         "ec9b14c58de6244e62603fe4cf4061a8fac4f35ac9cd7c225ccfa8bd8327280f")
        self.assertEqual(correction["historical_protocol_sha256"],
                         hashlib.sha256(protocol_path.read_bytes()).hexdigest())
        self.assertEqual(len(correction["corrections"]), 1)
        erratum = correction["corrections"][0]
        self.assertEqual(erratum["field"], "calibration")
        self.assertEqual(erratum["original_text"], original["calibration"])
        self.assertIn("p_clip = clip(p, 1e-6, 1 - 1e-6)", erratum["effective_text"])
        self.assertIn("z = ln(p_clip / (1 - p_clip))", erratum["effective_text"])

    def test_calibration_logit_clips_probability_before_monotone_log(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy optional for hosted archive tests")
        run = load_module("run")
        p = np.array([0, 1e-12, 1e-6, 1e-4, .1, .5, .9, 1-1e-4, 1-1e-6, 1-1e-12, 1])
        result = run.calibration_logit(p)
        # Match the literal frozen expression without tolerance.
        historic_p = np.clip(p, 1e-6, 1-1e-6)
        historic = np.log(historic_p/(1-historic_p)).reshape(-1,1)
        np.testing.assert_array_equal(result, historic)
        self.assertEqual(result.shape, (len(p), 1))
        self.assertTrue(np.all(np.isfinite(result)))
        self.assertTrue(np.all(np.diff(result[:,0]) >= 0))
        self.assertAlmostEqual(result[0,0], -13.815509557963773, places=8)
        self.assertAlmostEqual(result[-1,0], 13.815509557963773, places=8)
        self.assertEqual(result[5,0], 0.)

    def test_loading_runner_ignores_and_restores_foreign_policy(self):
        foreign = ModuleType("policy")
        with patch.dict(sys.modules, {"policy": foreign}):
            run = load_module("run")
            self.assertEqual(len(run.RESTRICTED), 42)
            self.assertIs(sys.modules["policy"], foreign)

    def test_pinned_parent_source_matches_historical_bytes(self):
        run = load_module("run")
        path, data = run.verified_parent_source(ROOT.parent / "pilot-v1")
        self.assertIn(path.name, {"run.py", "run_frozen.py"})
        self.assertEqual(hashlib.sha256(data).hexdigest(),
                         "76c2dd64ba7c3313e2c5cf6d6ea03400f86996feea57870b2b1d175ce120b957")

    def test_archive_preferred_and_tampering_fails_closed(self):
        run = load_module("run")
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            data = b"frozen source"
            digest = hashlib.sha256(data).hexdigest()
            current = folder / "run.py"
            archive = folder / "run_frozen.py"
            with patch.object(run, "FROZEN_PARENT_RUN_SHA256", digest):
                current.write_bytes(data)
                self.assertEqual(run.verified_parent_source(folder), (current, data))
                current.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    run.verified_parent_source(folder)
                archive.write_bytes(data)
                self.assertEqual(run.verified_parent_source(folder), (archive, data))
                archive.write_bytes(b"changed archive")
                current.write_bytes(data)
                with self.assertRaisesRegex(ValueError, "digest mismatch"):
                    run.verified_parent_source(folder)

    def test_aggregate_projection_matches_fold_csv(self):
        p = load_module("project_report")
        report = json.loads((ROOT / "macro-and-coverage.aggregate.json").read_text())
        self.assertEqual(report["source_report_sha256"], p.PRIVATE_REPORT_SHA256)
        self.assertEqual(report["protocol_sha256"],
                         hashlib.sha256((ROOT / "protocol.json").read_bytes()).hexdigest())
        with (ROOT / "metrics.aggregate.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(report["macro"]), 16)
        self.assertEqual(len(rows), 64)
        for q, coverage in report["counts"].items():
            subset = [r for r in rows if r["question"] == q]
            self.assertEqual(len(subset), 16)
            for record in subset:
                self.assertEqual(int(record["n"]), coverage["test"]["planned"])
                self.assertEqual(int(record["valid"]), coverage["test"]["shared_eligible"])
            for counts in coverage.values():
                self.assertLessEqual(counts["shared_eligible"], counts["prior_eligible"])
                self.assertLessEqual(counts["prior_eligible"], counts["planned"])
        self.assertEqual([report["counts"][str(q)]["fit"]["shared_eligible"] for q in range(1,5)],
                         [549,534,514,536])
        self.assertEqual([report["counts"][str(q)]["cal"]["shared_eligible"] for q in range(1,5)],
                         [169,164,158,160])
        for arm, metrics in report["macro"].items():
            subset = [r for r in rows if r["arm"] == arm]
            self.assertEqual(len(subset), 4)
            for metric in ("roc_auc","brier"):
                self.assertAlmostEqual(metrics[metric], sum(float(r[metric]) for r in subset) / 4)
            for field in ("auc_ci95", "brier_ci95"):
                low, high = metrics[field]
                self.assertTrue(0 <= low <= high <= 1)
            if arm != "neutral":
                base = report["macro"][arm.split("/")[0] + "/full_fusion"]["roc_auc"]
                self.assertAlmostEqual(metrics["paired_auc_delta_vs_full"], metrics["roc_auc"] - base)
                low, high = metrics["paired_auc_delta_ci95"]
                self.assertTrue(-1 <= low <= high <= 1)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            p.project(b"{}")

    def test_modeled_overlap_report_and_source_guard(self):
        audit = load_module("modeled_split_audit")
        report = json.loads((ROOT / "modeled-split.aggregate.json").read_text())
        self.assertEqual(report["source_sha256"], audit.SOURCE_SHA256)
        self.assertEqual(report["upstream_commit"], audit.UPSTREAM_COMMIT)
        self.assertEqual(report["configuration"], {
            "n_splits": 5, "n_repeats": 1, "seed": 42, "val_ratio": 0.28})
        for row_order in ("source_order", "filename_sorted"):
            folds = report[row_order]
            self.assertEqual([f["fold"] for f in folds], [1,2,3,4,5])
            self.assertEqual([f["test_clips"] for f in folds], [314,314,314,313,313])
            self.assertEqual([f["test_speakers"] for f in folds], [158,160,164,162,166])
            for f in folds:
                self.assertEqual(f["fit_clips"] + f["validation_clips"] + f["test_clips"], 1568)
                self.assertEqual(f["test_clips"], f["test_clips_with_speaker_in_fit"])
                self.assertEqual(f["test_speakers"], f["test_speakers_in_fit"])
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            audit.audit(b"changed source")

    def test_modeled_split_synthetic(self):
        try:
            import sklearn
        except ImportError:
            self.skipTest("scikit-learn optional for hosted aggregate/policy tests")
        audit = load_module("modeled_split_audit")
        rows = [(f"video{i}", f"speaker{i//8}", i % 2) for i in range(80)]
        first = audit.audit_rows(rows)
        self.assertEqual(first, audit.audit_rows(rows))
        self.assertEqual(sum(f["test_clips"] for f in first), 80)
        for f in first:
            self.assertEqual(f["fit_clips"] + f["validation_clips"] + f["test_clips"], 80)
            self.assertLessEqual(f["test_clips_with_speaker_in_fit"], f["test_clips"])
        with self.assertRaisesRegex(ValueError, "Invalid metadata"):
            audit.audit_rows(rows + [rows[0]])
