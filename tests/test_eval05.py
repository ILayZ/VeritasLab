"""Public compatibility audit is deterministic and deliberately locked."""
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from veritaslab import eval05


class Eval05InventoryTests(unittest.TestCase):
    def setUp(self):
        self.obj, self.sha = eval05.read_matrix(eval05.DEFAULT)

    def test_exact_frozen_public_replay(self):
        self.assertEqual(self.sha, hashlib.sha256(eval05.DEFAULT.read_bytes()).hexdigest())
        eval05.verify_local_evidence(self.obj)
        result = eval05.summarize(self.obj, self.sha)
        archived = json.loads(eval05.DEFAULT.with_name("report.aggregate.json").read_text())
        self.assertEqual(result, archived)
        self.assertEqual(result["directions_total"], 42)
        self.assertEqual(result["potential_same_family_future"], 8)
        self.assertEqual(result["eligible_transfer_directions"], 0)
        self.assertEqual(result["evaluated_transfer_directions"], 0)
        self.assertEqual(result["target_label_keys_opened_by_this_audit"], 0)
        self.assertIsNone(result["external_metrics"])

    def test_endpoint_families_are_separate(self):
        result = eval05.summarize(self.obj, self.sha)
        future = {(d["source"], d["target"]) for d in result["directions"] if d["potential_same_family_future"]}
        self.assertEqual(future, {
            ("i3d_v2", "mu3d"), ("mu3d", "i3d_v2"),
            ("polly", "decepticon"), ("decepticon", "polly"),
            ("polly", "independent_panel"), ("independent_panel", "polly"),
            ("decepticon", "independent_panel"), ("independent_panel", "decepticon"),
        })
        for d in result["directions"]:
            self.assertEqual(d["status"], "BLOCKED")
            self.assertFalse(d["shared_verified_feature_contracts"])
            if not d["potential_same_family_future"]:
                self.assertIn("incompatible_endpoint_family", d["blockers"])
        bad = copy.deepcopy(self.obj)
        bad["corpora"][0]["endpoint_family"] = "factual_support_candidate"
        with self.assertRaisesRegex(ValueError, "endpoint family mismatch"):
            eval05.validate_matrix(bad)

    def test_pair_coverage_is_not_clip_coverage_or_new_speakers(self):
        result = eval05.summarize(self.obj, self.sha)
        i3d = result["corpus_inventory"]["i3d_v2"]
        test = i3d["i3d_complete_pair_coverage"]["exposed_test"]
        self.assertEqual(test, {"planned": 264, "complete": 192, "missing": 72,
                                "complete_by_question": [42, 44, 64, 42],
                                "planned_speakers": 66, "complete_speakers": 65})
        self.assertEqual(i3d["strict_eligible_speakers"], 0)
        for corpus, inv in result["corpus_inventory"].items():
            if corpus != "i3d_v2":
                self.assertIsNone(inv["i3d_complete_pair_coverage"])
            self.assertEqual(inv["strict_eligible_pairs"], 0)
        bad = copy.deepcopy(self.obj)
        bad["corpora"][0]["inventory"]["pair_counts"]["exposed_test"]["complete_speakers"] = 66
        with self.assertRaisesRegex(ValueError, "frozen exposed-test"):
            eval05.validate_matrix(bad)

    def test_unrecognized_fields_and_private_labels_refused(self):
        for item, field, value in (("top", "target_key", "/private/key.json"),
                                   ("row", "label", 1), ("row", "features", [1, 2])):
            bad = copy.deepcopy(self.obj)
            (bad if item == "top" else bad["corpora"][0])[field] = value
            with self.assertRaisesRegex(ValueError, "fields"):
                eval05.validate_matrix(bad)

    def test_readiness_and_overlap_not_user_switches(self):
        for field in ("strict_eligible_speakers", "strict_eligible_pairs"):
            for value in (False, 1):
                bad = copy.deepcopy(self.obj)
                bad["corpora"][-1]["inventory"][field] = value
                with self.assertRaisesRegex(ValueError, "locked"):
                    eval05.validate_matrix(bad)
        bad = copy.deepcopy(self.obj)
        bad["corpora"][-1]["blockers"].remove("cross_corpus_disjointness")
        with self.assertRaisesRegex(ValueError, "disjointness"):
            eval05.validate_matrix(bad)
        bad = copy.deepcopy(self.obj)
        bad["scope"] = "ready"
        with self.assertRaisesRegex(ValueError, "scope"):
            eval05.validate_matrix(bad)

    def test_snapshot_date_is_version_specific(self):
        self.assertEqual(self.obj["snapshot"], eval05.SNAPSHOT_V1)
        bad = copy.deepcopy(self.obj)
        bad["snapshot"] = "2026-12-25"
        with self.assertRaisesRegex(ValueError, "snapshot date"):
            eval05.validate_matrix(bad)

    def test_corrected_historical_question_report_receipt(self):
        self.assertEqual(
            self.obj["input_sha256"]["i3d_question_report"],
            "35d4bdc83a7933210b73c2217f4642a5c12ca1221c5be637474ac3ba78896048",
        )

    def test_evidence_digest_mismatch_and_unexpected_path(self):
        bad = copy.deepcopy(self.obj)
        bad["local_evidence_sha256"][eval05.LOCAL_FILES[0]] = "0" * 64
        eval05.validate_matrix(bad)
        with self.assertRaisesRegex(ValueError, "evidence changed"):
            eval05.verify_local_evidence(bad)
        bad["local_evidence_sha256"]["/private/key"] = "1" * 64
        with self.assertRaisesRegex(ValueError, "evidence set"):
            eval05.validate_matrix(bad)

    def test_archived_evidence_root_replay_and_drift_rejection(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel in eval05.LOCAL_FILES:
                target = root / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((eval05.ROOT / rel).read_bytes())
            cmd = [sys.executable, "-m", "veritaslab.eval05", "--evidence-root", str(root)]
            result = subprocess.run(cmd, cwd=eval05.ROOT, check=True, capture_output=True)
            self.assertEqual(result.stdout, eval05.DEFAULT.with_name("report.aggregate.json").read_bytes())
            first = root / eval05.LOCAL_FILES[0]
            first.write_bytes(first.read_bytes() + b"\nsource changed\n")
            rejected = subprocess.run(cmd, cwd=eval05.ROOT, capture_output=True)
            self.assertEqual(rejected.returncode, 2)
            self.assertFalse(rejected.stdout)
            self.assertIn(b"pinned aggregate evidence changed", rejected.stderr)
            first.unlink()
            missing = subprocess.run(cmd, cwd=eval05.ROOT, capture_output=True)
            self.assertEqual(missing.returncode, 2)
            self.assertFalse(missing.stdout)

    def test_cli_no_inference_and_reject_duplicate_nonfinite(self):
        run = subprocess.run([sys.executable, "-m", "veritaslab.eval05"], cwd=eval05.ROOT, check=True,
                             text=True, capture_output=True)
        self.assertEqual(run.stdout, eval05.DEFAULT.with_name("report.aggregate.json").read_text())
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.json"
            for content in ('{"schema_version":1,"schema_version":1}', '{"x":NaN}'):
                p.write_text(content)
                proc = subprocess.run([sys.executable, "-m", "veritaslab.eval05", "--matrix", str(p)],
                                      cwd=eval05.ROOT, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 2)
                self.assertFalse(proc.stdout)

if __name__ == "__main__":
    unittest.main()
