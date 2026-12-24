"""Regression coverage for the I3D pilot's frozen protocol and safe replay."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import stat
import tempfile
import unittest

from veritaslab import i3d_pilot_receipt as receipt
from veritaslab.metrics import score_positive

ROOT = Path(__file__).resolve().parents[1] / "experiments/i3d/pilot-v1"
SPEC = importlib.util.spec_from_file_location("i3d_pilot", ROOT / "run.py")
pilot = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pilot)


class I3DPilotTests(unittest.TestCase):
    def test_feature_groups_and_split_contract(self):
        self.assertEqual([len(x) for x in (pilot.TEXT, pilot.ACOUSTIC, pilot.PAUSE, pilot.NUISANCE)], [16, 94, 17, 8])
        self.assertEqual(len(set(pilot.ALL)), 135)
        self.assertEqual(pilot.SPLITS, {"A": (77, 23, 51), "B": (23, 7, 15)})
        a = {f"A{i}" for i in range(151)}
        b = {f"B{i}" for i in range(45)}
        split = pilot.speaker_split({"A": a, "B": b})
        self.assertEqual(split, pilot.speaker_split({"A": sorted(a, reverse=True), "B": sorted(b, reverse=True)}))
        self.assertEqual(set(split), a | b)
        self.assertEqual([sum(split[i] == s for i in a) for s in ("fit", "cal", "test")], [77, 23, 51])
        self.assertEqual([sum(split[i] == s for i in b) for s in ("fit", "cal", "test")], [23, 7, 15])
        with self.assertRaisesRegex(ValueError, "alias crossing"):
            pilot.speaker_split({"A": a, "B": b - {"B0"} | {"A0"}})

    def test_split_leakage_and_label_rejected(self):
        def row(i, split):
            item = {"id": f"id-{i}", "speaker": f"speaker-{i}", "question": 1,
                    "side": "A", "features": {k: 0. for k in pilot.ALL}, "exclusions": []}
            if split != "test":
                item["label"] = 1
            return item
        rows = {"fit": [row(100, "fit")], "cal": [row(101, "cal")],
                "test": [row(i, "test") for i in range(50)]}
        pilot.check_splits(rows)
        rows["test"][0]["label"] = 0
        with self.assertRaisesRegex(ValueError, "schema/label leak"):
            pilot.check_splits(rows)
        del rows["test"][0]["label"]
        rows["test"][0]["speaker"] = rows["fit"][0]["speaker"]
        with self.assertRaisesRegex(ValueError, "split leakage"):
            pilot.check_splits(rows)

    def test_private_key_created_exclusively(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "key"
            pilot.write_private_key(path, b"synthetic-key-for-test")
            if os.name == "posix":
                self.assertEqual(stat.S_IMODE(path.stat().st_mode) & 0o077, 0)
            with self.assertRaises(FileExistsError):
                pilot.write_private_key(path, b"replacement")
            self.assertEqual(path.read_bytes(), b"synthetic-key-for-test")

    def test_receipt_counts_and_modified_input_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            rows = [
                {"speaker": "one", "question": 1, "features": {}},
                {"speaker": "two", "question": 2, "features": None},
                {"speaker": "two", "question": 4, "features": {}},
            ]
            hashes = {}
            for split in ("fit", "cal", "test"):
                blob = json.dumps(rows).encode()
                (d / f"{split}.json").write_bytes(blob)
                hashes[split] = hashlib.sha256(blob).hexdigest()
            audit = {"blind_sha256": hashes}
            (d / "audit.json").write_text(json.dumps(audit))
            report = d / "report.json"
            report.write_text(json.dumps({"audit": audit, "modes": {}}))
            got = receipt.archive_metadata(report, d)
            self.assertEqual(got["archive_report_sha256"], hashlib.sha256(report.read_bytes()).hexdigest())
            self.assertEqual(got["fit_calibration_support"]["heldout_q4"]["fit"],
                             {"planned_rows": 2, "eligible_rows": 1, "planned_speakers": 2, "eligible_speakers": 1})
            self.assertEqual(got["fit_calibration_support"]["all_questions"]["cal"]["eligible_rows"], 2)
            (d / "fit.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "modified frozen input: fit"):
                receipt.archive_metadata(report, d)

    def test_planned_label_denominators(self):
        key = {"a": 1, "b": 1, "c": 1, "d": 0, "e": 0, "f": 0}
        preds = {"a": .9, "b": .5, "c": None, "d": .9, "e": .1, "f": None}
        m = score_positive(key, preds)
        self.assertEqual(m["confusion_decided"], {"tp": 1, "fp": 1, "tn": 1, "fn": 0})
        self.assertEqual(m["recall"], 1 / 3)
        self.assertEqual(m["false_positive_rate"], 1 / 3)
        self.assertEqual(m["precision"], .5)

    def test_negative_calibration_slope_abstains_without_prediction(self):
        def forbidden():
            self.fail("negative calibration slope invoked the inversion path")
        self.assertEqual(pilot.guarded_calibration(-.2, 3, forbidden), [.5, .5, .5])
        self.assertEqual(pilot.guarded_calibration(.2, 2, lambda: [.3, .7]), [.3, .7])
        self.assertEqual(pilot.guarded_calibration(0., 2, lambda: [.4, .4]), [.4, .4])
        for bad in (float("nan"), float("inf"), -float("inf")):
            with self.assertRaisesRegex(ValueError, "nonfinite calibration slope"):
                pilot.guarded_calibration(bad, 2, forbidden)

    def test_calibration_audit_bound_to_historical_bytes(self):
        archive = (ROOT / "report.aggregate.json").read_bytes()
        audit = json.loads((ROOT / "report.calibration-audit.json").read_text())
        self.assertEqual(audit["archive_report_sha256"], hashlib.sha256(archive).hexdigest())
        self.assertEqual(audit["historical_runner_sha256"], hashlib.sha256((ROOT / "run_frozen.py").read_bytes()).hexdigest())
        report = json.loads(archive)
        self.assertEqual(audit["reproduced_predictions_sha256"], report["predictions_sha256"])
        self.assertEqual(audit["blind_sha256"], report["audit"]["blind_sha256"])
        self.assertEqual(set(audit["calibration_slopes"]), {"all_questions", "heldout_q4"})
        for slopes in audit["calibration_slopes"].values():
            self.assertEqual(set(slopes), set(pilot.ARMS))
            self.assertTrue(all(isinstance(v, float) and v > 0 for v in slopes.values()))
        self.assertEqual(audit["negative_slopes"], 0)

    def test_frozen_archive_pins_and_receipt(self):
        old_hash = "76c2dd64ba7c3313e2c5cf6d6ea03400f86996feea57870b2b1d175ce120b957"
        report_hash = "3c4d7572ddc2acc3ca85a4a5febac2f766c61a8cc531c391aa266612f195ec65"
        self.assertEqual(hashlib.sha256((ROOT / "run_frozen.py").read_bytes()).hexdigest(), old_hash)
        raw = (ROOT / "report.aggregate.json").read_bytes()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), report_hash)
        archive = json.loads(raw)
        meta = json.loads((ROOT / "report.metadata.json").read_text())
        self.assertEqual(meta["archive_report_sha256"], report_hash)
        self.assertEqual(meta["blind_sha256"], archive["audit"]["blind_sha256"])
        self.assertEqual(meta["metric_definitions"], receipt.METRIC_DEFINITIONS)
        expected = {"fit": {"planned_rows": 600, "eligible_rows": 540, "planned_speakers": 100, "eligible_speakers": 99},
                    "cal": {"planned_rows": 180, "eligible_rows": 160, "planned_speakers": 30, "eligible_speakers": 30}}
        self.assertEqual(meta["fit_calibration_support"]["heldout_q4"], expected)
        for split in ("fit", "cal"):
            a = archive["audit"]["counts"][split]
            m = meta["fit_calibration_support"]["all_questions"][split]
            self.assertEqual(m, {"planned_rows": a["planned"], "eligible_rows": a["eligible"],
                                 "planned_speakers": a["speakers"], "eligible_speakers": a["eligible_speakers"]})


if __name__ == "__main__":
    unittest.main()
