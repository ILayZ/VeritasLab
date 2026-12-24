import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from veritaslab.scripted_scenes import load_catalog, observable_export, validate_annotations
from veritaslab.face_features import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "datasets/ekman/v1/catalog.json"
FIXTURE = ROOT / "datasets/scripted-v1/annotations.synthetic.jsonl"


class ScriptedTests(unittest.TestCase):
    def setUp(self):
        self.rows = read_jsonl(FIXTURE)
        self.catalog_ids = load_catalog(CATALOG)

    def reject(self, mutate, message=None):
        rows = copy.deepcopy(self.rows)
        mutate(rows)
        with self.assertRaisesRegex(ValueError, message or ".+"):
            validate_annotations(rows, self.catalog_ids)

    def test_valid_fixture_and_observable_export(self):
        report = validate_annotations(self.rows, self.catalog_ids)
        self.assertEqual(report["cases"], 3)
        self.assertEqual(report["observations"], 6)
        self.assertEqual(report["reviewed_decisive_observations"], 4)
        self.assertEqual(report["real_factuality_eligible"], 0)
        self.assertEqual(report["observation_counts"]["disputed:unknown"], 1)
        export = observable_export(self.rows, self.catalog_ids)
        self.assertEqual(len(export), 4)
        self.assertTrue(all(not r["real_factuality_eligible"] and r["endpoint"] == "scripted_observation" for r in export))
        self.assertNotIn("narrative", json.dumps(export))
        self.assertNotIn("reviewer_ids", json.dumps(export))
        self.assertNotIn("SYNTHETIC_NARR", json.dumps(export))

    def test_reject_real_and_unversioned_inputs(self):
        self.reject(lambda r: r[0].update(domain="real"), "only declared scripted")
        self.reject(lambda r: r[0].update(schema_version=True), "only declared scripted")
        self.reject(lambda r: r[0].update(source_kind="real"), "only declared scripted")
        self.reject(lambda r: r[0].update(actor_id="Named person"), "pseudonymous")
        self.reject(lambda r: r[1].update(source_kind="authorized_local"), "do not mix")

    def test_cross_split_leakage(self):
        for field in ("episode_id", "scene_id", "event_id", "actor_id", "character_id"):
            with self.subTest(field=field):
                self.reject(lambda r: r[1].update({field: r[0][field]}), f"cross-split {field}")
        self.reject(lambda r: r[1]["timebase"].update(media_sha256=r[0]["timebase"]["media_sha256"]),
                    "inconsistent source")

    def test_duplicate_cases_cues_and_overlaps(self):
        self.reject(lambda r: r[1].update(id=r[0]["id"]), "duplicate scene-case")
        self.reject(lambda r: r[1]["observations"][0].update(cue_id=r[0]["observations"][0]["cue_id"]), "duplicate cue")
        self.reject(lambda r: r[0]["observations"][1].update(technique_id="EK-MICRO"), "overlapping windows")
        def overlap(r):
            r[1].update(split=r[0]["split"], actor_id=r[0]["actor_id"], episode_id=r[0]["episode_id"],
                        timebase=copy.deepcopy(r[0]["timebase"]))
        self.reject(overlap, "overlapping same-source")

    def test_distinct_techniques_and_actors_can_overlap(self):
        rows = copy.deepcopy(self.rows)
        rows[1].update(split=rows[0]["split"], episode_id=rows[0]["episode_id"],
                       timebase=copy.deepcopy(rows[0]["timebase"]))
        self.assertEqual(validate_annotations(rows, self.catalog_ids)["actors"], 3)
        rows[1].update(actor_id=rows[0]["actor_id"], start_ms=2500, end_ms=4000,
                       observations=[], question_context={"status":"unknown", "start_ms":None,
                                                          "end_ms":None,"evidence_ref":None})
        self.assertEqual(validate_annotations(rows, self.catalog_ids)["cases"], 3)

    def test_invalid_timebases_and_ranges(self):
        self.reject(lambda r: r[0]["timebase"].update(media_sha256="bad"), "invalid episode timebase")
        self.reject(lambda r: r[0]["timebase"].update(duration_ms=1200), "invalid scene interval")
        self.reject(lambda r: r[0]["timebase"].update(origin="edited_clip"), "invalid episode timebase")
        self.reject(lambda r: r[0].update(start_ms=True), "invalid scene interval")
        self.reject(lambda r: r[0]["question_context"].update(end_ms=1001), "preceding question")
        self.reject(lambda r: r[2]["question_context"].update(end_ms=900), "must not assert")
        self.reject(lambda r: r[0]["observations"][0].update(start_ms=999), "cue range")

    def test_label_review_must_be_consistent(self):
        self.reject(lambda r: r[0]["observations"][0].update(technique_id="EK-UNLISTED"), "unknown catalog")
        self.reject(lambda r: r[0]["observations"][0].update(action_units=["AU00", "AU00"]), "invalid labeled action units")
        self.reject(lambda r: r[0]["observations"][1].update(status="present"), "two agreeing reviewer")
        self.reject(lambda r: r[1]["observations"][0].update(status="present"), "disagreement must remain unknown")
        self.reject(lambda r: r[2]["observations"][0].update(status="present"), "unreviewed labels cannot be scored")
        self.reject(lambda r: r[0]["narrative"]["votes"][1].update(label="true"), "two agreeing reviewer")
        self.reject(lambda r: r[0]["observations"][0].update(evidence_ref=None), "two agreeing reviewer")
        self.reject(lambda r: r[0]["observations"][0]["votes"][1].update(start_ms=1021), "two agreeing reviewer")
        self.reject(lambda r: r[0]["observations"][0]["votes"][1].update(start_ms=999), "vote span outside scene")
        self.reject(lambda r: r[0]["observations"][0].update(reviewer_ids=["SYNTHETIC_R1", "SYNTHETIC_R1"]), "reviewer IDs")

    def test_reject_full_transcripts_and_raw_paths(self):
        self.reject(lambda r: r[0].update(transcript="anything"), "unexpected fields")
        self.reject(lambda r: r[0]["timebase"].update(media_path="clip.mp4"), "unexpected fields")
        self.reject(lambda r: r[0]["question_context"].update(evidence_ref="https://private.example/foo"), "preceding question")

    def test_cli_requires_explicit_non_synthetic_local_declaration(self):
        transformed = json.loads(json.dumps(self.rows).replace("SYNTHETIC_", "SCRIPTED_")
                                 .replace('"source_kind": "synthetic"', '"source_kind": "authorized_local"'))
        # Still wholly invented; only exercising the declaration path.
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trial.jsonl"
            path.write_text("".join(json.dumps(r)+"\n" for r in transformed), encoding="utf-8")
            args = [sys.executable, "-m", "veritaslab.scripted_scenes", "--catalog", str(CATALOG),
                    "--annotations", str(path)]
            no = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(no.returncode, 0)
            self.assertIn("--authorized-local-copy", no.stderr)
            yes = subprocess.run(args+["--authorized-local-copy"], cwd=ROOT, capture_output=True, check=True, text=True)
            self.assertEqual(json.loads(yes.stdout)["real_factuality_eligible"], 0)

    def test_catalog_duplicates_and_version(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "catalog.json"
            catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
            catalog["techniques"].append(copy.deepcopy(catalog["techniques"][0]))
            path.write_text(json.dumps(catalog), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate technique ID"):
                load_catalog(path)
            catalog["techniques"].pop()
            catalog["catalog_version"] = "2.0.0"
            path.write_text(json.dumps(catalog), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported catalog"):
                load_catalog(path)

    def test_malformed_catalog_cannot_admit_unknown_technique(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "catalog.json"
            catalog = {"schema_version": 1, "catalog_version": "1.0.0",
                       "techniques": [{"technique_id": "EK-UNKNOWN"}]}
            path.write_text(json.dumps(catalog), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "catalog: expected exactly"):
                load_catalog(path)
            # Even a complete catalog with a malformed entry must be rejected.
            catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
            catalog["techniques"][0].pop("sources")
            path.write_text(json.dumps(catalog), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "technique: expected exactly"):
                load_catalog(path)

    def test_cli_with_actual_catalog(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "out.jsonl"
            command = [sys.executable, "-m", "veritaslab.scripted_scenes", "--catalog", str(CATALOG),
                       "--annotations", str(FIXTURE), "--observable-export", str(out)]
            result = subprocess.run(command, cwd=ROOT, capture_output=True, check=True, text=True)
            self.assertEqual(result.stdout, (ROOT / "datasets/scripted-v1/synthetic-report.json").read_text(encoding="utf-8"))
            self.assertEqual(len(read_jsonl(out)), 4)
            manifest = out.with_name(out.name + ".manifest.json")
            self.assertEqual(manifest.read_text(encoding="utf-8"), result.stdout)
            report = json.loads(result.stdout)
            self.assertEqual(report["input_sha256"]["catalog"],
                             hashlib.sha256(CATALOG.read_bytes()).hexdigest())
            self.assertEqual(report["observable_export_sha256"],
                             hashlib.sha256(out.read_bytes()).hexdigest())
            again = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(again.returncode, 0)  # no overwrite
            self.assertEqual(manifest.read_text(encoding="utf-8"), result.stdout)
            out.unlink()
            collision = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
            self.assertNotEqual(collision.returncode, 0)
            self.assertFalse(out.exists())  # no orphan export without its manifest
            self.assertEqual(manifest.read_text(encoding="utf-8"), result.stdout)


if __name__ == "__main__":
    unittest.main()
