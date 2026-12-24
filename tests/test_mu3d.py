"""MU3D intake tests use synthetic byte stubs only, never actual recordings."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from veritaslab import mu3d


class MU3D(unittest.TestCase):
    def setUp(self):
        for candidate in (tempfile.gettempdir(), "/dev/shm", str(Path.home())):
            try:
                mu3d.private_path(candidate)
                self.temp = tempfile.TemporaryDirectory(dir=candidate)
                break
            except (ValueError, OSError):
                continue
        else:
            self.fail("No writable temporary directory outside Git worktrees")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.media = self.root / "media"
        self.media.mkdir()
        self.key = self.root / "secret.key"
        self.key.write_bytes(bytes(range(32)))  # synthetic fixed key, not for real data
        self.key.chmod(0o600)
        self.codebook = self.root / "normalization.csv"
        self.rows = []
        for i in range(80):
            speaker = f"synthetic_{i:03d}"
            for veracity, valence in mu3d.CONDITIONS:
                filename = f"{speaker}-{veracity}-{valence}.avi"
                (self.media / filename).write_bytes(("SYNTHETIC STUB " + filename).encode())
                self.rows.append([speaker, veracity, valence, filename])
        self.save()

    def save(self, header=mu3d.COLUMNS):
        with self.codebook.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(self.rows)

    def intake(self, name="out", **kwargs):
        return mu3d.intake(codebook=self.codebook, media_root=self.media,
                           key_file=self.key, output=self.root / name,
                           mode=kwargs.pop("mode", "synthetic"), **kwargs)

    def load(self, filename, name="out"):
        return [json.loads(s) for s in (self.root / name / filename).read_text().splitlines()]

    def test_cli_complete_and_balanced_private_projection(self):
        command = [sys.executable, "-m", "veritaslab.mu3d", "--synthetic",
                   "--codebook", str(self.codebook), "--media-root", str(self.media),
                   "--key-file", str(self.key), "--output", str(self.root / "out")]
        run = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        report = json.loads((self.root / "out" / "audit.json").read_text())
        self.assertEqual(report["status"], "structural_checks_passed")
        self.assertFalse(report["integration_complete"])
        self.assertEqual(report["real_data_audit"], "not_performed_synthetic")
        self.assertEqual(report["observed"], {"speakers": 80, "codebook_rows": 320,
                         "nonempty_media_rows": 320, "unique_media_sha256": 320})
        blind = self.load("blind.jsonl")
        labels = self.load("labels.jsonl")
        media = self.load("media.jsonl")
        self.assertEqual(len(blind), 320)
        self.assertEqual(len(labels), 320)
        self.assertEqual(len(media), 320)
        self.assertEqual({r["id"] for r in blind}, {r["id"] for r in labels})
        self.assertEqual({r["id"] for r in blind}, {r["id"] for r in media})
        self.assertTrue(all(set(r) == {"id", "speaker", "split", "domain", "label_scope"}
                            for r in blind))
        self.assertTrue(all(set(r) == {"id", "instructed_deception", "emotional_valence"}
                            for r in labels))
        self.assertTrue(all(r["label_scope"] == "instructed_deception" for r in blind))
        self.assertTrue(all(r["speaker"].startswith("MUS-") and "synthetic_" not in r["speaker"]
                            for r in blind))
        self.assertEqual(Counter((r["instructed_deception"], r["emotional_valence"])
                                 for r in labels), {(0,"positive"):80, (0,"negative"):80,
                                                    (1,"positive"):80, (1,"negative"):80})
        speakers = defaultdict(set)
        for row in blind:
            speakers[row["speaker"]].add(row["split"])
        self.assertTrue(all(len(s) == 1 for s in speakers.values()))
        self.assertEqual(Counter(next(iter(s)) for s in speakers.values()),
                         {"development": 48, "validation": 16, "test": 16})
        for split, expected in mu3d.SPLITS:
            self.assertEqual(set(report["splits"][split]["cells"].values()), {expected})
            self.assertEqual(report["splits"][split]["clips"], expected * 4)
        for row in media:
            payload = (self.media / row["relative_path"]).read_bytes()
            self.assertEqual(row["sha256"], hashlib.sha256(payload).hexdigest())
            self.assertEqual(row["bytes"], len(payload))
        for name, sha in report["files_sha256"].items():
            file = self.root / "out" / name
            self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), sha)
            if os.name == "posix":
                self.assertEqual(file.stat().st_mode & 0o777, 0o600)
        if os.name == "posix":
            self.assertEqual((self.root / "out").stat().st_mode & 0o777, 0o700)

    def test_identical_key_and_reordered_export_preserve_ids_and_split(self):
        first = self.intake()
        self.rows.reverse()
        self.save()
        second = self.intake("reordered")
        self.assertEqual(first["files_sha256"], second["files_sha256"])
        self.assertNotEqual(first["normalized_codebook_sha256"], second["normalized_codebook_sha256"])
        with self.assertRaises(ValueError):
            self.intake()  # never overwrite an audit
        self.key.write_bytes(b"Z" * 32)
        third = self.intake("other-key")
        self.assertNotEqual(first["files_sha256"]["blind.jsonl"], third["files_sha256"]["blind.jsonl"])

    def test_ambiguous_case_variant_speaker_blocks_split_export(self):
        # Two complete four-condition participants with distinct media bytes;
        # only their IDs differ by case. Exact-string grouping previously
        # returned 80 speakers and placed these aliases in different splits.
        for row in self.rows[4:8]:
            row[0] = "SYNTHETIC_000"
        self.save()
        report = self.intake()
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["observed"]["speakers"], 80)
        self.assertEqual(report["issue_counts"], {"ambiguous_speaker_id": 1})
        self.assertEqual(report["issues"], [{"reason": "ambiguous_speaker_id",
                                             "row": 6, "first_row": 2}])
        self.assertEqual(report["splits"], {})
        self.assertEqual(report["files_sha256"], {})
        self.assertEqual({p.name for p in (self.root / "out").iterdir()}, {"audit.json"})
        self.rows.reverse()
        self.save()
        reordered = self.intake("reordered")
        self.assertEqual(reordered["issue_counts"], report["issue_counts"])
        self.assertEqual(reordered["status"], "blocked")
        self.assertEqual({p.name for p in (self.root / "reordered").iterdir()}, {"audit.json"})

    def test_uniform_uppercase_id_preserves_valid_participant(self):
        # Uppercase identifiers are valid when spelled consistently. Do not
        # normalize or silently merge identifiers used by the private mapping.
        for row in self.rows[:4]:
            row[0] = "SYNTHETIC_000"
        self.save()
        report = self.intake()
        self.assertEqual(report["status"], "structural_checks_passed")
        self.assertEqual(report["issue_counts"], {})
        self.assertEqual(len(self.load("blind.jsonl")), 320)

    def test_missing_file_and_missing_condition_fail_closed(self):
        (self.media / self.rows[0][3]).unlink()
        del self.rows[4]
        self.save()
        report = self.intake()
        self.assertEqual(report["status"], "blocked")
        expected = {"missing_media_file": 1, "missing_condition": 1,
                    "row_count_mismatch": 1, "unmapped_media_file": 1}
        self.assertEqual(report["issue_counts"], expected)
        self.assertEqual({p.name for p in (self.root / "out").iterdir()}, {"audit.json"})

    def test_duplicate_cell_path_and_content_detected(self):
        self.rows[1] = self.rows[0][:]
        self.rows[3][3] = "copy.avi"
        (self.media / "copy.avi").write_bytes((self.media / self.rows[0][3]).read_bytes())
        self.save()
        report = self.intake()
        self.assertEqual(report["status"], "blocked")
        for reason in ("duplicate_condition", "duplicate_media_path", "duplicate_media_content",
                       "duplicate_case_id", "missing_condition"):
            self.assertIn(reason, report["issue_counts"])
        self.assertFalse((self.root / "out" / "blind.jsonl").exists())

    def test_invalid_emotional_label_and_traversal(self):
        self.rows[0][2] = "negation"
        self.rows[1][3] = "../private.avi"
        self.rows[2][3] = "/tmp/outside.avi"
        self.rows[3][3] = r"folder\video.avi"
        self.save()
        report = self.intake()
        self.assertEqual(report["issue_counts"]["invalid_condition"], 1)
        self.assertEqual(report["issue_counts"]["invalid_media_path"], 3)
        self.assertEqual(report["status"], "blocked")

    def test_wrong_schema_and_git_paths_rejected(self):
        self.save((*mu3d.COLUMNS, "participant_transcript"))
        with self.assertRaisesRegex(ValueError, "header"):
            self.intake()
        self.save()
        git = self.root / "repo"
        git.mkdir()
        (git / ".git").mkdir()
        with self.assertRaisesRegex(ValueError, "outside Git"):
            self.intake("repo/out")
        if os.name == "posix":
            self.key.chmod(0o644)
            with self.assertRaisesRegex(ValueError, "permissions"):
                self.intake()

    def test_authorized_mapping_is_still_not_an_independent_audit(self):
        with self.assertRaisesRegex(ValueError, "original local workbook"):
            self.intake(mode="authorized_local_copy")
        original = self.root / "dummy.xlsx"
        original.write_bytes(b"SYNTHETIC ORIGINAL WORKBOOK STUB")
        with self.assertRaisesRegex(ValueError, "ethics-board"):
            self.intake(mode="authorized_local_copy", original_codebook=original)
        report = self.intake(mode="authorized_local_copy", original_codebook=original,
                             ethics_approved=True)
        self.assertEqual(report["status"], "structural_checks_passed")
        self.assertEqual(report["real_data_audit"], "independent_review_required")
        self.assertFalse(report["integration_complete"])
        self.assertEqual(report["original_workbook_sha256"],
                         hashlib.sha256(original.read_bytes()).hexdigest())

    def test_symlink_and_empty_media_rejected(self):
        target = self.root / "elsewhere.avi"
        target.write_bytes(b"STUB NOT PART OF MEDIA ROOT")
        path = self.media / self.rows[0][3]
        path.unlink()
        try:
            path.symlink_to(target)
        except (OSError, NotImplementedError):
            self.skipTest("symlink not available")
        (self.media / self.rows[1][3]).write_bytes(b"")
        report = self.intake()
        self.assertEqual(report["issue_counts"]["unsafe_media_path"], 1)
        self.assertEqual(report["issue_counts"]["empty_media_file"], 1)
        self.assertEqual(report["status"], "blocked")


if __name__ == "__main__":
    unittest.main()
