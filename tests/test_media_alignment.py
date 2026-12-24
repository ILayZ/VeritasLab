"""Media provenance and time-alignment tests without any network/model calls."""
import json
import shutil
import subprocess
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from veritaslab import media_alignment as m


class MediaAlignment(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.audio = self.directory / "fixture.wav"
        with wave.open(str(self.audio), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(bytes(8000 * 2 * 4))  # silence, not a real recording
        self.cues = self.directory / "cues.json"
        self.phrase = self.directory / "phrase.txt"
        self.phrase.write_text("A synthetic test", encoding="utf-8")
        self.base = [{"start_ms": 100, "end_ms": 500, "track": "one", "text": "A synthetic"},
                     {"start_ms": 510, "end_ms": 900, "track": "one", "text": "test"}]
        self.write_cues(self.base)

    def write_cues(self, cues, source_sha=None):
        self.cues.write_text(json.dumps({"schema_version": 1, "media_sha256": source_sha or m.digest(self.audio),
                                        "cues": cues}), encoding="utf-8")

    def align(self, **kw):
        args = dict(media_path=self.audio, media_sha=m.digest(self.audio),
                    cues_path=self.cues, cues_sha=m.digest(self.cues),
                    phrase_path=self.phrase, rights="user-authorized", target_track="one")
        args.update(kw)
        return m.align_caption(**args)

    def test_inventory(self):
        r = m.validate_inventory()
        self.assertEqual(r["development_candidates"], 25)
        self.assertEqual(r["historical_coordinate_rows_checked"], 6)
        self.assertEqual(r["recordings_verified"], 0)
        self.assertEqual(r["speech_intervals_verified"], 0)

    def test_committed_report_cannot_drift(self):
        media = self.directory / "media-v1"
        shutil.copytree(m.MEDIA, media)
        path = media / "inventory-report.json"
        report = m.read_json(path)
        for drift in (dict(report, development_candidates=24),
                      dict(report, recordings_verified=False)):
            path.write_text(json.dumps(drift))
            with self.assertRaisesRegex(ValueError, "committed inventory report"):
                m.validate_inventory(media=media)

    def test_frozen_inventory_inconsistent_ids_or_missing_fields(self):
        media = self.directory / "media-v1"
        shutil.copytree(m.MEDIA, media)
        manifest = m.read_json(media / "manifest.json")
        del manifest["schema_version"]
        (media / "manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "frozen inventory input"):
            m.validate_inventory(media=media)
        # Simulate a pinned audit dataset that lacks one evidence row.
        original_rows = m.rows
        with patch.object(m, "rows", side_effect=lambda path:
                          original_rows(path)[:-1] if path.name == "audit.jsonl"
                          else original_rows(path)):
            with self.assertRaisesRegex(ValueError, "IDs differ"):
                m.validate_inventory()

    def test_missing_directory_and_duration_errors(self):
        with self.assertRaises(ValueError):
            m.verify_historical(self.directory / "missing")
        with self.assertRaises(ValueError):
            m.duration_ms(self.directory / "missing.wav")
        video = self.directory / "fixture.mkv"
        video.write_bytes(b"synthetic invalid container")
        for err in (FileNotFoundError("missing ffprobe"),
                    subprocess.CalledProcessError(1, ["ffprobe"]),
                    subprocess.TimeoutExpired(["ffprobe"], 30)):
            with patch.object(m.subprocess, "run", side_effect=err):
                with self.assertRaisesRegex(ValueError, "cannot determine duration"):
                    m.duration_ms(video)
        with patch.object(m.subprocess, "run", return_value=subprocess.CompletedProcess(
                [], 0, stdout=b'{"format":{"duration":"bad"}}')):
            with self.assertRaisesRegex(ValueError, "cannot determine duration"):
                m.duration_ms(video)

    def test_verified_hash_only_not_alignment(self):
        result = m.verify_historical(self.directory)
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["hash_matches"], 0)
        self.assertEqual(len(result["checks"]), 13)
        self.assertEqual(result["speech_intervals_verified"], 0)
        (self.directory / "wsj.mkv").write_bytes(b"not original")
        r = m.verify_historical(self.directory)
        self.assertEqual(next(x for x in r["checks"] if x["filename"] == "wsj.mkv")["status"], "hash_mismatch")

    def test_cue_candidate_exact_bounds_not_speech_proof(self):
        result = self.align()
        self.assertEqual(result["status"], "caption_candidate")
        self.assertEqual((result["start_ms"], result["end_ms"]), (100, 900))
        self.assertFalse(result["speech_interval_verified"])
        self.assertEqual(result["duration_ms"], 4000)

    def test_unmatched_and_ambiguous_never_return_exact_offsets(self):
        self.write_cues(self.base + [{"start_ms": 1000, "end_ms": 1600,
                                      "track": "one", "text": "A synthetic test"}])
        result = self.align()
        self.assertEqual(result["status"], "ambiguous")
        self.assertIsNone(result["start_ms"])
        self.assertIsNone(result["end_ms"])
        self.write_cues([self.base[0], dict(self.base[1], track="two")])
        self.assertEqual(self.align()["status"], "not_found")
        self.write_cues([self.base[0], dict(self.base[1], start_ms=2000, end_ms=2500)])
        self.assertEqual(self.align()["status"], "not_found")

    def test_wrong_hash_and_unbound_cue_file(self):
        with self.assertRaises(ValueError):
            self.align(media_sha="0" * 64)
        with self.assertRaises(ValueError):
            self.align(cues_sha="0" * 64)
        with self.assertRaises(ValueError):
            self.align(rights="unknown")
        self.write_cues(self.base, source_sha="0" * 64)
        with self.assertRaises(ValueError):
            self.align()

    def test_malformed_or_overlapping_cues(self):
        for cue in [dict(self.base[1], start_ms=499), dict(self.base[1], end_ms=4001),
                    dict(self.base[1], start_ms=True), dict(self.base[1], track=None)]:
            self.write_cues([self.base[0], cue])
            with self.assertRaises(ValueError):
                self.align()


if __name__ == "__main__":
    unittest.main()
