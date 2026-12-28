"""Only fabricated geometric video and test tones; no real media or network."""
from decimal import Decimal
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from veritaslab import media_qc as q


class PureChecks(unittest.TestCase):
    def test_ci_requires_both_decoders(self):
        if os.environ.get("GITHUB_ACTIONS") == "true":
            self.assertTrue(shutil.which("ffmpeg"))
            self.assertTrue(shutil.which("ffprobe"))

    def test_strict_source_clock(self):
        for value in ("end", "", "2:61", "0:01:99", "-1:20", "00:20:NaN", "1.5"):
            with self.subTest(value=value):
                self.assertIsNone(q.source_seconds(value))
        self.assertEqual(q.source_seconds("1:01:01.25"), Decimal("3661.25"))
        self.assertEqual(q.source_seconds("80:00"), Decimal("4800"))

    def test_duration_and_av_threshold_equality(self):
        row = dict(container_duration_s=Decimal("3"), video_start_s=Decimal("0"),
                   video_duration_s=Decimal("2"), audio_start_s=Decimal(".25"),
                   audio_duration_s=Decimal("2"))
        flags = set()
        q.add_interval_flags(row, flags, "0:00", "0:02")
        q.add_stream_gap_flags(row, flags)
        self.assertEqual(flags, set())
        self.assertEqual(row["av_end_gap_s"], Decimal(".25"))
        row["audio_start_s"] = Decimal(".250001")
        row["container_duration_s"] = Decimal("3.000001")
        q.add_interval_flags(row, flags, "0:00", "0:02")
        q.add_stream_gap_flags(row, flags)
        self.assertEqual(flags, {"duration_vs_source_span_gt_1s", "av_start_gap_gt_250ms", "av_end_gap_gt_250ms"})

    def test_unknown_not_zero_and_invalid_intervals(self):
        row = dict(container_duration_s=Decimal(3), video_start_s=None, audio_start_s=Decimal(0))
        flags = set()
        q.add_stream_gap_flags(row, flags)
        q.add_interval_flags(row, flags, "0:03", "0:02")
        self.assertEqual(flags, {"av_start_unknown", "av_end_unknown", "source_interval_invalid"})
        self.assertNotIn("av_start_gap_s", row)
        self.assertNotIn("source_span_s", row)
        for value in ("NaN", "Infinity", "", None, True):
            self.assertIsNone(q.finite_decimal(value))

    def test_manifest_strict_columns_and_duplicates(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"manifest.csv"
            head = "pair,clip_sha256,source,start,end,language\n"
            row = "synthetic," + "1"*64 + ",synthetic-source,0:00,0:02,en\n"
            p.write_text(head + row + row)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                q.read_manifest(p)
            p.write_text(head.rstrip()+" ,label\n"+row)
            with self.assertRaisesRegex(ValueError, "label-free"):
                q.read_manifest(p)

    def test_rgb_jump_screen_is_not_identity(self):
        row, flags = {}, set()
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td)/"frames.raw"
            raw.write_bytes(bytes(q.FRAME_BYTES) + bytes([255])*q.FRAME_BYTES)
            q._video_metrics(raw, row, flags)
        self.assertEqual(row["decoded_primary_video_frames"], 2)
        self.assertEqual(row["high_frame_jump_count"], 1)
        self.assertIn("possible_edit_or_camera_motion", flags)
        self.assertTrue(row["video_decode_ok"])

    def test_progress_duration_shortage_and_unknown(self):
        row = dict(video_decode_ok=True, video_duration_s=Decimal(2))
        flags = set()
        q._video_progress_coverage(b"out_time_us=1750000\nprogress=end\n", row, flags)
        self.assertEqual(flags, set())
        q._video_progress_coverage(b"out_time_us=1749999\nprogress=end\n", row, flags)
        self.assertIn("video_decode_duration_short", flags)
        self.assertFalse(row["video_decode_ok"])
        row, flags = dict(video_decode_ok=True), set()
        q._video_progress_coverage(b"out_time_us=N/A\nprogress=end\n", row, flags)
        self.assertIn("video_decode_timeline_unverified", flags)

    def test_raw_frame_truncation_and_declared_count(self):
        with tempfile.TemporaryDirectory() as td:
            raw = Path(td)/"frames.raw"
            raw.write_bytes(bytes(q.FRAME_BYTES-1))
            row, flags = {}, set()
            q._video_metrics(raw, row, flags)
            self.assertIn("video_decode_empty", flags)
            raw.write_bytes(bytes(q.FRAME_BYTES))
            row, flags = {"reported_primary_video_frames": 2}, set()
            q._video_metrics(raw, row, flags)
            self.assertEqual(row["frame_count_metadata_difference"], 1)
            self.assertTrue(row["video_decode_ok"])
            # Metadata count may include non-displayable edit-list packets.
            # Exact independent decode agreement must not be a false failure.
            with patch.object(q, "_count_frames", return_value=1):
                q._verify_video_count(raw, 0, 30, row, flags)
            self.assertEqual(flags, set())
            self.assertEqual(row["frame_count_recheck_status"], "decoded_counts_agree_metadata_differs")
            self.assertTrue(row["video_decode_ok"])
            with patch.object(q, "_count_frames", return_value=2):
                q._verify_video_count(raw, 0, 30, row, flags)
            self.assertIn("video_decode_frame_count_disagrees", flags)
            self.assertFalse(row["video_decode_ok"])
            flags.clear()
            row["video_decode_ok"] = True
            with patch.object(q, "_count_frames", side_effect=subprocess.TimeoutExpired("synthetic", 1)):
                q._verify_video_count(raw, 0, 30, row, flags)
            self.assertEqual(flags, {"video_frame_count_recheck_unavailable"})
            self.assertEqual(row["frame_count_recheck_status"], "unavailable")


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "local ffmpeg/ffprobe needed")
class SyntheticMedia(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.normal = cls.root/"normal.mp4"
        cls.short_audio = cls.root/"short-audio.mp4"
        cls.cover = cls.root/"cover.png"
        cls.cover_only = cls.root/"cover-only.mp4"
        cls.with_cover = cls.root/"with-cover.mp4"
        cls.edit_list = cls.root/"edit-list.mp4"

        def create(*args):
            subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "1",
                            "-filter_threads", "1", "-y", *map(str, args)],
                           check=True, capture_output=True, timeout=30)
        for path, audio_s in ((cls.normal, "2"), (cls.short_audio, "1")):
            create("-f", "lavfi", "-i", "testsrc2=size=128x72:rate=10:duration=2",
                   "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=8000:duration={audio_s}",
                   "-c:v", "mpeg4", "-c:a", "aac", "-movflags", "+faststart", path)
        preroll = cls.root/"preroll.mp4"
        create("-f", "lavfi", "-i", "testsrc2=size=128x72:rate=10:duration=4",
               "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=8000:duration=4",
               "-c:v", "mpeg4", "-g", "40", "-c:a", "aac", preroll)
        create("-ss", "0.6", "-i", preroll, "-t", "2", "-c", "copy", cls.edit_list)
        create("-f", "lavfi", "-i", "color=c=red:s=64x64", "-frames:v", "1", "-c:v", "png", "-threads", "1", cls.cover)
        create("-i", cls.normal, "-i", cls.cover, "-map", "0:v:0", "-map", "0:a:0", "-map", "1:v:0",
               "-c", "copy", "-disposition:v:1", "attached_pic", cls.with_cover)
        create("-i", cls.normal, "-i", cls.cover, "-map", "0:a:0", "-map", "1:v:0",
               "-c", "copy", "-disposition:v:0", "attached_pic", cls.cover_only)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.dir = Path(self.temp.name)
        self.media = self.dir/"media"
        self.media.mkdir()
        self.manifest = self.dir/"manifest.csv"
        self.output = self.dir/"qc.csv"

    def write_manifest(self, hashes, start="0:00", end="0:02"):
        with self.manifest.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pair", "clip_sha256", "source", "start", "end", "language"])
            for h in hashes:
                w.writerow(["synthetic-pair", h, "https://not-fetched.invalid/synthetic-source", start, end, "en"])

    def copy(self, source, name="fixture.mp4"):
        path = self.media/name
        shutil.copyfile(source, path)
        return q.digest(path)

    def audit(self, **kw):
        return q.audit(self.manifest, self.output, media_dir=self.media, **kw)

    def test_entry_point_good_decode_exposes_no_private_context(self):
        h = self.copy(self.normal)
        self.write_manifest([h])
        proc = subprocess.run([sys.executable, "-m", "veritaslab.media_qc",
                               "--manifest", str(self.manifest), "--media-dir", str(self.media),
                               "--output", str(self.output)], capture_output=True, text=True, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        s = json.loads(proc.stdout)
        self.assertEqual(s["rows"], 1)
        self.assertEqual(s["semantic_alignment_verified"], 0)
        raw = self.output.read_text()
        self.assertNotIn("synthetic-source", raw)
        self.assertNotIn("synthetic-pair", raw)
        self.assertNotIn("fixture.mp4", raw)
        r = next(csv.DictReader(raw.splitlines()))
        self.assertEqual(r["clip_sha256"], h)
        self.assertEqual(r["measured_sha256"], h)
        self.assertEqual(r["video_decode_ok"], "True")
        self.assertEqual(r["audio_decode_ok"], "True")
        self.assertEqual(r["semantic_alignment_verified"], "False")
        self.assertEqual(r["eligibility_assessed"], "False")
        self.assertEqual(stat.S_IMODE(self.output.stat().st_mode), 0o600)
        # FFmpeg 6 reports last frame PTS (1.9s at 10 fps) and FFmpeg 7
        # may report the end of that frame (2.0s). Both cover the full clip.
        self.assertLessEqual(abs(Decimal(r["decoded_video_timeline_s"]) - Decimal("2")), Decimal("0.25"))
        with self.assertRaisesRegex(ValueError, "overwrite"):
            self.audit()

    def test_duplicate_media_bytes_flagged(self):
        h = self.copy(self.normal)
        self.copy(self.normal, "copy.mp4")
        self.write_manifest([h])
        row = self.audit()[0]
        self.assertEqual(row["matching_media_count"], 2)
        self.assertIn("duplicate_media_bytes", row["flags"])
        self.assertEqual(row["status"], "integrity_failed")

    def test_expected_hash_missing(self):
        self.copy(self.normal)
        self.write_manifest(["0"*64])
        r = self.audit()[0]
        self.assertEqual(r["flags"], "media_hash_missing")
        self.assertNotIn("video_decode_ok", r)
        self.assertNotIn("measured_sha256", r)

    def test_truncated_faststart_video_not_passed(self):
        # Keep header/moov; amputate payload. Expected hash intentionally
        # binds to truncated file so successful hashing cannot imply intact media.
        path = self.media/"trunc.mp4"
        raw = self.normal.read_bytes()
        path.write_bytes(raw[:len(raw)//2])
        self.write_manifest([q.digest(path)])
        r = self.audit()[0]
        self.assertEqual(r["status"], "integrity_failed")
        self.assertTrue(set(r["flags"].split(";")) & q.INTEGRITY_FLAGS)
        self.assertFalse(r.get("video_decode_ok", False) and r.get("audio_decode_ok", False))

    def test_attached_cover_not_second_moving_video(self):
        h = self.copy(self.with_cover)
        self.write_manifest([h])
        r = self.audit()[0]
        self.assertEqual(r["video_stream_count"], 2)
        self.assertEqual(r["attached_picture_count"], 1)
        self.assertEqual(r["moving_video_stream_count"], 1)
        self.assertNotIn("multiple_moving_video_streams_review", r["flags"])
        self.assertTrue(r["video_decode_ok"])
        self.assertTrue(r["audio_decode_ok"])

    def test_cover_only_not_moving_video(self):
        h = self.copy(self.cover_only)
        self.write_manifest([h])
        r = self.audit()[0]
        self.assertEqual(r["attached_picture_count"], 1)
        self.assertEqual(r["moving_video_stream_count"], 0)
        self.assertIn("no_moving_video_stream", r["flags"])
        self.assertFalse(r["video_decode_ok"])
        self.assertTrue(r["audio_decode_ok"])

    def test_actual_edit_list_preroll_not_false_integrity_failure(self):
        h = self.copy(self.edit_list)
        self.write_manifest([h])
        r = self.audit()[0]
        self.assertGreater(r["reported_primary_video_frames"], r["decoded_primary_video_frames"])
        self.assertEqual(r["independent_ffprobe_decoded_frames"], r["decoded_primary_video_frames"])
        self.assertEqual(r["frame_count_recheck_status"], "decoded_counts_agree_metadata_differs")
        self.assertTrue(r["video_decode_ok"])
        self.assertTrue(r["audio_decode_ok"])
        self.assertNotEqual(r["status"], "integrity_failed")

    def test_real_av_stream_duration_mismatch(self):
        h = self.copy(self.short_audio)
        self.write_manifest([h])
        r = self.audit()[0]
        self.assertTrue(r["video_decode_ok"])
        self.assertTrue(r["audio_decode_ok"])
        self.assertIn("av_end_gap_gt_250ms", r["flags"])
        self.assertGreater(r["av_end_gap_s"], Decimal(".25"))

    def test_wrong_expected_source_duration_and_malformed_interval(self):
        h = self.copy(self.normal)
        self.write_manifest([h], end="0:04")
        r = self.audit()[0]
        self.assertIn("duration_vs_source_span_gt_1s", r["flags"])
        self.output.unlink()
        self.write_manifest([h], start="garbled")
        r = self.audit()[0]
        self.assertIn("source_interval_invalid", r["flags"])
        self.assertNotIn("source_span_s", r)

    def test_archive_selection_without_label_or_path_leakage(self):
        archive = self.dir/"synthetic.zip"
        h = q.digest(self.normal)
        with zipfile.ZipFile(archive, "w") as z:
            z.write(self.normal, "Video/synthetic-label-clue.mp4")
            z.writestr("Transcripts/synthetic.txt", "not read")
        self.write_manifest([h])
        rows = q.audit(self.manifest, self.output, archive=archive,
                       expected_archive_sha256=q.digest(archive))
        self.assertEqual(rows[0]["archive_sha256"], q.digest(archive))
        self.assertTrue(rows[0]["video_decode_ok"])
        self.assertNotIn("synthetic-label-clue", self.output.read_text())
        self.output.unlink()
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            q.audit(self.manifest, self.output, archive=archive,
                    expected_archive_sha256="0"*64)
        self.assertFalse(self.output.exists())

    def test_zip_unsafe_or_symlink_member_rejected(self):
        archive = self.dir/"synthetic.zip"
        self.write_manifest([q.digest(self.normal)])
        for member in ("Video/../unsafe.mp4", "Video/link.mp4"):
            with zipfile.ZipFile(archive, "w") as z:
                info = zipfile.ZipInfo(member)
                if member.endswith("link.mp4"):
                    info.create_system = 3
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                z.writestr(info, b"synthetic")
            with self.assertRaises(ValueError):
                q.audit(self.manifest, self.output, archive=archive)
            self.assertFalse(self.output.exists())

    def test_decode_timeout_is_not_silently_clean(self):
        h = self.copy(self.normal)
        self.write_manifest([h])
        with patch.object(q, "_decode", side_effect=subprocess.TimeoutExpired("synthetic", 1)):
            r = self.audit()[0]
        self.assertEqual(r["status"], "integrity_failed")
        self.assertIn("video_decode_timeout", r["flags"])
        self.assertIn("audio_decode_timeout", r["flags"])


if __name__ == "__main__":
    unittest.main()
