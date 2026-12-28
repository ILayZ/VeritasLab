"""Generated frames and generated lossless video only; no RLT footage."""
import dataclasses
from fractions import Fraction
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile
import sys
import unittest
import weakref

from veritaslab import rlt_visual as v
from veritaslab.rlt_visual_stream import Decoded, decode_gray, decoder_receipt, file_digest, prepare_streams


def metadata(i, **kwargs):
    return dataclasses.replace(v.Clip(str(i), f"s{i}", f"c{i}", f"r{i}",
        hashlib.sha256(str(i).encode()).hexdigest(), "witness", 7000, ()), **kwargs)


def raw(pts, n):
    return Decoded(pts, 8, 8, bytes((i+n)%256 for i in range(64)))


def reviewed(c, slot, d):
    return v.Frame(d.at_ms, d.pixels(), (v.Box(2,2,6,6),),
                   (v.Box(0,6,8,8),), True, True, True)


class StreamChecks(unittest.TestCase):
    def run_stream(self, clips, frames, review=reviewed):
        return prepare_streams(clips, lambda c: iter(frames[c.id]), review,
                               min_transitions=1, min_fraction=0)

    def test_exact_grid_matches_legacy_and_every_frame_hashed(self):
        c = metadata(1)
        origin = Fraction(1001,3)
        f = [raw(origin+x,i) for i,x in enumerate((0,0,199,200,399,600,2000))]
        seen = []
        def review(c, slot, d):
            seen.append(slot)
            return reviewed(c, slot, d)
        s = self.run_stream([c], {c.id:f}, review)
        p = v.prepare([dataclasses.replace(c,frames=tuple(reviewed(c,0,d) for d in f))],
                      min_transitions=1,min_fraction=0)
        self.assertEqual(s,p)
        self.assertEqual(seen,[0,1,3,10])
        self.assertEqual(s.transitions[0],(1,10))

    def test_unsampled_difference_prevents_false_exact_duplicate(self):
        a,b = metadata(1), metadata(2)
        x = [raw(0,1),raw(40,2),raw(200,3)]
        y = [raw(0,1),raw(40,99),raw(200,3)]
        p = self.run_stream([a,b],{a.id:x,b.id:y})
        self.assertEqual(len(p.rows),2)
        self.assertEqual(p.groups["pixel_overlap"][0],p.groups["pixel_overlap"][1])
        self.assertNotEqual(p.groups["component"][0],p.groups["component"][1])

    def test_full_sequence_duplicates_preserve_conflict_and_bridge(self):
        a = metadata(1)
        b = metadata(2,speaker=a.speaker,case=a.case,source=a.source)
        x = [raw(0,1),raw(40,2),raw(200,3)]
        p = self.run_stream([a,b],{a.id:x,b.id:x})
        self.assertEqual(len(p.rows),1)
        self.assertEqual(list(p.exclusions.values()),["exact_duplicate"])
        b = dataclasses.replace(b,speaker="different")
        p = self.run_stream([a,b],{a.id:x,b.id:x})
        self.assertEqual(p.exclusions,{0:"duplicate_metadata_conflict",1:"duplicate_metadata_conflict"})
        self.assertEqual(p.groups["component"][0],p.groups["component"][1])

    def test_bad_pts_retained_in_hash_groups_but_quarantined(self):
        clips = [metadata(i) for i in range(4)]
        frames = { "0":[raw(None,0),raw(200,1)], "1":[raw(0,2),raw(-1,3)],
                   "2":[raw(0,4),raw(7000,5)], "3":[raw(0,6),raw(200,7)] }
        p = self.run_stream(clips,frames)
        self.assertEqual(p.exclusions,{0:"missing_pts",1:"decreasing_pts",2:"out_of_clip_pts"})
        self.assertEqual([r.index for r in p.rows],[3])

    def test_unreviewed_target_never_accepted(self):
        c = metadata(1)
        x = [raw(0,1),raw(200,2)]
        p = self.run_stream([c],{c.id:x},
             lambda c,s,d:dataclasses.replace(reviewed(c,s,d),target_reviewed=False))
        self.assertEqual(p.exclusions,{0:"target_unreviewed"})
        with self.assertRaisesRegex(ValueError,"changed decoded"):
            self.run_stream([c],{c.id:x},
               lambda c,s,d:dataclasses.replace(reviewed(c,s,d),at_ms=99))

    def test_previous_clip_frames_are_released_before_next_decode(self):
        clips = [metadata(i) for i in range(3)]
        refs = []
        def review(c,s,d):
            f = reviewed(c,s,d)
            refs.append(weakref.ref(f))
            return f
        def decode(c):
            self.assertTrue(all(r() is None for r in refs))
            for j in range(11):
                yield raw(j*40,int(c.id)*20+j)
        p = prepare_streams(clips,decode,review,min_transitions=1,min_fraction=0)
        self.assertEqual(len(p.rows),3)
        self.assertEqual(len(refs),9)
        self.assertTrue(all(r() is None for r in refs))

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_decoder_preserves_variable_pts_and_nonzero_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"invented-vfr.mkv"
            original = [raw(i*40, i) for i in range(10)]
            subprocess.run(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","gray",
                            "-s","8x8","-r","25","-i","pipe:0",
                            "-vf","setpts=PTS+25+if(gte(N\\,5)\\,10\\,0)", "-fps_mode","passthrough",
                            "-c:v","ffv1",str(path)],
                           input=b"".join(d.gray for d in original), check=True)
            out = list(decode_gray(path, expected_sha=file_digest(path), expected_end_ms=1800))
            self.assertEqual([d.at_ms for d in out],
                             [1000+i*40+(400 if i>=5 else 0) for i in range(10)])
            self.assertEqual([d.gray for d in out],[d.gray for d in original])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_real_decoder_on_generated_lossless_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"invented.mkv"
            original = [raw(i*40, i) for i in range(26)]
            subprocess.run(["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","gray",
                            "-s","8x8","-r","25","-i","pipe:0","-c:v","ffv1",str(path)],
                           input=b"".join(d.gray for d in original), check=True)
            sha = file_digest(path)
            with self.assertRaisesRegex(ValueError, "endpoint unavailable"):
                list(decode_gray(path, expected_sha=sha))
            receipt = decoder_receipt()
            self.assertEqual(len(receipt["ffmpeg"]["sha256"]), 64)
            self.assertIn("ffmpeg version", receipt["ffmpeg"]["version"])
            with self.assertRaisesRegex(ValueError, "receipt mismatch"):
                list(decode_gray(path, expected_sha=sha, expected_decoder={}))
            decoded = list(decode_gray(path,expected_sha=sha,
                                       expected_end_ms=1040, expected_decoder=receipt))
            self.assertEqual(decoded,original)
            c = metadata(1,digest=sha,duration_ms=1040)
            p = prepare_streams([c],lambda _:decode_gray(path,expected_sha=sha,expected_end_ms=1040),reviewed,
                                min_transitions=1,min_fraction=0)
            self.assertEqual(p.transitions[0],(5,5))
            with self.assertRaisesRegex(ValueError,"digest mismatch"):
                list(decode_gray(path,expected_sha="0"*64))


    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg unavailable")
    def test_h264_bframes_corrupt_tail_and_zero_exit_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"clean.mp4"
            encoders = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"],
                                      check=True, capture_output=True, text=True)
            if " libx264 " not in encoders.stdout:
                self.skipTest("FFmpeg libx264 encoder unavailable")
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "testsrc2=s=160x90:r=25:d=10", "-c:v", "libx264",
                            "-bf", "3", "-movflags", "+faststart", str(path)], check=True)
            sha = file_digest(path)
            clean = list(decode_gray(path, expected_sha=sha))
            self.assertEqual([frame.at_ms for frame in clean], list(range(0,10000,40)))

            corrupt = Path(tmp)/"corrupt.mp4"
            content = bytearray(path.read_bytes())
            at = len(content)*60//100
            for i in range(at, at+300):
                content[i] ^= 0x5a
            corrupt.write_bytes(content)
            with self.assertRaises((ValueError, RuntimeError, subprocess.CalledProcessError)):
                list(decode_gray(corrupt, expected_sha=file_digest(corrupt)))

            # Simulate the reported FFmpeg 6.1.1 exit-0 failure independently
            # of which actual FFmpeg release and encoder implementation CI has.
            wrapper = Path(tmp)/"decoder-zero-exit"
            wrapper.write_text(f"#!{sys.executable}\n"
                "import subprocess, sys\n"
                f"subprocess.run([{shutil.which('ffmpeg')!r}, *sys.argv[1:]], check=True)\n"
                "print('[decoder] [error] corrupt decoded frame', file=sys.stderr)\n")
            wrapper.chmod(0o700)
            with self.assertRaisesRegex(ValueError, "ffmpeg reported a decode error"):
                list(decode_gray(path, expected_sha=sha, ffmpeg=wrapper))

            # An independently frozen endpoint cannot be overridden by the
            # shorter last decoded bin; reject even with perfectly clean logs.
            with self.assertRaisesRegex(ValueError, "decoded tail"):
                list(decode_gray(path, expected_sha=sha, expected_end_ms=15000))

            # Simulate silent loss relative to selected-stream metadata,
            # while preserving genuine clean FFmpeg output and exit status.
            probe = Path(tmp)/"probe-longer-stream"
            probe.write_text(f"#!{sys.executable}\n"
                "import json, subprocess, sys\n"
                f"r = subprocess.run([{shutil.which('ffprobe')!r}, *sys.argv[1:]], "
                "check=True, capture_output=True)\n"
                "p = json.loads(r.stdout)\n"
                "p['streams'][0]['duration_ts'] *= 2\n"
                "print(json.dumps(p))\n")
            probe.chmod(0o700)
            with self.assertRaisesRegex(ValueError, "decoded tail"):
                list(decode_gray(path, expected_sha=sha, ffprobe=probe))


if __name__ == "__main__":
    unittest.main()
