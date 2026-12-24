import copy
import hashlib
import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
import tempfile
import unittest
import wave

from veritaslab import audio, audio_archive

DIGEST = "1" * 64
WORDS_DIGEST = "2" * 64


def turn(id="turn", sha=DIGEST, start=0, end=2800, **changes):
    return dict({
        "id":id,"speaker":"S1","group_id":"T1","split":"development",
        "role":"target","media_sha256":sha,"start_ms":start,"end_ms":end,
        "recorded_at_utc":None,"speaker_verified":True,"timing_verified":True,
        "overlap":False,"timed_word_count": {
            "count":14,"start_ms":start,"end_ms":end,
            "method":"reviewed_word_timestamps","transcript_sha256":WORDS_DIGEST,
        },
    },**changes)


def synthetic_samples(rate=8000):
    # Numerical calibration signal (not speech, no model/speaker inference).
    tone = [0.2*math.sin(2*math.pi*200*i/rate) for i in range(rate)]
    gap = [0.0]*(rate*4//10)
    edge = [0.0]*(rate*2//10)
    return edge+tone+gap+tone+edge


def write_wav(path, samples, rate=8000):
    with wave.open(str(path),"wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        data = b"".join(int(max(-32768,min(32767,round(x*32768)))).to_bytes(
            2,"little",signed=True) for x in samples)
        w.writeframes(data)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))


def feature_fixture(id, idx, start, end, f0, role="prior", group=None, **changes):
    split = "reference" if role=="prior" else "development"
    t = turn(id=id,start=start,end=end,group_id=group or f"G{idx//2}",role=role,split=split,
             **changes)
    t.pop("timed_word_count")
    features = {
        "duration_ms":end-start,"rms_dbfs":-20.0,"clipped_fraction":0.0,
        "quiet_fraction":0.1,"leading_quiet_ms":0,"trailing_quiet_ms":0,
        "internal_pause_count":1,"internal_pause_total_ms":250,"internal_pause_max_ms":250,
        "pitch_voiced_fraction":0.7,"f0_median_hz":f0,"f0_p90_p10_hz":25,
        "speaking_rate_wpm":120,
    }
    return dict(t,features=features,pcm_sha256=DIGEST,status="valid",
                quality_flags=[],algorithm=audio.ALGORITHM,audio_offset_ms=0,
                sample_rate_hz=8000,timing_error_bound_ms=.125,
                word_count_provenance={"method":"reviewed_word_timestamps",
                                       "transcript_sha256":WORDS_DIGEST})


class Acoustic(unittest.TestCase):
    def test_synthetic_pcm_features_and_exact_timing(self):
        for rate in (8000,16000):
            with self.subTest(rate=rate):
                f = audio.acoustic_features(synthetic_samples(rate),rate)
                self.assertEqual(f["duration_ms"],2800)
                self.assertAlmostEqual(f["f0_median_hz"],200,delta=2)
                self.assertLess(f["f0_p90_p10_hz"],2)
                self.assertAlmostEqual(f["quiet_fraction"],.8/2.8,places=7)
                self.assertEqual(f["internal_pause_count"],1)
                self.assertEqual(f["internal_pause_total_ms"],400)
                self.assertEqual(f["leading_quiet_ms"],200)
                self.assertEqual(f["trailing_quiet_ms"],200)
                self.assertIsNone(f["speaking_rate_wpm"])

    def test_cli_extract_quality_and_word_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); wav=root/"signal.wav"; turns=root/"turns.jsonl";out=root/"out.jsonl"
            write_wav(wav,synthetic_samples())
            digest=audio.file_sha(wav)
            write_jsonl(turns,[turn(id="a",sha=digest),turn(id="b",sha=digest,
                timed_word_count=None),turn(id="c",sha=digest,overlap=True),
                turn(id="d",sha=digest,end=3000),turn(id="e",sha=digest,speaker_verified=False),
                turn(id="f",sha=digest,timing_verified=False)])
            result=audio.extract(wav,turns,out)
            self.assertEqual(result["status_counts"],{"valid":1,"partial":1,"blocked":4})
            rows=audio.load_lines(out)
            for r in rows: audio.validate_feature_row(r)
            self.assertEqual(rows[0]["features"]["speaking_rate_wpm"],300)
            self.assertEqual(rows[0]["pcm_sha256"],digest)
            self.assertIsNone(rows[1]["features"]["speaking_rate_wpm"])
            self.assertIn("timed_words_missing",rows[1]["quality_flags"])
            self.assertIn("overlapping_speech",rows[2]["quality_flags"])
            self.assertIn("window_outside_audio",rows[3]["quality_flags"])
            self.assertIn("speaker_not_verified",rows[4]["quality_flags"])
            self.assertIn("timing_not_verified",rows[5]["quality_flags"])
            for r in rows[2:]:
                self.assertTrue(all(v is None for v in r["features"].values()))
            with self.assertRaises(FileExistsError):
                audio.extract(wav,turns,out)

    def test_offset_wrong_digest_partial_word_count_and_invalid_format(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); wav=root/"signal.wav"; turns=root/"turns.jsonl";out=root/"out.jsonl"
            write_wav(wav,synthetic_samples())
            digest=audio.file_sha(wav)
            write_jsonl(turns,[turn()])
            with self.assertRaisesRegex(ValueError,"media SHA"):
                audio.extract(wav,turns,out)
            self.assertFalse(out.exists())
            r=turn(sha=digest,start=500,end=3300)
            r["timed_word_count"]["start_ms"]=501
            write_jsonl(turns,[r])
            with self.assertRaisesRegex(ValueError,"exact reviewed turn"):
                audio.extract(wav,turns,out,audio_offset_ms=500)
            r["timed_word_count"]["start_ms"]=500
            write_jsonl(turns,[r])
            audio.extract(wav,turns,out,audio_offset_ms=500)
            rr=audio.load_lines(out)[0]
            self.assertEqual(rr["status"],"valid")
            self.assertEqual(rr["start_ms"],500)
            self.assertEqual(rr["features"]["duration_ms"],2800)
            self.assertEqual(rr["audio_offset_ms"],500)

    def test_extraction_rejects_cross_split_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); wav=root/"signal.wav"; turns=root/"turns.jsonl";out=root/"out.jsonl"
            write_wav(wav,synthetic_samples())
            digest=audio.file_sha(wav)
            write_jsonl(turns,[turn(id="a",sha=digest),turn(id="b",sha=digest,
                split="test",group_id="other-group")])
            with self.assertRaisesRegex(ValueError,"overlap across benchmark splits"):
                audio.extract(wav,turns,out)
            self.assertFalse(out.exists())

    @unittest.skipUnless(shutil.which("ffmpeg"),"Optional local ffmpeg not installed")
    def test_cli_decode_offset_provenance_and_demuxer_whitelist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); wav=root/"signal.wav";flac=root/"signal.flac"
            turns=root/"turns.jsonl";out=root/"out.jsonl";expected=root/"expected.wav"
            write_wav(wav,synthetic_samples(16000),16000)
            subprocess.run(["ffmpeg","-v","error","-i",str(wav),str(flac)],check=True)
            digest=audio.file_sha(flac)
            write_jsonl(turns,[turn(sha=digest,start=500,end=3300)])
            cmd=[sys.executable,"-m","veritaslab.audio","extract","--media",str(flac),
                 "--turns",str(turns),"--output",str(out),"--decode"]
            missing=subprocess.run(cmd,capture_output=True,text=True)
            self.assertNotEqual(missing.returncode,0)
            self.assertIn("requires reviewed --audio-offset-ms",missing.stderr)
            with self.assertRaisesRegex(ValueError,"requires reviewed audio_offset_ms"):
                audio.extract(flac,turns,out,decode=True)
            self.assertFalse(out.exists())
            subprocess.run(cmd+["--audio-offset-ms","500"],check=True,capture_output=True)
            row=audio.load_lines(out)[0]
            audio.validate_feature_row(row)
            self.assertEqual(row["status"],"valid")
            self.assertEqual(row["media_sha256"],digest)
            self.assertEqual(row["audio_offset_ms"],500)
            self.assertEqual(row["sample_rate_hz"],16000)
            self.assertEqual(row["features"]["duration_ms"],2800)
            self.assertAlmostEqual(row["features"]["f0_median_hz"],200,delta=2)
            subprocess.run(["ffmpeg","-v","error","-i",str(flac),"-ar","16000","-ac","1",
                            "-c:a","pcm_s16le",str(expected)],check=True)
            self.assertEqual(row["pcm_sha256"],audio.file_sha(expected))
            self.assertNotEqual(row["pcm_sha256"],digest)
            # Even valid FLAC bytes in a playlist-named file must be rejected.
            unsupported=root/"signal.m3u8"
            shutil.copyfile(flac,unsupported)
            with self.assertRaisesRegex(ValueError,"Unsupported local media extension"):
                audio.extract(unsupported,turns,root/"bad.jsonl",decode=True,audio_offset_ms=500)
            self.assertFalse((root/"bad.jsonl").exists())

    def test_silence_clipping_and_short_turn_blocked(self):
        for samples,flag,endpoint in (([0.0]*8000,"insufficient_active_audio",1000),
                ([1.0]*8000,"clipping",1000),([0.1]*4000,"window_too_short",500)):
            with self.subTest(flag=flag),tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp); wav=root/"signal.wav"; turns=root/"turns.jsonl";out=root/"out.jsonl"
                write_wav(wav,samples)
                write_jsonl(turns,[turn(sha=audio.file_sha(wav),end=endpoint)])
                audio.extract(wav,turns,out)
                r=audio.load_lines(out)[0]
                self.assertEqual(r["status"],"blocked")
                self.assertIn(flag,r["quality_flags"])
                self.assertTrue(all(v is None for v in r["features"].values()))

    def test_nonperiodic_signal_pitch_missing(self):
        # Aperiodic deterministic bounded signal, not generated speech.
        import random
        rng=random.Random(12)
        signal=[rng.uniform(-.1,.1) for _ in range(8000)]
        result=audio.acoustic_features(signal,8000)
        self.assertIsNone(result["f0_median_hz"])
        self.assertEqual(result["pitch_voiced_fraction"],0)


class Baseline(unittest.TestCase):
    def fixtures(self):
        refs=[feature_fixture(f"p{i}",i,i*4000,(i+1)*4000,140+10*i) for i in range(6)]
        t=feature_fixture("t",99,30000,34000,210,role="target",group="TG")
        return refs,t

    def test_prior_only_group_median_and_target_perturbation(self):
        refs,t=self.fixtures()
        future=feature_fixture("future",12,40000,44000,399)
        other_speaker=feature_fixture("other",13,25000,29000,90,speaker="S2")
        result=audio.make_baselines(refs+[t,future,other_speaker])[0]
        ref=result["reference"]["f0_median_hz"]
        self.assertEqual(ref["windows"],6)
        self.assertEqual(ref["groups"],3)
        self.assertEqual(ref["duration_ms"],24000)
        self.assertEqual(ref["median"],165)
        self.assertAlmostEqual(ref["mad_scale"],29.652)
        self.assertEqual(result["excluded_not_prior"],1)
        self.assertNotIn("future",ref["reference_ids"])
        altered=copy.deepcopy(t)
        altered["features"]["f0_median_hz"]=100
        out=audio.make_baselines(refs+[altered,future,other_speaker])[0]
        self.assertEqual(result["reference"],out["reference"])
        self.assertNotEqual(result["features"]["f0_median_hz"],out["features"]["f0_median_hz"])
        self.assertIsNone(result["features"]["quiet_fraction"]) # constant reference
        self.assertEqual(result["reference"]["quiet_fraction"]["status"],"constant_reference")

    def test_overlap_group_duplicate_and_unknown_origin(self):
        refs,t=self.fixtures()
        bad=copy.deepcopy(refs[0]);bad["id"]="overlap";bad["start_ms"]=3000;bad["end_ms"]=7000
        with self.assertRaisesRegex(ValueError,"overlap"):
            audio.make_baselines(refs+[t,bad])
        bad=copy.deepcopy(t);bad["group_id"]=refs[0]["group_id"]
        with self.assertRaisesRegex(ValueError,"groups"):
            audio.make_baselines(refs+[bad])
        with self.assertRaisesRegex(ValueError,"Duplicate"):
            audio.make_baselines(refs+[t,t])
        t=copy.deepcopy(t);t["media_sha256"]="3"*64;t["pcm_sha256"]="4"*64
        out=audio.make_baselines(refs+[t])[0]
        self.assertEqual(out["status"],"no_reference")
        self.assertEqual(out["excluded_not_prior"],6)

    def test_exact_pcm_alias_and_inconsistent_source_provenance(self):
        refs,t=self.fixtures()
        # A remuxed file has another container digest and timeline offset but
        # shares identical PCM. Same sample interval must not become reference.
        target=copy.deepcopy(t)
        target["media_sha256"]="3"*64
        target["audio_offset_ms"]=30000
        with self.assertRaisesRegex(ValueError,"overlap"):
            audio.make_baselines(refs+[target])
        # Mixed decode results for one media hash cannot establish alignment.
        target=copy.deepcopy(t)
        target["pcm_sha256"]="4"*64
        with self.assertRaisesRegex(ValueError,"Inconsistent decoded"):
            audio.make_baselines(refs+[target])

    def test_target_interval_isolation_across_splits(self):
        refs,t=self.fixtures()
        other=copy.deepcopy(t)
        other.update(id="other",group_id="distinct",split="test")
        with self.assertRaisesRegex(ValueError,"overlap across benchmark splits"):
            audio.make_baselines(refs+[t,other])
        # Exact decoded audio with an alias container and shifted source clock.
        other.update(media_sha256="3"*64,audio_offset_ms=1000,start_ms=31000,end_ms=35000)
        with self.assertRaisesRegex(ValueError,"overlap across benchmark splits"):
            audio.make_baselines(refs+[t,other])
        # Touching half-open endpoints are not overlapping.
        other.update(start_ms=35000,end_ms=39000)
        self.assertEqual(len(audio.make_baselines(refs+[t,other])),2)
        # Repeated windows within one partition can be analyzed descriptively.
        other.update(split="development",start_ms=31000,end_ms=35000)
        self.assertEqual(len(audio.make_baselines(refs+[t,other])),2)

    def test_blocked_target_distinct_from_no_reference(self):
        refs,t=self.fixtures()
        self.assertEqual(audio.make_baselines([t])[0]["status"],"no_reference")
        t.update(status="blocked",quality_flags=["speaker_not_verified"],
                 speaker_verified=False,word_count_provenance=None,
                 features=dict.fromkeys(audio.FEATURES))
        self.assertEqual(audio.make_baselines(refs+[t])[0]["status"],"blocked")

    def test_cross_source_date_requires_reviewed_exact_prior_time(self):
        refs,t=self.fixtures()
        for prior in refs: prior["recorded_at_utc"]="2020-01-01T10:00:00Z"
        t["media_sha256"]="3"*64;t["pcm_sha256"]="4"*64
        t["recorded_at_utc"]="2020-01-02T10:00:00Z"
        self.assertEqual(audio.make_baselines(refs+[t])[0]["reference"]["f0_median_hz"]["windows"],6)
        t["recorded_at_utc"]="2019-12-31T10:00:00Z"
        self.assertEqual(audio.make_baselines(refs+[t])[0]["reference"]["f0_median_hz"]["status"],"insufficient_reference")

    def test_insufficient_groups_coverage_and_partial_features(self):
        refs,t=self.fixtures()
        out=audio.make_baselines(refs[:4]+[t])[0]
        self.assertEqual(out["status"],"no_reference")
        self.assertEqual(out["reference"]["f0_median_hz"]["windows"],4)
        for ref in refs:
            ref["status"]="partial"
            ref["features"]["speaking_rate_wpm"]=None
            ref["quality_flags"]=["timed_words_missing"]
            ref["word_count_provenance"]=None
        out=audio.make_baselines(refs+[t])[0]
        self.assertEqual(out["reference"]["speaking_rate_wpm"]["windows"],0)
        self.assertEqual(out["reference"]["f0_median_hz"]["windows"],6)
        for ref in refs: ref["group_id"]="ONE"
        self.assertEqual(audio.make_baselines(refs+[t])[0]["status"],"no_reference")


class DerivedArchive(unittest.TestCase):
    def test_historical_replay_is_derived_not_raw_media(self):
        report=audio_archive.replay()
        self.assertEqual((audio_archive.ROOT/"audio-archive-replay.json").read_bytes(),
                         (json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n").encode("utf-8"))
        self.assertEqual([x["frames"] for x in report["clips"]],[553,490])
        for clip in report["clips"]:
            self.assertLessEqual(clip["max_absolute_aggregate_error"],1e-4)
            self.assertLessEqual(clip["archive_boundary_residual_ms"],10)
            self.assertFalse(clip["source_alignment_verified"])
            self.assertFalse(clip["original_media_reverified"])
            self.assertFalse(clip["speaker_baseline_validated"])
            self.assertIsNone(clip["timed_word_rate_on_this_window"])


if __name__=="__main__":
    unittest.main()

