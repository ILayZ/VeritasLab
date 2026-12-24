import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from veritaslab.face_features import (
    CHANNELS, MAX_WINDOW_MS, aggregate, digest, feature_names, summarize,
)
from veritaslab.modality_fusion import ARMS, evaluate
from veritaslab.synthetic_modalities import generate


class FaceFusionTests(unittest.TestCase):
    def setUp(self):
        self.cases,self.windows,self.frames,self.texts,self.voices=generate()
        self.face=summarize(self.windows,self.frames)
        self.rows={"text":self.texts,"voice":self.voices,"face":self.face}

    def test_face_summary_and_quality_gates(self):
        self.assertEqual(len(self.face),52)
        self.assertEqual(sum(r["status"]=="valid" for r in self.face),50)
        self.assertTrue(all(set(r["features"])==set(feature_names("blendshape_v1"))
                            for r in self.face if r["status"]=="valid"))
        blocked=[r for r in self.face if r["status"]=="blocked"]
        self.assertTrue(all(r["features"] is None for r in blocked))
        self.assertIn("cut_in_window",blocked[0]["quality"]["reasons"])
        self.assertIn("missing_or_multiple_faces",blocked[1]["quality"]["reasons"])
        self.assertIn("target_track_not_continuous",blocked[1]["quality"]["reasons"])
        w=self.windows[0]
        rows=[r for r in self.frames if r["id"]==w["id"]]
        for edit,expected in [
            (lambda r:r[4].update(track_id="changed"),"target_track_not_continuous"),
            (lambda r:r[4].update(tracking_confidence=.79),"low_tracking_confidence"),
            (lambda r:r.reverse(),"nonmonotonic_timestamps"),
            (lambda r:r[4].update(timestamp_ms=r[3]["timestamp_ms"]),"nonmonotonic_timestamps"),
            (lambda r:r[0].update(timestamp_ms=-1),"invalid_struct"),
            (lambda r:r[0].update(timestamp_ms=w["end_ms"]),"frame_outside_reviewed_window"),
            (lambda r:r[1]["scores"].pop("eyeBlinkLeft"),"missing_or_invalid_movement_scores"),
        ]:
            with self.subTest(expected=expected):
                altered=copy.deepcopy(rows);edit(altered)
                if expected=="invalid_struct":
                    with self.assertRaises(ValueError):
                        aggregate(w,altered)
                else:
                    outcome=aggregate(w,altered)
                    self.assertEqual(outcome["status"],"blocked")
                    self.assertIn(expected,outcome["quality"]["reasons"])
        self.assertIn("insufficient_temporal_coverage",
                      aggregate(w,rows[:2]+rows[7:])["quality"]["reasons"])
        self.assertIn("no_frames",aggregate(w,[])["quality"]["reasons"])
        for flag in ("alignment_reviewed","shot_inventory_reviewed"):
            outcome=aggregate(dict(w,**{flag:False}),rows)
            self.assertEqual(outcome["status"],"blocked")
        changed=copy.deepcopy(rows);changed[0]["media_sha256"]="0"*64
        with self.assertRaisesRegex(ValueError,"digest mismatch"):
            aggregate(w,changed)

    def test_window_duration_gates_are_row_local(self):
        for duration, reason in ((999, "window_too_short"),
                                 (MAX_WINDOW_MS + 1, "window_too_long"),
                                 (10**400, "window_too_long")):
            windows = copy.deepcopy(self.windows)
            windows[0]["end_ms"] = windows[0]["start_ms"] + duration
            outcome = summarize(windows, self.frames)
            self.assertEqual(len(outcome), len(windows))
            self.assertEqual(outcome[0]["status"], "blocked")
            self.assertIn(reason, outcome[0]["quality"]["reasons"])
            self.assertIsNone(outcome[0]["features"])
            self.assertEqual(outcome[1:], self.face[1:])

    def test_known_signal_and_openface_schema(self):
        w=dict(self.windows[0],schema="openface_au_v1")
        timestamps=[50+100*i for i in range(10)]
        frames=[]
        for t in timestamps:
            frames.append({
                "id":w["id"],"media_sha256":w["media_sha256"],"timestamp_ms":t,
                "track_id":w["target_track"],"target_tracked":True,"cut":False,
                "face_count":1,"tracking_confidence":1.0,
                "scores":{name:float(t)/1000 for name in CHANNELS[w["schema"]]},
            })
        r=aggregate(w,frames);self.assertEqual(r["status"],"valid")
        self.assertAlmostEqual(r["features"]["AU01_r.mean"],.5)
        self.assertAlmostEqual(r["features"]["AU01_r.mean_abs_velocity_per_s"],1)
        for frame in frames:
            frame["scores"]={name:1.0 for name in CHANNELS[w["schema"]]}
        r=aggregate(w,frames)
        self.assertAlmostEqual(r["features"]["AU01_r.sd"],0)
        self.assertAlmostEqual(r["features"]["AU01_r.mean_abs_velocity_per_s"],0)

    def test_seven_arms_matched_support_and_missing_channels(self):
        r=evaluate(self.cases,self.rows)
        self.assertEqual(len(r["arms"]),len(ARMS))
        self.assertEqual(r["real_evaluation_status"],"BLOCKED_NO_INDEPENDENT_ALIGNED_MULTIMODAL_CASES")
        self.assertEqual(r["partitions"]["fit"]["matched"],24)
        self.assertEqual(r["partitions"]["calibration"]["matched"],12)
        self.assertEqual(r["partitions"]["evaluation"]["matched"],12)
        self.assertEqual(len(r["paired_incremental_deltas"]),9)
        for arm in r["arms"].values():
            self.assertEqual(arm["calibrated_matched_metrics"]["n"],12)
            self.assertEqual(arm["matched_reliability"]["n"],12)
            self.assertEqual(arm["all_evaluation_metrics"]["n"],16)
            for key in arm["unavailable_ids"]:
                self.assertIsNone(arm["predictions"][key]["p_true"])
        self.assertEqual(len(r["arms"]["text+voice+face"]["unavailable_ids"]),4)
        self.assertEqual(len(r["arms"]["face"]["unavailable_ids"]),2)

    def test_no_evaluation_data_can_change_fit_or_calibration(self):
        r=evaluate(self.cases,self.rows)
        edited_cases=copy.deepcopy(self.cases)
        ids={c["id"] for c in edited_cases if c["split"]=="evaluation"}
        for row in edited_cases:
            if row["id"] in ids:
                row["true"]=1-row["true"]
        edited=copy.deepcopy(self.rows)
        for m,rows in edited.items():
            for row in rows:
                if row["id"] in ids and row["status"]=="valid":
                    row["features"]={key:(0.4 if key=="p_true" else v+.1)
                                     for key,v in row["features"].items()}
        changed=evaluate(edited_cases,edited)
        for arm in r["arms"]:
            self.assertEqual(r["arms"][arm]["fit_state"],changed["arms"][arm]["fit_state"])

    def test_reject_real_case_and_cross_split_alignment(self):
        c=copy.deepcopy(self.cases);c[0]["fixture"]="real"
        with self.assertRaisesRegex(ValueError,"synthetic"):
            evaluate(c,self.rows)
        for field in ("speaker","group_id","media_sha256"):
            c=copy.deepcopy(self.cases)
            c[-1][field]=c[0][field]
            with self.assertRaisesRegex(ValueError,"Cross-split"):
                evaluate(c,self.rows)
        r=copy.deepcopy(self.rows);r["voice"][0]["end_ms"]+=1
        with self.assertRaisesRegex(ValueError,"alignment mismatch"):
            evaluate(self.cases,r)
        r=copy.deepcopy(self.rows);r["text"][0]["features"]["true"]=0
        with self.assertRaisesRegex(ValueError,"numeric feature schema"):
            evaluate(self.cases,r)

    def test_cli_replay_and_refuse_overwrite(self):
        def run(*args,check=True):
            return subprocess.run([sys.executable,"-m",*map(str,args)],
                                  capture_output=True,text=True,check=check)
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);fixture=base/"fixture";face=base/"face";result=base/"result"
            run("veritaslab.synthetic_modalities","--output",fixture)
            run("veritaslab.face_features","--windows",fixture/"windows.jsonl",
                "--frames",fixture/"frames.jsonl","--output",face)
            cmd=("veritaslab.modality_fusion","--synthetic","--cases",fixture/"cases.jsonl",
                 "--text",fixture/"text.jsonl","--voice",fixture/"voice.jsonl",
                 "--face",face/"face.jsonl")
            run(*cmd,"--output",result)
            path=result/"report.json"
            original=path.read_bytes()
            # Pin the deterministic input generator to the committed archive.
            # Derived floating-point bytes may vary across interpreter versions.
            archive = Path(__file__).resolve().parents[1] / "experiments/modalities/synthetic-v1"
            archived_report = json.loads((archive / "report.json").read_text())
            archived_face = json.loads((archive / "face-manifest.json").read_text())
            for name in ("cases", "text", "voice"):
                self.assertEqual(digest(fixture / f"{name}.jsonl"),
                                 archived_report["input_sha256"][name])
            for name in ("windows", "frames"):
                self.assertEqual(digest(fixture / f"{name}.jsonl"),
                                 archived_face[f"{name}_sha256"])
            self.assertEqual(archived_face["face_sha256"],
                             archived_report["input_sha256"]["face"])
            for line in (archive / "SHA256SUMS").read_text().splitlines():
                expected, name = line.split("  ", 1)
                self.assertEqual(digest(archive / name), expected)

            r=run(*cmd,"--output",result,check=False)
            self.assertNotEqual(r.returncode,0)
            self.assertEqual(path.read_bytes(),original)
            run(*cmd,"--output",base/"replay")
            self.assertEqual((base/"replay/report.json").read_bytes(),original)
