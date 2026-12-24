"""No external data: exercise FACE-03's fail-closed synthetic adapter."""
import copy
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from veritaslab import i3d_landmarks as face


def fixtures():
    cases, pairs, windows, frames = [], [], [], []
    for idx, fold in enumerate(("fit","cal","test")):
        speaker = f"SYNTHETIC_s{idx}"
        pair = f"SYNTHETIC_p{idx}"
        members = []
        for arm in range(2):
            clip = f"SYNTHETIC_c{idx}_{arm}"
            members.append(clip)
            c = {"clip_id":clip, "speaker_id":speaker, "pair_id":pair,
                 "question":idx+1, "fold":fold,
                 "media_sha256":hashlib.sha256(clip.encode()).hexdigest(),
                 "start_ms":1000, "end_ms":2000}
            cases.append(c)
            w = dict(c, track_id=f"SYNTHETIC_track_{idx}_{arm}", fps_num=10, fps_den=1,
                     frame_count=10, tracking_run_sha256="b"*64,
                     all_faces_reviewed=True, clock_reviewed=True,
                     shot_inventory_reviewed=True, speaker_reviewed=True,
                     coordinate_reviewed=True)
            windows.append(w)
            for i in range(10):
                pts = {"left_eye_outer":[1,2], "right_eye_outer":[3,2],
                       "left_upper_lid":[1.25,2.1], "left_lower_lid":[1.25,2.3],
                       "right_upper_lid":[2.75,2.1], "right_lower_lid":[2.75,2.3],
                       "upper_lip":[2,3], "lower_lip":[2,3.2+i*.01*(arm+1)]}
                frames.append({"clip_id":clip,"speaker_id":speaker,
                               "media_sha256":c["media_sha256"],"track_id":w["track_id"],
                               "frame_index":i,"timestamp_ms":1000+100*i,
                               "face_count":1,"target_tracked":True,"confidence":.95,
                               "cut":False,"points":pts})
        pairs.append({"id":pair, "speaker":speaker, "question":idx+1, "split":fold,
                      "a_case":members[0],"b_case":members[1], "eligible":True,
                      "shared_held_questions":[1,2,3,4], "a_exclusions":[],"b_exclusions":[]})
    return cases,pairs,windows,frames


class LandmarksTest(unittest.TestCase):
    def test_source_inventory(self):
        root=Path(__file__).resolve().parents[1]
        inventory=root/"experiments/i3d/face-03/SHA256SUMS"
        paths={"veritaslab/i3d_landmarks.py","tests/test_i3d_landmarks.py",
               "docs/i3d-face-03.md"}
        seen=set()
        for line in inventory.read_text().splitlines():
            digest,name=line.split("  ",1)
            self.assertIn(name,paths)
            self.assertNotIn(name,seen)
            self.assertEqual(hashlib.sha256((root/name).read_bytes()).hexdigest(),digest)
            seen.add(name)
        self.assertEqual(seen,paths)

    def test_input_envelope_guards(self):
        args=fixtures()
        args[2][0]["fps_num"]=121*args[2][0]["fps_den"]
        with self.assertRaisesRegex(ValueError,"Invalid window"):
            face.adapt(*args)
        args=fixtures()
        args[-1][0]["points"]["lower_lip"]=[2,100.]
        _,summary=face.adapt(*args)
        self.assertEqual(summary["blocked_pairs"],1)
        self.assertEqual(summary["quality_reasons"],{"invalid_normalized_distance":1})

    def test_motion_only_pair_direction_and_rotation_invariance(self):
        args = fixtures()
        got, summary = face.adapt(*args)
        self.assertEqual(summary["complete_pairs"],3)
        f = got[0]["features"]
        self.assertEqual(set(f),set(face.FEATURES))
        self.assertAlmostEqual(f["mouth_open.mean_abs_velocity_per_s"],-.05)
        for frame in args[-1]:
            for p in frame["points"].values():
                # Independent per-frame similarity transform; movement features
                # shouldn't change merely because camera translation/zoom/roll vary.
                t = frame["frame_index"]
                x,y = p
                p[:] = [(2+t)*(-y)+30+t,(2+t)*x+30+t]
        transformed,_ = face.adapt(*args)
        for a,b in zip(got,transformed):
            for name in face.FEATURES:
                self.assertAlmostEqual(a["features"][name],b["features"][name])

    def test_static_geometry_not_returned(self):
        args=fixtures()
        # Distinct constant apertures in A and B make a leaked aperture mean
        # or other static geometry impossible to hide by cancellation.
        for f in args[-1]:
            arm=int(f["clip_id"].rsplit("_",1)[1])
            f["points"]["lower_lip"]=[2,3.2+.4*arm]
            f["points"]["left_lower_lid"]=[1.25,2.3+.2*arm]
            f["points"]["right_lower_lid"]=[2.75,2.3+.3*arm]
        features,_=face.adapt(*args)
        for row in features:
            self.assertEqual(set(row),{"id","features"})
            self.assertEqual(set(row["features"]),set(face.FEATURES))
            self.assertTrue(all(abs(v)<1e-10 for v in row["features"].values()))

    def test_velocity_features_invariant_to_different_constant_aperture_offsets(self):
        args=fixtures()
        original,_=face.adapt(*args)
        for f in args[-1]:
            arm=int(f["clip_id"].rsplit("_",1)[1])
            for point,offset in (("lower_lip",.2),
                                 ("left_lower_lid",.1),
                                 ("right_lower_lid",.3)):
                f["points"][point][1]+=offset*(arm+1)
        shifted,_=face.adapt(*args)
        self.assertEqual(len(original),len(shifted))
        for a,b in zip(original,shifted):
            self.assertEqual(a["id"],b["id"])
            self.assertEqual(set(a["features"]),set(b["features"]))
            for name in face.FEATURES:
                self.assertAlmostEqual(a["features"][name],b["features"][name])


    def test_missing_window_blocks_both(self):
        c,p,w,f=fixtures()
        w.pop(0)
        f=[r for r in f if r["clip_id"]!=c[0]["clip_id"]]
        features,summary=face.adapt(c,p,w,f)
        self.assertEqual(len(features),2)
        self.assertEqual(summary["valid_tracks"],5)
        self.assertEqual(summary["blocked_pairs"],1)
        self.assertEqual(summary["quality_reasons"],{"missing_tracking_window":1})

    def test_quality_failures_block_whole_pair(self):
        for mut in (
            lambda f: f[0].update(timestamp_ms=1005),
            lambda f: f[1].update(frame_index=0),
            lambda f: f[1].update(timestamp_ms=1000),
            lambda f: f[0].update(face_count=2),
            lambda f: f[0].update(track_id="SYNTHETIC_other"),
            lambda f: f[0].update(target_tracked=False),
            lambda f: f[0].update(confidence=.7),
            lambda f: f[0].update(cut=True),
            lambda f: f[0]["points"].update(lower_lip=[0,0]),
            lambda f: f[0]["points"].update(lower_lip=[float("nan"),1]),
            lambda f: f[0]["points"].update(lower_lip=[2,3,4]),
            lambda f: f[0]["points"].update(right_eye_outer=[1,2]),
            lambda f: f[0].update(speaker_id="SYNTHETIC_wrong"),
            lambda f: f[0].update(media_sha256="a"*64),
            lambda f: f.pop(0),
            lambda f: f.insert(0, copy.deepcopy(f[0])),
            lambda f: f[0].update(label=1),
        ):
            with self.subTest(mut=mut):
                args=fixtures()
                mut(args[-1])
                features,summary=face.adapt(*args)
                self.assertEqual(len(features),2)
                self.assertEqual(summary["blocked_pairs"],1)

    def test_unreviewed_window(self):
        for k in ("all_faces_reviewed","clock_reviewed","shot_inventory_reviewed",
                  "speaker_reviewed","coordinate_reviewed"):
            args=fixtures()
            args[2][0][k]=False
            self.assertEqual(face.adapt(*args)[1]["blocked_pairs"],1)

    def test_join_mismatch_rejected(self):
        for k,v in (("speaker_id","SYNTHETIC_other"),("start_ms",999),
                    ("end_ms",2001),("fold","test"),("question",4)):
            args=fixtures()
            args[2][0][k]=v
            with self.assertRaises(ValueError):
                face.adapt(*args)

    def test_duplicate_windows_or_orphan_frame(self):
        args=fixtures()
        args[2].append(copy.deepcopy(args[2][0]))
        with self.assertRaises(ValueError):
            face.adapt(*args)
        args=fixtures()
        args[3][0]["clip_id"]="SYNTHETIC_orphan"
        with self.assertRaises(ValueError):
            face.adapt(*args)

    def test_pair_manifest_freeze_and_coverage(self):
        c,p,w,f=fixtures()
        p[0]["shared_held_questions"]=[3]
        p[2]["eligible"]=False
        p[2]["a_exclusions"]=["source_quality"]
        rows,summary=face.adapt(c,p,w,f)
        self.assertEqual(len(rows),2)
        self.assertEqual(summary["baseline_eligible_pairs"],2)
        self.assertEqual(summary["baseline_excluded_pairs"],1)
        self.assertEqual(summary["landmark_attrition_pairs"],0)
        self.assertEqual(summary["blocked_pairs"],1)
        self.assertEqual(summary["held_fold_coverage"]["2"]["fit"]["baseline_pairs"],0)
        self.assertEqual(summary["held_fold_coverage"]["3"]["fit"]["complete_pairs"],1)
        self.assertEqual(summary["held_fold_coverage"]["3"]["test"], {
            "planned_pairs":1,"baseline_eligible_pairs":0,"baseline_excluded_pairs":1,
            "reference_unsupported_pairs":0,"baseline_pairs":0,
            "landmark_attrition_pairs":0,"complete_pairs":0,
        })
        p[0]["a_case"]=p[0]["b_case"]
        with self.assertRaises(ValueError):
            face.adapt(c,p,w,f)

    def test_held_test_gate_and_separate_attrition_denominators(self):
        # Both landmark tracks are valid but Q3 test lacks reference support.
        for held_support in ([], [1,2,4]):
            with self.subTest(support=held_support):
                c,p,w,f=fixtures()
                p[2]["shared_held_questions"]=held_support
                # Cal Q2 is baseline-eligible and held-Q3 supported, but loses
                # the pair because one landmark track is invalid.
                bad=next(frame for frame in f if frame["clip_id"]==p[1]["a_case"])
                bad["confidence"]=.5
                # Fit Q1 is source-excluded even though tracks are valid.
                p[0]["eligible"]=False
                p[0]["a_exclusions"]=["source_quality"]
                features,summary=face.adapt(c,p,w,f)
                self.assertEqual([r["id"] for r in features],[p[2]["id"]])
                self.assertEqual({k:summary[k] for k in (
                    "planned_pairs","baseline_eligible_pairs","baseline_excluded_pairs",
                    "landmark_attrition_pairs","blocked_pairs","complete_pairs",
                    "exported_pairs_without_held_fold_support")}, {
                    "planned_pairs":3,"baseline_eligible_pairs":2,"baseline_excluded_pairs":1,
                    "landmark_attrition_pairs":1,"blocked_pairs":2,"complete_pairs":1,
                    "exported_pairs_without_held_fold_support":1,
                })
                h3=summary["held_fold_coverage"]["3"]
                self.assertEqual(h3["fit"],{
                    "planned_pairs":1,"baseline_eligible_pairs":0,"baseline_excluded_pairs":1,
                    "reference_unsupported_pairs":0,"baseline_pairs":0,
                    "landmark_attrition_pairs":0,"complete_pairs":0,
                })
                self.assertEqual(h3["cal"],{
                    "planned_pairs":1,"baseline_eligible_pairs":1,"baseline_excluded_pairs":0,
                    "reference_unsupported_pairs":0,"baseline_pairs":1,
                    "landmark_attrition_pairs":1,"complete_pairs":0,
                })
                self.assertEqual(h3["test"],{
                    "planned_pairs":1,"baseline_eligible_pairs":1,"baseline_excluded_pairs":0,
                    "reference_unsupported_pairs":1,"baseline_pairs":0,
                    "landmark_attrition_pairs":0,"complete_pairs":0,
                })
                # Restoring only the valid reference gate changes fold
                # eligibility, not planned denominator or landmark features.
                p[2]["shared_held_questions"]=[3]
                restored,report=face.adapt(c,p,w,f)
                self.assertEqual(features,restored)
                self.assertEqual(report["held_fold_coverage"]["3"]["test"],{
                    "planned_pairs":1,"baseline_eligible_pairs":1,"baseline_excluded_pairs":0,
                    "reference_unsupported_pairs":0,"baseline_pairs":1,
                    "landmark_attrition_pairs":0,"complete_pairs":1,
                })
                self.assertEqual(report["exported_pairs_without_held_fold_support"],0)
                for fold in report["held_fold_coverage"].values():
                    for cell in fold.values():
                        self.assertEqual(cell["planned_pairs"],sum(cell[k] for k in (
                            "baseline_excluded_pairs","reference_unsupported_pairs",
                            "landmark_attrition_pairs","complete_pairs")))

    def test_cross_fold_and_non_synthetic_rejected(self):
        args=fixtures()
        args[0][2]["speaker_id"]=args[0][0]["speaker_id"]
        with self.assertRaises(ValueError):
            face.adapt(*args)
        args=fixtures()
        args[0][1]["media_sha256"]=args[0][0]["media_sha256"]
        with self.assertRaises(ValueError):
            face.adapt(*args)
        args=fixtures()
        args[0][0]["clip_id"]="not-synthetic"
        with self.assertRaises(ValueError):
            face.adapt(*args)

    def test_cli_exclusive_outputs_hashes_replay(self):
        with tempfile.TemporaryDirectory() as dirname:
            path=Path(dirname)
            args=[]
            for kind,values in zip(("cases","pairs","windows","frames"),fixtures()):
                p=path/f"{kind}.jsonl"
                p.write_text("".join(json.dumps(v)+"\n" for v in values))
                args.extend(["--"+kind,str(p)])
            cmd=[sys.executable,"-m","veritaslab.i3d_landmarks",*args]
            out=path/"out"
            subprocess.run([*cmd,"--output",str(out)],check=True)
            report=json.loads((out/"report.aggregate.json").read_text())
            self.assertEqual(report["complete_pairs"],3)
            self.assertEqual(report["input_sha256"]["frames"],
                             hashlib.sha256((path/"frames.jsonl").read_bytes()).hexdigest())
            rerun=path/"rerun"
            subprocess.run([*cmd,"--output",str(rerun)],check=True)
            for p in out.iterdir():
                self.assertEqual(p.read_bytes(),(rerun/p.name).read_bytes())
            self.assertNotEqual(subprocess.run([*cmd,"--output",str(out)],
                                             capture_output=True).returncode,0)


if __name__=="__main__":
    unittest.main()
