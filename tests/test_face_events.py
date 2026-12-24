import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from veritaslab.face_events import extract, extract_all, compare, scripted_spans, _match
from veritaslab.face_event_fixture import make, fixtures, archive_quality


class FaceEventsTests(unittest.TestCase):
    def test_event_samples_and_provenance_openface(self):
        w,f,r = make("exact")
        out = extract(w,f)
        self.assertEqual(out["status"],"valid")
        event, = out["events"]
        self.assertEqual(event["channel"],"AU01_r")
        self.assertEqual((event["onset_us"],event["peak_us"],event["offset_us"],event["duration_us"]),
                         (120000,180000,280000,160000))
        self.assertEqual(event["amplitude"],4.0)
        self.assertEqual(event["peak_value"],4.5)
        self.assertEqual(event["onset_bracket_us"],[100000,120000])
        self.assertEqual(event["offset_bracket_us"],[260000,280000])
        self.assertEqual(event["min_tracking_confidence"],0.95)
        self.assertEqual(event["media_sha256"],w["media_sha256"])

    def test_nonzero_physical_origin_and_no_clock_inference(self):
        w,f,r=make("nonzero")
        delta=3_097_000
        for key in ("start_us","end_us"):
            w[key]+=delta
            r[key]+=delta
        for frame in f:
            frame["physical_timestamp_us"]+=delta
        for span in r["spans"]:
            for key in span:
                span[key]+=delta
        out=extract(w,f)
        event,=out["events"]
        self.assertEqual(event["onset_us"],delta+120000)
        self.assertEqual(event["duration_us"],160000)
        self.assertEqual(compare([out],[r])["synthetic"]["tp"],1)

    def test_blendshape_schema_separate_scale(self):
        from veritaslab.face_features import CHANNELS
        w,f,_ = make("blendshape")
        w["schema"]="blendshape_v1"
        for frame in f:
            v=frame["scores"]["AU01_r"]/5
            frame["scores"]={k:v if k=="browInnerUp" else 0 for k in CHANNELS[w["schema"]]}
        event,=extract(w,f)["events"]
        self.assertEqual(event["channel"],"browInnerUp")
        self.assertAlmostEqual(event["amplitude"],.8)

    def test_quality_and_fixed_variable_sampling(self):
        windows,frames,reviews=fixtures()
        outputs=extract_all(windows,frames)
        indexed={o["id"].removeprefix("SYNTHETIC_"):o for o in outputs}
        for name in ("50fps","25fps","variable","face_80"):
            self.assertEqual(indexed[name]["status"],"valid")
            self.assertEqual(len(indexed[name]["events"]),1)
        for name,reason in (
            ("12_5fps","insufficient_temporal_resolution"),
            ("face_79","insufficient_native_face_width"),("face_30","insufficient_native_face_width"),
            ("duplicate_pts","nonmonotonic_physical_timestamps"),("cut","cut_in_window"),
            ("occlusion","target_occluded"),("second_face","missing_or_multiple_faces"),
            ("switch","target_track_not_continuous"),("timestamp_discontinuity","timing_discontinuity"),
            ("missing_face","missing_or_multiple_faces"),
            ("index_gap","missing_duplicate_or_reordered_frame_indices")):
            with self.subTest(name=name):
                self.assertEqual(indexed[name]["status"],"blocked")
                self.assertIn(reason,indexed[name]["quality"]["reasons"])
                self.assertEqual(indexed[name]["events"],[])

    def test_no_interpolated_or_partial_events(self):
        w,f,_=make("partial")
        for r in f[:14]:
            r["scores"]["AU01_r"]=4
        out=extract(w,f)
        self.assertEqual(out["events"],[])
        self.assertEqual(out["censored_by_channel"]["AU01_r"],{"missing_onset_boundary":1})
        w,f,_=make("partial_end")
        for r in f[7:]:
            r["scores"]["AU01_r"]=4
        out=extract(w,f)
        self.assertEqual(out["events"],[])
        self.assertEqual(out["censored_by_channel"]["AU01_r"],{"missing_offset_boundary":1})
        w,f,_=make("short",observed="quiet")
        f[10]["scores"]["AU01_r"]=4
        out=extract(w,f)
        self.assertEqual(out["events"],[])
        self.assertEqual(out["censored_by_channel"]["AU01_r"],{"below_event_duration_or_samples":1})

    def test_source_weakened_or_malformed(self):
        w,f,_=make("quality")
        for field in ("inventory_reviewed","physical_timestamps_reviewed","alignment_reviewed"):
            with self.subTest(field=field):
                p=dict(w);p[field]=False
                self.assertEqual(extract(p,f)["status"],"blocked")
        f[8]["scores"].pop("AU01_r")
        self.assertIn("missing_or_invalid_movement_scores",extract(w,f)["quality"]["reasons"])
        f[8]["scores"]["AU01_r"]=float("nan")
        self.assertEqual(extract(w,f)["status"],"blocked")
        f[8]["native_face_width_px"]=None
        self.assertIn("insufficient_native_face_width",extract(w,f)["quality"]["reasons"])
        f[8]["native_face_width_px"]=1000
        with self.assertRaises(ValueError):extract(w,f)

    def test_physical_order_source_mismatches_and_bool(self):
        w,f,_=make("order")
        f[10],f[11]=f[11],f[10]
        self.assertIn("nonmonotonic_physical_timestamps",extract(w,f)["quality"]["reasons"])
        f[0]["media_sha256"]="a"*64
        with self.assertRaises(ValueError):extract(w,f)
        w,f,_=make("bool")
        f[2]["physical_timestamp_us"]=True
        with self.assertRaises(ValueError):extract(w,f)
        with self.assertRaises(ValueError):extract_all([w,w],f)

    def test_metrics_and_review_gate(self):
        w,f,r=fixtures()
        results=extract_all(w,f)
        report=compare(results,r)["synthetic"]
        self.assertEqual((report["tp"],report["fp"],report["fn_covered"]),(4,1,1))
        self.assertEqual(report["covered"],7)
        self.assertEqual(report["review_eligible"],19)
        self.assertEqual(report["blocked_reference_events"],12)
        self.assertAlmostEqual(report["precision_covered"],.8)
        self.assertAlmostEqual(report["recall_covered"],.8)
        self.assertAlmostEqual(report["recall_all_review_eligible"],4/17)
        self.assertEqual(report["mean_absolute_timing_error_us"]["onset_us"],13750)
        dupe=r[0]
        with self.assertRaises(ValueError):compare(results,[dupe,dupe])
        changed=dict(dupe);changed["media_sha256"]="a"*64
        with self.assertRaises(ValueError):compare(results,[changed])

    def test_reviewer_id_aliases_do_not_establish_independence(self):
        w,f,r=fixtures()
        results=extract_all(w,f)
        for ids in (["reviewer", "reviewer "], [" reviewer", "other"],
                    ["reviewer", "REVIEWER"], ["reviewer", "reviewer"],
                    ["reviewer", "revıewer"], ["reviewer", "other\u200b"]):
            with self.subTest(ids=ids):
                changed=dict(r[0], reviewer_ids=ids)
                with self.assertRaisesRegex(ValueError, "Malformed review inventory"):
                    compare(results,[changed])
        single=dict(r[0], reviewer_ids=["reviewer"])
        self.assertEqual(compare(results,[single])["synthetic"]["review_eligible"],0)
        distinct=dict(r[0], reviewer_ids=["Reviewer_A", "reviewer_b"])
        self.assertEqual(compare(results,[distinct])["synthetic"]["review_eligible"],1)

    def test_unreviewed_not_negative_and_malformed_span(self):
        w,f,r=make("review")
        r["independent_review"]=False
        report=compare([extract(w,f)],[r])["synthetic"]
        self.assertEqual(report["review_eligible"],0)
        self.assertIsNone(report["precision_covered"])
        r["independent_review"]=True
        r["spans"][0]["offset_us"]=600000
        with self.assertRaises(ValueError):compare([extract(w,f)],[r])

    def test_matching_is_one_to_one(self):
        def span(on,off):return {"onset_us":on,"offset_us":off,"peak_us":on}
        pred=[span(100000,200000),span(190000,290000)]
        ref=[span(130000,230000)]
        self.assertEqual(len(_match(pred,ref)),1)
        self.assertEqual(_match(pred,ref)[0][0],pred[0])
        # Neither edge can be outside the frozen tolerance.
        self.assertEqual(_match([span(0,200000)],ref),[])

    def test_scripted_reference_not_complete_inventory(self):
        from veritaslab.scripted_scenes import load_catalog
        from veritaslab.face_features import read_jsonl
        repo=Path(__file__).resolve().parents[1]
        rows=read_jsonl(repo/"datasets/scripted-v1/annotations.synthetic.jsonl")
        ids=load_catalog(repo/"datasets/ekman/v1/catalog.json")
        span,=scripted_spans(rows,ids,"AU01_r","openface_au_v1")
        self.assertEqual(span["episode_onset_us"],1020000)
        self.assertIsNone(span["peak_us"])
        self.assertFalse(span["review_complete"])
        self.assertFalse(span["physical_clock_verified"])
        self.assertNotIn("intended_veracity",span)
        with self.assertRaises(ValueError):scripted_spans(rows,ids,"browInnerUp","blendshape_v1")
        broken=copy.deepcopy(rows);broken[0]["observations"][0]["votes"][0]["label"]="unknown"
        with self.assertRaises(ValueError):scripted_spans(broken,ids,"AU01_r","openface_au_v1")

    def test_fixture_and_cli_roundtrip(self):
        repo=Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            fixture=root/"fixture"
            subprocess.run([sys.executable,"-m","veritaslab.face_event_fixture","--output",str(fixture)],
                           check=True,cwd=repo)
            actual=root/"actual"
            subprocess.run([sys.executable,"-m","veritaslab.face_events","--output",str(actual),
                            "--windows",str(fixture/"windows.jsonl"),"--frames",str(fixture/"frames.jsonl"),
                            "--reviews",str(fixture/"reviews.jsonl")],check=True,cwd=repo)
            self.assertEqual((actual/"events.jsonl").read_bytes(),(fixture/"events.jsonl").read_bytes())
            recorded=repo/"experiments/modalities/face-events-v1/synthetic-report.json"
            self.assertEqual((fixture/"report.json").read_bytes(),recorded.read_bytes())
            summary=json.loads((fixture/"report.json").read_text())
            self.assertEqual(summary["metrics"],json.loads((actual/"report.json").read_text())["review_metrics"])
            self.assertEqual(summary["archive_quality"]["rows"],37)
            self.assertAlmostEqual(summary["archive_quality"]["median_native_face_width_px"],31.2704)
            self.assertEqual(summary["archive_quality"]["reviewed_ground_truth_events"],0)


if __name__=="__main__":
    unittest.main()
