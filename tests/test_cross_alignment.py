import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import unittest

from veritaslab.cross_alignment import detect, evaluate, validate, predict_all


def segment(native_start=3000, native_end=13000, common_start=0, common_end=10000, error=15):
    return {"native_start_ms":native_start,"native_end_ms":native_end,
            "common_start_ms":common_start,"common_end_ms":common_end,
            "error_bound_ms":error,"reviewed":True}


def example(name="match", domain="scripted"):
    return {"id":"SYNTHETIC_"+name,"source_kind":"synthetic","domain":domain,
            "media_sha256":hashlib.sha256(name.encode()).hexdigest(),"speaker_id":"actor_a",
            "utterance":{"speaker_id":"actor_a","start_ms":4000,"end_ms":4700,
                         "label":"affirm","mode":"explicit","evidence_ref":"synthetic-speech"},
            "gesture":{"speaker_id":"actor_a","start_ms":1100,"end_ms":1500,
                       "label":"nod","evidence_ref":"synthetic-gesture",
                       "frame_pts_ms":list(range(1100,1501,40)),"track_verified":True,
                       "single_target":True,"occluded":False,"cut":False,
                       "discontinuous":False,"confidence":0.95},
            "clocks":{"speech":[segment()],"gesture":[segment(0,10000,0,10000)]},
            "review":{"reviewer_ids":["synthetic-input-a","synthetic-input-b"],
                      "speaker_verified":True,"question_verified":True,
                      "complete_answer_verified":True,"av_sync_verified":True,
                      "shot_inventory_verified":True}}


def key(case, mismatch):
    return {"id":case["id"],"mismatch":mismatch,
            "reviewer_ids":["synthetic-key-a","synthetic-key-b"],
            "evidence_ref":"synthetic-independent-oracle"}


def fixture():
    result=[]
    def add(name, label, mutate=None, domain="scripted"):
        c=example(name,domain)
        if mutate: mutate(c)
        result.append((c,key(c,label)))
    add("affirm_nod",False)
    add("affirm_shake",True,lambda c:c["gesture"].update(label="shake"))
    add("deny_nod",True,lambda c:c["utterance"].update(label="deny"))
    add("deny_shake",False,lambda c:(c["utterance"].update(label="deny"),c["gesture"].update(label="shake")))
    add("quotation",None,lambda c:c["utterance"].update(mode="quotation"))
    add("double_negation",None,lambda c:c["utterance"].update(mode="double_negation"))
    add("backchannel",None,lambda c:c["utterance"].update(mode="backchannel"))
    add("unknown_gesture",None,lambda c:c["gesture"].update(label="unknown"))
    add("cut",True,lambda c:c["gesture"].update(cut=True,label="shake"))
    add("missing",True,lambda c:c.update(gesture=None))
    add("wrong_speaker",None,lambda c:c["gesture"].update(speaker_id="actor_b"))
    add("unreviewed_sync",False,lambda c:c["review"].update(av_sync_verified=False))
    add("duplicate_pts",True,lambda c:(c["gesture"]["frame_pts_ms"].insert(2,1140),c["gesture"].update(label="shake")))
    add("sparse_pts",True,lambda c:c["gesture"].update(frame_pts_ms=[1100,1300,1500],label="shake"))
    add("second_face",True,lambda c:c["gesture"].update(single_target=False,label="shake"))
    add("occlusion",True,lambda c:c["gesture"].update(occluded=True,label="shake"))
    add("shift_sensitive",True,lambda c:c["gesture"].update(start_ms=1600,end_ms=1800,frame_pts_ms=list(range(1600,1801,40)),label="shake"))
    add("drift",False,lambda c:c["clocks"]["speech"].__setitem__(0,segment(common_end=10030)))
    add("different_domain",True,lambda c:c["gesture"].update(label="shake"),domain="game_object_description")
    def joins(c):
        # Nine discontinuities, each with a different native gap. Derived
        # segment mapping aligns the event after the ninth join.
        starts=[]; native=3000
        for i in range(10):
            starts.append(segment(native,native+1000,1000*i,1000*(i+1),10))
            native+=1000+17+i
        c["clocks"]["speech"]=starts
        x=starts[-1]["native_start_ms"]
        c["utterance"].update(start_ms=x+100,end_ms=x+900)
        c["gesture"].update(start_ms=9320,end_ms=9600,frame_pts_ms=list(range(9320,9601,40)))
    add("nine_joins",False,joins)
    def cross(c):
        c["clocks"]["speech"]=[segment(3000,4250,0,1250),segment(4278,13000,1250,9972)]
    add("join_spanning",True,cross)
    return [c for c,k in result],[k for c,k in result]


class CrossAlignmentTests(unittest.TestCase):
    def test_controls(self):
        cases,keys=fixture()
        p={r["id"]:detect(r) for r in cases}
        for name,expected in [("affirm_nod",False),("affirm_shake",True),("deny_nod",True),
                              ("deny_shake",False),("drift",False),("nine_joins",False)]:
            row=p["SYNTHETIC_"+name]
            self.assertEqual(row["status"],"valid")
            self.assertIs(row["mismatch"],expected)
            self.assertIn("evidence_ref",row["speech_span"])
        self.assertAlmostEqual(p["SYNTHETIC_drift"]["speech_span"]["start_ms"],1003)
        self.assertAlmostEqual(p["SYNTHETIC_nine_joins"]["speech_span"]["start_ms"],9100)
        for k,r in p.items():
            if k not in {"SYNTHETIC_"+x for x in ("affirm_nod","affirm_shake","deny_nod","deny_shake","drift","nine_joins","different_domain")}:
                self.assertEqual(r["status"],"abstain",k)
                self.assertIsNone(r["mismatch"])
        self.assertEqual(p["SYNTHETIC_join_spanning"]["reason"],"speech_outside_segment_or_join_spanning")
        self.assertEqual(p["SYNTHETIC_shift_sensitive"]["reason"],"alignment_shift_sensitive")
        report=evaluate(cases,list(p.values()),keys)
        self.assertEqual(report["real_evaluation_status"],"BLOCKED_NO_INDEPENDENT_REAL_MISMATCH_LABELS")
        self.assertEqual(report["groups"]["synthetic:scripted"]["precision"],1)
        self.assertLess(report["groups"]["synthetic:scripted"]["recall_all_reviewed_mismatch"],1)
    def test_archived_cli_replay(self):
        root=Path(__file__).resolve().parents[1]
        archive=root/"experiments/cross/synthetic-v1"
        with TemporaryDirectory() as d:
            output=Path(d)/"result"
            subprocess.run([sys.executable,"-m","veritaslab.cross_alignment",
                            "--cases",str(archive/"cases.jsonl"),"--key",str(archive/"key.jsonl"),
                            "--output",str(output)],cwd=root,check=True,capture_output=True)
            for name in ("predictions.jsonl","report.json"):
                self.assertEqual((archive/name).read_bytes(),(output/name).read_bytes())
        cases,keys=fixture()
        for name,rows in (("cases",cases),("key",keys)):
            self.assertEqual([json.loads(line) for line in (archive/(name+".jsonl")).read_text().splitlines()],rows)

    def test_actual_scripted_registry_contract(self):
        from veritaslab.scripted_scenes import load_catalog
        root=Path(__file__).resolve().parents[1]
        rows=[json.loads(line) for line in (root/"datasets/scripted-v1/annotations.synthetic.jsonl").read_text().splitlines()]
        ids=load_catalog(root/"datasets/ekman/v1/catalog.json")
        scene=rows[0]; c=example()
        c.update(id=scene["id"],speaker_id=scene["actor_id"],media_sha256=scene["timebase"]["media_sha256"])
        c["utterance"]["speaker_id"]=c["speaker_id"]
        c["gesture"]["speaker_id"]=c["speaker_id"]
        out=predict_all([c],rows,ids)[0]
        self.assertEqual(out["status"],"valid")
        # Narrative labels are never read by the classifier.
        altered=copy.deepcopy(rows)
        n=altered[0]["narrative"]
        n.update(intended_veracity="unknown",review_status="unreviewed",reviewer_ids=[],votes=[],evidence_ref=None)
        self.assertEqual(out,predict_all([c],altered,ids)[0])
        c["media_sha256"]="0"*64
        self.assertEqual(predict_all([c],rows,ids)[0]["reason"],"scripted_registry_identity_or_question_mismatch")
        c["media_sha256"]=scene["timebase"]["media_sha256"]
        c["utterance"].update(start_ms=5000,end_ms=5600)
        c["gesture"].update(start_ms=2120,end_ms=2600,frame_pts_ms=list(range(2120,2601,40)))
        self.assertEqual(predict_all([c],rows,ids)[0]["reason"],"scripted_span_outside_scene")

    def test_invalid_inputs(self):
        for f in (lambda c:c.update(mismatch=True),lambda c:c.update(source_kind="authorized_local"),
                  lambda c:c["clocks"]["speech"].append(segment(3500,4000,500,1000)),
                  lambda c:c["gesture"].update(confidence=True)):
            c=example();f(c)
            with self.assertRaises(ValueError):validate(c)
    def test_prediction_provenance(self):
        c=example(); p=detect(c); k=key(c,False)
        self.assertEqual(evaluate([c],[p],[k])["groups"]["synthetic:scripted"]["correct"],1)
        for field, value in (("media_sha256","f"*64), ("speaker_id","other"),
                             ("domain","interview"), ("source_kind","authorized_local")):
            with self.subTest(field=field):
                stale=dict(p,**{field:value})
                with self.assertRaisesRegex(ValueError,"Prediction provenance differs"):
                    evaluate([c],[stale],[k])
                missing=dict(p); del missing[field]
                with self.assertRaisesRegex(ValueError,"Prediction provenance differs"):
                    evaluate([c],[missing],[k])
        stale=dict(p,media_sha256="f"*64,speaker_id="other",status="abstain",mismatch=None)
        with self.assertRaisesRegex(ValueError,"Prediction provenance differs"):
            evaluate([c],[stale],[k])

    def test_explicit_independent_key(self):
        c=example();p=detect(c);k=key(c,False)
        for keyrows in ([],[k,k],[dict(k,reviewer_ids=c["review"]["reviewer_ids"])],
                        [dict(k,mismatch=0)],
                        [dict(k,reviewer_ids=["SYNTHETIC-INPUT-A","synthetic-key-b"])],
                        [dict(k,reviewer_ids=["same"," SAME "])]):
            with self.assertRaises(ValueError):evaluate([c],[p],keyrows)
    def test_reviewer_alias_rejected(self):
        for ids in (["reviewer"," reviewer "],["reviewer","REVIEWER"]):
            c=example(); c["review"]["reviewer_ids"]=ids
            with self.assertRaises(ValueError):detect(c)

    def test_scale_and_common_clock_cadence(self):
        c=example()
        c["clocks"]["speech"][0]["common_end_ms"]=1000000
        self.assertEqual(detect(c)["reason"],"speech_clock_scale_outside_frozen_bounds")
        c=example()
        c["clocks"]["gesture"][0]["common_end_ms"]=10400
        c["gesture"]["frame_pts_ms"]=[1100,1200,1300,1400,1500]
        self.assertEqual(detect(c)["reason"],"mapped_frame_gap_too_large")

    def test_abstain_at_uncertain_bounds(self):
        c=example()
        c["clocks"]["speech"][0]["error_bound_ms"]=101
        self.assertEqual(detect(c)["reason"],"speech_clock_unreviewed_or_uncertain")


if __name__=="__main__":
    unittest.main()
