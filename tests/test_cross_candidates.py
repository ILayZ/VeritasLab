import copy
import unittest

from veritaslab.cross_candidates import scan


class CrossCandidateTests(unittest.TestCase):
    def test_only_same_role_lexical_overlap_not_truth(self):
        manifest={"schema":"veritaslab.box-of-lies.v1","episodes":[{"episode_id":"e1",
            "participants":[{"role":"host","speaker_id":"h"},{"role":"guest","speaker_id":"g"}],
            "rounds":[{"round_label":"unknown","turns":[
                {"turn_id":"t1","speaker_id":"h","alignment_status":"unverified","text":"Yes.","start_ms":0,"end_ms":200},
                {"turn_id":"t2","speaker_id":"g","alignment_status":"unverified","text":"No.","start_ms":300,"end_ms":500},
                {"turn_id":"t3","speaker_id":"g","alignment_status":"unverified","text":"I think so.","start_ms":600,"end_ms":800}]}]}]}
        def gesture(s,a,b):
            return {"episode_id":"e1","speaker_id":s,"alignment_status":"unverified",
                "annotation_start_ms":a,"annotation_end_ms":b,
                "category":"Head","observable_annotation":"Single Nod (Down)"}
        gestures=[gesture("h",20,160),gesture("h",300,480),gesture("g",600,800)]
        stage={"status":"review_required_not_model_input","scoreable_targets":0,
            "source_media_alignment_verified":0,"source_archive_sha256":"a"*64}
        report=scan(manifest,gestures,[],stage)
        self.assertEqual(report["turns"],3)
        self.assertEqual(report["turn_counts"]["host"]["inside_one_round"]["cooccurrence_candidates"],1)
        self.assertEqual(report["turn_counts"]["guest"]["inside_one_round"]["cooccurrence_candidates"],0)
        self.assertEqual(report["scoreable_cases"],0)
        alternate=copy.deepcopy(manifest)
        alternate["episodes"][0]["rounds"][0]["round_label"]="deceptive"
        self.assertEqual(scan(alternate,gestures,[],stage),report)
        with self.assertRaises(ValueError):
            scan(manifest,gestures,[],dict(stage,scoreable_targets=1))
