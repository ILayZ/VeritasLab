import copy
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest
import zipfile

from veritaslab import box_of_lies as bol


def turn(tid, speaker, kind, a, b, text, q=None, label="unknown",
         annotation="unknown", review="reviewed", alignment="reviewed"):
    return {"turn_id": tid, "speaker_id": speaker, "kind": kind, "start_ms": a,
            "end_ms": b, "text": text, "question_turn_id": q,
            "annotation_label": annotation, "object_label": label, "review_status": review,
            "evidence_ref": "synthetic annotation review", "alignment_status": alignment}


def fixture(root, hosts=("host","host","host")):
    episodes = []
    for i, host in enumerate(hosts):
        guest = f"guest-{i}"
        name = f"episode-{i}"
        (root / f"{name}.mp4").write_bytes(f"synthetic stand-in {i}".encode())
        rnd = {"round_id": "r1", "start_ms": 0, "end_ms": 1000, "cutoff_ms": 800,
               "describer_id": guest, "round_label": "deceptive", "actual_object": "PRIVATE-OBJECT", "opponent_guess": "PRIVATE-GUESS",
               "game_outcome": "PRIVATE-OUTCOME", "review_status": "verified",
               "evidence_ref": "synthetic object review", "turns": [
                   turn("q", host, "question", 10, 100, "What color?"),
                   turn("a", guest, "answer", 100, 200, "Blue.", "q", "truthful", "deceptive"),
                   turn("b", guest, "description", 210, 300, "Round.", None, "ambiguous"),
                   turn("c", guest, "answer", 310, 400, "Square.", "not-in-source", "deceptive"),
                   turn("d", guest, "description", 700, 810, "AFTER-CUTOFF", None, "deceptive"),
                   turn("g", host, "guess", 820, 900, "PRIVATE-GUESS"),
                   turn("r", guest, "reveal", 910, 990, "PRIVATE-OBJECT")] }
        episodes.append({"episode_id": name, "source_id": f"source-{i}",
                         "media_file": f"{name}.mp4", "duration_ms": 1100, "clock_offset_ms": 50,
                         "participants": [{"speaker_id": host, "role": "host"},
                                          {"speaker_id": guest, "role": "guest"}],
                         "rounds": [rnd]})
    return {"schema": bol.SCHEMA, "corpus": "synthetic", "access_review": "fixture",
            "episodes": episodes}


EAF = b"""<ANNOTATION_DOCUMENT><TIME_ORDER>
<TIME_SLOT TIME_SLOT_ID="s1" TIME_VALUE="0"/><TIME_SLOT TIME_SLOT_ID="s2" TIME_VALUE="100"/>
<TIME_SLOT TIME_SLOT_ID="s3" TIME_VALUE="200"/><TIME_SLOT TIME_SLOT_ID="s4" TIME_VALUE="300"/>
</TIME_ORDER>
<TIER TIER_ID="Host_verbal"><ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a1" TIME_SLOT_REF1="s1" TIME_SLOT_REF2="s2"><ANNOTATION_VALUE>Which shape?</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION></TIER>
<TIER TIER_ID="Guest_verbal"><ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a2" TIME_SLOT_REF1="s2" TIME_SLOT_REF2="s3"><ANNOTATION_VALUE>A square.</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION>
<ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a5" TIME_SLOT_REF1="s3" TIME_SLOT_REF2="s4"><ANNOTATION_VALUE>Outside round</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION></TIER>
<TIER TIER_ID="Describer_Object"><ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a3" TIME_SLOT_REF1="s1" TIME_SLOT_REF2="s3"><ANNOTATION_VALUE>PRIVATE-OBJECT</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION></TIER>
<TIER TIER_ID="Veracity_description"><ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a4" TIME_SLOT_REF1="s2" TIME_SLOT_REF2="s3"><ANNOTATION_VALUE>lie</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION></TIER>
<TIER TIER_ID="Guest_Head"><ANNOTATION><ALIGNABLE_ANNOTATION ANNOTATION_ID="a6" TIME_SLOT_REF1="s2" TIME_SLOT_REF2="s3"><ANNOTATION_VALUE>Single Nod (Down)</ANNOTATION_VALUE></ALIGNABLE_ANNOTATION></ANNOTATION></TIER>
</ANNOTATION_DOCUMENT>"""


class BoxTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.key = b"x"*32
        self.manifest = fixture(self.root)

    def norm(self, obj=None):
        return bol.normalize(self.manifest if obj is None else obj, self.root, self.key)

    def test_blind_and_key_separated(self):
        result = self.norm()
        self.assertEqual(len(result["blind"]), 9)
        self.assertEqual(result["report"]["scoreable_targets"], 3)
        self.assertEqual(result["report"]["label_counts"], {"1": 3, "unknown": 6})
        text = json.dumps(result["blind"])
        for secret in ("PRIVATE", "AFTER-CUTOFF", "annotation_label", "media_sha256", "speaker_id"):
            self.assertNotIn(secret, text)
        for row in result["blind"]:
            self.assertEqual(set(row), {"id", "question", "answer"})
        self.assertEqual({r["id"] for r in result["blind"]}, {r["id"] for r in result["key"]})
        scored = [k for k in result["key"] if k["true"] is not None]
        self.assertTrue(all(k["true"] == 1 and k["annotation_label"] == "deceptive" for k in scored))
        cases = {c["id"]: c for c in result["cases"]}
        for k in scored:
            self.assertEqual((cases[k["id"]]["start_ms"], cases[k["id"]]["end_ms"]), (150, 250))
            self.assertEqual(cases[k["id"]]["question_span_ms"], [60,150])

    def test_host_connects_all_episodes(self):
        report = self.norm()["report"]
        self.assertFalse(report["strict_three_way_feasible"])
        self.assertEqual(report["strict_components"], 1)
        self.assertEqual(report["strict_split_counts"], {"unassigned": 9})
        self.assertFalse(report["guest_diagnostic_is_strict"])
        self.assertEqual(set(report["guest_diagnostic_split_counts"]), {"development", "validation", "test"})

    def test_conflicting_speaker_aliases_require_identity_review(self):
        for hosts in (("host", "HOST", "Host"), ("hôst", "ho\u0302st", "other"),
                      ("host", "ｈｏｓｔ", "other"), ("Straße", "STRASSE", "other")):
            with self.subTest(hosts=hosts), self.assertRaisesRegex(ValueError, "identity review required"):
                self.norm(fixture(self.root, hosts))
        # The CLI must reject before writing any private split artifacts.
        manifest_path = self.root / "manifest.json"
        manifest_path.write_text(json.dumps(fixture(self.root, ("host", "HOST", "Host"))))
        key_path = self.root / "key"
        key_path.write_bytes(self.key)
        output = self.root / "normalized"
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            bol.main(["import", "--manifest", str(manifest_path), "--media-root", str(self.root),
                      "--pseudonym-key", str(key_path), "--output", str(output)])
        self.assertEqual(exc.exception.code, 2)
        self.assertFalse(output.exists())

    def test_disjoint_groups_and_determinism(self):
        manifest = fixture(self.root, ("host-0","host-1","host-2"))
        r = self.norm(manifest)
        self.assertTrue(r["report"]["strict_three_way_feasible"])
        self.assertEqual(r, self.norm(manifest))
        reversed_input = copy.deepcopy(manifest)
        reversed_input["episodes"].reverse()
        self.assertEqual(r, self.norm(reversed_input))
        split_by_participant = {}
        for case in r["cases"]:
            for participant in case["participant_ids"]:
                self.assertEqual(split_by_participant.setdefault(participant, case["split"]), case["split"])

    def test_duplicate_round_and_episode(self):
        x = copy.deepcopy(self.manifest)
        x["episodes"][0]["rounds"].append(copy.deepcopy(x["episodes"][0]["rounds"][0]))
        with self.assertRaisesRegex(ValueError, "Repeated round"):
            self.norm(x)
        x = copy.deepcopy(self.manifest)
        x["episodes"][1]["source_id"] = x["episodes"][0]["source_id"]
        with self.assertRaisesRegex(ValueError, "Duplicate episode"):
            self.norm(x)
        x = copy.deepcopy(self.manifest)
        x["episodes"][1]["media_file"] = x["episodes"][0]["media_file"]
        with self.assertRaisesRegex(ValueError, "Duplicate media"):
            self.norm(x)

    def test_cutoff_alignment_missing_media_and_unreviewed(self):
        x = copy.deepcopy(self.manifest)
        x["episodes"][0]["rounds"][0]["cutoff_ms"] = 850
        with self.assertRaisesRegex(ValueError, "Outcome-bearing"):
            self.norm(x)
        x = copy.deepcopy(self.manifest)
        x["episodes"][0]["media_file"] = None
        x["episodes"][1]["rounds"][0]["turns"][1]["alignment_status"] = "unverified"
        x["episodes"][2]["rounds"][0]["turns"][1]["review_status"] = "unreviewed"
        self.assertEqual(self.norm(x)["report"]["scoreable_targets"], 0)

    def test_no_git_private_destination(self):
        repo = self.root / "repo"
        (repo / ".git").mkdir(parents=True)
        (repo / ".git/HEAD").write_text("ref: refs/heads/main")
        with self.assertRaises(ValueError):
            bol.write_private(self.norm(), repo / "unsafe")
        private = self.root / "out"
        bol.write_private(self.norm(), private)
        self.assertEqual(private.stat().st_mode & 0o777, 0o700)
        self.assertEqual((private/"key.jsonl").stat().st_mode & 0o777, 0o600)
        with self.assertRaises(ValueError):
            bol.write_private(self.norm(), private)

    def test_archive_staging_not_model_input(self):
        archive = self.root / "official-synthetic.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("README_data_sharing.txt", "| 1.BoL.An.Tr | Fictional Guest Part 1 |\n| 2.BoL.An.Tr | Fictional Guest Part 2 |\n")
            z.writestr("1.BoL.An.Tr.eaf", EAF)
            z.writestr("2.BoL.An.Tr.eaf", EAF.replace(b"A square.", b"A circle."))
        staged = bol.stage_archive(archive, self.key)
        self.assertEqual(staged["report"]["caption_distinct_guests"], 1)
        self.assertEqual(staged["report"]["scoreable_targets"], 0)
        self.assertEqual(staged["report"]["annotation_clock_alignment"], {
            "inside_one_round": 4, "outside_or_multiple_rounds": 2,
            "dominant_source_label": 2, "ambiguous_or_unmatched_label": 4})
        self.assertEqual(len(staged["review_gestures"]), 2)
        self.assertEqual(staged["review_gestures"][0]["alignment_status"], "unverified")
        self.assertNotIn("blind", staged)
        self.assertNotIn("PRIVATE-OBJECT", json.dumps(staged["review_manifest"]))
        with self.assertRaises(ValueError):
            self.norm(staged["review_manifest"])
        bol.write_private(staged, self.root / "stage")
        self.assertEqual(json.loads((self.root / "stage/review_manifest.json").read_text()), staged["review_manifest"])

    def test_eaf_and_archive_rejection(self):
        with self.assertRaises(ValueError):
            bol.read_eaf(b'<!DOCTYPE x [<!ENTITY x "x">]>' + EAF)
        with self.assertRaises(ValueError):
            bol.read_eaf(EAF.replace(b'TIME_VALUE="200"', b'TIME_VALUE="0"'))
        archive = self.root / "unsafe.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("media.mp4", b"fixture")
        with self.assertRaises(ValueError):
            bol.stage_archive(archive, self.key)


if __name__ == "__main__":
    unittest.main()
