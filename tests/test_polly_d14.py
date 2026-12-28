"""Synthetic reference checks for A-14; no real POLLY data."""
import copy
from dataclasses import replace
import hashlib
import json
from math import comb
from pathlib import Path
import random
import subprocess
import sys
import unittest
from unittest.mock import patch

import numpy as np
from veritaslab import polly_d14 as d

PROTOCOL = Path(__file__).parent / "fixtures/polly_d14/a14-candidate.md"


def analyze(rows=None, independence="CONFIRMED"):
    bundle = d.make_bundle(d.demo_rows() if rows is None else rows)
    return d.analyze_synthetic(bundle, d.synthetic_receipt(bundle, independence),
                               protocol=PROTOCOL.read_bytes(), protocol_head=d.PROTOCOL_HEAD)


class D14Tests(unittest.TestCase):
    def test_candidate_pin_and_cli(self):
        candidate = PROTOCOL.read_bytes()
        self.assertEqual(hashlib.sha256(candidate).hexdigest(), d.PROTOCOL_SHA256)
        self.assertIn(f"SHA-256 dataset.csv: {d.OFFICIAL_DATASET_SHA256}".encode(), candidate)
        result = subprocess.run([sys.executable, "-m", "veritaslab.polly_d14", "--synthetic", "demo",
                                 "--protocol", str(PROTOCOL), "--protocol-head", d.PROTOCOL_HEAD],
                                check=True, capture_output=True, text=True)
        self.assertEqual(json.loads(result.stdout), analyze())
        for arg in ("--input", "--real", "--manifest"):
            failed = subprocess.run([sys.executable, "-m", "veritaslab.polly_d14", arg, "does-not-exist"],
                                    capture_output=True)
            self.assertNotEqual(failed.returncode, 0)
        with self.assertRaises(d.Blocked):
            d.verify_candidate(PROTOCOL.read_bytes()+b"\n", d.PROTOCOL_HEAD)
        with self.assertRaises(d.Blocked):
            d.verify_candidate(PROTOCOL.read_bytes(), "0"*40)
        with self.assertRaises(d.Blocked):
            d.verify_candidate(PROTOCOL.read_bytes(), "295744a5726646eb5c1d0ca902119643dbe03604")

    def test_times(self):
        cases = {"60:00": 3600, "1:00:00": 3600, "120:59:59": 435599, " 000:00 ": 0,
                 "0:01": 1, "1:60": None, "1:00:60": None, "١:00": None,
                 "1:0": None, "1:00.0": None, "-1:00": None, "+1:00": None,
                 "1:00\n2:00": None, "": None, "1:60:00": None}
        for v, expected in cases.items():
            with self.subTest(v=v):
                self.assertEqual(d.parse_time(v), expected)

    def test_url_variants_and_rejects(self):
        vid = "AbC_123-xyZ"
        good = [f"https://WWW.YouTube.com/watch?v={vid}&t=20", f"http://m.youtube.com/shorts/{vid}",
                f"https://music.youtube.com/live/{vid}", f"https://youtube.com/embed/{vid}",
                f"https://youtube-nocookie.com/embed/{vid}", f"https://youtu.be/{vid}?si=tracking"]
        for url in good:
            self.assertEqual(d.youtube_id(url), vid)
        self.assertNotEqual(d.youtube_id(good[0].replace(vid, vid.lower())), vid)
        bad = [f"https://youtube.com/watch?v={vid}&v={vid}", f"https://youtu.be/{vid}?v=x",
               f"https://youtube.com/watch?v={vid}x", "https://youtube.com/watch?v=short",
               f"https://youtube.com:443/watch?v={vid}", f"https://youtube.com:/watch?v={vid}",
               f"https://user@youtube.com/watch?v={vid}", f"https://youtube.com.evil/watch?v={vid}",
               f"https://youtube-nocookie.com/watch?v={vid}", f"https://youtu.be/embed/{vid}",
               f"https://youtube.com/redirect?q={vid}", f"https://youtube.com/watch?v={vid}#v=other",
               f"https://youtu.be/{vid}/", f"https://youtube.com/watch?v=%41{vid[1:]}",
               f"https://youtube.com/watch?v={vid}&url=elsewhere", f"https://youtube.com/watch?v={vid[:-1]}é",
               f"https://www.www.youtube.com/watch?v={vid}"]
        for url in bad:
            with self.subTest(url=url):
                self.assertIsNone(d.youtube_id(url))

    def test_denominators_and_independent_reference(self):
        result = analyze()
        self.assertEqual((result["total_rows"], result["structural_pairs"], result["primary"]["N"],
                         result["valid_end"]["N"], result["nonoverlap"]["N"]), (8,4,3,2,1))
        self.assertEqual((result["invalid_start_pairs"], result["invalid_end_pairs"],
                          result["overlap_pairs"]), (1,1,1))
        self.assertEqual(result["primary"], {"N":3,"F_later":1,"F_earlier":1,"ties":1,"contrast":0})
        self.assertEqual(result["valid_end"]["contrast"], 0.25)
        self.assertEqual(result["nonoverlap"]["contrast"], 0.5)
        # Independent calculation with explicitly known synthetic truth;
        # use Python loops for bootstrap means and sorted quantile interpolation.
        rows = d.demo_rows()
        ordered = sorted((min(rows[2*i]["clip_sha256"], rows[2*i+1]["clip_sha256"]), score)
                         for i, score in enumerate([1.,.5,0.]))
        scores = [score for _, score in ordered]
        self.assertEqual(np.__version__, "2.3.5")
        draws = np.random.default_rng(20261228).integers(0, 3, size=(10000, 3))
        means = sorted(sum(scores[x] for x in indices)/3-.5 for indices in draws)
        def percentile(q):
            a = (len(means)-1)*q
            return means[int(a)] + (means[int(a)+1]-means[int(a)])*(a-int(a))
        self.assertEqual(result["primary_inference"]["bootstrap_ci_95"], [percentile(.025), percentile(.975)])
        self.assertEqual(result["primary_inference"]["exact_sign_p"], 1.)
        self.assertNotIn("primary_inference", result["valid_end"])
        serialized = json.dumps(result)
        for row in rows:
            for field in ("row_key","subject_name","video_url","clip_sha256"):
                self.assertNotIn(row[field], serialized)

    def test_order_and_side_symmetry_nonsymmetric(self):
        rows = d.demo_rows()
        rows[4]["clip_start"] = "3:00"
        rows[4]["clip_end"] = "3:20"
        first = analyze(rows)
        shuffled = rows.copy()
        random.Random(123).shuffle(shuffled)
        self.assertEqual(first, analyze(shuffled))
        flipped = analyze([dict(row, label="T" if row["label"]=="F" else "F") for row in rows])
        for key in ("primary","valid_end","nonoverlap"):
            self.assertEqual(first[key]["contrast"], -flipped[key]["contrast"])
            self.assertEqual(first[key]["F_later"], flipped[key]["F_earlier"])
        ci = first["primary_inference"]["bootstrap_ci_95"]
        for a,b in zip(ci, reversed(flipped["primary_inference"]["bootstrap_ci_95"])):
            self.assertAlmostEqual(a, -b)

    def test_independence_gate_alias_even_invalid_times(self):
        rows = d.demo_rows()
        # Last pair excluded for invalid start but repeated recording still blocks.
        for r in rows[-2:]:
            r["video_url"] = "https://www.youtube-nocookie.com/embed/SYNTH000001"
        result = analyze(rows)
        self.assertIn("repeated_recording_identity", result["inference_blockers"])
        self.assertIsNone(result["primary_inference"]["bootstrap_ci_95"])
        for r in rows[-2:]:
            r["video_url"] = "https://example.invalid/unknown"
        self.assertIn("unresolved_recording_identity", analyze(rows)["inference_blockers"])
        for decision in ("UNKNOWN", "FAILED"):
            result = analyze(independence=decision)
            self.assertEqual(result["primary"]["N"], 3)
            self.assertIsNone(result["primary_inference"]["exact_sign_p"])

    def test_rehearsal_source_gate(self):
        for url in (
            "https://youtu.be/AbC_123-xyZ",  # valid A-14 ID, not fictional
            "https://youtube.com/watch?v=AbC_123-xyZ",
            "https://example.com/any",
            "https://example.invalid.evil/any",
            "https://example.invalid:443/any",
        ):
            rows = d.demo_rows()
            rows[0]["video_url"] = url  # even an otherwise excluded row must fail
            with self.subTest(url=url), self.assertRaisesRegex(d.Blocked, "non_synthetic_video_source"):
                analyze(rows)
        variants = [
            "https://youtube.com/watch?v=SYNTH000001",
            "http://m.youtube.com/shorts/SYNTH000001",
            "https://music.youtube.com/live/SYNTH000001",
            "https://www.youtube-nocookie.com/embed/SYNTH000001",
            "https://youtu.be/SYNTH000001",
        ]
        for url in variants:
            self.assertTrue(d.synthetic_video_url(url))
            self.assertEqual(d.youtube_id(url), "SYNTH000001")
        rows = d.demo_rows()
        for row in rows[:2]:
            row["video_url"] = "https://fixture.invalid/unknown"
        result = analyze(rows)
        self.assertIn("unresolved_recording_identity", result["inference_blockers"])
        self.assertIsNone(result["primary_inference"]["bootstrap_ci_95"])

    def test_golden_twenty_asymmetric_pairs_and_exact_rng(self):
        # Independent fictional manifest order: ascending minima 1,3,...,39.
        scores = [1,0,1,.5,1,1,0,1,0,1,.5,1,1,0,1,0,1,.5,1,0]
        rows = []
        for i, score in enumerate(scores):
            fs, ts = ("2:00", "1:00") if score == 1 else ("1:00", "2:00") if score == 0 else ("1:00", "1:00")
            for j, (label, start) in enumerate(zip(("F", "T"), (fs, ts))):
                rows.append({
                    "row_key": f"SYNTH-GOLD-{i}-{j}", "subject_name": f"SYNTH-GOLD-{i}",
                    "video_url": f"https://youtu.be/SYNTH{i:06d}", "clip_start": start,
                    "clip_end": "3:00", "label": label, "verification_url": "",
                    "clip_sha256": f"{2*i+j+1:064x}",
                })
        # A reversed input order ensures the test fails if the hash sort is skipped.
        rows.reverse()
        rng = np.random.default_rng(20261228)
        golden_indices = rng.integers(0,20,size=(10000,20))
        means = sorted(sum(scores[j] for j in sample)/20-.5 for sample in golden_indices)
        def percentile(q):
            a = (len(means)-1)*q
            return means[int(a)] + (means[int(a)+1]-means[int(a)])*(a-int(a))
        expected_ci = [percentile(.025), percentile(.975)]
        with patch.object(d, "_inference", wraps=d._inference) as spy, \
                patch.object(np.random, "default_rng", wraps=np.random.default_rng) as seed_spy:
            result = analyze(rows)
            self.assertEqual(spy.call_args.args[0], scores)
            seed_spy.assert_called_once_with(20261228)
        self.assertEqual(result["primary"], {"N":20,"F_later":11,"F_earlier":6,"ties":3,"contrast":.125})
        self.assertEqual(result["primary_inference"]["bootstrap_ci_95"], expected_ci)
        self.assertAlmostEqual(expected_ci[0], -.075)
        self.assertAlmostEqual(expected_ci[1], .30)
        self.assertAlmostEqual(result["primary_inference"]["exact_sign_p"], 2 * sum(comb(17, k) for k in range(7)) / 2**17)
        # Reordering input and exchanging F/T must respect the same manifest order.
        shuffled = rows.copy()
        random.Random(127).shuffle(shuffled)
        self.assertEqual(result, analyze(shuffled))
        flipped = analyze([dict(row, label="T" if row["label"]=="F" else "F") for row in rows])
        self.assertAlmostEqual(flipped["primary"]["contrast"], -.125)
        for actual, expected in zip(flipped["primary_inference"]["bootstrap_ci_95"], expected_ci[::-1]):
            self.assertAlmostEqual(actual, -expected)

    def _decision_rows(self, scores):
        rows = []
        for i, score in enumerate(scores):
            fs, ts = ("2:00","1:00") if score == 1 else ("1:00","2:00") if score == 0 else ("1:00","1:00")
            for j, (label, start) in enumerate(zip(("F","T"),(fs,ts))):
                rows.append({"row_key": f"SYNTH-DECISION-{i}-{j}",
                             "subject_name": f"SYNTH-DECISION-{i}",
                             "video_url": f"https://youtu.be/SYNTH{i:06d}",
                             "clip_start": start, "clip_end": "3:00", "label": label,
                             "verification_url": "", "clip_sha256": f"{2*i+j+1:064x}"})
        return rows

    def test_exact_sign_is_exclusive_decision_rule(self):
        later = analyze(self._decision_rows([1]*6))
        earlier = analyze(self._decision_rows([0]*6))
        self.assertEqual(later["primary_decision"], "SHIFT_F_LATER")
        self.assertEqual(earlier["primary_decision"], "SHIFT_F_EARLIER")
        self.assertEqual(later["primary_inference"]["exact_sign_p"], .03125)
        self.assertEqual(earlier["primary_inference"]["exact_sign_p"], .03125)
        self.assertEqual(d._primary_decision(.05, .1), "SHIFT_F_LATER")
        self.assertEqual(d._primary_decision(.0500001, .1), "INSUFFICIENT_EVIDENCE_OF_SHIFT")
        self.assertEqual(d._primary_decision(None, 0), "DESCRIPTIVE_ONLY")
        # C-07 counterexample: the descriptive bootstrap excludes zero
        # while exact sign test is > .05. No significant conclusion is allowed.
        discordant = analyze(self._decision_rows([1]*37+[0]*22))
        self.assertGreater(discordant["primary_inference"]["bootstrap_ci_95"][0], 0)
        self.assertGreater(discordant["primary_inference"]["exact_sign_p"], .05)
        self.assertEqual(discordant["primary_decision"], "INSUFFICIENT_EVIDENCE_OF_SHIFT")
        self.assertIn("does not establish absence", discordant["primary_decision_note"])
        # A stronger sensitivity slice may not override the primary test.
        rows = self._decision_rows([1]*6+[0]*6)
        for row in rows[12:]:
            row["clip_end"] = row["clip_start"]
        sensitivity = analyze(rows)
        self.assertEqual(sensitivity["valid_end"]["contrast"], .5)
        self.assertEqual(sensitivity["primary_decision"], "INSUFFICIENT_EVIDENCE_OF_SHIFT")

    def test_degenerate_intervals_and_independence_caveat(self):
        for scores in ([1], [1]*3, [.5]*3):
            result = analyze(self._decision_rows(scores))
            ci = result["primary_inference"]
            self.assertEqual(ci["bootstrap_ci_95"][0], ci["bootstrap_ci_95"][1])
            self.assertEqual(ci["bootstrap_ci_status"], "UNINFORMATIVE_DEGENERATE")
            self.assertIn("metadata may be erroneous", ci["bootstrap_ci_independence_caveat"])
        ties = analyze(self._decision_rows([.5]*3))
        self.assertEqual(ties["primary_decision"], "DESCRIPTIVE_ONLY")
        for status in ("UNKNOWN","FAILED"):
            result = analyze(self._decision_rows([1]*6), independence=status)
            self.assertEqual(result["primary_decision"], "DESCRIPTIVE_ONLY")
            self.assertEqual(result["primary_inference"]["bootstrap_ci_status"], "UNAVAILABLE")
        empty = analyze([])
        self.assertEqual(empty["primary_decision"], "DESCRIPTIVE_ONLY")
        variable = analyze(self._decision_rows([1,0,.5]))
        self.assertEqual(variable["primary_inference"]["bootstrap_ci_status"], "DESCRIPTIVE_ONLY")

    def test_numpy_version_mismatch_is_blocked(self):
        with patch.object(np, "__version__", "2.3.4"):
            with self.assertRaisesRegex(d.Blocked, "^numpy_version_mismatch$"):
                analyze()

    def test_equal_end_and_start_is_invalid(self):
        rows = d.demo_rows()
        rows[0]["clip_end"] = rows[0]["clip_start"]
        result = analyze(rows)
        self.assertEqual(result["primary"]["N"], 3)
        self.assertEqual(result["valid_end"]["N"], 1)
        self.assertEqual(result["nonoverlap"]["N"], 0)

    def test_duplicate_json_key_is_rejected_even_with_matching_receipt(self):
        bundle = d.make_bundle(d.demo_rows())
        for field in ("dataset", "derived", "manifest"):
            original = getattr(bundle, field)
            marker = b'"row_key":'
            # Duplicate the exact same key/value, i.e. a parser silently accepting
            # the last value would appear to pass all remaining checks.
            altered = original.replace(marker,b'"row_key":"SYNTH-1-F",'+marker,1)
            self.assertNotEqual(altered, original)
            bad = replace(bundle, **{field: altered})
            with self.assertRaisesRegex(d.Blocked, "^duplicate_input_key$"):
                d.analyze_synthetic(bad, d.synthetic_receipt(bad), protocol=PROTOCOL.read_bytes(), protocol_head=d.PROTOCOL_HEAD)

    def test_subject_edge_whitespace_is_stripped_for_pairing(self):
        rows = d.demo_rows()[:2]
        baseline = analyze(rows)
        self.assertEqual(baseline["structural_pairs"], 1)
        for side in (0, 1):
            padded = copy.deepcopy(rows)
            padded[side]["subject_name"] = " \t" + padded[side]["subject_name"] + "\n "
            with self.subTest(side=side):
                self.assertEqual(analyze(padded), baseline)
        for row in rows:
            row["subject_name"] = " \t "
        self.assertEqual(analyze(rows)["structural_pairs"], 0)

    def test_video_url_edge_whitespace_is_stripped_literally(self):
        rows = d.demo_rows()[:2]
        baseline = analyze(rows)
        self.assertEqual(baseline["structural_pairs"], 1)
        for side in (0, 1):
            padded = copy.deepcopy(rows)
            padded[side]["video_url"] = " \t" + padded[side]["video_url"] + "\n "
            with self.subTest(side=side):
                self.assertEqual(analyze(padded), baseline)
        for row in rows:
            row["video_url"] = " \t "
        self.assertEqual(analyze(rows)["structural_pairs"], 0)

    def test_speaker_alias_collision(self):
        rows = d.demo_rows()
        for row in rows[-2:]:
            row["subject_name"] = "SYNTH-PERSON-1".replace("PERSON","person")
        self.assertIn("possible_repeated_person", analyze(rows)["inference_blockers"])
        for row in rows[:2]:
            row["subject_name"] = "SYNTH-A B"
        for row in rows[-2:]:
            row["subject_name"] = "SYNTH-A  B"
        self.assertIn("possible_repeated_person", analyze(rows)["inference_blockers"])

    def test_hash_duplicate_conflict_or_missing_stops_all(self):
        rows = d.demo_rows()
        for corrupt in ("", "A"*64, rows[0]["clip_sha256"]):
            clone = copy.deepcopy(rows)
            clone[-1]["clip_sha256"] = corrupt
            with self.assertRaises(d.Blocked):
                analyze(clone)
        bundle = d.make_bundle(rows)
        manifest = json.loads(bundle.manifest)
        manifest[0]["clip_sha256"] = "0"*64
        bad = replace(bundle, manifest=json.dumps(manifest).encode())
        with self.assertRaisesRegex(d.Blocked, "clip_hash"):
            d.analyze_synthetic(bad, d.synthetic_receipt(bad), protocol=PROTOCOL.read_bytes(), protocol_head=d.PROTOCOL_HEAD)
        bad = replace(bundle, manifest=json.dumps(manifest[1:]).encode())
        with self.assertRaisesRegex(d.Blocked, "one_to_one"):
            d.analyze_synthetic(bad, d.synthetic_receipt(bad), protocol=PROTOCOL.read_bytes(), protocol_head=d.PROTOCOL_HEAD)

    def test_receipt_mismatch_and_unconfirmed_access(self):
        bundle = d.make_bundle(d.demo_rows())
        base = d.synthetic_receipt(bundle)
        def attempt(receipt):
            return d.analyze_synthetic(bundle, receipt, protocol=PROTOCOL.read_bytes(), protocol_head=d.PROTOCOL_HEAD)
        for key, wrong in (("scope","M-13"), ("mode","REAL"), ("protocol_head","0"*40),
                           ("protocol_sha256","0"*64), ("implementation_sha256","0"*64),
                           ("synthetic_input_sha256", {})):
            receipt = copy.deepcopy(base)
            receipt["binding"][key] = wrong
            with self.assertRaises(d.Blocked):
                attempt(receipt)
        for role in d.ROLES[:-1]:
            receipt = copy.deepcopy(base)
            receipt["attestations"][role]["decision"] = "UNKNOWN"
            with self.assertRaises(d.Blocked):
                attempt(receipt)
        receipt = copy.deepcopy(base)
        receipt["attestations"]["c07_reviewer"]["name"] = receipt["attestations"]["executor_1"]["name"]
        with self.assertRaises(d.Blocked):
            attempt(receipt)
        receipt = copy.deepcopy(base)
        receipt["attestations"]["c07_reviewer"]["binding"]["protocol_head"] = "0"*40
        with self.assertRaises(d.Blocked):
            attempt(receipt)
        for changed in ("dataset","derived","manifest"):
            altered = replace(bundle, **{changed:getattr(bundle,changed)+b" "})
            with self.assertRaises(d.Blocked):
                d.analyze_synthetic(altered, base, protocol=PROTOCOL.read_bytes(), protocol_head=d.PROTOCOL_HEAD)

    def test_unreadable_implementation_fails_closed(self):
        bundle = d.make_bundle(d.demo_rows())
        receipt = d.synthetic_receipt(bundle)
        candidate = PROTOCOL.read_bytes()
        # Do not let filesystem exceptions disclose source paths or bypass the
        # fixed aggregate error contract, including at the public API boundary.
        for error in (PermissionError("private path"), FileNotFoundError("missing path")):
            with patch.object(d.Path, "read_bytes", side_effect=error):
                with self.assertRaisesRegex(d.Blocked, "^implementation_source_unreadable$"):
                    d.implementation_sha256()
                with self.assertRaisesRegex(d.Blocked, "^implementation_source_unreadable$"):
                    d.analyze_synthetic(bundle, receipt, protocol=candidate, protocol_head=d.PROTOCOL_HEAD)

    def test_input_correspondence_and_strict_synthetic_boundary(self):
        bundle = d.make_bundle(d.demo_rows())
        for field,value in (("label","T"),("clip_start","1:00"),("claim_factuality_status","F")):
            derived = json.loads(bundle.derived)
            derived[0][field] = value
            altered = replace(bundle, derived=json.dumps(derived).encode())
            with self.assertRaises(d.Blocked):
                d.analyze_synthetic(altered, d.synthetic_receipt(altered), protocol=PROTOCOL.read_bytes(), protocol_head=d.PROTOCOL_HEAD)
        rows = d.demo_rows()
        rows[0]["subject_name"] = "NOT-A-SYNTHETIC-NAME"
        with self.assertRaises(d.Blocked):
            analyze(rows)

    def test_empty_ties_and_all_rows_control(self):
        result = analyze([])
        self.assertIsNone(result["primary"]["contrast"])
        self.assertIsNone(result["primary_inference"]["exact_sign_p"])
        rows = d.demo_rows()[:2]
        rows[0]["clip_start"] = rows[1]["clip_start"]
        result = analyze(rows)
        self.assertEqual(result["primary"]["ties"], 1)
        self.assertIsNone(result["primary_inference"]["exact_sign_p"])
        self.assertEqual(result["primary_inference"]["bootstrap_ci_95"], [0.,0.])
        unpaired = d.demo_rows()[-1]
        rows.append(unpaired)
        result = analyze(rows)
        self.assertEqual(result["pairing_excluded_rows"], 1)
        self.assertEqual(result["verification_url_presence_all_rows"]["T"]["absent"], 2)

    def test_d12_unchanged_gate(self):
        from veritaslab import polly_selection as ps
        with self.assertRaises(ValueError):
            ps.analyze_polly_selection(ps.generate_synthetic_rows(), synthetic_only=False)


if __name__ == "__main__":
    unittest.main()
