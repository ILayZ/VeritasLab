"""Pure-stdlib tests for the exposed-test question-shift reference policy."""
import importlib.util
from pathlib import Path
import unittest

SPEC = importlib.util.spec_from_file_location(
    "i3d_policy", Path(__file__).resolve().parents[1] /
    "experiments/i3d/question-shift/policy.py")
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)

def row(speaker, q, value, label=0):
    return {"speaker":speaker,"question":q,"label":label,
            "features":None if value is None else {c:value for c in P.RESTRICTED}}

class ReferencePolicyTests(unittest.TestCase):
    def test_outer_hold_and_other_question_only(self):
        rows = [row("A",1,1000),row("A",1,999),row("A",2,4),
                row("A",2,6),row("A",3,2),row("A",4,9000),row("B",3,80)]
        refs = P.references(rows,4)
        self.assertEqual(P.normalized(rows[-2],refs)[0],8994)
        # q1 baseline excludes both q1 examples and outer q4.
        self.assertEqual(P.normalized(rows[0],refs)[0],996)
        self.assertNotIn(rows[-2],refs["A"])
    def test_reference_is_label_free(self):
        rows = [row("A",1,3),row("A",2,7),row("A",3,20)]
        before = P.normalized(rows[2],P.references(rows,3))
        for r in rows:
            del r["label"]
        after = P.normalized(rows[2],P.references(rows,3))
        self.assertEqual(before,after)
    def test_common_support_and_exclusions(self):
        rows = [row("A",1,3),row("A",2,7),row("A",3,20),row("B",1,1),
                row("B",3,20),row("C",1,1),row("C",2,None),row("C",3,9)]
        planned,eligible,_ = P.select(rows,3,test=True)
        self.assertEqual(len(planned),3)
        self.assertEqual([r["speaker"] for r in eligible],["A"])
        planned,eligible,_=P.select(rows,3)
        self.assertEqual(len(planned),5)
        self.assertEqual(eligible,[]) # no held-out rows can rescue references
    def test_whitelist(self):
        self.assertEqual(len(P.RESTRICTED_TEXT),5)
        self.assertEqual(len(P.RESTRICTED_VOICE),37)
        self.assertEqual(len(set(P.RESTRICTED)),42)
        for key in P.RESTRICTED:
            self.assertFalse(any(x in key for x in ("count","duration","frequency","speech_rate","side","audio_snr","delta")))
        self.assertIn("pause_pause_ratio",P.RESTRICTED)
        self.assertNotIn("complexity_en",P.RESTRICTED)
    def test_bad_question_rejected(self):
        with self.assertRaises(ValueError):
            P.select([],9)

if __name__=="__main__":
    unittest.main()
