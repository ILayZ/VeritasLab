"""Pair policy and optional numerical tests (no source records or key)."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest

PTH=Path(__file__).resolve().parents[1]/"experiments/i3d/pair-01"
sys.path.insert(0,str(PTH))
try:
    import policy as P
    import run as R
finally:
    sys.path.remove(str(PTH))

def row(i,s,q,val,label=None):
    r={"id":i,"speaker":s,"question":q,"features":None if val is None else {c:val for c in P.COLS}}
    if label is not None:r["label"]=label
    return r

class PairPolicy(unittest.TestCase):
    def test_seed_order_ignores_labels_and_original_order(self):
        a,b=row("a","s",1,1,1),row("b","s",1,2,0)
        pid=P.pair_id("s",1)
        order=P.order_pair([a,b],pid)
        a["label"],b["label"]=0,1
        self.assertEqual(order,P.order_pair([b,a],pid))
        self.assertNotEqual(pid,P.pair_id("s",2))

    def test_missing_partner_and_cross_pair_rejected(self):
        a,b=row("a","s",1,1),row("b","s",1,None)
        self.assertIsNone(P.difference(a,b))
        with self.assertRaises(ValueError): P.order_pair([a],P.pair_id("s",1))
        with self.assertRaises(ValueError): P.difference(a,row("c","t",1,2))
        with self.assertRaises(ValueError): P.difference(a,row("c","s",2,2))
        with self.assertRaises(ValueError): P.order_pair([a,a],P.pair_id("s",1))

    def test_signed_differences_antisymmetric_no_identifiers(self):
        a,b=row("a","s",1,12),row("b","s",1,2)
        ab,ba=P.difference(a,b),P.difference(b,a)
        self.assertEqual(ab,{c:-v for c,v in ba.items()})
        self.assertEqual(set(ab),set(P.COLS))
        self.assertFalse({"id","speaker","question","label","side","audio_snr","audio_quality_score"}&set(ab))
        self.assertEqual(len(P.FUSION),42)

    def test_reference_support_no_outer_or_own_question(self):
        rows=[row("a","s",1,1),row("b","s",2,2),row("c","s",3,None),row("d","s",4,4)]
        self.assertTrue(P.support(rows,1,1))
        self.assertFalse(P.support(rows,1,4))

    def test_select_isolation(self):
        rows=[dict(row(str(q),"s",q,q),shared_held_questions=[1,2,3,4]) for q in P.QUESTIONS]
        rows[1]["shared_held_questions"].remove(1)
        planned,eligible=R.select(rows,1)
        self.assertEqual([x["question"] for x in planned],[2,3,4])
        self.assertEqual([x["question"] for x in eligible],[3,4])
        planned,eligible=R.select(rows,1,test=True)
        self.assertEqual([x["question"] for x in eligible],[1])

    def test_equal_missing_support_and_removed_arm_rejected(self):
        rows={s:[dict(row(s+"1","s",1,1),shared_held_questions=[1,2,3,4]),
                 dict(row(s+"2","s",2,1),shared_held_questions=[1,2,3,4])] for s in ("fit","cal","test")}
        expected={"planned":1,"complete":1,"shared_complete":1,"speakers":1}
        fold={"counts":{s:dict(expected) for s in rows},
              "diagnostics":{s:{} for s in P.ARMS},
              "predictions":{s:{"test1":.5} for s in R.PREDICTION_NAMES}}
        R.verify_forecast_fold(fold,rows,1)
        for predictions in fold["predictions"].values():predictions["test1"]=None
        with self.assertRaisesRegex(ValueError,"supported pairs"):R.verify_forecast_fold(fold,rows,1)
        for predictions in fold["predictions"].values():predictions["test1"]=.5
        del fold["predictions"]["neutral"]
        with self.assertRaisesRegex(ValueError,"prediction arms"):R.verify_forecast_fold(fold,rows,1)

    def test_ties_and_rank_swap_extremes(self):
        self.assertEqual(P.credit(1,.5),.5)
        self.assertEqual(P.credit(0,.5),.5)
        self.assertIsNone(P.credit(1,None))
        for a,b in [(0.,1e-8),(1e-9,0.),(1.,1.-1e-8),(1.-1e-8,1.),(.7,.2),(.2,.7),(.4,.4)]:
            p,rev=P.pair_score(a,b),P.pair_score(b,a)
            self.assertAlmostEqual(p+rev,1.,places=12)
            if a!=b:self.assertEqual(P.credit(int(a>b),p),1.)
            else:self.assertEqual(p,.5)
        self.assertIsNone(P.pair_score(None,.7))

    @unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("sklearn"),"ML stack local only")
    def test_fit_and_shuffle_numerical(self):
        import numpy as np
        rows=[{"question":i//4+1} for i in range(12)]
        ys=np.array([0,1,1,0]*3)
        a=R.shuffle_labels(rows,ys,52)
        self.assertTrue(np.array_equal(a,R.shuffle_labels(rows,ys,52)))
        self.assertTrue(np.any(a!=ys))
        for j in range(0,12,4):self.assertEqual(sum(a[j:j+4]),sum(ys[j:j+4]))
        x=np.array([[-2.,0.],[-1.,1.],[1.,0.],[2.,-1.]])
        y=np.array([0,0,1,1])
        p,_,slope,error=R.fit_arm(x,y,x,y,x)
        swapped,_,_,_=R.fit_arm(x,y,x,y,-x)
        self.assertTrue(np.allclose(p+swapped,1))
        self.assertLessEqual(error,1e-12)
        self.assertGreater(slope,0)
        self.assertTrue(p[0]<.5<p[-1])

if __name__=="__main__":
    unittest.main()
