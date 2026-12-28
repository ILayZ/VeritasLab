"""Tiny invented fold/noise fixtures. No RLT inputs."""
import dataclasses
import importlib.util
import importlib.metadata
import unittest

from veritaslab import rlt_visual as v
from veritaslab import rlt_visual_eval as e


def numeric():
    return (importlib.util.find_spec("sklearn") is not None
            and importlib.metadata.version("scikit-learn")=="1.8.0")


class EvalProtocol(unittest.TestCase):
    @unittest.skipUnless(numeric(),"pinned sklearn unavailable")
    def test_receipt_before_fit_and_noise_common_support(self):
        clips,labels=v.synthetic_clips()
        p=v.prepare(clips)
        labels={r.index:labels[r.index] for r in p.rows}
        with self.assertRaisesRegex(ValueError,"support gate"):
            e.freeze_folds(p,labels)
        plan=e.freeze_folds(p,labels,seeds=(0,),folds=3,require_support=False)
        sha=e.canonical_digest(plan)
        with self.assertRaisesRegex(ValueError,"receipt mismatch"):
            e._diagnostic(p,labels,plan,expected_plan_sha="0"*64,
                          bootstrap=50,noise_count=1,require_support=False)
        r=p.rows[0]
        changed=dataclasses.replace(p,rows=(dataclasses.replace(r,face=(.9,)*32),*p.rows[1:]))
        with self.assertRaisesRegex(ValueError,"receipt mismatch"):
            e._diagnostic(changed,labels,plan,expected_plan_sha=sha,
                          bootstrap=50,noise_count=1,require_support=False)
        result=e._diagnostic(p,labels,plan,expected_plan_sha=sha,bootstrap=100,
                             noise_count=2,require_support=False)
        self.assertEqual(result["noise"]["count"],2)
        self.assertEqual(result["protocols"]["component"]["max_group_overlap"]["component"],0)
        self.assertEqual(result["protocols"]["alternate"]["max_group_overlap"]["component"],0)
        self.assertEqual(result["eligible"],len(labels))
        self.assertEqual(result["fold_receipt_sha256"],sha)
        self.assertNotIn("partitions",result)
        self.assertNotIn("support",result)
        # Unknown roles cannot be learned as a third role category.
        coins = [dict.fromkeys(plan["support"],0)]
        role = e._fit_arm(p,labels,plan,"random","role",coins)
        majority = e._fit_arm(p,labels,plan,"random","majority",coins)
        self.assertEqual(role,majority)
