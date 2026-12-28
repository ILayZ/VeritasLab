"""Tiny invented fold/noise fixtures. No RLT inputs."""
import dataclasses
import importlib.util
import importlib.metadata
import unittest
from unittest.mock import patch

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
        self.assertEqual(result["roles"],{"witness":0,"defendant":0,"unknown":len(labels)})
        self.assertEqual(result["fold_receipt_sha256"],sha)
        self.assertNotIn("partitions",result)
        self.assertNotIn("support",result)
        # Unknown roles cannot be learned as a third role category.
        coins = [dict.fromkeys(plan["support"],0)]
        role = e._fit_arm(p,labels,plan,"random","role",coins)
        majority = e._fit_arm(p,labels,plan,"random","majority",coins)
        self.assertEqual(role,majority)

    def test_synthetic_preflight_rejects_new_fixture_role_before_fit(self):
        clips,labels=v.synthetic_clips()
        p=v.prepare(clips)
        r=p.rows[0]
        changed=dataclasses.replace(p,rows=(dataclasses.replace(r,role="toy_unreviewed"),*p.rows[1:]))
        with patch.object(v,"prepare",return_value=changed), patch.object(e,"_diagnostic") as fit:
            with self.assertRaisesRegex(ValueError,"unmapped raw role"):
                e.synthetic_preflight()
            fit.assert_not_called()

    def test_role_map_and_blind_receipt(self):
        clips,labels=v.synthetic_clips()
        p=v.prepare(clips)
        categories={r.role for r in p.rows}
        mapping={k:"witness" if k=="toy_witness" else "defendant" for k in categories}
        digest=e.canonical_digest(mapping)
        mapped=e.canonicalize_roles(p,mapping,expected_role_map_sha=digest)
        self.assertEqual(len(mapped.rows),len(p.rows))
        self.assertEqual({r.role for r in mapped.rows},{"witness","defendant"})
        with self.assertRaisesRegex(ValueError,"role map receipt"):
            e.canonicalize_roles(p,mapping,expected_role_map_sha="0"*64)
        incomplete=dict(mapping)
        incomplete.pop(next(iter(categories)))
        with self.assertRaisesRegex(ValueError,"unmapped"):
            e.canonicalize_roles(p,incomplete,expected_role_map_sha=e.canonical_digest(incomplete))
        unknown_map=dict.fromkeys(categories,"unknown")
        unknown=e.canonicalize_roles(p,unknown_map,expected_role_map_sha=e.canonical_digest(unknown_map))
        self.assertEqual({r.role for r in unknown.rows},{"unknown"})
        # Passing the support check cannot bypass the independently approved map.
        with patch.object(v,"d11_support",return_value=True):
            with self.assertRaisesRegex(ValueError,"role map receipt"):
                e.freeze_folds(p,{r.index:labels[r.index] for r in p.rows})

    def test_attrition_requires_full_exact_support(self):
        clips,labels=v.synthetic_clips()
        p=v.prepare(clips)
        labels=dict(enumerate(labels)) if not isinstance(labels,dict) else labels
        report=e.attrition_after_reveal(p,labels)
        self.assertEqual(sum(report["eligible"].values()),len(p.rows))
        self.assertEqual(sum(sum(row.values()) for row in report["excluded_by_reason"].values()),len(p.exclusions))
        with self.assertRaisesRegex(ValueError,"full label"):
            e.attrition_after_reveal(p,{r.index:labels[r.index] for r in p.rows})

    @unittest.skipUnless(numeric(),"pinned sklearn unavailable")
    def test_role_mapping_bound_before_fit(self):
        clips,labels=v.synthetic_clips()
        p=v.prepare(clips)
        labels={r.index:labels[r.index] for r in p.rows}
        mapping=dict.fromkeys({r.role for r in p.rows},"unknown")
        sha=e.canonical_digest(mapping)
        plan=e.freeze_folds(p,labels,seeds=(0,),folds=3,require_support=False,
                            role_map=mapping,expected_role_map_sha=sha)
        self.assertEqual(plan["role_map_sha256"],sha)
        changed=dict.fromkeys(mapping,"witness")
        with self.assertRaisesRegex(ValueError,"receipt mismatch"):
            e._diagnostic(p,labels,plan,expected_plan_sha=e.canonical_digest(plan),
                          bootstrap=50,noise_count=0,require_support=False,
                          role_map=changed,expected_role_map_sha=e.canonical_digest(changed))
        result=e._diagnostic(p,labels,plan,expected_plan_sha=e.canonical_digest(plan),
                             bootstrap=50,noise_count=0,require_support=False,
                             role_map=mapping,expected_role_map_sha=sha)
        self.assertEqual(result["roles"],{"witness":0,"defendant":0,"unknown":len(labels)})
