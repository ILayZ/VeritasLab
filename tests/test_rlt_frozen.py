"""Public tests use only invented tables and arrays; no real source files."""
import ast
import importlib.util
from pathlib import Path
import tempfile
import unittest

HAS_EXPERIMENTS = all(importlib.util.find_spec(m) for m in ("numpy","pandas","scipy","sklearn"))


class SourceContract(unittest.TestCase):
    def test_runner_is_local_only_and_frozen(self):
        path=Path(__file__).parents[1]/"veritaslab"/"rlt_frozen.py"
        tree=ast.parse(path.read_text())
        imported=set()
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                imported.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node,ast.ImportFrom):
                imported.add((node.module or "").split(".")[0])
        self.assertFalse(imported & {"requests","urllib","http","socket","subprocess"})
        constants={n.targets[0].id:n.value for n in tree.body
                   if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
        self.assertEqual(ast.literal_eval(constants["PLAN"]),"ae79441f64ceafabcdc6fd2ed1c130fbf89dd808")
        self.assertEqual(ast.literal_eval(constants["BOOT_SEED"]),20261228)
        self.assertEqual(ast.literal_eval(constants["BOOT_N"]),10000)
        self.assertEqual(ast.literal_eval(constants["C_GRID"]),[.01,.1,1,10])


@unittest.skipUnless(HAS_EXPERIMENTS, "optional pinned experiment dependencies")
class FrozenTests(unittest.TestCase):
    def test_metadata_join_and_duplicates_fail_closed(self):
        import pandas as pd
        from veritaslab.rlt_frozen import validate_tables
        m=pd.DataFrame({"id":["c1","c2"],"file":["one","two"],"label":["lie","truth"],
                        "role":["other","witness"],"trial":["t1","t2"],"speaker":["s1","s2"],"gender":["M","F"]})
        f=pd.DataFrame({"id":["c2","c1"],"f0_mean":[2.,1.],"dur":[1.,2.],"ch_z":[.1,.2]})
        joined,cols=validate_tables(m,f,(2,2,2,2))
        self.assertEqual(joined.id.tolist(),["c1","c2"])
        self.assertEqual(cols,["f0_mean","dur"])
        bad=f.copy();bad.loc[1,["f0_mean","dur"]]=bad.loc[0,["f0_mean","dur"]]
        with self.assertRaisesRegex(ValueError,"duplicate"):
            validate_tables(m,bad,(2,2,2,2))
        bad=f.copy();bad.loc[1,"id"]="c3"
        with self.assertRaisesRegex(ValueError,"nonidentical"):
            validate_tables(m,bad,(2,2,2,2))

    def test_joint_components_and_paired_bootstrap(self):
        import numpy as np
        from veritaslab.rlt_frozen import components, contrast
        a=components(np.array(["s1","s1","s2","s3"]),np.array(["t1","t2","t2","t3"]))
        self.assertEqual(len(set(a)),2)
        self.assertEqual(a[0],a[2]);self.assertNotEqual(a[0],a[3])
        res=contrast(np.ones(4),np.zeros(4),a)
        self.assertEqual(res,{"delta":1.0,"ci":[1.0,1.0]})

    def test_gender_norm_uses_training_stats_only(self):
        import numpy as np
        from veritaslab.rlt_frozen import GenderNorm
        train=np.array([[1.,0.],[3.,0.],[10.,1.],[14.,1.]])
        transform=GenderNorm().fit(train)
        self.assertTrue(np.allclose(transform.transform(train),[[-1.],[1.],[-1.],[1.]]))
        self.assertTrue(np.allclose(transform.transform(np.array([[100.,0.],[100.,1.]])),[[98.],[44.]]))

    def test_nested_fit_actual_guards_and_same_support(self):
        import numpy as np
        from veritaslab.rlt_frozen import components,make_folds,fit_one
        from veritaslab.rlt_replication import synthetic_records
        rows=synthetic_records()
        speaker=np.array([r.speaker for r in rows]);trial=np.array([r.case for r in rows])
        data={"x":np.array([r.speech for r in rows]),"y":np.array([r.label for r in rows]),
              "duration":np.array([[r.length] for r in rows]),"role":np.array([r.role!="witness" for r in rows],int),
              "gender":np.array([i%2 for i in range(len(rows))]),
              "groups":{"speaker":speaker,"trial":trial,"component":components(speaker,trial)}}
        for normalized in (False,True):
            folds=make_folds(data,"component",0,normalized)
            result=fit_one((data,"component",normalized,0,folds))
            self.assertEqual(result["fit_checks"],8*21)
            self.assertTrue(all(v==0 for v in result["outer_overlap"].values()))
            self.assertTrue(all(v==0 for v in result["inner_overlap"].values()))
            self.assertEqual(len(result["predictions"]["speech"]),len(rows))
            if not normalized:
                self.assertEqual(set(result["predictions"]),{"speech","role","length","majority","random"})

    def test_numeric_comparison_uses_only_exact_published_arm(self):
        import pandas as pd
        from veritaslab.rlt_frozen import compare_author
        report={"arms":{p:{"accuracy":{"speech":.6}} for p in ("random","speaker","trial")}}
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"author.csv"
            rows=[{"protocol":p,"seed":s,"fs":"speech","model":"LogReg","acc":.65 if p=="trial" else .6}
                  for p in ("random","speaker","trial") for s in range(10)]
            rows.extend([{"protocol":"trial","seed":s,"fs":"speech_gendernorm","model":"LogReg","acc":.6} for s in range(10)])
            pd.DataFrame(rows).to_csv(file,index=False)
            self.assertEqual(compare_author(report,file)["numeric_reproduction"],"not_reproduced")
            pd.DataFrame(rows[1:]).to_csv(file,index=False)
            self.assertEqual(compare_author(report,file)["numeric_reproduction"],"not_checkable")

            for bad in (None, "invalid", float("inf"), -0.01, 1.01):
                with self.subTest(bad=bad):
                    data=pd.DataFrame(rows[:30])
                    data["acc"]=.6
                    data["acc"]=data["acc"].astype(object)
                    data.loc[20,"acc"]=bad
                    data.to_csv(file,index=False)
                    self.assertEqual(compare_author(report,file)["numeric_reproduction"],"not_checkable")
            data.loc[20:29,"acc"]=None
            data.to_csv(file,index=False)
            self.assertEqual(compare_author(report,file)["numeric_reproduction"],"not_checkable")

    def test_private_receipt_does_not_overwrite(self):
        from veritaslab.rlt_frozen import digest,private_write
        with tempfile.TemporaryDirectory() as tmp:
            file=Path(tmp)/"receipt.json"
            h=private_write(file,{"invented":True})
            self.assertEqual(digest(file),h)
            self.assertEqual(file.stat().st_mode & 0o777,0o600)
            with self.assertRaisesRegex(ValueError,"overwrite"):
                private_write(file,{"invented":False})
