"""Public aggregate receipt and synthetic within-question policy checks."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT=Path(__file__).resolve().parents[1]/"experiments/i3d/within-question"

def load(name):
    spec=importlib.util.spec_from_file_location("within_question_"+name,ROOT/(name+".py"))
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

R=load("run")
P=load("project")
NUMERIC=importlib.util.find_spec("numpy") and importlib.util.find_spec("sklearn") and importlib.util.find_spec("scipy")

class WithinQuestionTests(unittest.TestCase):
    def test_feature_contract_and_fixed_protocol(self):
        self.assertEqual(len(R.TEXT),16)
        self.assertEqual(len(R.VOICE),111)
        self.assertEqual(len(R.RTEXT),5)
        self.assertEqual(len(R.RVOICE),37)
        self.assertEqual(len(R.LENGTH),7)
        self.assertEqual(len(R.NUISANCE),8)
        self.assertFalse(set(R.RTEXT+R.RVOICE)&set(R.LENGTH))
        self.assertEqual(hashlib.sha256((ROOT/"protocol.json").read_bytes()).hexdigest(),
                         "41a2478d35ead8b07680d7e1b70e5cfee5b02346b610a7940e3814e6da506dd7")

    def test_original_frozen_runner_and_numerical_logic_unchanged(self):
        frozen=ROOT/"run_frozen.py"
        self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(),
                         "97d575cda6ac004d8589f41b1b350cb70aa4cfd21706aa15bd022300cdddb0c1")
        def functions(path):
            return {node.name:node for node in ast.parse(path.read_text()).body if isinstance(node,ast.FunctionDef)}
        before,after=functions(frozen),functions(ROOT/"run.py")
        for name,old in before.items():
            if name=="dump":continue  # exclusive private write replaced intentionally
            current=after[name]
            if name in ("infer","score"):
                self.assertEqual(ast.unparse(current.body.pop(0)),"dest = private_destination(dest)")
            self.assertEqual(ast.dump(current),ast.dump(old))

    def test_private_output_preflight_never_loads_inputs_or_keys(self):
        invalid=ROOT/"should-not-write.json"
        with mock.patch.object(R,"versions",side_effect=AssertionError("read inputs")):
            with self.assertRaisesRegex(ValueError,"outside any Git working tree"):
                R.infer(None,None,invalid)
            with self.assertRaisesRegex(ValueError,"outside any Git working tree"):
                R.score(None,None,None,None,None,None,None,invalid)
        with tempfile.TemporaryDirectory() as d:
            missing=str(Path(d)/"nonexistent")
            commands=(("infer",missing,missing,str(invalid)),
                      ("score",*(missing for _ in range(7)),str(invalid)))
            for args in commands:
                result=subprocess.run([sys.executable,str(ROOT/"run.py"),*args],capture_output=True,text=True)
                self.assertNotEqual(result.returncode,0)
                self.assertIn("outside any Git working tree",result.stderr)
                self.assertNotIn("FileNotFoundError",result.stderr)
        self.assertFalse(invalid.exists())

    def test_private_output_owner_only_and_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            dest=Path(d)/"synthetic-private.json"
            obj={"test":"only invented data"}
            old_mask=os.umask(0o022)
            try:
                R.dump(dest,obj)
            finally:os.umask(old_mask)
            if os.name=="posix":self.assertEqual(stat.S_IMODE(dest.stat().st_mode),0o600)
            self.assertEqual(dest.read_bytes(),b'{\n  "test": "only invented data"\n}\n')
            with self.assertRaises(FileExistsError):R.dump(dest,{"changed":True})
            self.assertEqual(dest.read_bytes(),b'{\n  "test": "only invented data"\n}\n')

    def test_private_output_git_and_symlink_boundaries(self):
        with tempfile.TemporaryDirectory() as d:
            here=Path(d)
            tree=here/"tree"
            tree.mkdir(); marker=tree/".git"
            marker.mkdir()
            self.assertEqual(R.private_destination(tree/"out.json"),tree.resolve()/"out.json")
            (marker/"HEAD").write_text("ref: refs/heads/main\n")
            with self.assertRaisesRegex(ValueError,"outside any Git working tree"):
                R.dump(tree/"out.json",{})
            (here/"linked").symlink_to(tree,target_is_directory=True)
            with self.assertRaisesRegex(ValueError,"outside any Git working tree"):
                R.dump(here/"linked"/"out.json",{})
            (here/"dangling.json").symlink_to(here/"absent.json")
            with self.assertRaisesRegex(ValueError,"must not be a symlink"):
                R.dump(here/"dangling.json",{})
            self.assertFalse((here/"absent.json").exists())
            linked_worktree=here/"other-worktree"; linked_worktree.mkdir()
            (linked_worktree/".git").write_text("gitdir: ../tree/.git\n")
            with self.assertRaisesRegex(ValueError,"outside any Git working tree"):
                R.dump(linked_worktree/"out.json",{})
            with mock.patch.dict(os.environ,{"GIT_DIR":str(marker),"GIT_WORK_TREE":str(here)}):
                with self.assertRaisesRegex(ValueError,"Git environment overrides"):
                    R.dump(here/"out.json",{})
            self.assertFalse((here/"out.json").exists())
            self.assertFalse((tree/"out.json").exists())

    def test_single_gate_never_reads_own_question_or_other_person(self):
        rows=[{"id":i,"speaker":s,"question":q,"features":x}
              for i,s,q,x in (("t","a",1,{}),("other","a",1,{}),("ref","a",2,{}),
                              ("missing","a",3,None),("foreign","b",4,{}))]
        planned,valid=R.eligible_single(rows,1)
        self.assertEqual(len(planned),2)
        self.assertEqual(valid,[])
        rows.append({"id":"ref2","speaker":"a","question":4,"features":{}})
        self.assertEqual(R.eligible_single(rows,1)[1],planned)

    def test_pair_gate_and_fit_test_filters_are_question_local(self):
        rows=[{"id":str(q),"speaker":"s","question":q,"features":{} if q!=3 else None,
               "shared_held_questions":[1,2] if q!=4 else [1]} for q in R.QUESTIONS]
        self.assertEqual([x["id"] for x in R.eligible_pair(rows,1)[1]],["1"])
        self.assertEqual(R.eligible_pair(rows,4)[1],[])
        plan,valid,_=R.fold_inputs({s:rows for s in R.PARTITIONS},2,"pair")
        self.assertTrue(all([r["id"] for r in p]==["2"] for p in plan.values()))
        self.assertTrue(all([r["id"] for r in p]==["2"] for p in valid.values()))

    def test_random_is_repeatable_and_pair_namespace_is_historical(self):
        self.assertEqual(R.coin("pair-01-random","abc"),R.coin("pair-01-random","abc"))
        expected=int(hashlib.sha256(b"pair-01-random|52|abc").hexdigest(),16)&1
        self.assertEqual(R.coin("pair-01-random","abc"),expected)

    def test_public_shards_reassemble_and_match_held_support(self):
        import json
        report=json.loads(P.reassemble(ROOT))
        self.assertEqual(report["planned_test_speaker_blocks"],66)
        self.assertEqual(report["strict_raw_media_eligible"],0)
        for endpoint,count in (("single",453),("pair",192)):
            section=report["endpoints"][endpoint]
            self.assertTrue(all(m["eligible"]==count for m in section["macro"].values()))
            for q in section["folds"].values():
                support=q["counts"]["test"]["eligible"]
                self.assertTrue(all(m["eligible"]==support for m in q["metrics"].values()))
                self.assertEqual(q["metrics"]["neutral"]["accuracy"],.5)
            self.assertEqual(section["macro"]["neutral"]["auc"],.5)
        self.assertEqual(report["endpoints"]["pair"]["test_speakers_represented"],65)
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            raw=folder/"report.json"
            raw.write_bytes(P.reassemble(ROOT))
            P.project(raw,folder)
            self.assertEqual(P.reassemble(folder),raw.read_bytes())
            with (folder/"report.single.aggregate.json").open("ab") as f:f.write(b" ")
            with self.assertRaisesRegex(ValueError,"Changed report shard"):
                P.reassemble(folder)

    def test_projection_cli_creates_fresh_nested_destination_without_overwriting(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            raw=folder/"report.json"
            raw.write_bytes(P.reassemble(ROOT))
            dest=folder/"fresh"/"public-report"
            command=[sys.executable,str(ROOT/"project.py"),str(raw),str(dest)]
            self.assertFalse(dest.exists())
            result=subprocess.run(command,capture_output=True,text=True)
            self.assertEqual(result.returncode,0,result.stderr)
            names=("report.metadata.json","report.pair.aggregate.json","report.single.aggregate.json")
            for name in names:
                self.assertEqual((dest/name).read_bytes(),(ROOT/name).read_bytes())
            self.assertEqual(P.reassemble(dest),raw.read_bytes())
            again=subprocess.run(command,capture_output=True,text=True)
            self.assertNotEqual(again.returncode,0)
            for name in names:
                self.assertEqual((dest/name).read_bytes(),(ROOT/name).read_bytes())

    def test_projection_invalid_input_does_not_create_destination(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            raw=folder/"bad.json"
            raw.write_text("{}")
            dest=folder/"fresh"/"public-report"
            with self.assertRaisesRegex(ValueError,"Unexpected report bytes"):
                P.project(raw,dest)
            self.assertFalse(dest.parent.exists())

    def test_projection_collision_after_first_shard_leaves_destination_untouched(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d); raw=folder/"report.json"
            raw.write_bytes(P.reassemble(ROOT))
            dest=folder/"existing"; dest.mkdir()
            sentinel=dest/"report.single.aggregate.json"; sentinel.write_bytes(b"sentinel")
            with self.assertRaises(FileExistsError):P.project(raw,dest)
            self.assertEqual(list(dest.iterdir()),[sentinel])
            self.assertEqual(sentinel.read_bytes(),b"sentinel")
            sentinel.unlink()
            sentinel.symlink_to(folder/"not-created")
            with self.assertRaises(FileExistsError):P.project(raw,dest)
            self.assertEqual(list(dest.iterdir()),[sentinel])
            self.assertTrue(sentinel.is_symlink())
            self.assertFalse((folder/"not-created").exists())
            sentinel.unlink()
            P.project(raw,dest)
            self.assertEqual(P.reassemble(dest),raw.read_bytes())

    def test_projection_rolls_back_first_shard_if_second_collides_during_write(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d); raw=folder/"report.json"
            raw.write_bytes(P.reassemble(ROOT))
            dest=folder/"racing"; dest.mkdir()
            sentinel=dest/"report.single.aggregate.json"
            open_path=Path.open
            def race(path,*args,**kwargs):
                if path==sentinel and args==("xb",):
                    with open_path(path,"xb") as f:f.write(b"sentinel")
                return open_path(path,*args,**kwargs)
            with mock.patch.object(Path,"open",race):
                with self.assertRaises(FileExistsError):P.project(raw,dest)
            self.assertEqual(list(dest.iterdir()),[sentinel])
            self.assertEqual(sentinel.read_bytes(),b"sentinel")

    @unittest.skipUnless(NUMERIC,"Optional numerical dependencies")
    def test_numeric_pair_antisymmetry_and_negative_calibration(self):
        import numpy as np
        x=np.array([[-2.,0.],[-1.,1.],[1.,0.],[2.,-1.]])
        y=np.array([0,0,1,1])
        a,slope=R.fit_predict(x,y,x,y,x,True)
        b,_=R.fit_predict(x,y,x,y,-x,True)
        self.assertGreater(slope,0)
        self.assertTrue(np.allclose(np.array(a)+b,1))
        c,slope=R.fit_predict(x,y,x,1-y,x,True)
        self.assertLess(slope,0)
        self.assertEqual(c,[.5]*4)

    @unittest.skipUnless(NUMERIC,"Optional numerical dependencies")
    def test_numeric_shared_cluster_accuracy_auc_brier(self):
        import numpy as np
        y={"a":0,"b":1,"c":1,"d":0}
        p={"a":.1,"b":.9,"c":.5,"d":.5}
        speakers={"a":"x","b":"x","c":"z","d":"z"}
        point,draws=R.score_cells(y,p,speakers,np.array([[1,1],[2,0],[0,2]]),{"x":0,"z":1})
        self.assertEqual(point["accuracy"],.75)
        self.assertAlmostEqual(point["auc"],.875)
        self.assertAlmostEqual(point["brier"],.13)
        self.assertEqual(point["ties"],2)
        self.assertTrue(np.allclose(draws["accuracy"],[.75,1,.5]))

if __name__=="__main__":
    unittest.main()
