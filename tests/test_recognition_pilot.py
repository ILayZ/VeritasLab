import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from veritaslab import recognition_pilot as r

ROOT=Path(__file__).resolve().parents[1]
PLAN=ROOT/'experiments/llm/20261224-v3-recognition-local/plan'

class RecognitionPilot(unittest.TestCase):
    def test_plan_rebuild_and_no_evidence_in_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);r.make_plan(ROOT/'datasets/v3',ROOT/'datasets/v3/masking-dev-sample',ROOT/'prompts/claim-only-v1.txt',ROOT/'prompts/recognition-only-v1.txt',out)
            for name in ('truth-plan.jsonl','probe-plan.jsonl','key/crosswalk.jsonl','plan-manifest.json'):
                self.assertEqual((out/name).read_bytes(),(PLAN/name).read_bytes())
        for name,n in (('truth-plan.jsonl',20),('probe-plan.jsonl',40)):
            rows=r.read_rows(PLAN/name);self.assertEqual(len(rows),n)
            self.assertTrue(all(set(x['input'])=={'id','claim','as_of'} for x in rows))
    def test_strict_response_and_failure(self):
        item={'id':'A','phase':'truth','arm':'unmasked'}
        def reply(content,model='M'):
            return SimpleNamespace(status='http_ok',http_status=200,raw_body=json.dumps({'model':model,'choices':[{'finish_reason':'stop','message':{'content':content}}]}))
        good='{"id":"A","p_true":0.5,"recognized":false,"reason":"No evidence"}'
        self.assertEqual(r.parse_response(reply(good),item,'M')['status'],'valid')
        self.assertEqual(r.parse_response(reply(good,'N'),item,'M')['status'],'model_mismatch')
        self.assertEqual(r.parse_response(reply(good.replace('0.5','true')),item,'M')['status'],'invalid_response')
        self.assertEqual(r.parse_response(reply('```json\n'+good+'\n```'),item,'M')['status'],'invalid_response')
    def test_fixture_plan_records_all_and_probe_requires_receipt(self):
        model=next(iter(r.MODELS));rev=r.MODELS[model]
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);calls=[]
            def fixture(req):
                calls.append(req);case=json.loads(req['messages'][0]['content'].rsplit('\n',1)[1]);body={'model':model,'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'id':case['id'],'p_true':0.5,'recognized':False,'reason':'fixture'})}}]}
                return SimpleNamespace(status='http_ok',http_status=200,raw_body=json.dumps(body))
            r.execute(PLAN,'truth',model,19211,out/'truth',20,rev,transport=fixture)
            self.assertEqual(len(calls),20);self.assertTrue(all(len(x['messages'])==1 and x['temperature']==0 for x in calls));self.assertEqual(len(r.read_rows(out/'truth/predictions.jsonl')),20)
            with self.assertRaises(ValueError):r.execute(PLAN,'probe',model,19211,out/'probe',40,rev,transport=fixture)
            with self.assertRaises(ValueError):r.execute(PLAN,'truth',model,19211,out/'bad',19,rev,transport=fixture)

    def test_receipt_requires_complete_matching_truth_run(self):
        archive=PLAN.parent/'results/qwen/truth'
        model='Qwen2.5-1.5B-Instruct-Q4_K_M'
        rev=r.MODELS[model]
        def never_called(_):
            self.fail('Invalid truth evidence must abort before transport')
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            truth=out/'truth'
            shutil.copytree(archive,truth)
            receipt=truth/'score-receipt.json'
            record=json.loads(receipt.read_text())
            def execute_probe(truth_dir=truth,rec=receipt):
                return r.execute(PLAN,'probe',model,19211,out/'probe',40,rev,rec,truth_run=truth_dir,transport=never_called)
            with self.assertRaises(ValueError):
                execute_probe(None)
            with self.assertRaises(ValueError):
                execute_probe(out/'missing')
            receipt.write_text(json.dumps(dict(record,truth_predictions_sha256='0'*64)))
            with self.assertRaises(ValueError):
                execute_probe()
            receipt.write_text(json.dumps(record))
            for file in ('predictions.jsonl','summary.json','manifest.json','requests.jsonl','score.json'):
                path=truth/file
                raw=path.read_bytes()
                if file.endswith('jsonl'):
                    path.write_bytes(raw+b'\n')
                else:
                    doc=json.loads(raw)
                    key={'summary.json':'predictions_sha256','manifest.json':'plan_sha256','score.json':'predictions_sha256'}[file]
                    path.write_text(json.dumps(dict(doc,**{key:'0'*64})))
                with self.subTest(file=file),self.assertRaises(ValueError):
                    execute_probe()
                path.write_bytes(raw)
            self.assertFalse((out/'probe').exists())
            calls=[]
            def fixture(req):
                calls.append(req)
                case=json.loads(req['messages'][0]['content'].rsplit('\n',1)[1])
                body={'model':model,'choices':[{'finish_reason':'stop','message':{'content':json.dumps({'id':case['id'],'confidence':0.5,'recognized':False,'explanation':'fixture'})}}]}
                return SimpleNamespace(status='http_ok',http_status=200,raw_body=json.dumps(body))
            r.execute(PLAN,'probe',model,19211,out/'probe',40,rev,receipt,truth_run=truth,transport=fixture)
            self.assertEqual(len(calls),40)
            self.assertEqual(len(r.verify_run(PLAN,out/'probe','probe',model)[0]),40)
            self.assertTrue(all(set(json.loads(q['messages'][0]['content'].rsplit('\n',1)[1]))=={'id','claim','as_of'} for q in calls))
    def test_optimized_interpreter_rejects_tampered_run(self):
        archive=PLAN.parent/'results/qwen/truth'
        with tempfile.TemporaryDirectory() as tmp:
            truth=Path(tmp)/'truth'
            shutil.copytree(archive,truth)
            # Update summary digest too: hash checks alone are not sufficient
            # when a request/response journal's contents were modified.
            path=truth/'requests.jsonl'
            rows=r.read_rows(path)
            rows[0]['body']['messages'][0]['content']+=' altered'
            path.write_bytes(r.dump_rows(rows))
            manifest=truth/'manifest.json'
            doc=json.loads(manifest.read_text())
            doc['requests_sha256']=r.sha(path.read_bytes())
            manifest.write_bytes(r.canonical(doc))
            script="from pathlib import Path; from veritaslab.recognition_pilot import verify_run; import sys; verify_run(Path(sys.argv[1]), Path(sys.argv[2]), 'truth')"
            result=subprocess.run([sys.executable,'-O','-B','-c',script,str(PLAN),str(truth)],cwd=ROOT,text=True,capture_output=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn('Request does not match frozen blind plan',result.stderr)
    def test_archived_runner_and_actual_receipts(self):
        snapshot=PLAN.parent/'runner_snapshot.py'
        for name in ('qwen','gemma'):
            root=PLAN.parent/'results'/name
            truth,sm=r.verify_run(PLAN,root/'truth','truth')
            probe,ps=r.verify_run(PLAN,root/'probe','probe',sm['model'])
            self.assertEqual(len(truth)+len(probe),60)
            for phase in ('truth','probe'):
                manifest=json.loads((root/phase/'manifest.json').read_text())
                self.assertEqual(manifest['runner_sha256'],r.sha(snapshot.read_bytes()))
            r.validate_score_receipt(PLAN,root/'truth',root/'truth/score-receipt.json',sm['model'])


if __name__=='__main__':unittest.main()
