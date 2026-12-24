import json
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

if __name__=='__main__':unittest.main()
