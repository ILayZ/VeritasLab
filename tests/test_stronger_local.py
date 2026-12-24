"""Frozen stronger local plan tests; no model or network calls."""
import importlib.util
import json
from pathlib import Path
import tempfile
import subprocess
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'experiments/llm/20261224-v3-stronger-local'
OLD=ROOT/'experiments/llm/20261224-v3-recognition-local'
spec=importlib.util.spec_from_file_location('stronger_driver',P/'driver.py')
d=importlib.util.module_from_spec(spec)
spec.loader.exec_module(d)


class StrongerLocal(unittest.TestCase):
    def test_exact_frozen_requests(self):
        items, requests=d.verify_plan(P/'plan')
        self.assertEqual(len(items),20)
        old=d.rp.read_rows(OLD/'results/qwen/truth/requests.jsonl')
        self.assertEqual(requests,[{**x,'body':{**x['body'],'model':d.MODEL}} for x in old])
        self.assertEqual((P/'plan/truth-plan.jsonl').read_bytes(),
                         (OLD/'plan/truth-plan.jsonl').read_bytes())
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'new'
            d.freeze(OLD/'plan/truth-plan.jsonl',out)
            for name in d.PLAN_FILES:
                self.assertEqual((out/name).read_bytes(),(P/'plan'/name).read_bytes())
            (out/'requests.jsonl').write_text('{}\n')
            with self.assertRaises(ValueError):
                d.verify_plan(out)

    def test_stage_inventory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'stage'
            d.stage(P/'plan',out)
            self.assertEqual({str(x.relative_to(out)) for x in out.rglob('*') if x.is_file()},
                             set(d.CODE_FILES)|{'plan/'+n for n in d.PLAN_FILES})

    def test_archive_inventory(self):
        expected = {
            'README.md', 'RESULTS.md', 'driver.py', 'score.py',
            '../../../tests/test_stronger_local.py',
            *('plan/' + n for n in d.PLAN_FILES),
            *('results/' + n for n in ('manifest.json', 'predictions.jsonl',
                                      'requests.jsonl', 'score.json', 'summary.json')),
        }
        entries = [line.split('  ', 1) for line in (P/'SHA256SUMS').read_text().splitlines()]
        self.assertEqual(len(entries), len(expected))
        self.assertEqual({name for _, name in entries}, expected)
        for digest, name in entries:
            self.assertEqual(d.digest(P/name), digest, name)

    def test_frozen_real_results_replay(self):
        """Post-run regression of the archived outcome, not a preregistered criterion."""
        actual=d.verify_results(P/'plan',P/'results')
        self.assertEqual(len(actual),20)
        self.assertTrue(all(r['status']=='valid' and r['p_true']==.5 for r in actual.values()))
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'score.json'
            subprocess.run([sys.executable,str(P/'score.py'),'--plan',str(P/'plan'),
                            '--result',str(P/'results'),'--output',str(out)],
                           check=True,cwd=ROOT)
            self.assertEqual(out.read_bytes(),(P/'results/score.json').read_bytes())

    def test_stub_journal_all_cases_and_corruption(self):
        calls=[]
        def transport(body):
            id_=json.loads(body['messages'][0]['content'].rsplit('\n',1)[1])['id']
            calls.append(id_)
            if len(calls)==2:
                return d.Reply('transport_error',error='TimeoutError')
            answer={'id':id_,'p_true':.5,'recognized':False,'reason':'fixture only'}
            if len(calls)==3:
                answer['reason']='bad \ud800'
            return d.Reply('http_ok',json.dumps({'model':d.MODEL,'choices':[
                {'finish_reason':'stop','message':{'content':json.dumps(answer)}}]}),200)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'result'
            d.collect(P/'plan',out,transport,'fixture','fixture only')
            rows=d.verify_results(P/'plan',out)
            self.assertEqual(len(calls),20)
            self.assertEqual(sum(r['status']=='valid' for r in rows.values()),18)
            self.assertEqual(rows[calls[1]]['status'],'transport_error')
            self.assertEqual(rows[calls[2]]['status'],'invalid_response')
            with (out/'predictions.jsonl').open('a') as f:
                f.write('{}\n')
            with self.assertRaises(ValueError):
                d.verify_results(P/'plan',out)


if __name__=='__main__':
    unittest.main()
