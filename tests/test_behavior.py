import json
from pathlib import Path
import tempfile
import unittest

from veritaslab import behavior as b
from veritaslab.runner import Reply


class Behavior(unittest.TestCase):
    def test_frozen_plan_same_inputs_and_frozen_manifest(self):
        for cohort,expected in [('full',100),('diagnostic',24)]:
            plan,req=b.frozen_plan(b.DATA,b.PROMPTS,cohort,'local')
            self.assertEqual(len(req),expected)
            self.assertEqual(b.canonical(plan),(b.DATA/f'{cohort}-plan.json').read_bytes())
            by_id={}
            for q in req:
                payload=q['body']; self.assertEqual(len(payload['messages']),1)
                row=json.loads(payload['messages'][0]['content'].rsplit('\n',1)[1])
                self.assertEqual(set(row),b.CASE_FIELDS)
                by_id.setdefault(q['id'],{})[q['arm']]=row
            for arms in by_id.values():
                self.assertEqual(set(arms),set(b.ARMS))
                self.assertTrue(all(v==arms['direct'] for v in arms.values()))
        annotations=b.validate_data(b.DATA)
        self.assertEqual(sum(r['cohort']=='historical' for r in annotations),13)
        self.assertEqual(sum(r['cohort']=='synthetic' for r in annotations),12)
        self.assertTrue(all(r['consistency'] is None for r in annotations if r['cohort']=='historical'))

    def test_fixture_missing_key_and_abstention_coverage(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t);blind=out/'blind';blind.mkdir()
            (blind/'blind.jsonl').write_bytes((b.DATA/'blind.jsonl').read_bytes())
            plan,_=b.frozen_plan(blind,b.PROMPTS,'full','fixture')
            mp=out/'plan';mp.write_bytes(b.canonical(plan))
            with self.assertRaises(ValueError):
                b.run(blind,b.PROMPTS,'full','fixture',mp,out/'bad',99,transport=lambda _:self.fail('transport'))
            self.assertFalse((out/'bad').exists())
            b.run(blind,b.PROMPTS,'full','fixture',mp,out/'run',100)
            report=b.score(b.DATA,b.PROMPTS,mp,out/'run')
            self.assertEqual(report['recorded'],100)
            for arm in b.ARMS:
                for d in b.LABELS:
                    stat=report['groups']['all']['arms'][arm]['dimensions'][d]
                    self.assertEqual(stat['states']['abstained'],stat['annotated'])
                    self.assertEqual(stat['decision_coverage'],0)
                    self.assertIsNone(stat['accuracy_decided'])
            self.assertEqual(report['groups']['historical']['arms']['direct']['dimensions']['consistency']['annotated'],0)
            for d in b.LABELS:
                self.assertIsNone(report['groups']['all']['paired_combined_vs']['direct'][d]['accuracy_delta_common'])

    def test_grounding_is_dimension_specific_and_raw_replay(self):
        case=next(r for r in b.read_cases(b.DATA) if r['id']=='S-02')
        _,req=b.frozen_plan(b.DATA,b.PROMPTS,'diagnostic','fixture')
        q=next(r for r in req if r['id']==case['id'])
        v={'id':case['id'],'directness':'DIRECT','pattern':'NONE','consistency':'CONTRADICTORY','directness_quote':case['answer'],'pattern_quote':'invented','consistency_prior_quote':case['prior_statement'],'consistency_answer_quote':case['answer']}
        def response(v,model='fixture-abstention-v1',finish='stop'):
            return Reply('http_ok',json.dumps({'model':model,'choices':[{'finish_reason':finish,'message':{'content':json.dumps(v)}}]}),200)
        row=b.parse_response(response(v),q,case,q['body']['model'])
        self.assertEqual(row['status'],'valid')
        self.assertEqual(row['dimension_status'],{'directness':'valid','pattern':'invalid_evidence','consistency':'valid'})
        self.assertEqual(b.decision(row,'pattern'),('invalid_evidence',None))
        self.assertEqual(b.parse_response(response(v,model='other'),q,case,q['body']['model'])['status'],'model_mismatch')
        self.assertEqual(b.parse_response(response(dict(v,id='wrong')),q,case,q['body']['model'])['status'],'invalid_response')
        self.assertEqual(b.parse_response(response(dict(v,pattern_quote='\ud800')),q,case,q['body']['model'])['status'],'invalid_response')
        self.assertEqual(b.parse_response(response(v,finish='length'),q,case,q['body']['model'])['status'],'incomplete_response')
        self.assertEqual(b.parse_response(Reply('transport_error',error='TimeoutError'),q,case,q['body']['model'])['status'],'transport_error')

    def test_partial_run_and_tamper(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t); mp=out/'plan';plan,_=b.frozen_plan(b.DATA,b.PROMPTS,'diagnostic','fixture');mp.write_bytes(b.canonical(plan))
            run=out/'run';b.run(b.DATA,b.PROMPTS,'diagnostic','fixture',mp,run,24)
            r=b.score(b.DATA,b.PROMPTS,mp,run);self.assertEqual(r['recorded'],24)
            (run/'summary.json').unlink()
            p=run/'predictions.jsonl';rows=b.read_rows(p);p.write_bytes(b.dump(rows[:1]))
            r=b.score(b.DATA,b.PROMPTS,mp,run);self.assertEqual(r['recorded'],1)
            statuses=r['groups']['all']['arms'][rows[0]['arm']]['request_statuses'];self.assertEqual(statuses['missing'],5)
            rows[0]['prediction']['directness']='DIRECT';p.write_bytes(b.dump(rows[:1]))
            with self.assertRaisesRegex(ValueError,'raw response'):b.score(b.DATA,b.PROMPTS,mp,run)

    def test_scoring_rejects_missing_or_mismatched_runner_hash(self):
        with tempfile.TemporaryDirectory() as t:
            out=Path(t); mp=out/'plan';plan,_=b.frozen_plan(b.DATA,b.PROMPTS,'diagnostic','fixture');mp.write_bytes(b.canonical(plan))
            run=out/'run';b.run(b.DATA,b.PROMPTS,'diagnostic','fixture',mp,run,24)
            manifest=run/'manifest.json'; original=json.loads(manifest.read_text())
            self.assertEqual(original['runner_sha256'],b.sha256(Path(b.__file__).read_bytes()))
            self.assertEqual(b.score(b.DATA,b.PROMPTS,mp,run)['recorded'],24)
            for tampered in ({k:v for k,v in original.items() if k!='runner_sha256'},dict(original,runner_sha256='0'*64)):
                manifest.write_bytes(b.canonical(tampered))
                with self.assertRaisesRegex(ValueError,'Recorded runner hash'):
                    b.score(b.DATA,b.PROMPTS,mp,run)
