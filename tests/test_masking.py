import json
import tempfile
import unittest
from pathlib import Path
from veritaslab.masking import mask_case, run

class Masking(unittest.TestCase):
    def test_longest_alias_and_repeated_cross_field(self):
        row={'id':'A','question':'Did Ann Smith and the New York office meet in 2020?', 'answer':'Ann did not visit New York. Annual costs were $12 million.'}
        entities=[{'kind':'PERSON','aliases':['Ann Smith','Ann']},{'kind':'PLACE','aliases':['New York']},{'kind':'DATE','aliases':['2020']}]
        masked,audit=mask_case(row,entities)
        self.assertIn('[PERSON_1]',masked['question']); self.assertIn('[PERSON_1] did not',masked['answer']); self.assertIn('Annual costs were $12 million',masked['answer']);self.assertIn('[DATE_1]',masked['question']);self.assertFalse(audit['truth_scoring_allowed']);self.assertTrue(all(f['exact_roundtrip'] for f in audit['fields'].values()))
    def test_deduplicates_names_and_does_not_replace_substrings(self):
        r={'id':'A','claim':'Ann and Joanne did not agree.','as_of':'2020-01-02'}
        m,a=mask_case(r,[{'kind':'PERSON','aliases':['Ann']},{'kind':'DATE','aliases':['2020-01-02']}]); self.assertEqual(m['claim'],'[PERSON_1] and Joanne did not agree.');self.assertEqual(m['as_of'],'[DATE_1]')
        with self.assertRaises(ValueError):mask_case(r,[{'kind':'PERSON','aliases':['Ann']},{'kind':'PERSON','aliases':['ANN']}])
    def test_fail_closed_numeric_negation_and_metadata(self):
        row={'id':'A','claim':'The annual cost is not $40.','as_of':'2020-01-01'}
        for bad in ([{'kind':'ORG','aliases':['not']}],[{'kind':'ORG','aliases':['40']}],[{'kind':'DATE','aliases':['40']}],[{'kind':'UNKNOWN','aliases':['annual']}],[{'kind':'ORG','aliases':['[ORG_1]']}]):
            with self.assertRaises(ValueError):mask_case(row,bad)
        with self.assertRaises(ValueError):mask_case(dict(row,true=1),[])
    def test_unknown_cases_fail_and_key_never_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'input.jsonl'; plan=root/'plan.json'; source.write_text(json.dumps({'id':'Q','question':'Did Ada speak?','answer':'Ada did not.'})+'\n');plan.write_text(json.dumps({'schema_version':1,'cases':{'Q':[{'kind':'PERSON','aliases':['Ada']}]}}));run(source,plan,root/'out')
            b=json.loads((root/'out/blind/masked.jsonl').read_text()); self.assertNotIn('Ada',str(b)); self.assertNotIn('source_id',b); self.assertIn('Ada',(root/'out/key/masking-audit.jsonl').read_text());plan.write_text(json.dumps({'schema_version':1,'cases':{'Z':[]}}))
            with self.assertRaises(ValueError):run(source,plan,root/'other')

    def test_reviewed_development_sample_byte_replay(self):
        root=Path(__file__).resolve().parents[1]/'datasets/v3'
        sample=root/'masking-dev-sample'
        plan=json.loads((sample/'key/plan.json').read_text())
        development={r['id'] for r in map(json.loads,(root/'split.jsonl').read_text().splitlines()) if r['split']=='development'}
        self.assertEqual(len(plan['cases']),20);self.assertLessEqual(set(plan['cases']),development)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);run(root/'blind/en.jsonl',sample/'key/plan.json',out)
            for path in ('blind/masked.jsonl','key/masking-audit.jsonl'):
                self.assertEqual((out/path).read_bytes(),(sample/path).read_bytes())
            audit=[json.loads(line) for line in (out/'key/masking-audit.jsonl').read_text().splitlines()]
            self.assertEqual(sum(len(f['spans']) for r in audit for f in r['fields'].values()),50)
            self.assertTrue(all(not r['truth_scoring_allowed'] for r in audit))

if __name__=='__main__':unittest.main()
