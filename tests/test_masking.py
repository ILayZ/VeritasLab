import json
import tempfile
import unittest
from pathlib import Path
from veritaslab.masking import mask_case, pending_residuals, run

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
            root=Path(tmp);source=root/'input.jsonl'; plan=root/'plan.json'; source.write_text(json.dumps({'id':'Q','question':'Did Ada speak?','answer':'Ada did not.'})+'\n');plan.write_text(json.dumps({'schema_version':2,'cases':{'Q':{'entities':[{'kind':'PERSON','aliases':['Ada']}],'residual_acknowledgements':{'question':{'capitalized_candidates':['Did']}}}}}));run(source,plan,root/'out')
            b=json.loads((root/'out/blind/masked.jsonl').read_text()); self.assertNotIn('Ada',str(b)); self.assertNotIn('source_id',b); self.assertIn('Ada',(root/'out/key/masking-audit.jsonl').read_text());plan.write_text(json.dumps({'schema_version':2,'cases':{'Z':{'entities':[],'residual_acknowledgements':{}}}}))
            with self.assertRaises(ValueError):run(source,plan,root/'other')

    def test_case_sensitive_aliases_preserve_common_words(self):
        row={'id':'A','claim':'Will Hurd says taxes will rise. Mark may mark May.',
             'as_of':'2020-01-02'}
        entities=[{'kind':'PERSON','aliases':['Will Hurd','Will']},
                  {'kind':'PERSON','aliases':['Mark']},
                  {'kind':'PERSON','aliases':['May']},
                  {'kind':'DATE','aliases':['2020-01-02']}]
        masked,_=mask_case(row,entities)
        self.assertEqual(masked['claim'],'[PERSON_1] says taxes will rise. [PERSON_2] may mark [PERSON_3].')
        # Multiple explicitly supplied surface forms of one reviewed alias are
        # allowed; a folded match from a different entity remains ambiguous.
        row['claim']='Ada and ADA spoke.'
        masked,_=mask_case(row,[{'kind':'PERSON','aliases':['Ada','ADA']},entities[-1]])
        self.assertEqual(masked['claim'],'[PERSON_1] and [PERSON_1] spoke.')
        with self.assertRaises(ValueError):
            mask_case(row,[{'kind':'PERSON','aliases':['Ada']},
                           {'kind':'ORG','aliases':['ADA']},entities[-1]])

    def test_residuals_include_single_names_decades_and_short_years(self):
        row={'id':'A','claim':"Obama said Texas lost jobs in the 1990s and in '08. Évora, Texas.",
             'as_of':'2020-01-02'}
        entities=[{'kind':'DATE','aliases':['2020-01-02']}]
        _,a=mask_case(row,entities)
        expected={'claim':{'year_candidates':['1990s',"'08"],
                           'capitalized_candidates':['Obama','Texas','Évora','Texas']}}
        self.assertEqual(pending_residuals(a),expected)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'input.jsonl';plan=root/'plan.json';out=root/'out'
            source.write_text(json.dumps(row)+'\n')
            def write(ack):
                plan.write_text(json.dumps({'schema_version':2,'cases':{'A':{
                    'entities':entities,'residual_acknowledgements':ack}}}))
            for bad in ({}, {'claim':{'year_candidates':['1990s',"'08"],
                                      'capitalized_candidates':['Obama','Texas','Évora']}},
                        {'claim':{'year_candidates':["'08",'1990s'],
                                  'capitalized_candidates':['Obama','Texas','Évora','Texas']}}):
                write(bad)
                with self.assertRaisesRegex(ValueError,'Unacknowledged or stale'):
                    run(source,plan,out)
                self.assertFalse(out.exists())
            plan.write_text(json.dumps({'schema_version':2,'cases':{'A':{'entities':entities}}}))
            with self.assertRaisesRegex(ValueError,'Explicit residual'):
                run(source,plan,out)
            self.assertFalse(out.exists())
            write(expected);run(source,plan,out)
            saved=json.loads((out/'key/masking-audit.jsonl').read_text())
            self.assertEqual(saved['residual_acknowledgements'],expected)

    def test_as_of_must_be_fully_masked_even_if_candidates_are_acknowledged(self):
        row={'id':'A','claim':'The 2020 report was published.','as_of':'2020-01-02'}
        for entities in ([],[{'kind':'DATE','aliases':['2020']}]):
            with self.assertRaisesRegex(ValueError,'as_of must be completely masked'):
                mask_case(row,entities)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'input.jsonl';plan=root/'plan.json';out=root/'out'
            source.write_text(json.dumps(row)+'\n')
            plan.write_text(json.dumps({'schema_version':2,'cases':{'A':{'entities':[],
                'residual_acknowledgements':{'claim':{'capitalized_candidates':['The'],'year_candidates':['2020']},
                                             'as_of':{'year_candidates':['2020']}}}}}))
            with self.assertRaisesRegex(ValueError,'as_of must be completely masked'):
                run(source,plan,out)
            self.assertFalse(out.exists())

    def test_spelled_quantities_and_ordinals_are_not_entities(self):
        row={'id':'A','claim':'Seventy-seven cities are poor; the twenty-first report was reviewed.',
             'as_of':'2020-01-02'}
        date={'kind':'DATE','aliases':['2020-01-02']}
        for alias in ('Seventy-seven','twenty-first','million','Fifth'):
            with self.subTest(alias=alias), self.assertRaisesRegex(ValueError,'Numeric quantities'):
                mask_case(row,[{'kind':'ORG','aliases':[alias]},date])
        masked,_=mask_case(row,[date])
        self.assertEqual(masked['claim'],row['claim'])

    def test_new_reviewed_sample_same_blind_and_explicit_new_audit(self):
        root=Path(__file__).resolve().parents[1]/'datasets/v3'
        sample=root/'masking-dev-sample'
        revised=root/'masking-dev-review-v2'
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            run(root/'blind/en.jsonl',revised/'key/plan.json',out)
            self.assertEqual((out/'blind/masked.jsonl').read_bytes(),(sample/'blind/masked.jsonl').read_bytes())
            self.assertEqual((out/'key/masking-audit.jsonl').read_bytes(),(revised/'key/masking-audit.jsonl').read_bytes())
            rows=[json.loads(line) for line in (out/'key/masking-audit.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),20)
            self.assertEqual(sum(len(f['spans']) for r in rows for f in r['fields'].values()),50)
            self.assertTrue(all(r['residual_acknowledgements']==pending_residuals(r) for r in rows))

    def test_schema_one_rejected_except_exact_archive_replay(self):
        root=Path(__file__).resolve().parents[1]/'datasets/v3'
        sample=root/'masking-dev-sample'
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)/'out'
            with self.assertRaisesRegex(ValueError,'schema_version 2'):
                run(root/'blind/en.jsonl',sample/'key/plan.json',out)
            changed=Path(tmp)/'changed.json'
            changed.write_bytes((sample/'key/plan.json').read_bytes()+b'\n')
            with self.assertRaisesRegex(ValueError,'exact frozen'):
                run(root/'blind/en.jsonl',changed,out,legacy_replay=True)
            self.assertFalse(out.exists())

    def test_reviewed_development_sample_byte_replay(self):
        root=Path(__file__).resolve().parents[1]/'datasets/v3'
        sample=root/'masking-dev-sample'
        plan=json.loads((sample/'key/plan.json').read_text())
        development={r['id'] for r in map(json.loads,(root/'split.jsonl').read_text().splitlines()) if r['split']=='development'}
        self.assertEqual(len(plan['cases']),20);self.assertLessEqual(set(plan['cases']),development)
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp);run(root/'blind/en.jsonl',sample/'key/plan.json',out,legacy_replay=True)
            for path in ('blind/masked.jsonl','key/masking-audit.jsonl'):
                self.assertEqual((out/path).read_bytes(),(sample/path).read_bytes())
            audit=[json.loads(line) for line in (out/'key/masking-audit.jsonl').read_text().splitlines()]
            self.assertEqual(sum(len(f['spans']) for r in audit for f in r['fields'].values()),50)
            self.assertTrue(all(not r['truth_scoring_allowed'] for r in audit))

if __name__=='__main__':unittest.main()
