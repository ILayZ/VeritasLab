import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from veritaslab import dataset_v3 as d
from veritaslab.source_audit_v3 import extract, source_links, read_case_files, normalized


class DatasetV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blind, cls.key, cls.split = [d.load_jsonl(d.DATA/p) for p in ('blind/en.jsonl','key/evidence.jsonl','split.jsonl')]

    def test_exact_balance_and_groups(self):
        r=d.validate(self.blind,self.key,self.split)
        self.assertEqual(r['cases'],200)
        self.assertEqual(r['speakers'],188)
        self.assertEqual(r['splits'],{'development':120,'validation':40,'test':40})
        self.assertEqual(set(r['cells'].values()),{50})
        self.assertEqual(r['media_ready'],0)

    def test_frozen_hashes_and_baselines(self):
        report=json.loads((d.DATA/'report.json').read_text())
        for path,sha in report['files_sha256'].items():
            self.assertEqual(d.digest((d.DATA/path).read_bytes()),sha)
        b=d.baseline(self.blind,self.key)
        self.assertEqual(b,report['baselines'])
        self.assertEqual(b['all']['explicit_negation']['correct'],100)
        self.assertEqual(b['test']['legacy_negation']['correct'],20)

    def test_corrected_split_rebuild_keeps_archival_data(self):
        revision=d.validate_revision()
        self.assertEqual(revision['groups'],169)
        self.assertEqual(revision['splits'],{'development':120,'validation':40,'test':40})
        self.assertEqual(revision['baselines']['test']['legacy_negation']['correct'],20)
        self.assertEqual(len(revision['revision']['split_changes']),4)
        self.assertEqual(len(revision['revision']['protected_experiment_ids']),20)
        self.assertEqual(len(revision['revision']['protected_experiment_components_ids']),22)
        key=d.load_jsonl(d.LATEST_DATA/'key/evidence.jsonl')
        family=[r for r in key if r['source_row'] in d.OBAMA_RELATED_ROWS]
        self.assertEqual({r['split'] for r in family},{'development'})
        self.assertEqual(len({r['group_id'] for r in family}),1)
        self.assertTrue(all('obama-business-employment' in r['related_event_tags'] for r in family))
        old={r['id']:r for r in self.key}
        for row in key:
            fields=set(row)-{'split','group_id','related_event_tags'}
            self.assertEqual({f:row[f] for f in fields},{f:old[row['id']][f] for f in fields})
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            d.revise(d.DATA,out)
            for path in ('blind/en.jsonl','key/evidence.jsonl','split.jsonl','report.json'):
                self.assertEqual((out/path).read_bytes(),(d.LATEST_DATA/path).read_bytes())
            (out/'split.jsonl').write_text('tampered')
            with self.assertRaises(ValueError):d.validate_revision(out)
            with self.assertRaises(ValueError):d.revise(d.DATA,out)

    def test_prepare_defaults_to_revised_and_blocks_old_holdout(self):
        command=[sys.executable,'-m','veritaslab.dataset_v3','prepare','--split','test']
        requests=[json.loads(line) for line in subprocess.check_output(command,text=True).splitlines()]
        expected={r['id'] for r in d.load_jsonl(d.LATEST_DATA/'split.jsonl') if r['split']=='test'}
        self.assertEqual({r['id'] for r in requests},expected)
        blocked=subprocess.run(command+['--data',str(d.DATA)],capture_output=True,text=True)
        self.assertNotEqual(blocked.returncode,0)
        self.assertIn('holdouts are retired',blocked.stderr)

    def test_prepare_without_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            data=Path(tmp); (data/'blind').mkdir();
            (data/'blind/en.jsonl').write_bytes((d.DATA/'blind/en.jsonl').read_bytes())
            (data/'split.jsonl').write_bytes((d.DATA/'split.jsonl').read_bytes())
            for split, expected in (('development',120),('validation',40),('test',40)):
                rows=[json.loads(line) for line in subprocess.check_output([sys.executable,'-m','veritaslab.dataset_v3','prepare','--data',tmp,'--split',split],text=True).splitlines()]
                self.assertEqual(len(rows),expected)
                self.assertTrue(all(set(r)=={'id','prompt'} and 'speaker' not in json.loads(r['prompt'].split('\n')[-1]) for r in rows))

    def test_group_leak_and_blind_schema_rejected(self):
        b=copy.deepcopy(self.blind); b[0]['label']=1
        with self.assertRaises(ValueError):d.validate(b,self.key,self.split)
        k=copy.deepcopy(self.key); k[0]['speaker']=next(x['speaker'] for x in k if x['split']!=k[0]['split'])
        with self.assertRaises(ValueError):d.validate(self.blind,k,self.split)

    def test_manual_audit_resolutions_bind_frozen_cases(self):
        path=d.DATA/'source-audit/manual-resolutions.json'
        report=json.loads(path.read_text())
        self.assertEqual(report['original_automatic_full_matches'],196)
        self.assertEqual(report['confirmed_review_metadata_after_manual_review'],200)
        audit={r['id']:r for r in d.load_jsonl(d.DATA/'source-audit/audit.jsonl')}
        keys={r['id']:r for r in self.key}
        claims={r['id']:r['claim'] for r in self.blind}
        ids={r['id'] for r in report['records']}
        self.assertEqual(ids,{i for i,r in audit.items() if r['status']=='review_metadata_mismatch'})
        self.assertEqual(ids,d.AUDIT_MISMATCH_IDS)
        for rec in report['records']:
            oid=rec['id']
            self.assertEqual(rec['review_url'],keys[oid]['review_url'])
            self.assertEqual(rec['observed_rating'],keys[oid]['verdict_original'])
            self.assertEqual(rec['confirmed_speaker'],keys[oid]['speaker'])
            self.assertEqual(rec['frozen_claim_sha256'],d.digest(claims[oid].encode()))
            self.assertEqual(rec['normalized_claim_sha256'],d.digest(normalized(claims[oid]).encode()))
            self.assertEqual(rec['normalized_quote_sha256'],rec['normalized_claim_sha256'])
            self.assertFalse(rec['original_media_verified'])
            self.assertEqual(rec['corpus_change'],'none')

    def test_projection_query_filter(self):
        from veritaslab.project_audit_v3 import safe
        self.assertFalse(safe('https://example.com/doc?AUTHKEY=opaque'))
        self.assertFalse(safe('https://example.com/doc?thid=opaque'))
        self.assertTrue(safe('https://example.com/doc?year=2020'))
        self.assertTrue(safe('https://example.com/doc?v=abc'))

    def test_spaced_double_dash_typography_only(self):
        self.assertEqual(normalized('“Alpha — beta.”'),normalized('"Alpha -- beta."'))
        self.assertNotEqual(normalized('12--15'),normalized('12-15'))
        self.assertNotEqual(normalized('not allowed'),normalized('allowed'))

    def test_source_metadata_parser(self):
        body='''<div class="pf-statement pf-statement-lg pf-statement-true"><a class="pf-statement-person">Example Person</a><span class="pf-statement-date">stated on Jan 1, 2020 in an interview:</span><div class="pf-statement-quote"><p>A public claim.</p></div></div><section id="sources"><a href="https://cnn.com/transcripts/example">transcript</a><a href="https://example.com/?token=do-not-export">secret</a></section>'''
        e=extract(body,{'speaker':'Example Person','verdict_original':'true'},'A public claim.')
        self.assertEqual(e['status'],'verified_review_metadata'); self.assertEqual(e['transcript_candidate_urls'],['https://cnn.com/transcripts/example']); self.assertFalse(e['original_media_verified']); self.assertNotIn('secret',str(e)); self.assertIsNone(e['start_ms']); self.assertEqual(extract(body,{'speaker':'Example Person','verdict_original':'false'},'A public claim.')['status'],'review_metadata_mismatch')
        self.assertEqual(read_case_files(d.DATA)[0].__len__(),200)


if __name__=='__main__':unittest.main()
