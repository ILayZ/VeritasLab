import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from veritaslab import dataset_v3 as d
from veritaslab.source_audit_v3 import extract, source_links, read_case_files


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

    def test_source_metadata_parser(self):
        body='''<div class="pf-statement pf-statement-lg pf-statement-true"><a class="pf-statement-person">Example Person</a><span class="pf-statement-date">stated on Jan 1, 2020 in an interview:</span><div class="pf-statement-quote"><p>A public claim.</p></div></div><section id="sources"><a href="https://cnn.com/transcripts/example">transcript</a><a href="https://example.com/?token=do-not-export">secret</a></section>'''
        e=extract(body,{'speaker':'Example Person','verdict_original':'true'},'A public claim.')
        self.assertEqual(e['status'],'verified_review_metadata'); self.assertEqual(e['transcript_candidate_urls'],['https://cnn.com/transcripts/example']); self.assertFalse(e['original_media_verified']); self.assertNotIn('secret',str(e)); self.assertIsNone(e['start_ms']); self.assertEqual(extract(body,{'speaker':'Example Person','verdict_original':'false'},'A public claim.')['status'],'review_metadata_mismatch')
        self.assertEqual(read_case_files(d.DATA)[0].__len__(),200)


if __name__=='__main__':unittest.main()
