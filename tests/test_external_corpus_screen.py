import csv
import json
from pathlib import Path
import tempfile
import unittest
import zipfile
from veritaslab import external_corpus_screen as s


class ScreenTests(unittest.TestCase):
    def test_synthetic_overlap_and_quarantine(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); (root/'datasets/v3.1/key').mkdir(parents=True);(root/'datasets/v3.1/blind').mkdir();(root/'datasets/v3/source-audit').mkdir(parents=True)
            claim='one two three four five six seven eight nine ten'
            evidence={'id':'A','speaker':'Fake Person','split':'test','review_url':'https://youtu.be/fake','transcript_url':None}
            (root/'datasets/v3.1/key/evidence.jsonl').write_text(json.dumps(evidence)+'\n')
            (root/'datasets/v3.1/blind/en.jsonl').write_text(json.dumps({'id':'A','claim':claim})+'\n')
            (root/'datasets/v3/source-audit/audit.jsonl').write_text(json.dumps({'id':'A','transcript_candidate_urls':[]})+'\n')
            table=root/'table.csv';archive=root/'t.zip'
            row=dict(subject_name='Fake Person',video_url='https://www.youtube.com/watch?v=fake',clip_start='0:01',clip_end='0:03',label='F',verification_url='https://example.invalid/',country='fixture',language='fixture')
            with table.open('w') as f:
                writer=csv.DictWriter(f,fieldnames=sorted(s.FIELDS));writer.writeheader();writer.writerow(row);writer.writerow(dict(row,label='T',clip_end='*',verification_url=''))
            with zipfile.ZipFile(archive,'w') as z:z.writestr('Transcripts/automated_translation/Fake_Person_F.txt',claim)
            r=s.audit(table,archive,root)
            self.assertEqual(r['rows'],2);self.assertEqual(r['paired_speakers'],1);self.assertEqual(r['malformed_time_spans'],1)
            self.assertEqual(r['overlap_candidate_pairs'],{'speaker':2,'source_pointer':2,'text_candidate':1})
            self.assertEqual(r['quarantined_external_rows_from_overlap'],2);self.assertEqual(r['eligible_confirmatory_cases'],0)
            self.assertNotIn('Fake Person',json.dumps(r));self.assertNotIn(claim,json.dumps(r))


if __name__=='__main__':unittest.main()
