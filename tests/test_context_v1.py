import json
from pathlib import Path
import shutil
import tempfile
import unittest

from veritaslab import context_v1 as c

class ContextV1(unittest.TestCase):
    def test_exact_coverage(self):
        report=c.validate()
        self.assertEqual(report,c.parse((c.DATA/'coverage.json').read_bytes()))
        self.assertEqual((report['priority_reviewed'],report['priority'],report['checked']),(20,20,24))
        self.assertEqual((report['primary_questions'],report['primary_other_turns']),(2,2))
        self.assertEqual((report['directness_ready'],report['media_ready']),(0,0))
        self.assertEqual(report['statuses']['not_reviewed'],96)

    def test_prepare_exact_matched_ids_in_keyless_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);data=root/'context';base=root/'base'
            (data/'blind').mkdir(parents=True);(base/'blind').mkdir(parents=True)
            for path in ('manifest.json','blind/context.jsonl'):
                shutil.copyfile(c.DATA/path,data/path)
            for path in ('blind/en.jsonl','split.jsonl'):
                shutil.copyfile(c.LATEST_DATA/path,base/path)
            # Physically absent review evidence, no answer key and no source URLs.
            for cohort,n in (('questions',2),('all-primary',4)):
                context=list(c.prepare(data,base,'context',cohort));claims=list(c.prepare(data,base,'claim-only',cohort))
                self.assertEqual([r['id'] for r in context],[r['id'] for r in claims]); self.assertEqual(len(context),n)
                for x,y in zip(context,claims):
                    raw=c.parse(x['prompt'].split('\n')[-1]); bare=c.parse(y['prompt'].split('\n')[-1])
                    self.assertEqual({k:raw[k] for k in ('id','claim','as_of')},bare)
                    self.assertFalse(raw['directness_scoring_allowed'])
                    self.assertFalse(raw['answer_turn_complete'])
                    self.assertNotIn('https://',x['prompt'])
                    self.assertNotIn('review_url',raw)

    def test_tampering_and_ineligible_rows_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'context';shutil.copytree(c.DATA,path)
            blind=path/'blind/context.jsonl';original=blind.read_text()
            blind.write_text(original+'\n')
            with self.assertRaises(ValueError):list(c.prepare(path))
            rows=[c.parse(line) for line in original.splitlines()]
            # Even with an updated manifest, semantic validation fails closed.
            rows[0]['directness_scoring_allowed']=True
            blind.write_text(''.join(c.canonical(r)+'\n' for r in rows))
            (path/'manifest.json').write_text(c.canonical(c.manifest(path,c.LATEST_DATA)))
            with self.assertRaises(ValueError):list(c.prepare(path))
            rows[0]['directness_scoring_allowed']=False
            splits=c.rows((c.LATEST_DATA/'split.jsonl').read_bytes())
            rows[0]['id']=next(i for i,s in splits.items() if s['split']=='test')
            blind.write_text(''.join(c.canonical(r)+'\n' for r in rows))
            (path/'manifest.json').write_text(c.canonical(c.manifest(path,c.LATEST_DATA)))
            with self.assertRaises(ValueError):list(c.prepare(path))

    def test_blind_context_rejects_urls_in_every_text_field(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'context';shutil.copytree(c.DATA,path)
            blind=path/'blind/context.jsonl';original=blind.read_text()
            for field in ('preceding_turn_excerpt','preceding_turn_summary','answer_excerpt','answer_turn_summary'):
                for url in ('http://example.test','https://example.test','HTTPS://example.test'):
                    with self.subTest(field=field,url=url):
                        rows=[c.parse(line) for line in original.splitlines()]
                        rows[0][field]=url
                        blind.write_text(''.join(c.canonical(r)+'\n' for r in rows))
                        (path/'manifest.json').write_text(c.canonical(c.manifest(path,c.LATEST_DATA)))
                        with self.assertRaisesRegex(ValueError,'Unexpected source URL'):
                            list(c.prepare(path))

    def test_frozen_review_date_rejected_after_manifest_refresh(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'context';shutil.copytree(c.DATA,path)
            review=path/'review.jsonl'
            rows=[c.parse(line) for line in review.read_text().splitlines()]
            row=next(r for r in rows if r['status']!='not_reviewed')
            self.assertEqual(row['checked_on'],c.REVIEW_DATE)
            row['checked_on']='2026-12-25'
            review.write_text(''.join(c.canonical(r)+'\n' for r in rows))
            (path/'manifest.json').write_text(c.canonical(c.manifest(path,c.LATEST_DATA)))
            with self.assertRaisesRegex(ValueError,'Unexpected review date'):
                c.validate(path)

    def test_rights_caps_reject_extra_verbatim(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'context';shutil.copytree(c.DATA,path)
            blind=path/'blind/context.jsonl'
            rows=[c.parse(line) for line in blind.read_text().splitlines()]
            rows[0]['answer_excerpt']=' '.join(['word']*26)
            blind.write_text(''.join(c.canonical(r)+'\n' for r in rows))
            (path/'manifest.json').write_text(c.canonical(c.manifest(path,c.LATEST_DATA)))
            with self.assertRaises(ValueError):list(c.prepare(path))

if __name__=='__main__':unittest.main()
