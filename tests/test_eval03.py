import copy
import hashlib
import json
import math
from pathlib import Path
import unittest
from veritaslab import eval03 as e


class Eval03Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows,cls.labels=e.synthetic_fixture()
        cls.report,cls.pred=e.evaluate(cls.rows,cls.labels)

    def test_protocol_and_hash(self):
        protocol=json.loads((Path(__file__).parents[1]/'experiments/eval03/v1/protocol.json').read_text())
        self.assertEqual(e.protocol(),protocol)
        self.assertEqual(len(e.ARMS),7)
        self.assertEqual(set(e.ARMS['E_hybrid']),set(e.ARMS['D_standard'])|set(e.ARMS['C_observable_cues']))
        self.assertEqual(self.report['prediction_sha256'],hashlib.sha256(e.jsonl(self.pred).encode()).hexdigest())
        self.assertEqual(len(self.pred),4*16*7)
        replay,p=e.evaluate(*e.synthetic_fixture())
        self.assertEqual(self.report,replay);self.assertEqual(self.pred,p)

    def test_matched_and_standalone(self):
        self.assertEqual(len(self.report['domains']),4)
        for d in self.report['domains']:
            self.assertEqual(len(d['partitions']['fit']['matched_ids']),20)
            self.assertEqual(len(d['partitions']['calibration']['matched_ids']),12)
            self.assertEqual(len(d['partitions']['test']['matched_ids']),12)
            for arm,m in d['arms'].items():
                self.assertEqual(m['matched']['n'],12)
                self.assertEqual(m['matched_forecast_ids'],d['partitions']['test']['matched_ids'])
                self.assertEqual(m['standalone']['n'],16)
                self.assertEqual(m['matched']['valid'],12)
                self.assertEqual(m['matched']['positive_label'],e.ENDPOINTS[d['endpoint']])
                self.assertEqual(m['matched']['support'],{'positive':6,'negative':6})
            a=d['arms']['A_neutral']['standalone']
            self.assertEqual((a['brier'],a['roc_auc'],a['coverage'],a['valid_coverage'],a['recall']),(.25,.5,0,1,0))
            self.assertIsNone(a['precision']);self.assertIsNone(a['accuracy_decided'])
            self.assertEqual(d['arms']['E_hybrid']['standalone']['valid_coverage'],.75)
            self.assertEqual(d['arms']['E_hybrid']['standalone']['recall'],.75)
            self.assertEqual(d['primary_paired_all_eligible']['n_common_valid'],12)
            self.assertEqual(d['primary_paired_matched']['n'],12)
            self.assertEqual(d['primary_paired_matched']['clusters'],6)
            actual=d['arms']['E_hybrid']['matched']['brier']-d['arms']['D_standard']['matched']['brier']
            self.assertAlmostEqual(d['primary_paired_matched']['point_estimates']['brier'],actual)
            self.assertEqual(sum(r['excluded'] for r in d['partitions']['test']['by_source'].values()),4)

    def test_evaluation_labels_cannot_change_predictions_or_models(self):
        altered=dict(self.labels)
        for r in self.rows:
            if r['split']=='test': altered[r['id']]=1-altered[r['id']]
        updated,p=e.evaluate(self.rows,altered)
        self.assertEqual(p,self.pred)
        for old,new in zip(self.report['domains'],updated['domains']):
            self.assertEqual({a:v['model'] for a,v in old['arms'].items()},{a:v['model'] for a,v in new['arms'].items()})

    def test_validation_fail_closed(self):
        def split_overlap(c,key):
            c[24][key]=c[0][key]
        muts=[lambda c:c.append(c[0]),lambda c:c[0].update(id='real'),lambda c:c[0].update(fixture='real'),lambda c:c[0].update(endpoint='unknown'),
              *[lambda c,k=k:split_overlap(c,k) for k in ('speaker','event','source')],
              lambda c:c[0]['features'].update(secret_label=1),lambda c:c[0]['features'].update(answer_relevance=True),lambda c:c[0]['features'].update(answer_relevance=float('nan')),
              lambda c:c[0]['features'].pop('answer_relevance'),lambda c:c[0]['channel_status'].update(text='missing'),lambda c:c[0]['channel_status'].update(text=[])]
        for mutate in muts:
            with self.subTest(mutation=mutate):
                rows=copy.deepcopy(self.rows);mutate(rows)
                with self.assertRaises(ValueError):e.validate_cases(rows,self.labels)
        with self.assertRaises(ValueError):e.validate_cases(self.rows,{})

    def test_opaque_ids_aliases_and_large_integers_fail_closed(self):
        for field in ('id','corpus','speaker','event','source'):
            for suffix in (' ', '\t', '\n', '\x00', '\u200b'):
                rows=copy.deepcopy(self.rows); old=rows[0][field]; rows[0][field]=old+suffix
                labels=dict(self.labels)
                if field=='id': labels[old+suffix]=labels.pop(old)
                with self.subTest(field=field,suffix=repr(suffix)),self.assertRaises(ValueError):
                    e.validate_cases(rows,labels)
            rows=copy.deepcopy(self.rows); old=rows[0][field]; alias='SYNTHETIC_'+old.removeprefix('SYNTHETIC_').upper()
            previous=rows[24][field]; rows[24][field]=alias
            labels=dict(self.labels)
            if field=='id': labels[alias]=labels.pop(previous)
            with self.subTest(field=field, alias=alias),self.assertRaises(ValueError):
                e.validate_cases(rows,labels)
        rows=copy.deepcopy(self.rows);rows[0]['features']['f0_iqr_hz']=10**500
        with self.assertRaises(ValueError):e.validate_cases(rows,self.labels)
        with self.assertRaises(ValueError):e.cue_adapter(supported_events=10**500,valid_exposure_seconds=1,event_status='valid',alignment_status='missing')
        with self.assertRaises(ValueError):e.endpoint_score({'a':1},{'a':10**500},'evasion')
        fit=[{'id':f'SYNTHETIC_fit_{i}','features':{'shared':i},'label':i%2} for i in range(4)]
        cal=[dict(r,id=r['id'].replace('fit','FIT')) for r in fit]
        with self.assertRaises(ValueError):e.fit_model(fit,cal,('shared',))
        for suffix in (' ','\n','\x00'):
            with self.assertRaises(ValueError):e.fit_model(fit,[dict(r,id=r['id']+suffix) for r in cal],('shared',))

    def test_finite_extreme_features_rejected_before_numeric_overflow(self):
        for name in ('f0_iqr_hz','supported_short_event_rate_per_s'):
            rows=copy.deepcopy(self.rows)
            for row in rows[:2]: row['features'][name]=1e308
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError,'unsafe magnitude'):
                    e.validate_cases(rows,self.labels)
                with self.assertRaisesRegex(ValueError,'unsafe magnitude'):
                    e.evaluate(rows,self.labels)
        # Shared helper callers do not necessarily call validate_cases.
        fit=[{'id':f'SYNTHETIC_fit_{i}','features':{'shared':i},'label':i%2} for i in range(4)]
        cal=[dict(r,id=r['id'].replace('fit','cal'),features=dict(r['features'])) for r in fit]
        model=e.fit_model(fit,cal,('shared',))
        with self.assertRaisesRegex(ValueError,'unsafe magnitude'):
            e.predict_model(model,{'id':'SYNTHETIC_test','features':{'shared':-1e308}})
        fit[0]['features']['shared']=1e308
        fit[1]['features']['shared']=1e308
        with self.assertRaisesRegex(ValueError,'unsafe magnitude'):
            e.fit_model(fit,cal,('shared',))
        # Even a finite ratio can exceed the numerical safety domain.
        with self.assertRaisesRegex(ValueError,'unsafe magnitude'):
            e.cue_adapter(supported_events=1,valid_exposure_seconds=1e-200,
                          event_status='valid',alignment_status='missing')

    def test_adapter_counts_zero_vs_unavailable(self):
        f,s=e.cue_adapter(supported_events=0,valid_exposure_seconds=3,event_status='valid',alignment_status='unreviewed')
        self.assertEqual(f,{'supported_short_event_rate_per_s':0});self.assertEqual(s['speech_gesture'],'unreviewed')
        f,s=e.cue_adapter(supported_events=3,valid_exposure_seconds=6,event_status='valid',detector_mismatches=1,detector_decisive=4,alignment_status='valid')
        self.assertEqual(f,{'supported_short_event_rate_per_s':.5,'aligned_detector_disagreement_fraction':.25})
        for kwargs in [dict(detector_mismatches=0,detector_decisive=0,alignment_status='valid'),dict(supported_events=0,valid_exposure_seconds=0,event_status='valid'),dict(detector_mismatches=1,alignment_status='quality')]:
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                e.cue_adapter(**({'event_status':'missing','alignment_status':'missing'}|kwargs))

    def test_endpoint_metric_false_recall_and_threshold(self):
        y={'a':1,'b':1,'c':0,'d':0}
        p={'a':.9,'b':None,'c':math.nextafter(.5,0),'d':.5}
        r=e.endpoint_score(y,p,'instructed_deception')
        self.assertEqual(r['recall'],.5);self.assertEqual(r['precision'],1);self.assertEqual(r['coverage'],.5);self.assertEqual(r['positive_label'],'instructed_false_statement');self.assertEqual(r['accuracy_decided'],1)
        with self.assertRaises(ValueError):e.endpoint_score(y,{'bad':.5},'evasion')

    def test_native_tiny_scores_do_not_collapse_to_auc_ties(self):
        labels={'a':1,'b':0,'c':1,'d':0}
        p={'a':1e-20,'b':1e-30,'c':1e-21,'d':1e-31}
        baseline={'a':1e-30,'b':1e-20,'c':1e-31,'d':1e-21}
        self.assertEqual(e.endpoint_score(labels,p,'evasion')['roc_auc'],1)
        self.assertEqual(e.endpoint_score(labels,baseline,'evasion')['roc_auc'],0)
        intervals=e.endpoint_paired_intervals(labels,p,baseline,{'a':'one','b':'one','c':'two','d':'two'})
        self.assertEqual(intervals['point_estimates']['roc_auc'],1)
        self.assertEqual(intervals['metrics']['roc_auc']['interval'],[1,1])

    def test_helper_preserves_transfer_api_and_separate_ids(self):
        fit=[{'id':f'SYNTHETIC_fit_{i}','features':{'shared':i},'label':i%2} for i in range(4)]
        cal=[dict(r,id=r['id'].replace('fit','cal')) for r in fit]
        model=e.fit_model(fit,cal,('shared',))
        self.assertIsNone(e.predict_model(model,{'id':'SYNTHETIC_test','features':{}}))
        self.assertIsInstance(e.predict_model(model,{'id':'SYNTHETIC_test','features':{'shared':1}}),float)
        with self.assertRaises(ValueError):e.fit_model(fit,fit,('shared',))
        with self.assertRaises(ValueError):e.predict_model(model,{'id':'real','features':{'shared':1}})


if __name__=='__main__':unittest.main()
