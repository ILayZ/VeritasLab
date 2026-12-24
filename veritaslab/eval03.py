"""Frozen seven-arm synthetic diagnostic. No real-person truth or intent scoring."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import random

from veritaslab.metrics import score, paired_intervals
from veritaslab.modality_fusion import logistic_fit, linear, scaler, transform, stable_sigmoid, ITERATIONS, LR, RIDGE, Z_CLIP, MIN_SCALE, reliability

CHANNEL_FEATURES = {
    'text': ('answer_relevance', 'lexical_consistency'),
    'voice': ('f0_iqr_hz', 'internal_pause_fraction'),
    'static_au': ('au01_mean', 'au04_mean', 'au12_mean'),
    'brief_events': ('supported_short_event_rate_per_s',),
    'speech_gesture': ('aligned_detector_disagreement_fraction',),
}
STANDARD = CHANNEL_FEATURES['text'] + CHANNEL_FEATURES['voice'] + CHANNEL_FEATURES['static_au']
CUES = CHANNEL_FEATURES['brief_events'] + CHANNEL_FEATURES['speech_gesture']
ARMS = {
    'A_neutral': (), 'B_static_au': CHANNEL_FEATURES['static_au'], 'C_observable_cues': CUES,
    'D_standard': STANDARD, 'E_hybrid': STANDARD + CUES,
    'text_only': CHANNEL_FEATURES['text'], 'text_voice': CHANNEL_FEATURES['text'] + CHANNEL_FEATURES['voice'],
}
ENDPOINTS = {'factual_support': 'unsupported_claim', 'instructed_deception': 'instructed_false_statement', 'evasion': 'evasive_answer', 'observable_disagreement': 'observable_mismatch'}
SPLITS = ('fit', 'calibration', 'test')
FEATURES = tuple(f for v in CHANNEL_FEATURES.values() for f in v)
REASONS = {'missing', 'unreviewed', 'quality', 'alignment', 'unsupported'}
RESAMPLES = 500
SEED = 35


def protocol():
    return {'version': 1, 'dataset_kind': 'synthetic_only', 'arms': {k:list(v) for k,v in ARMS.items()},
            'channel_features': {k:list(v) for k,v in CHANNEL_FEATURES.items()}, 'positive_endpoints': ENDPOINTS,
            'primary_contrast': 'E_hybrid minus D_standard', 'split_roles': list(SPLITS),
            'split_disjoint_keys': ['speaker','event','source'], 'group_domains': ['corpus','endpoint'],
            'calibration': 'logistic calibration on disjoint raw logits, fit-only scaling',
            'model': {'iterations': ITERATIONS, 'learning_rate': LR, 'ridge': RIDGE, 'min_scale': MIN_SCALE, 'z_clip': Z_CLIP},
            'budget': 'same matched IDs and fixed iterations for each learned arm; neutral baseline untrained',
            'threshold_p_positive': 0.5, 'abstention_policy': 'exact 0.5 abstains; missing channel unavailable, never imputed',
            'standalone_policy': 'same matched-trained model applied to all eligible test IDs where its own features exist',
            'intervals': {'resamples': RESAMPLES, 'seed': SEED, 'confidence': .95, 'cluster': 'speaker'},
            'real_data_gate': 'LOCKED: independent aligned reviewed endpoint labels and permission needed; Holmes excluded from confirmatory training/selection',
            'feature_adapter_contract': {'static_au': 'reviewed numeric action-unit means; no blendshape-to-AU equivalence assumption',
                'brief_events': 'EK-MICRO: count detector-supported short movement events divided by reviewed valid exposure seconds; quality/cut/track gates first',
                'speech_gesture': 'EK-HEAD-SPEECH: fraction of detector-decisive aligned utterances flagged mismatch; reviewed context is an eligibility gate, not the target annotation; unresolved windows unavailable'},
            'cue_direction': 'No directional deception hypothesis assumed; learn coefficients only from compatible endpoint labels. Detector predictions must be independent of held-out human endpoint labels.',
            'catalog_commit': 'd079b1c5d133c484a2b6f037181e4a413f0a2440',
            'evidence_matrix_commit': '5dbc57a911e9a24b68be8ec58042069e9bb2368a',
            'excluded_from_cue_arm': ['EK-CAUSE-TARGET','EK-GAZE','EK-LOW-EXPRESSION','EK-NOSTRIL'],
            'unsupported_other_measurements': 'No remaining cue ID operationalized in v1 without a reviewed adapter; do not silently substitute related features.'}


def _finite(x):
    return type(x) in (float,int) and math.isfinite(x)


def _fixture(id):
    return isinstance(id,str) and id.startswith('SYNTHETIC_') and len(id)>10


def _names(names):
    names = tuple(names)
    if len(set(names)) != len(names) or any(not isinstance(n,str) or not n for n in names):
        raise ValueError('feature names must be distinct nonempty strings')
    return names


def _vector(row, names):
    if not _fixture(row.get('id')) or not isinstance(row.get('features'),dict):
        raise ValueError('only synthetic fixture rows supported')
    values = [row['features'].get(f) for f in names]
    if any(v is not None and not _finite(v) for v in values):
        raise ValueError('invalid numeric feature')
    return None if any(v is None for v in values) else [float(v) for v in values]


def _fit_labels(rows):
    if not rows or any(type(r.get('label')) is not int or r['label'] not in (0,1) for r in rows):
        raise ValueError('need binary synthetic endpoint labels')
    if {r['label'] for r in rows} != {0,1}:
        raise ValueError('fit/calibration must each contain both classes')
    return [r['label'] for r in rows]


def fit_model(fit_rows, calibration_rows, features):
    """Fixed optimizer and disjoint calibration. See #36 transfer reuse contract.

    Callers enforce corpus/endpoint compatibility and grouping before joining
    labels. This helper additionally rejects repeated/overlapping fixture IDs.
    """
    names = _names(features)
    ids = [r.get('id') for r in fit_rows + calibration_rows]
    if any(not _fixture(i) for i in ids) or len(set(ids)) != len(ids):
        raise ValueError('duplicate, overlapping, or non-synthetic fit/cal IDs')
    yf = _fit_labels(fit_rows); yc = _fit_labels(calibration_rows)
    xf = [_vector(r,names) for r in fit_rows]; xc = [_vector(r,names) for r in calibration_rows]
    if any(v is None for v in xf + xc):
        raise ValueError('missing fit/calibration feature')
    if not names:
        return {'features': [], 'neutral': True}
    loc, scale = scaler(xf)
    w = logistic_fit([transform(v,loc,scale) for v in xf],yf)
    zc = [[linear(w,transform(v,loc,scale))] for v in xc]
    cal = logistic_fit(zc,yc)
    return {'features':list(names), 'neutral':False, 'loc':loc,'scale':scale,'weights':w,'calibration':cal}


def predict_model(model,row, *, calibrated=True):
    """Predict p_positive on synthetic rows; None for unavailable features."""
    v = _vector(row,model['features'])
    if v is None:
        return None
    if model['neutral']:
        return .5
    z = linear(model['weights'],transform(v,model['loc'],model['scale']))
    return stable_sigmoid(linear(model['calibration'],[z]) if calibrated else z)


def _metric_inputs(labels,predictions):
    if not labels or any(type(y) is not int or y not in (0,1) for y in labels.values()):
        raise ValueError('invalid endpoint labels')
    if set(predictions)-set(labels):
        raise ValueError('unknown forecast ID')
    probs = {}
    for i,p in predictions.items():
        if p is None:
            continue
        if not _finite(p) or not 0<=p<=1:
            raise ValueError('invalid p_positive')
        q=1-p
        if q==.5 and p!=.5:  # Preserve decision on one-ULP asymmetry.
            q=math.nextafter(.5,0 if p>.5 else 1)
        probs[i] = {'p_true':q}
    return {i:1-y for i,y in labels.items()}, probs


def endpoint_score(labels,predictions,endpoint):
    if endpoint not in ENDPOINTS:
        raise ValueError('unknown endpoint')
    y,p = _metric_inputs(labels,predictions)
    result=score(y,p,allow_incomplete=True)
    support=result.pop('support')
    result['support']={'positive':support['false_claim'],'negative':support['true_claim']}
    result['positive_label']=ENDPOINTS[endpoint]
    result.pop('threshold_p_true');result['threshold_p_positive']=.5
    result['calibration']=reliability(labels,{i:{'p_true':predictions[i]} for i in p})
    return result


def endpoint_paired_intervals(labels,predictions,baseline,speakers):
    y,p = _metric_inputs(labels,predictions)
    _,b = _metric_inputs(labels,baseline)
    return paired_intervals(y,p,b,speakers,resamples=RESAMPLES,seed=SEED,confidence=.95)


def cue_adapter(*, supported_events=None, valid_exposure_seconds=None, event_status,
                detector_mismatches=None, detector_decisive=None, alignment_status):
    """Convert #33/#34 detector aggregates, never reference annotations.

    Caller must verify speaker/timebase/review provenance and quality gates. An
    unsupported channel returns no feature, not a zero. Zero *supported*
    detector events is distinct from no valid exposure or decisive utterances.
    """
    features={}; statuses={'brief_events':event_status,'speech_gesture':alignment_status}
    for status in statuses.values():
        if not isinstance(status,str) or status not in REASONS | {'valid'}:
            raise ValueError('unknown detector status')
    if event_status=='valid':
        if (type(supported_events) is not int or supported_events<0 or
            not _finite(valid_exposure_seconds) or valid_exposure_seconds<=0):
            raise ValueError('valid event detector status requires count and exposure')
        rate=supported_events/valid_exposure_seconds
        if not math.isfinite(rate): raise ValueError('nonfinite rate')
        features['supported_short_event_rate_per_s']=rate
    elif supported_events is not None or valid_exposure_seconds is not None:
        raise ValueError('unavailable event channel cannot supply measurements')
    if alignment_status=='valid':
        if (type(detector_mismatches) is not int or type(detector_decisive) is not int or
            not 0<=detector_mismatches<=detector_decisive or detector_decisive<=0):
            raise ValueError('valid alignment requires positive decisive count')
        features['aligned_detector_disagreement_fraction']=detector_mismatches/detector_decisive
    elif detector_mismatches is not None or detector_decisive is not None:
        raise ValueError('unavailable alignment channel cannot supply measurements')
    return features,statuses


def validate_cases(rows,labels):
    if not isinstance(rows,list) or not rows or not isinstance(labels,dict):
        raise ValueError('missing cases or label sidecar')
    index={}; groups={k:{} for k in ('speaker','event','source')}
    fields={'id','fixture','corpus','endpoint','speaker','event','source','split','features','channel_status'}
    for r in rows:
        if not isinstance(r,dict) or set(r)!=fields or r['fixture']!='synthetic' or not all(_fixture(r[k]) for k in ('id','corpus','speaker','event','source')):
            raise ValueError('only declared synthetic fixture schema permitted')
        if r['id'] in index or not isinstance(r['endpoint'],str) or r['endpoint'] not in ENDPOINTS or r['split'] not in SPLITS:
            raise ValueError('duplicate case or invalid endpoint/split')
        f=r['features'];s=r['channel_status']
        if not isinstance(f,dict) or not isinstance(s,dict) or set(s)!=set(CHANNEL_FEATURES) or set(f)-set(FEATURES):
            raise ValueError('unknown feature/channel schema')
        for channel,names in CHANNEL_FEATURES.items():
            status=s[channel]
            if status=='valid':
                for name in names:
                    v=f.get(name)
                    if not _finite(v) or v<0 or (name not in ('f0_iqr_hz','supported_short_event_rate_per_s') and v>1):
                        raise ValueError('invalid numeric feature in valid channel')
            elif not isinstance(status,str) or status not in REASONS or any(name in f for name in names):
                raise ValueError('invalid unavailable channel or leaked features')
        for k,mapping in groups.items():
            if mapping.setdefault(r[k],r['split']) != r['split']:
                raise ValueError(f'cross-split {k} leakage')
        index[r['id']]=r
    if set(index)!=set(labels) or any(type(y) is not int or y not in (0,1) for y in labels.values()):
        raise ValueError('label sidecar mismatch')
    return index


def _available(row,names):
    return all(f in row['features'] for f in names)


def evaluate(rows, labels):
    index=validate_cases(rows,labels)
    grouped=defaultdict(list)
    for r in rows: grouped[(r['corpus'],r['endpoint'])].append(r['id'])
    out={'protocol':protocol(),'real_evaluation_status':'BLOCKED_NO_INDEPENDENT_ALIGNED_MULTIMODAL_CASES','domains':[]}
    predictions=[]
    for (corpus,endpoint),ids in sorted(grouped.items()):
        partitions={s:sorted(i for i in ids if index[i]['split']==s) for s in SPLITS}
        matched={s:[i for i in ids if _available(index[i],FEATURES)] for s,ids in partitions.items()}
        for s in SPLITS:
            if not matched[s] or len({index[i]['speaker'] for i in matched[s]})<2 or {labels[i] for i in matched[s]}!={0,1}:
                raise ValueError(f'insufficient matched domain support {corpus}/{endpoint}/{s}')
        test=partitions['test']; common=matched['test']; targets={i:labels[i] for i in test}; common_targets={i:labels[i] for i in common}
        joined=lambda s:[{**index[i],'label':labels[i]} for i in matched[s]]
        exclusions={s:{'total':len(ids),'matched':len(matched[s]),'matched_ids':matched[s],
                           'by_channel_reason':{c:dict(sorted(Counter(index[i]['channel_status'][c] for i in ids if index[i]['channel_status'][c]!='valid').items())) for c in CHANNEL_FEATURES},
                           'by_source':{source:{'excluded':sum(i not in matched[s] and index[i]['source']==source for i in ids), 'channel_reasons':{c:dict(sorted(Counter(index[i]['channel_status'][c] for i in ids if index[i]['source']==source and index[i]['channel_status'][c]!='valid').items())) for c in CHANNEL_FEATURES}} for source in sorted({index[i]['source'] for i in ids})}} for s,ids in partitions.items()}
        domain={'corpus':corpus,'endpoint':endpoint,'partitions':exclusions,'arms':{}}
        forecast={}
        for arm,names in ARMS.items():
            model=fit_model(joined('fit'),joined('calibration'),names)
            pred={}; raw={}
            for i in test:
                raw[i]=predict_model(model,index[i],calibrated=False);pred[i]=predict_model(model,index[i]);
                predictions.append({'corpus':corpus,'endpoint':endpoint,'id':i,'arm':arm,'matched':i in common,
                                    'p_positive_raw':raw[i],'p_positive':pred[i],
                                    'status':'unavailable' if pred[i] is None else 'abstain' if pred[i]==.5 else 'decided'})
            forecast[arm]=pred
            domain['arms'][arm]={'model':model,'matched':endpoint_score(common_targets,{i:pred[i] for i in common},endpoint),
                                  'raw_matched':endpoint_score(common_targets,{i:raw[i] for i in common},endpoint),
                                  'standalone':endpoint_score(targets,pred,endpoint),
                                  'matched_forecast_ids':common,
                                  'unavailable_ids':[i for i in test if pred[i] is None]}
        domain['primary_paired_matched']=endpoint_paired_intervals(common_targets,
              {i:forecast['E_hybrid'][i] for i in common},{i:forecast['D_standard'][i] for i in common}, {i:index[i]['speaker'] for i in common})
        domain['primary_paired_all_eligible']=endpoint_paired_intervals(targets,forecast['E_hybrid'],forecast['D_standard'], {i:index[i]['speaker'] for i in test})
        out['domains'].append(domain)
    out['prediction_sha256']=hashlib.sha256(jsonl(predictions).encode()).hexdigest()
    return out,predictions


def jsonl(rows):
    return ''.join(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n' for r in rows)


def synthetic_fixture():
    """Deterministic planted-signal fixture, never empirical evidence."""
    rng=random.Random(SEED);rows=[];labels={}
    for endpoint in ENDPOINTS:
        corpus='SYNTHETIC_'+endpoint
        for split,n in [('fit',24),('calibration',16),('test',16)]:
            for i in range(n):
                prefix=f'SYNTHETIC_{endpoint}_{split}'
                id=f'{prefix}_{i:02}';y=i%2;noise=lambda:rng.uniform(-.22,.22)
                base=.5+.12*(2*y-1)
                clip=lambda v: min(1,max(0,v))
                features={f:clip(base+noise()) for f in FEATURES}
                features['f0_iqr_hz']=20+10*(base+noise())
                features['supported_short_event_rate_per_s']=max(0,.35+.26*(2*y-1)+noise())
                features['aligned_detector_disagreement_fraction']=clip(.5+.25*(2*y-1)+noise())
                status={c:'valid' for c in CHANNEL_FEATURES}
                if i>=n-4:
                    channel=('brief_events','speech_gesture','static_au','voice')[i-(n-4)]
                    status[channel]=('unreviewed','alignment','quality','missing')[i-(n-4)]
                    for f in CHANNEL_FEATURES[channel]: del features[f]
                rows.append(dict(id=id,fixture='synthetic',corpus=corpus,endpoint=endpoint,speaker=f'{prefix}_speaker_{i//2:02}',event=f'{prefix}_event_{i//2:02}',source=f'{prefix}_source_{i//2:02}',split=split,features=features,channel_status=status));labels[id]=y
    return rows,labels


def compact_report(report):
    """Publishable aggregate projection; the full raw prediction file is reproducible."""
    keys=('n','brier','roc_auc','precision','recall','false_positive_rate','coverage','valid_coverage','accuracy_decided')
    summary={k:report[k] for k in ('input_sha256','prediction_sha256','real_evaluation_status')}
    summary['domains']=[]
    for d in report['domains']:
        arms={}
        for name, metrics in d['arms'].items():
            arms[name]={}
            for cohort in ('matched','standalone'):
                m=metrics[cohort]
                arms[name][cohort]={**{k:m[k] for k in keys}, 'ece_5_bins':m['calibration']['ece_5_bins']}
        summary['domains'].append({'corpus':d['corpus'],'endpoint':d['endpoint'],
            'partitions':{k:{'total':v['total'],'matched':v['matched'],'by_channel_reason':v['by_channel_reason']} for k,v in d['partitions'].items()},
            'arms':arms,'paired_matched':d['primary_paired_matched'],'paired_all_eligible':d['primary_paired_all_eligible']})
    return summary


def _write(path,obj):
    path.write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--synthetic',required=True,action='store_true')
    parser.add_argument('--output',required=True,type=Path)
    args=parser.parse_args()
    rows,labels=synthetic_fixture()
    report,predictions=evaluate(rows,labels)
    args.output.mkdir(parents=True,exist_ok=False)
    _write(args.output/'protocol.json',protocol())
    (args.output/'inputs.jsonl').write_text(jsonl(rows),encoding='utf-8')
    _write(args.output/'labels.json',labels)
    (args.output/'predictions.jsonl').write_text(jsonl(predictions),encoding='utf-8')
    report['input_sha256']={name:hashlib.sha256((args.output/name).read_bytes()).hexdigest() for name in ('protocol.json','inputs.jsonl','labels.json')}
    _write(args.output/'report.json',report)
    _write(args.output/'results.json',compact_report(report))


if __name__=='__main__':
    main()
