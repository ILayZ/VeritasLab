"""Offline audit and paired recognition summary; never run a model here."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import re


def canonical(r): return (json.dumps(r,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
def sha(data): return hashlib.sha256(data).hexdigest()
def rows(p): return [json.loads(l) for l in p.read_text().splitlines()]
def frozen_results(root,phase,plan,manifest):
    p=root/phase; req=rows(p/'requests.jsonl'); pred=rows(p/'predictions.jsonl'); sm=json.loads((p/'summary.json').read_text()); run=json.loads((p/'manifest.json').read_text())
    expected=rows(plan/f'{phase}-plan.jsonl'); assert len(req)==len(pred)==len(expected)==sm['recorded']==sm['planned']
    assert sm['predictions_sha256']==sha((p/'predictions.jsonl').read_bytes()) and run['requests_sha256']==sha((p/'requests.jsonl').read_bytes()) and run['plan_sha256']==manifest['files_sha256'][f'{phase}-plan.jsonl']
    assert [r['id'] for r in req]==[r['id'] for r in pred]==[r['id'] for r in expected]
    for request,row,item in zip(req,pred,expected):
        payload=request['body']; expected_content=item['prompt']+'\n'+json.dumps(item['input'],ensure_ascii=False)
        assert payload['messages']==[{'role':'user','content':expected_content}] and set(item['input'])=={'id','claim','as_of'}
        assert payload['model']==sm['model'] and row['request_sha256']==sha(canonical(request)) and row['phase']==phase and row['arm']==item['arm']
        assert row['status']!='valid' or row['response_model']==sm['model']
    return {r['id']:r for r in pred},sm


def valid_flag(r):
    return r.get('recognized') if r.get('status')=='valid' and type(r.get('recognized')) is bool else None


def describe_flags(v):
    return {'n':len(v),'true':sum(x is True for x in v),'false':sum(x is False for x in v),'unknown':sum(x is None for x in v)}


def calculate(data,plan,results,out):
    from veritaslab import metrics
    manifest=json.loads((plan/'plan-manifest.json').read_text());pairs=rows(plan/'key/crosswalk.jsonl'); keys={x['id']:x for x in rows(data/'key/evidence.jsonl')}; ids={r['source_id'] for r in pairs}; assert len(ids)==20 and all(keys[i]['split']=='development' for i in ids)
    k={i:keys[i]['true'] for i in ids}; speakers={i:keys[i]['speaker'] for i in ids}; blind={r['id']:r for r in rows(data/'blind/en.jsonl')}; baselines={'constant':{i:{'p_true':.5} for i in ids},'explicit_negation':{i:{'p_true':int(keys[i]['polarity']!='negative')} for i in ids},'legacy_negation':{i:{'p_true':int(not re.search(r'\b(no|never|not)\b',blind[i]['claim'],re.I))} for i in ids}};
    result={'development_cases':len(ids),'label_support':dict(Counter(k.values())),'models':{},'baselines':{n:metrics.score(k,b) for n,b in baselines.items()},'truth_only_unmasked':True,'all_payloads_match_blind_plans':True}; subsets={}; truths={}
    for name in ('qwen','gemma'):
        model_root=results/name; truth,ts=frozen_results(model_root,'truth',plan,manifest); probe,ps=frozen_results(model_root,'probe',plan,manifest);assert ts['model']==ps['model']; truths[name]=truth
        receipt=json.loads((model_root/'truth/score-receipt.json').read_text()); assert receipt['truth_predictions_sha256']==ts['predictions_sha256'] and receipt['model']==ts['model'] and receipt['scored'] is True
        uf={p['source_id']:valid_flag(probe[p['recognition_unmasked_id']]) for p in pairs}; mf={p['source_id']:valid_flag(probe[p['recognition_masked_id']]) for p in pairs}; common=[i for i in ids if uf[i] is not None and mf[i] is not None]
        subset={i for i in ids if uf[i] is False};subsets[name]=subset
        result['models'][name]={'model':ts['model'],'truth_statuses':ts['statuses'],'probe_statuses':ps['statuses'],'truth_all':metrics.score(k,truth,allow_incomplete=True),'truth_self_reported_recognition':describe_flags([valid_flag(truth[i]) for i in ids]),'unmasked_probe':describe_flags(list(uf.values())),'masked_probe':describe_flags(list(mf.values())),'probe_confidence_flag_disagreements':sum(r['status']=='valid' and ((r['confidence']>=.5)!=r['recognized']) for r in probe.values()),'paired_valid':len(common),'transitions':dict(Counter(f'{str(uf[i]).lower()}_to_{str(mf[i]).lower()}' for i in common)),'unrecognized_truth':metrics.score({i:k[i] for i in subset},{i:truth[i] for i in subset},allow_incomplete=True) if subset else None,'unrecognized_ids':sorted(subset)}
    common=set.intersection(*subsets.values());result['common_unrecognized_count']=len(common);result['common_unrecognized_scores']={name:metrics.score({i:k[i] for i in common},{i:truths[name][i] for i in common},allow_incomplete=True) if common else None for name in truths}
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result,sort_keys=True))


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();calculate(a.data,a.plan,a.results,a.output)
if __name__=='__main__':main()
