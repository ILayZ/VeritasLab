"""Offline audit and paired recognition summary; never run a model here."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from veritaslab.recognition_pilot import require, read_rows as rows, strict_json, sha, verify_run, validate_score_receipt


def valid_flag(r):
    return r.get('recognized') if r.get('status')=='valid' and type(r.get('recognized')) is bool else None


def describe_flags(v):
    return {'n':len(v),'true':sum(x is True for x in v),'false':sum(x is False for x in v),'unknown':sum(x is None for x in v)}


def calculate(data,plan,results,out):
    from veritaslab import metrics
    manifest=strict_json((plan/'plan-manifest.json').read_text())
    require(sha((plan/'key/crosswalk.jsonl').read_bytes())==manifest['files_sha256']['key/crosswalk.jsonl'],'Crosswalk hash mismatch')
    pairs=rows(plan/'key/crosswalk.jsonl'); keys={x['id']:x for x in rows(data/'key/evidence.jsonl')}; ids={r['source_id'] for r in pairs}; require(len(pairs)==len(ids)==20 and all(keys[i]['split']=='development' for i in ids),'Expected twenty development cases')
    k={i:keys[i]['true'] for i in ids}; speakers={i:keys[i]['speaker'] for i in ids}; blind={r['id']:r for r in rows(data/'blind/en.jsonl')}; baselines={'constant':{i:{'p_true':.5} for i in ids},'explicit_negation':{i:{'p_true':int(keys[i]['polarity']!='negative')} for i in ids},'legacy_negation':{i:{'p_true':int(not re.search(r'\b(no|never|not)\b',blind[i]['claim'],re.I))} for i in ids}};
    result={'development_cases':len(ids),'label_support':dict(Counter(k.values())),'models':{},'baselines':{n:metrics.score(k,b) for n,b in baselines.items()},'truth_only_unmasked':True,}; subsets={}; truths={}; verified_payload_count=0
    for name,model in (('qwen','Qwen2.5-1.5B-Instruct-Q4_K_M'),('gemma','Gemma-3-1B-IT-Q4_K_M')):
        model_root=results/name
        truth,ts=verify_run(plan,model_root/'truth','truth',model)
        probe,ps=verify_run(plan,model_root/'probe','probe',ts['model'])
        require(set(truth)==ids,'Truth IDs do not match crosswalk')
        require(set(probe)=={p[k] for p in pairs for k in ('recognition_unmasked_id','recognition_masked_id')},'Probe IDs do not match crosswalk')
        validate_score_receipt(plan,model_root/'truth',model_root/'truth/score-receipt.json',ts['model'])
        verified_payload_count+=len(truth)+len(probe)
        truths[name]=truth
        uf={p['source_id']:valid_flag(probe[p['recognition_unmasked_id']]) for p in pairs}; mf={p['source_id']:valid_flag(probe[p['recognition_masked_id']]) for p in pairs}; common=[i for i in ids if uf[i] is not None and mf[i] is not None]
        subset={i for i in ids if uf[i] is False};subsets[name]=subset
        result['models'][name]={'model':ts['model'],'truth_statuses':ts['statuses'],'probe_statuses':ps['statuses'],'truth_all':metrics.score(k,truth,allow_incomplete=True),'truth_self_reported_recognition':describe_flags([valid_flag(truth[i]) for i in ids]),'unmasked_probe':describe_flags(list(uf.values())),'masked_probe':describe_flags(list(mf.values())),'probe_confidence_flag_disagreements':sum(r['status']=='valid' and ((r['confidence']>=.5)!=r['recognized']) for r in probe.values()),'paired_valid':len(common),'transitions':dict(Counter(f'{str(uf[i]).lower()}_to_{str(mf[i]).lower()}' for i in common)),'unrecognized_truth':metrics.score({i:k[i] for i in subset},{i:truth[i] for i in subset},allow_incomplete=True) if subset else None,'unrecognized_ids':sorted(subset)}
    common=set.intersection(*subsets.values());result['common_unrecognized_count']=len(common);result['common_unrecognized_scores']={name:metrics.score({i:k[i] for i in common},{i:truths[name][i] for i in common},allow_incomplete=True) if common else None for name in truths}
    result['all_payloads_match_blind_plans']=(verified_payload_count==2*(20+40))
    require(result['all_payloads_match_blind_plans'],'Not all planned payloads audited')
    out.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n');print(json.dumps(result,sort_keys=True))


def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--results',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();calculate(a.data,a.plan,a.results,a.output)
if __name__=='__main__':main()
