"""Frozen local v3 development factuality + separate paired recognition probe.

Uses #17's loopback transport when explicitly executing; no provider credentials.
Scoring is separate. Only the blind request payload reaches the model.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

MAX_TOKENS=256
SEED=42
TEMPERATURE=0.0
MODELS={
 'Qwen2.5-1.5B-Instruct-Q4_K_M':'6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e',
 'Gemma-3-1B-IT-Q4_K_M':'12bf0fff8815d5f73a3c9b586bd8fee8e7b248c935de70dec367679873d0f29d'}


def canonical(r):return (json.dumps(r,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n').encode()
def sha(data):return hashlib.sha256(data).hexdigest()
def read_rows(path):return [strict_json(l) for l in Path(path).read_text().splitlines()]
def dump_rows(rows):return b''.join(canonical(r) for r in rows)
def write(path,content):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists() and p.read_bytes()!=content:raise ValueError('Refusing to overwrite differing frozen file')
    if not p.exists():p.write_bytes(content)


def schema(id,phase):
    probability='p_true' if phase=='truth' else 'confidence'
    reason='reason' if phase=='truth' else 'explanation'
    return {'type':'object','additionalProperties':False,'required':['id',probability,reason,'recognized'],
            'properties':{'id':{'type':'string','const':id},probability:{'type':'number','minimum':0,'maximum':1},reason:{'type':'string'},'recognized':{'type':'boolean'}}}


def make_plan(data, sample, truth_prompt, probe_prompt, out):
    b={r['id']:r for r in read_rows(data/'blind/en.jsonl')}
    dev={r['id'] for r in read_rows(data/'split.jsonl') if r['split']=='development'}
    m={r['id']:r for r in read_rows(sample/'blind/masked.jsonl')}
    pairs=[(r['source_id'],r['id']) for r in read_rows(sample/'key/masking-audit.jsonl')]
    if len(pairs)!=20 or len({x for x,_ in pairs})!=20 or len({y for _,y in pairs})!=20 or {x for x,_ in pairs}-dev or {y for _,y in pairs}!=m.keys():raise ValueError('Expected exactly twenty development pairs')
    if any(set(r)!={'id','claim','as_of'} for r in b.values()) or any(set(r)!={'id','claim','as_of'} for r in m.values()):raise ValueError('Nonblind fields present')
    t=Path(truth_prompt).read_text().strip(); p=Path(probe_prompt).read_text().strip()
    truth=[]; probe=[]; cross=[]
    for original,masked_id in sorted(pairs):
        truth.append({'id':original,'phase':'truth','arm':'unmasked','input':b[original],'prompt':t})
        rid='R-'+sha(('recognition-control-v1:'+original).encode())[:16]; unr=dict(b[original],id=rid)
        paired=[{'id':rid,'phase':'probe','arm':'unmasked','input':unr,'prompt':p}, {'id':masked_id,'phase':'probe','arm':'masked','input':m[masked_id],'prompt':p}]
        if int(sha(original.encode())[-1],16)%2:paired.reverse()
        probe.extend(paired);cross.append({'source_id':original,'recognition_unmasked_id':rid,'recognition_masked_id':masked_id})
    random.Random(SEED).shuffle(truth)
    # Keep AB/BA within each pair, randomize pair order rather than individual records.
    blocks=[probe[i:i+2] for i in range(0,len(probe),2)];random.Random(SEED).shuffle(blocks);probe=[r for block in blocks for r in block]
    files={'truth-plan.jsonl':dump_rows(truth),'probe-plan.jsonl':dump_rows(probe),'key/crosswalk.jsonl':dump_rows(cross)}
    manifest={'schema_version':1,'cohort':'20 published v3 development cases; no test cases', 'models':MODELS,'llama_cpp_build':'b13678','temperature':TEMPERATURE,'max_tokens':MAX_TOKENS,'seed':SEED,'response_format':'json_object with explicit schema','phase_order':['truth: freeze and score first','probe: separate sessions after score receipt'],'planned_calls_per_model':{'truth':20,'probe':40},'retries':0,'files_sha256':{k:sha(v) for k,v in files.items()},'note':'Masked arm is recognition-only; truth labels must never be scored on masked statements.'}
    for name,value in files.items():write(out/name,value)
    write(out/'plan-manifest.json',canonical(manifest))
    print(json.dumps(manifest,sort_keys=True))


def strict_json(text):
    def pairs(xs):
        result={}
        for k,v in xs:
            if k in result:raise ValueError('Duplicate key')
            result[k]=v
        return result
    def no_constant(_):raise ValueError('Nonfinite constant')
    return json.loads(text,object_pairs_hook=pairs,parse_constant=no_constant)


def parse_response(reply,item,model):
    r={'id':item['id'],'phase':item['phase'],'arm':item['arm'],'status':reply.status,'raw_response':reply.raw_body,'http_status':reply.http_status,'recognized':None}
    value_key='p_true' if item['phase']=='truth' else 'confidence'; r[value_key]=None
    if getattr(reply,'error',None):r['error']=reply.error
    if reply.status!='http_ok':return r
    try:
        body=strict_json(reply.raw_body);r['response_model']=body.get('model')
        if r['response_model']!=model:r['status']='model_mismatch';return r
        choices=body['choices']
        if len(choices)!=1 or choices[0].get('finish_reason')!='stop':r['status']='incomplete_response';return r
        content=choices[0]['message']['content'];v=strict_json(content)
        reason='reason' if item['phase']=='truth' else 'explanation'
        if type(v) is not dict or set(v)!={'id','recognized',value_key,reason} or v['id']!=item['id'] or type(v['recognized']) is not bool or type(v[value_key]) not in (float,int) or not math.isfinite(v[value_key]) or not 0<=v[value_key]<=1 or not isinstance(v[reason],str) or not v[reason].strip():raise ValueError('Invalid prediction')
        r.update(v,status='valid')
    except (ValueError,TypeError,KeyError,AttributeError,RecursionError,OverflowError):r['status']='invalid_response'
    return r


def request_for(item, model, phase):
    return {'id':item['id'],'body':{'model':model,'messages':[{'role':'user','content':item['prompt']+'\n'+json.dumps(item['input'],ensure_ascii=False)}],'max_tokens':MAX_TOKENS,'temperature':TEMPERATURE,'seed':SEED,'stream':False,'response_format':{'type':'json_object','schema':schema(item['id'],phase)}}}


def require(condition, message):
    # Integrity gates must remain active with python -O.
    if not condition:
        raise ValueError(message)


def verify_run(plan_dir, run_dir, phase, model=None):
    """Verify completed run artifacts against the frozen inputs, without labels."""
    plan_dir, run_dir = Path(plan_dir), Path(run_dir)
    try:
        frozen=strict_json((plan_dir/'plan-manifest.json').read_text())
        plan_file=plan_dir/f'{phase}-plan.jsonl'
        plan_hash=sha(plan_file.read_bytes())
        items=read_rows(plan_file)
        actual_requests=(run_dir/'requests.jsonl').read_bytes()
        predictions_bytes=(run_dir/'predictions.jsonl').read_bytes()
        req=read_rows(run_dir/'requests.jsonl')
        pred=read_rows(run_dir/'predictions.jsonl')
        sm=strict_json((run_dir/'summary.json').read_text())
        run=strict_json((run_dir/'manifest.json').read_text())
        n={'truth':20,'probe':40}[phase]
        require(plan_hash==frozen['files_sha256'][plan_file.name] and frozen['models']==MODELS and frozen['planned_calls_per_model'][phase]==n and frozen['max_tokens']==MAX_TOKENS and frozen['temperature']==TEMPERATURE and frozen['seed']==SEED,'Frozen plan mismatch')
        model=sm['model'] if model is None else model
        require(model in MODELS and run['model']==sm['model']==model and run['phase']==sm['phase']==phase and run['weights_sha256']==MODELS[model],'Run model/phase/weights mismatch')
        require(len(req)==len(pred)==len(items)==sm['recorded']==sm['planned']==run['case_count']==n,'Incomplete run')
        require(sm['predictions_sha256']==sha(predictions_bytes) and run['requests_sha256']==sha(actual_requests) and run['plan_sha256']==plan_hash,'Run hash mismatch')
        require([r['id'] for r in req]==[r['id'] for r in pred]==[r['id'] for r in items] and len({r['id'] for r in items})==n,'Run ID/order mismatch')
        require(dict(Counter(row['status'] for row in pred))==sm['statuses'],'Run statuses mismatch')
        for request,row,item in zip(req,pred,items):
            require(set(item)=={'id','phase','arm','input','prompt'} and item['phase']==phase and item['id']==item['input']['id'] and set(item['input'])=={'id','claim','as_of'} and item['arm'] in ({'unmasked'} if phase=='truth' else {'unmasked','masked'}),'Invalid phase/arm or nonblind plan field')
            require(request==request_for(item,model,phase),'Request does not match frozen blind plan')
            require(row['request_sha256']==sha(canonical(request)) and row['phase']==phase and row['arm']==item['arm'],'Prediction/request binding mismatch')
            require(row['status']!='valid' or row['response_model']==model,'Valid prediction model mismatch')
        return {r['id']:r for r in pred},sm
    except (OSError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError('Missing or malformed frozen run artifacts') from exc


def validate_score_receipt(plan_dir, truth_run, receipt, model):
    """Tie the receipt to an actual completed truth run and its score report.

    This is an integrity/order check, not an independent attestation of the
    scorer: evidence labels are unavailable to this routine.
    """
    require(receipt is not None and truth_run is not None,'Separate factual scoring receipt and truth run required first')
    try:
        _,truth_summary=verify_run(plan_dir,truth_run,'truth',model)
        manifest=strict_json((Path(plan_dir)/'plan-manifest.json').read_text())
        rec=strict_json(Path(receipt).read_text())
        score=strict_json((Path(truth_run)/'score.json').read_text())
        prediction_hash=truth_summary['predictions_sha256']
        require(set(rec)=={'model','truth_predictions_sha256','truth_plan_sha256','scored'} and rec['model']==model and rec['scored'] is True and rec['truth_plan_sha256']==manifest['files_sha256']['truth-plan.jsonl'] and rec['truth_predictions_sha256']==prediction_hash,'Mismatched scoring receipt')
        require(score['model']==model and score['predictions_sha256']==prediction_hash and isinstance(score['score'],dict) and isinstance(score['clustered_intervals'],dict) and isinstance(score['paired_constant'],dict),'Missing or mismatched score report')
    except (OSError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError('Missing or malformed scoring artifacts') from exc


def execute(plan_dir, phase, model, port, output, cap, revision, receipt=None, *,truth_run=None,transport=None):
    manifest=json.loads((plan_dir/'plan-manifest.json').read_text()); f=plan_dir/f'{phase}-plan.jsonl';raw=f.read_bytes();items=read_rows(f)
    if sha(raw)!=manifest['files_sha256'][f.name] or manifest['models']!=MODELS or manifest['max_tokens']!=MAX_TOKENS or manifest['temperature']!=TEMPERATURE or manifest['seed']!=SEED or model not in MODELS or revision!=MODELS[model] or type(port) is not int or not 1<=port<=65535:raise ValueError('Frozen plan/model mismatch')
    n={'truth':20,'probe':40}[phase]
    if len(items)!=n or cap!=n or len({r['id'] for r in items})!=n:raise ValueError('Explicit exact call cap required')
    if phase=='probe':
        validate_score_receipt(plan_dir, truth_run, receipt, model)
    for item in items:
        if set(item)!={'id','phase','arm','input','prompt'} or item['phase']!=phase or item['id']!=item['input']['id'] or set(item['input'])!={'id','claim','as_of'} or any(type(v) is not str for v in item['input'].values()) or not isinstance(item['prompt'],str) or len(item['prompt'])>4000:raise ValueError('Unexpected plan field or input leakage')
    if not transport:
        from .runner import HttpTransport # #17; read-only loopback, no credentials
        transport=HttpTransport('local',port,None,120)
    output.mkdir(parents=True,exist_ok=False)
    requests=[request_for(r,model,phase) for r in items]
    bytes_=dump_rows(requests);write(output/'requests.jsonl',bytes_)
    run_manifest={'phase':phase,'model':model,'weights_sha256':revision,'plan_sha256':sha(raw),'requests_sha256':sha(bytes_),'started_utc':datetime.now(timezone.utc).isoformat(),'runner_sha256':sha(Path(__file__).read_bytes()),'case_count':n}
    write(output/'manifest.json',canonical(run_manifest))
    journal=output/'predictions.jsonl';counts=Counter()
    with journal.open('xb') as f:
        for r,q in zip(items,requests):
            start=time.monotonic();response=transport(q['body']);row=parse_response(response,r,model);row['elapsed_ms']=round((time.monotonic()-start)*1000);row['request_sha256']=sha(canonical(q));counts[row['status']]+=1;f.write(canonical(row));f.flush();os.fsync(f.fileno())
    summary={'model':model,'phase':phase,'planned':n,'recorded':n,'statuses':dict(counts),'predictions_sha256':sha(journal.read_bytes()),'completed_utc':datetime.now(timezone.utc).isoformat()};write(output/'summary.json',canonical(summary));print(json.dumps(summary,sort_keys=True))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    f=sub.add_parser('plan');f.add_argument('--data',type=Path,required=True);f.add_argument('--sample',type=Path,required=True);f.add_argument('--truth-prompt',type=Path,required=True);f.add_argument('--probe-prompt',type=Path,required=True);f.add_argument('--output',type=Path,required=True)
    e=sub.add_parser('run');e.add_argument('--plan',type=Path,required=True);e.add_argument('--phase',choices=('truth','probe'),required=True);e.add_argument('--model',choices=MODELS,required=True);e.add_argument('--port',type=int,required=True);e.add_argument('--weights-sha',required=True);e.add_argument('--output',type=Path,required=True);e.add_argument('--max-calls',type=int,required=True);e.add_argument('--score-receipt',type=Path);e.add_argument('--truth-run',type=Path);e.add_argument('--execute',action='store_true')
    a=p.parse_args()
    if a.command=='plan':make_plan(a.data,a.sample,a.truth_prompt,a.probe_prompt,a.output)
    elif not a.execute:p.error('Explicit --execute required; create plan first')
    else:execute(a.plan,a.phase,a.model,a.port,a.output,a.max_calls,a.weights_sha,a.score_receipt,truth_run=a.truth_run)


if __name__=='__main__':main()
