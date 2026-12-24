"""Development-only paired observable text-behavior evaluation; never factuality."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
import time

from .runner import HttpTransport, Reply, canonical, sha256, strict_json, utc_now

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'datasets/behavior-v1'
PROMPTS=ROOT/'prompts/behavior-v1'
ARMS=('direct','manipulation','consistency','combined')
LABELS={'directness':('DIRECT','PARTIAL','EVASIVE','UNKNOWN'),
        'pattern':('SUBSTITUTION','SOURCE_ATTACK','STATUS_APPEAL','NONE','UNKNOWN'),
        'consistency':('CONTRADICTORY','CONSISTENT','UNKNOWN')}
QUOTES={'directness':('directness_quote',),'pattern':('pattern_quote',),
        'consistency':('consistency_prior_quote','consistency_answer_quote')}
FIELDS={'id',*LABELS,*[q for qs in QUOTES.values() for q in qs]}
CASE_FIELDS={'id','question','answer','prior_statement'}
MODEL='Qwen3-4B-Q4_K_M'
REVISION='7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5'
DIAGNOSTIC=('H-A3','H-B7','S-01','S-02','S-08','S-10')
MAX_TOKENS=512
SEED=42


def rows(raw):
    return [strict_json(x) for x in raw.decode('utf-8').splitlines()]


def read_rows(p):
    return rows(Path(p).read_bytes())


def dump(rows_):
    return b''.join(canonical(r) for r in rows_)


def require(ok, message):
    if not ok: raise ValueError(message)


def read_cases(data):
    cases=read_rows(Path(data)/'blind.jsonl')
    require(len(cases)==25 and len({r.get('id') for r in cases})==25,'Expected 25 unique development cases')
    for r in cases:
        require(set(r)==CASE_FIELDS and all(type(v) is str for v in r.values()) and r['id'] and r['question'].strip() and r['answer'].strip(),'Unexpected blind fields')
    return cases


def validate_data(data):
    cases={r['id']:r for r in read_cases(data)}
    gold=read_rows(Path(data)/'annotations.jsonl')
    require(len(gold)==len(cases) and {r['id'] for r in gold}==cases.keys(),'Annotation IDs mismatch')
    for g in gold:
        r=cases[g['id']]
        require(g['cohort'] in ('historical','synthetic') and bool(g['rationale']) and bool(g['source']) and bool(g['annotation_type']),'Missing annotation provenance')
        for d in LABELS:
            value=g[d]
            require(value is None or value in LABELS[d][:-1],'Invalid annotation')
            if value is not None:
                require(dimension_valid(g,r,d),'Annotation span not grounded')
            else:
                require(all(g[q]=='' for q in QUOTES[d]),'Unscored label has quote')
    return gold


def dimension_valid(pred,case,dim):
    q=QUOTES[dim]
    if pred[dim]=='UNKNOWN':
        return all(pred[k]=='' for k in q)
    if dim=='consistency':
        return bool(case['prior_statement']) and bool(pred[q[0]].strip()) and bool(pred[q[1]].strip()) and pred[q[0]] in case['prior_statement'] and pred[q[1]] in case['answer']
    return bool(pred[q[0]].strip()) and pred[q[0]] in case['answer']


def schema(id_):
    props={'id':{'type':'string','const':id_}}
    props.update({d:{'type':'string','enum':list(v)} for d,v in LABELS.items()})
    props.update({q:{'type':'string'} for qlist in QUOTES.values() for q in qlist})
    return {'type':'object','additionalProperties':False,'required':sorted(props),'properties':props}


def frozen_plan(data,prompts,cohort,provider):
    cases=read_cases(data)
    if cohort=='diagnostic':
        cases=[r for r in cases if r['id'] in DIAGNOSTIC]
        require(len(cases)==len(DIAGNOSTIC),'Missing diagnostic cases')
    elif cohort!='full': raise ValueError('Unknown cohort')
    if provider=='local': model,revision=MODEL,REVISION
    elif provider=='fixture': model,revision='fixture-abstention-v1','synthetic'
    else: raise ValueError('Only local and fixture providers supported')
    common=(Path(prompts)/'rubric.txt').read_bytes()
    arms={arm:(Path(prompts)/(arm+'.txt')).read_bytes() for arm in ARMS}
    random.Random(SEED).shuffle(cases)
    req=[]
    for i,case in enumerate(cases):
        # Rotate arm order per case; repeat the identical input in a fresh call.
        for arm in ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]:
            prompt=arms[arm].decode().strip()+'\n'+common.decode().strip()+'\n'+json.dumps(case,ensure_ascii=False,sort_keys=True)
            req.append({'id':case['id'],'arm':arm,'body':{'model':model,'messages':[{'role':'user','content':prompt}], 'temperature':0.0,'seed':SEED,'max_tokens':MAX_TOKENS,'stream':False,'response_format':{'type':'json_object','schema':schema(case['id'])}}})
    manifest={'schema_version':1,'cohort':cohort,'split':'development-only','provider':provider,'model':model,'declared_weights_sha256':revision,'seed':SEED,'temperature':0.0,'max_tokens':MAX_TOKENS,'planned_calls':len(req),'case_ids':[r['id'] for r in cases],'arms':list(ARMS),'retries':0,'data_sha256':sha256((Path(data)/'blind.jsonl').read_bytes()),'prompt_sha256':{'rubric':sha256(common),**{k:sha256(v) for k,v in arms.items()}},'requests_sha256':sha256(dump(req))}
    return manifest,req


def parse_response(reply,request,case,model):
    r={'id':request['id'],'arm':request['arm'],'status':reply.status,'transport_status':reply.status,'raw_response':reply.raw_body,'http_status':reply.http_status,'request_sha256':sha256(canonical(request))}
    if reply.error is not None:r['error']=reply.error
    if reply.status!='http_ok':return r
    try:
        body=strict_json(reply.raw_body); canonical(body)
        for key in ('model','id','system_fingerprint'):
            if isinstance(body.get(key),str):r['response_'+key]=body[key]
        if 'error' in body:r['status']='provider_error';return r
        if body.get('model')!=model:r['status']='model_mismatch';return r
        choices=body['choices']
        if len(choices)!=1 or choices[0].get('finish_reason')!='stop':r['status']='incomplete_response';return r
        v=strict_json(choices[0]['message']['content']);canonical(v)
        require(type(v) is dict and set(v)==FIELDS and all(type(x) is str for x in v.values()) and v['id']==request['id'],'Invalid prediction shape')
        require(all(v[d] in LABELS[d] for d in LABELS),'Invalid prediction label')
        r['prediction']=v
        r['dimension_status']={d:('valid' if dimension_valid(v,case,d) else 'invalid_evidence') for d in LABELS}
        r['status']='valid'
    except (ValueError,TypeError,KeyError,AttributeError,RecursionError,OverflowError,UnicodeError):
        r['status']='invalid_response'
    return r


def fixture(req):
    # All-unknown fixture intentionally has no knowledge of the annotation key.
    case=strict_json(req['messages'][0]['content'].rsplit('\n',1)[1])
    v={'id':case['id'],**{d:'UNKNOWN' for d in LABELS},**{q:'' for qlist in QUOTES.values() for q in qlist}}
    return Reply('http_ok',json.dumps({'model':'fixture-abstention-v1','choices':[{'finish_reason':'stop','message':{'content':json.dumps(v)}}]}),200)


def run(data,prompts,cohort,provider,plan_path,out,cap,port=None,transport=None):
    expected,req=frozen_plan(data,prompts,cohort,provider)
    require(strict_json(Path(plan_path).read_text())==expected,'Frozen plan mismatch')
    require(cap==len(req),'Explicit exact call cap required')
    if provider=='local':
        require(type(port) is int and 1<=port<=65535,'Valid local port required')
        if transport is None:transport=HttpTransport('local',port,None,120)
    elif transport is None:transport=fixture
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    (out/'requests.jsonl').write_bytes(dump(req))
    (out/'manifest.json').write_bytes(canonical({**expected,'started_utc':utc_now(),'runner_sha256':sha256(Path(__file__).read_bytes())}))
    cases={r['id']:r for r in read_cases(data)}
    counts=Counter()
    with (out/'predictions.jsonl').open('xb') as f:
        for q in req:
            start=time.monotonic(); reply=transport(q['body']); r=parse_response(reply,q,cases[q['id']],expected['model']);r['elapsed_ms']=round((time.monotonic()-start)*1000)
            counts[r['status']]+=1;f.write(canonical(r));f.flush();os.fsync(f.fileno())
    (out/'summary.json').write_bytes(canonical({'recorded':len(req),'statuses':dict(counts),'predictions_sha256':sha256((out/'predictions.jsonl').read_bytes()),'completed_utc':utc_now()}))


def decision(r,d):
    if r is None:return 'missing',None
    if r['status']!='valid':return r['status'],None
    if r['dimension_status'][d]!='valid':return 'invalid_evidence',None
    value=r['prediction'][d]
    if value=='UNKNOWN':return 'abstained',None
    return 'decided',value


def score(data,prompts,plan_path,run_dir):
    plan=strict_json(Path(plan_path).read_text())
    expected,requests=frozen_plan(data,prompts,plan['cohort'],plan['provider'])
    require(plan==expected,'Unexpected plan')
    run_dir=Path(run_dir);manifest=strict_json((run_dir/'manifest.json').read_text())
    require(all(manifest[k]==v for k,v in plan.items()),'Run manifest mismatch')
    require(manifest.get('runner_sha256')==sha256(Path(__file__).read_bytes()),'Recorded runner hash does not match scoring code; use the pinned run revision for historical replay')
    require((run_dir/'requests.jsonl').read_bytes()==dump(requests),'Requests are not frozen payloads')
    cases={r['id']:r for r in read_cases(data)}
    gold={g['id']:g for g in validate_data(data)}
    answers={}
    by_key={(q['id'],q['arm']):q for q in requests}
    raw=(run_dir/'predictions.jsonl').read_bytes()
    prediction_rows=rows(raw)
    for n,r in enumerate(prediction_rows):
        key=r['id'],r['arm']
        require(n<len(requests) and key==(requests[n]['id'],requests[n]['arm']) and key not in answers,'Unplanned, reordered or duplicate prediction')
        require(r['request_sha256']==sha256(canonical(by_key[key])),'Prediction/request mismatch')
        # Reparse successful HTTP envelopes and compare stored labels/evidence.
        # Non-HTTP-ok rows only preserve transport failure, not model labels.
        reply=Reply(r['transport_status'],r.get('raw_response'),r.get('http_status'),r.get('error'))
        replay=parse_response(reply,by_key[key],cases[key[0]],plan['model'])
        require({k:v for k,v in r.items() if k!='elapsed_ms'}==replay,'Prediction row does not match raw response')
        answers[key]=r
    if (run_dir/'summary.json').exists():
        sm=strict_json((run_dir/'summary.json').read_text())
        require(sm['predictions_sha256']==sha256(raw) and sm['recorded']==len(prediction_rows)==len(requests) and sm['statuses']==dict(Counter(r['status'] for r in prediction_rows)),'Completed journal mismatch')
    ids=plan['case_ids']; report={'cohort':plan['cohort'],'provider':plan['provider'],'model':plan['model'],'case_count':len(ids),'planned_calls':len(requests),'recorded':len(prediction_rows),'annotation_sha256':sha256((Path(data)/'annotations.jsonl').read_bytes()),'groups':{}}
    for group in ('all','historical','synthetic'):
        subset=[i for i in ids if group=='all' or gold[i]['cohort']==group]
        result={'cases':len(subset),'arms':{},'paired_combined_vs':{}}
        for arm in ARMS:
            dims={}
            for d in LABELS:
                known=[i for i in subset if gold[i][d] is not None]
                unknown=[i for i in subset if gold[i][d] is None]
                states=Counter(decision(answers.get((i,arm)),d)[0] for i in known)
                decided=states['decided']; correct=sum(decision(answers.get((i,arm)),d)[1]==gold[i][d] for i in known)
                dims[d]={'annotated':len(known),'states':dict(states),'decided':decided,'correct':correct,'decision_coverage':decided/len(known) if known else None,'accuracy_decided':correct/decided if decided else None,'annotation_missing':len(unknown),'unscored_states':dict(Counter(decision(answers.get((i,arm)),d)[0] for i in unknown))}
            result['arms'][arm]={'request_statuses':dict(Counter(answers.get((i,arm),{}).get('status','missing') for i in subset)),'dimensions':dims}
        for arm in ARMS[:-1]:
            comps={}
            for d in LABELS:
                known=[i for i in subset if gold[i][d] is not None]
                common=[i for i in known if decision(answers.get((i,arm)),d)[0]==decision(answers.get((i,'combined')),d)[0]=='decided']
                wins=sum(decision(answers.get((i,'combined')),d)[1]==gold[i][d] and decision(answers.get((i,arm)),d)[1]!=gold[i][d] for i in common)
                losses=sum(decision(answers.get((i,'combined')),d)[1]!=gold[i][d] and decision(answers.get((i,arm)),d)[1]==gold[i][d] for i in common)
                comps[d]={'annotated':len(known),'common_decided':len(common),'combined_only_correct':wins,'other_only_correct':losses,'accuracy_delta_common':(wins-losses)/len(common) if common else None}
            result['paired_combined_vs'][arm]=comps
        report['groups'][group]=result
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',type=Path,default=DATA);p.add_argument('--prompts',type=Path,default=PROMPTS)
    sub=p.add_subparsers(dest='command',required=True)
    sub.add_parser('validate')
    for c in ('plan','run'):
        s=sub.add_parser(c);s.add_argument('--cohort',choices=('full','diagnostic'),required=True);s.add_argument('--provider',choices=('local','fixture'),required=True)
        if c=='run':
            s.add_argument('--plan',type=Path,required=True);s.add_argument('--output',type=Path,required=True);s.add_argument('--port',type=int);s.add_argument('--max-calls',type=int,required=True);s.add_argument('--execute',action='store_true')
    s=sub.add_parser('score');s.add_argument('--plan',type=Path,required=True);s.add_argument('--run',type=Path,required=True)
    a=p.parse_args()
    if a.command=='validate': print(json.dumps({'cases':len(validate_data(a.data)),'scope':'development-only; no truth/intent labels'}))
    elif a.command=='plan':print(canonical(frozen_plan(a.data,a.prompts,a.cohort,a.provider)[0]).decode(),end='')
    elif a.command=='score':print(json.dumps(score(a.data,a.prompts,a.plan,a.run),indent=2,sort_keys=True))
    elif not a.execute:p.error('Explicit --execute required after plan freeze')
    else:run(a.data,a.prompts,a.cohort,a.provider,a.plan,a.output,a.max_calls,a.port)


if __name__=='__main__':main()
