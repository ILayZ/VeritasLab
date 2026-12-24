"""Development-only v3.1 question/turn-context supplement; offline, no network."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

from .dataset_v3 import LATEST_DATA, ROOT

DATA=ROOT/'datasets/v3.1-context-v1'
# Frozen review pass; change only for an explicitly versioned correction.
REVIEW_DATE='2026-12-24'
CLAIM_PROMPT=ROOT/'prompts/claim-only-v1.txt'
CONTEXT_PROMPT=ROOT/'prompts/contextual-claim-v1.txt'
BASE_HASHES={
    'blind/en.jsonl':'25d8a4d75394ee404e0ce026ce1879fd04bd821d8ab70447308e419c552d3cd5',
    'split.jsonl':'c3bd711511e2e1e4b0670237bda0d284683b42232e89f60b131b8d7a0fa12dcf',
}
BASE_REPORT_SHA='036baaff4cfc6d2f4f0a90ed5bb46481f4fba3addddef8718916a3e6bed68597'
BASE_KEY_SHA='5ff91cb5a5014cd9d3b63b6035e7855cab6946de7c079df4307e5cca6a178679'
STATUSES={'primary_question_verified','primary_other_turn_verified','official_no_question_verified',
          'archival_staged_question','secondary_excerpt_only','missing_or_unverified',
          'reported_no_question_established','not_reviewed'}
PRIMARY={'primary_question_verified','primary_other_turn_verified'}
KINDS={'question','statement','interruption','floor_recognition'}
REVIEW_FIELDS={'id','priority','status','checked_on','review_url','reported_event','source_url',
               'source_locator','source_role','preceding_turn_kind','rights_scope','notes',
               'media_verified','start_ms','end_ms'}
CONTEXT_FIELDS={'id','preceding_turn_kind','preceding_turn_excerpt','preceding_turn_complete',
                'preceding_turn_summary','answer_excerpt','answer_turn_complete',
                'answer_turn_summary','directness_scoring_allowed'}

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def canonical(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)

def reject_duplicates(pairs):
    out={}
    for k,v in pairs:
        if k in out: raise ValueError('Duplicate JSON object key')
        out[k]=v
    return out

def reject_constant(value):
    raise ValueError('Nonfinite JSON constant')

def parse(raw):
    return json.loads(raw,object_pairs_hook=reject_duplicates,parse_constant=reject_constant)

def rows(raw):
    out={}
    for line in raw.splitlines():
        obj=parse(line)
        if not isinstance(obj,dict) or not isinstance(obj.get('id'),str) or obj['id'] in out:
            raise ValueError('Invalid or duplicate row ID')
        out[obj['id']]=obj
    return out

def checked(path,sha):
    raw=Path(path).read_bytes()
    if digest(raw)!=sha: raise ValueError('Unexpected frozen input hash: '+Path(path).name)
    return raw

def nonempty(value):
    return isinstance(value,str) and bool(value.strip())

def valid_url(value):
    if not nonempty(value): return False
    p=urlsplit(value)
    return p.scheme in ('http','https') and bool(p.hostname) and p.username is None and p.password is None

def manifest(data,base):
    files={f:digest((data/f).read_bytes()) for f in ('blind/context.jsonl','review.jsonl')}
    return {'version':'v3.1-context-v1','base_version':'v3.1','scope':'development',
            'base_files_sha256':BASE_HASHES,
            'supplement_files_sha256':files,
            'prompt_sha256':{'claim-only':digest(CLAIM_PROMPT.read_bytes()),'context':digest(CONTEXT_PROMPT.read_bytes())}}

def load_blind(data=DATA,base=LATEST_DATA):
    """No label/evidence/review access: stage these files alone for preparation."""
    m=parse((data/'manifest.json').read_bytes())
    if (set(m)!={'version','base_version','scope','base_files_sha256','supplement_files_sha256','prompt_sha256'}
            or m['version']!='v3.1-context-v1' or m['base_version']!='v3.1' or
            m['scope']!='development' or m['base_files_sha256']!=BASE_HASHES
            or set(m['supplement_files_sha256'])!={'review.jsonl','blind/context.jsonl'}
            or set(m['prompt_sha256'])!={'claim-only','context'}):
        raise ValueError('Unexpected manifest')
    base_claims=rows(checked(base/'blind/en.jsonl',BASE_HASHES['blind/en.jsonl']))
    splits=rows(checked(base/'split.jsonl',BASE_HASHES['split.jsonl']))
    if len(base_claims)!=200 or set(base_claims)!=set(splits):
        raise ValueError('Unexpected base IDs')
    if any(set(r)!={'id','claim','as_of'} for r in base_claims.values()):
        raise ValueError('Unexpected base blind schema')
    if any(set(r)!={'id','split'} for r in splits.values()):
        raise ValueError('Unexpected split schema')
    dev={i for i,r in splits.items() if r['split']=='development'}
    if len(dev)!=120: raise ValueError('Unexpected development count')
    contexts=rows(checked(data/'blind/context.jsonl',m['supplement_files_sha256']['blind/context.jsonl']))
    if not set(contexts)<=dev or not contexts: raise ValueError('Context IDs outside development or absent')
    for i,r in contexts.items():
        if set(r)!=CONTEXT_FIELDS or r['preceding_turn_kind'] not in KINDS-{'floor_recognition'}:
            raise ValueError('Unexpected blind context fields')
        if type(r['preceding_turn_complete']) is not bool or r['answer_turn_complete'] is not False or r['directness_scoring_allowed'] is not False:
            raise ValueError('Incomplete excerpt cannot be a directness score')
        if r['preceding_turn_excerpt'] is None:
            if r['preceding_turn_complete']: raise ValueError('Missing complete predecessor')
        elif not nonempty(r['preceding_turn_excerpt']):
            raise ValueError('Empty preceding excerpt')
        if not all(nonempty(r[f]) for f in ('preceding_turn_summary','answer_excerpt','answer_turn_summary')):
            raise ValueError('Missing verified context')
        text=' '.join(r[f] or '' for f in ('preceding_turn_excerpt','answer_excerpt'))
        if len(text.split())>25:
            raise ValueError('Verbatim excerpt word cap exceeded')
        if any('http://' in (r[f] or '').lower() or 'https://' in (r[f] or '').lower()
               for f in ('preceding_turn_excerpt','preceding_turn_summary','answer_excerpt','answer_turn_summary')):
            raise ValueError('Unexpected source URL in blind context')
    for arm,path in (('claim-only',CLAIM_PROMPT),('context',CONTEXT_PROMPT)):
        checked(path,m['prompt_sha256'][arm])
    return m,base_claims,dev,contexts

def validate(data=DATA,base=LATEST_DATA):
    m,claims,dev,contexts=load_blind(data,base)
    reviews=rows(checked(data/'review.jsonl',m['supplement_files_sha256']['review.jsonl']))
    if set(reviews)!=dev: raise ValueError('Review coverage differs from development IDs')
    base_report=parse(checked(base/'report.json',BASE_REPORT_SHA))
    base_keys=rows(checked(base/'key/evidence.jsonl',BASE_KEY_SHA))
    if set(base_keys)!=set(claims):raise ValueError('Unexpected base evidence IDs')
    priority=set(base_report['revision']['protected_experiment_ids'])
    if len(priority)!=20 or not priority<=dev: raise ValueError('Unexpected historical cohort')
    links={}
    statuses=Counter()
    for i,r in reviews.items():
        if (set(r)!=REVIEW_FIELDS or r['status'] not in STATUSES or type(r['priority']) is not bool
                or r['priority']!=(i in priority) or r['media_verified'] is not False
                or r['start_ms'] is not None or r['end_ms'] is not None or not valid_url(r['review_url']) or r['review_url']!=base_keys[i]['review_url']
                or not nonempty(r['notes']) or (r['source_url'] is not None and not valid_url(r['source_url']))):
            raise ValueError('Invalid review provenance')
        status=r['status']
        if status=='not_reviewed':
            if r['checked_on'] is not None or r['priority'] or any(r[f] is not None for f in ('source_url','source_locator','source_role','preceding_turn_kind','rights_scope')):
                raise ValueError('Unreviewed case carries evidence')
        elif r['checked_on']!=REVIEW_DATE:
            raise ValueError('Unexpected review date')
        if status in PRIMARY:
            if (i not in contexts or r['source_role']!='original_publisher_transcript' or not valid_url(r['source_url'])
                    or not nonempty(r['source_locator']) or not nonempty(r['rights_scope'])
                    or r['preceding_turn_kind']!=contexts[i]['preceding_turn_kind']
                    or (status=='primary_question_verified')!=(r['preceding_turn_kind']=='question')):
                raise ValueError('Unbound verified context')
            ctx=contexts[i]
            url=r['source_url']
            links[url]=links.get(url,0)+sum(len((ctx[f] or '').split()) for f in ('preceding_turn_excerpt','answer_excerpt'))
            if links[url]>25: raise ValueError('Source excerpt cap exceeded')
        elif i in contexts:
            raise ValueError('Only primary-verified rows may reach preparation')
        if status in ('official_no_question_verified','archival_staged_question','secondary_excerpt_only'):
            if not valid_url(r['source_url']) or not nonempty(r['source_locator']) or not nonempty(r['source_role']) or r['preceding_turn_kind'] not in KINDS or not nonempty(r['rights_scope']):
                raise ValueError('Incomplete non-eligible source disposition')
        if status in ('missing_or_unverified','reported_no_question_established'):
            if r['preceding_turn_kind'] is not None:
                raise ValueError('Unverified row claims predecessor kind')
        statuses[status]+=1
    if set(contexts)!={i for i,r in reviews.items() if r['status'] in PRIMARY}:
        raise ValueError('Blind contexts and review rows differ')
    return {'development':len(dev),'priority':len(priority),'priority_reviewed':sum(reviews[i]['status']!='not_reviewed' for i in priority),
            'checked':len(dev)-statuses['not_reviewed'],'statuses':dict(sorted(statuses.items())),
            'primary_questions':statuses['primary_question_verified'],'primary_other_turns':statuses['primary_other_turn_verified'],
            'primary_contexts':len(contexts),'priority_primary_contexts':len(priority&contexts.keys()),
            'directness_ready':0,'media_ready':0}

def prepare(data=DATA,base=LATEST_DATA,arm='context',cohort='questions'):
    m,claims,dev,contexts=load_blind(data,base)
    if arm not in ('context','claim-only') or cohort not in ('questions','all-primary'):
        raise ValueError('Unexpected preparation mode')
    prompt=(CONTEXT_PROMPT if arm=='context' else CLAIM_PROMPT).read_text().strip()
    for i in sorted(contexts):
        if cohort=='questions' and contexts[i]['preceding_turn_kind']!='question':continue
        row=dict(claims[i])
        if arm=='context':row.update(contexts[i])
        yield {'id':i,'prompt':prompt+'\n'+canonical(row)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    for name in ('validate','prepare'):
        s=sub.add_parser(name);s.add_argument('--data',type=Path,default=DATA);s.add_argument('--base',type=Path,default=LATEST_DATA)
        if name=='prepare':
            s.add_argument('--arm',choices=('context','claim-only'),required=True)
            s.add_argument('--cohort',choices=('questions','all-primary'),default='questions')
    args=p.parse_args()
    if args.command=='validate':
        result=validate(args.data,args.base)
        expected=parse((args.data/'coverage.json').read_bytes())
        if result!=expected:raise ValueError('Coverage report differs')
        print(canonical(result))
    else:
        for record in prepare(args.data,args.base,args.arm,args.cohort):print(canonical(record))

if __name__=='__main__':main()
