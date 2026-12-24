"""Deterministic, reviewed masking for recognition/directness experiments only.

This never reuses truth labels for decontextualized claims. A human supplies
per-case surface forms; the tool validates and applies exactly those spans.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

KINDS={'PERSON','PLACE','ORG','COUNTRY','EVENT','DATE','PRODUCT','LAW','MEDIA'}
EXCHANGE={'id','question','answer'}
CLAIM={'id','claim','as_of'}
NEGATION=re.compile(r"\b(?:no|not|never|neither|nor|nothing|none|cannot|nobody|nowhere)\b|\b\w+n['’]t\b",re.I)
YEARS=re.compile(r'\b(?:19|20)\d{2}\b')
PLACEHOLDER=re.compile(r'\[(?:PERSON|PLACE|ORG|COUNTRY|EVENT|DATE|PRODUCT|LAW|MEDIA)_\d+\]')
# A candidate finder, not an NER classifier; generic sentence-initial words remain possible.
CAPITALIZED=re.compile(r"\b(?:[A-Z]{2,}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
NUMBER=re.compile(r'\b\d[\d,.]*(?:\s*%)?')


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def signature(text,pattern):
    return [m.group().casefold() for m in pattern.finditer(text)]


def compile_mapping(entities):
    if not isinstance(entities,list):raise ValueError('entities must be a list')
    mapping={}; counters=Counter()
    for entity in entities:
        if set(entity)!={'kind','aliases'} or entity['kind'] not in KINDS or not isinstance(entity['aliases'],list) or not entity['aliases']:
            raise ValueError('Invalid explicit entity mapping')
        kind=entity['kind'];counters[kind]+=1; placeholder=f'[{kind}_{counters[kind]}]'
        for alias in entity['aliases']:
            if not isinstance(alias,str) or not alias.strip() or alias!=alias.strip() or len(alias)>120 or PLACEHOLDER.search(alias) or NEGATION.search(alias):
                raise ValueError('Invalid alias or alias contains negation')
            if kind=='DATE' and not (YEARS.search(alias) or re.search(r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2}\b',alias,re.I)):
                raise ValueError('Date alias must explicitly identify a calendar date or year')
            key=alias.casefold()
            if key in mapping:raise ValueError('Duplicate/ambiguous alias across entities')
            mapping[key]=(alias,placeholder,kind)
    # Longest forms first, Unicode word boundaries. One simultaneous substitution.
    forms=sorted((v[0] for v in mapping.values()),key=lambda x:(-len(x),x.casefold()))
    pattern=re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(a) for a in forms)+r')(?!\w)',re.I) if forms else None
    return mapping,pattern


def mask_text(text, mapping, pattern):
    if PLACEHOLDER.search(text):raise ValueError('Input already has reserved placeholder')
    spans=[];chunks=[];last=0;offset=0
    for m in pattern.finditer(text) if pattern else ():
        original=m.group(); entry=mapping.get(original.casefold())
        if entry is None:raise ValueError('Ambiguous Unicode case matching')
        _,token,kind=entry
        if kind!='DATE' and NUMBER.search(original):
            raise ValueError('Numeric quantities may not be masked as non-date entities')
        prefix=text[last:m.start()];chunks.extend([prefix,token]);offset+=len(prefix)
        spans.append({'source_start':m.start(),'source_end':m.end(),'masked_start':offset,'masked_end':offset+len(token),'matched':original,'replacement':token,'kind':kind})
        offset+=len(token);last=m.end()
    chunks.append(text[last:]);masked=''.join(chunks)
    if pattern and pattern.search(masked):raise ValueError('Known alias remains after mask')
    if signature(text,NEGATION)!=signature(masked,NEGATION):raise ValueError('Negation was changed')
    # Remove approved spans from the original and placeholders from the result:
    # every unmasked character (including numeric quantities) must round-trip exactly.
    restored=masked
    for s in reversed(spans):
        if restored[s['masked_start']:s['masked_end']]!=s['replacement']:raise ValueError('Offset mismatch')
        restored=restored[:s['masked_start']]+s['matched']+restored[s['masked_end']:]
    if restored!=text:raise ValueError('Round-trip failed')
    residual_text=PLACEHOLDER.sub('',masked)
    return masked,spans,{'year_candidates':YEARS.findall(residual_text),'capitalized_candidates':CAPITALIZED.findall(residual_text)}


def mask_case(row,entities):
    fields=set(row)
    if fields not in (EXCHANGE,CLAIM) or any(type(v) is not str or not v.strip() for v in row.values()):raise ValueError('Unexpected input schema')
    mapping,pattern=compile_mapping(entities)
    id='M-'+digest('veritaslab-masking-v1:'+row['id'])[:16]
    masked={'id':id}; audit={'id':id,'source_id':row['id'],'fields':{},'truth_scoring_allowed':False,'review_required':True}
    matched=set()
    for name,value in row.items():
        if name=='id':continue
        out,spans,residual=mask_text(value,mapping,pattern)
        masked[name]=out; audit['fields'][name]={'spans':spans,'residual_candidates':residual,'source_sha256':digest(value),'masked_sha256':digest(out),'negation_preserved':True,'exact_roundtrip':True}
        matched.update(s['replacement'] for s in spans)
    audit['unmatched_entity_placeholders']=sorted({v[1] for v in mapping.values()}-matched)
    return masked,audit


def load_rows(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    if not rows or len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate/empty input IDs')
    return {r['id']:r for r in rows}


def run(input_path, plan_path, output):
    rows=load_rows(input_path); plan=json.loads(plan_path.read_text())
    if set(plan)!={'schema_version','cases'} or plan['schema_version']!=1 or not isinstance(plan['cases'],dict) or not plan['cases']:
        raise ValueError('Unexpected masking plan')
    cases=[]; audit=[]
    for id,entities in sorted(plan['cases'].items()):
        if id not in rows:raise ValueError('Mask plan contains unknown input ID')
        m,a=mask_case(rows[id],entities)
        if a['unmatched_entity_placeholders']:raise ValueError(f'Unused entity in {id}')
        cases.append(m);audit.append(a)
    # Store reversible mapping separately from blinded output. No labels ever read.
    files={'blind/masked.jsonl':cases,'key/masking-audit.jsonl':audit}
    encoded={name:''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in records).encode() for name,records in files.items()}
    for name,data in encoded.items():
        p=output/name
        if p.exists() and p.read_bytes()!=data:raise ValueError(f'Refusing to overwrite {name}')
    for name,data in encoded.items():
        p=output/name;p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():p.write_bytes(data)
    print(json.dumps({'cases':len(cases),'truth_scoring_allowed':False,'review_required':True,'masked_sha256':hashlib.sha256((output/'blind/masked.jsonl').read_bytes()).hexdigest(),'audit_sha256':hashlib.sha256((output/'key/masking-audit.jsonl').read_bytes()).hexdigest()},sort_keys=True))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('plan',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.input,a.plan,a.output)


if __name__=='__main__':main()
