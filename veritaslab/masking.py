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
LEGACY_YEARS=re.compile(r'\b(?:19|20)\d{2}\b')
YEARS=re.compile(r"\b(?:19|20)\d{2}s?\b|(?<!\w)['’]\d{2}s?\b")
PLACEHOLDER=re.compile(r'\[(?:PERSON|PLACE|ORG|COUNTRY|EVENT|DATE|PRODUCT|LAW|MEDIA)_\d+\]')
# Candidate finders, not NER classifiers. Include generic sentence-initial words
# rather than silently ignoring a sentence-initial surname or location.
LEGACY_CAPITALIZED=re.compile(r"\b(?:[A-Z]{2,}|[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b")
WORD_CANDIDATES=re.compile(r"\b[^\W\d_][\w-]*\b")
NUMBER=re.compile(r'\b\d[\d,.]*(?:\s*%)?')
NUMBER_WORDS=re.compile(
    r'\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|'
    r'thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|'
    r'thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|million|'
    r'billion|trillion|quadrillion|first|second|third|fourth|fifth|sixth|seventh|'
    r'eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|fifteenth|'
    r'sixteenth|seventeenth|eighteenth|nineteenth|twentieth|thirtieth|fortieth|'
    r'fiftieth|sixtieth|seventieth|eightieth|ninetieth|hundredth|thousandth|'
    r'millionth|billionth|trillionth|half|quarter|dozen|twice)(?:s)?\b',re.I)
MASKED_DATE=re.compile(r'\[DATE_\d+\]')
# Schema 1 is only for replaying the exact archived development sample.
LEGACY_INPUT_SHA256='25d8a4d75394ee404e0ce026ce1879fd04bd821d8ab70447308e419c552d3cd5'
LEGACY_PLAN_SHA256='08bbb91050125c7935fa906795c8140b1cd77446d0ca01c0f40828456e27b55d'
LEGACY_MASKED_SHA256='d207ec39cda5d46563ea56bf2a9e25c3e036c05372f39e9ffb8f3719a9a5d358'
LEGACY_AUDIT_SHA256='aa9e254cbbafc22e72caa423d06ebe203b519b1cacd84a6f70a3672be6b361b5'


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def signature(text,pattern):
    return [m.group().casefold() for m in pattern.finditer(text)]


def compile_mapping(entities, *, _legacy=False):
    if not isinstance(entities,list):raise ValueError('entities must be a list')
    mapping={}; counters=Counter(); casefold_owner={}
    for entity in entities:
        if not isinstance(entity,dict) or set(entity)!={'kind','aliases'} or entity['kind'] not in KINDS or not isinstance(entity['aliases'],list) or not entity['aliases']:
            raise ValueError('Invalid explicit entity mapping')
        kind=entity['kind'];counters[kind]+=1; placeholder=f'[{kind}_{counters[kind]}]'
        for alias in entity['aliases']:
            if not isinstance(alias,str) or not alias.strip() or alias!=alias.strip() or len(alias)>120 or PLACEHOLDER.search(alias) or NEGATION.search(alias):
                raise ValueError('Invalid alias or alias contains negation')
            if not _legacy and kind!='DATE' and (NUMBER.search(alias) or NUMBER_WORDS.search(alias)):
                raise ValueError('Numeric quantities may not be masked as non-date entities')
            if kind=='DATE' and not ((LEGACY_YEARS if _legacy else YEARS).search(alias) or re.search(r'\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?\s+\d{1,2}\b',alias,re.I)):
                raise ValueError('Date alias must explicitly identify a calendar date or year')
            folded=alias.casefold(); key=folded if _legacy else alias
            if key in mapping or (folded in casefold_owner and casefold_owner[folded]!=placeholder):
                raise ValueError('Duplicate/ambiguous alias across entities')
            casefold_owner[folded]=placeholder
            mapping[key]=(alias,placeholder,kind)
    # Longest forms first, Unicode word boundaries. One simultaneous substitution.
    forms=sorted((v[0] for v in mapping.values()),key=lambda x:(-len(x),x.casefold()))
    pattern=re.compile(r'(?<!\w)(?:'+'|'.join(re.escape(a) for a in forms)+r')(?!\w)',re.I if _legacy else 0) if forms else None
    return mapping,pattern


def mask_text(text, mapping, pattern, *, _legacy=False):
    if PLACEHOLDER.search(text):raise ValueError('Input already has reserved placeholder')
    spans=[];chunks=[];last=0;offset=0
    for m in pattern.finditer(text) if pattern else ():
        original=m.group(); entry=mapping.get(original.casefold() if _legacy else original)
        if entry is None:raise ValueError('Ambiguous Unicode case matching')
        alias,token,kind=entry
        if not _legacy and original!=alias:raise ValueError('Unreviewed case variant')
        if kind!='DATE' and (NUMBER.search(original) or (not _legacy and NUMBER_WORDS.search(original))):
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
    residual_text=PLACEHOLDER.sub('' if _legacy else ' ',masked)
    year_pattern=LEGACY_YEARS if _legacy else YEARS
    capitalized=(LEGACY_CAPITALIZED.findall(residual_text) if _legacy else
                 [w for w in WORD_CANDIDATES.findall(residual_text) if w[0].isupper() or w[0].istitle()])
    return masked,spans,{'year_candidates':year_pattern.findall(residual_text),'capitalized_candidates':capitalized}


def mask_case(row,entities, *, _legacy=False):
    fields=set(row)
    if fields not in (EXCHANGE,CLAIM) or any(type(v) is not str or not v.strip() for v in row.values()):raise ValueError('Unexpected input schema')
    mapping,pattern=compile_mapping(entities,_legacy=_legacy)
    id='M-'+digest('veritaslab-masking-v1:'+row['id'])[:16]
    masked={'id':id}; audit={'id':id,'source_id':row['id'],'fields':{},'truth_scoring_allowed':False,'review_required':True}
    matched=set()
    for name,value in row.items():
        if name=='id':continue
        out,spans,residual=mask_text(value,mapping,pattern,_legacy=_legacy)
        if name=='as_of' and not _legacy and not MASKED_DATE.fullmatch(out):
            raise ValueError('as_of must be completely masked as a single DATE placeholder')
        masked[name]=out; audit['fields'][name]={'spans':spans,'residual_candidates':residual,'source_sha256':digest(value),'masked_sha256':digest(out),'negation_preserved':True,'exact_roundtrip':True}
        matched.update(s['replacement'] for s in spans)
    audit['unmatched_entity_placeholders']=sorted({v[1] for v in mapping.values()}-matched)
    return masked,audit


def load_rows(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    if not rows or len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate/empty input IDs')
    return {r['id']:r for r in rows}


def pending_residuals(audit):
    # Acknowledgment is exact and case-specific, with list order/multiplicity.
    # An empty dict is valid only when there are no candidates in any field.
    return {
        field: {kind: values for kind,values in data['residual_candidates'].items() if values}
        for field,data in audit['fields'].items()
        if any(data['residual_candidates'].values())
    }


def run(input_path, plan_path, output, *, legacy_replay=False):
    if legacy_replay:
        if (hashlib.sha256(input_path.read_bytes()).hexdigest()!=LEGACY_INPUT_SHA256
                or hashlib.sha256(plan_path.read_bytes()).hexdigest()!=LEGACY_PLAN_SHA256):
            raise ValueError('Legacy replay is restricted to the exact frozen v1 input and plan')
    rows=load_rows(input_path); plan=json.loads(plan_path.read_text())
    if (not isinstance(plan,dict) or set(plan)!={'schema_version','cases'}
            or plan['schema_version']!=(1 if legacy_replay else 2)
            or not isinstance(plan['cases'],dict) or not plan['cases']):
        raise ValueError('Unexpected masking plan; use schema_version 2 for new work')
    cases=[]; audit=[]
    for id,entry in sorted(plan['cases'].items()):
        if id not in rows:raise ValueError('Mask plan contains unknown input ID')
        if legacy_replay:
            entities=entry
        else:
            if not isinstance(entry,dict) or set(entry)!={'entities','residual_acknowledgements'}:
                raise ValueError(f'Explicit residual acknowledgements required for {id}')
            entities=entry['entities']
        m,a=mask_case(rows[id],entities,_legacy=legacy_replay)
        if a['unmatched_entity_placeholders']:raise ValueError(f'Unused entity in {id}')
        if not legacy_replay:
            residuals=pending_residuals(a)
            if entry['residual_acknowledgements']!=residuals:
                raise ValueError(f'Unacknowledged or stale residual candidates in {id}: {residuals!r}')
            a['residual_acknowledgements']=residuals
        cases.append(m);audit.append(a)
    # Store reversible mapping separately from blinded output. No labels ever read.
    files={'blind/masked.jsonl':cases,'key/masking-audit.jsonl':audit}
    encoded={name:''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in records).encode() for name,records in files.items()}
    if legacy_replay:
        if (hashlib.sha256(encoded['blind/masked.jsonl']).hexdigest()!=LEGACY_MASKED_SHA256
                or hashlib.sha256(encoded['key/masking-audit.jsonl']).hexdigest()!=LEGACY_AUDIT_SHA256):
            raise ValueError('Legacy replay output does not match frozen hashes')
    for name,data in encoded.items():
        p=output/name
        if p.exists() and p.read_bytes()!=data:raise ValueError(f'Refusing to overwrite {name}')
    for name,data in encoded.items():
        p=output/name;p.parent.mkdir(parents=True,exist_ok=True)
        if not p.exists():p.write_bytes(data)
    print(json.dumps({'cases':len(cases),'truth_scoring_allowed':False,'review_required':True,'masked_sha256':hashlib.sha256((output/'blind/masked.jsonl').read_bytes()).hexdigest(),'audit_sha256':hashlib.sha256((output/'key/masking-audit.jsonl').read_bytes()).hexdigest()},sort_keys=True))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input',type=Path);p.add_argument('plan',type=Path);p.add_argument('output',type=Path);p.add_argument('--legacy-replay',action='store_true',help='Replay the exact historical v1 sample only');a=p.parse_args();run(a.input,a.plan,a.output,legacy_replay=a.legacy_replay)


if __name__=='__main__':main()
