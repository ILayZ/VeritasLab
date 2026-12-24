"""Frozen public claim-only corpus. No network or provider calls in this CLI."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'datasets/v3'  # historical frozen dataset used in archived experiments
LATEST_DATA = ROOT / 'datasets/v3.1'
ORIGINAL_REPORT_SHA = '39de14121b1e4e8450274fd6655e1e8a5b56f64e2bbe105afd5ad7d4b26a640c'
OBAMA_RELATED_ROWS = {6768, 11332, 14239}
AUDIT_MISMATCH_IDS = {'V3-5eba6ded215c997e', 'V3-66580ad45ec229c2',
                      'V3-8ca19efdbd8fddcb', 'V3-a843c424ecb70282'}
SOURCE_SHA = '0017ff31633ff2d5c03749f284ba68224b417c92446d7954a35badde6155ad44'
SPLITS = {'development': 30, 'validation': 10, 'test': 10}
CELLS = ('true_negative', 'true_affirmative', 'false_negative', 'false_affirmative')
MEDIA = {'news': 31, 'speech': 9, 'television': 5, 'radio': 4, 'testimony': 1}
NEG = re.compile(r"\b(?:no|not|never|neither|nor|nothing|none|cannot|nobody|nowhere)\b|\b\w+n['’]t\b", re.I)
LEGACY_NEG = re.compile(r'\b(no|never|not)\b', re.I)
SEED = 20261224


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def jsonl(rows) -> bytes:
    return ''.join(json.dumps(r, ensure_ascii=False, sort_keys=True, separators=(',', ':'))+'\n' for r in rows).encode()


def load_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text(encoding='utf-8').splitlines()]


def normalized(value):
    return ' '.join(unicodedata.normalize('NFKC', value).casefold().split())


def parse_date(value):
    return datetime.strptime(value, '%m/%d/%Y').date().isoformat()


def claim_id(url):
    return 'V3-' + digest(url.encode())[:16]


def tokens(value):
    return set(re.findall(r'\b\w+\b', normalized(value)))


def group_rows(rows):
    """Connected components: speaker, calendar date, related event, near duplicates."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    seen = {}
    for i, row in enumerate(rows):
        keys = ['speaker:' + normalized(row['speaker']), 'date:' + row['claim_date']]
        keys.extend('related:' + name for name in row['related_event_tags'])
        for k in keys:
            if k in seen:
                union(i, seen[k])
            else:
                seen[k] = i
    tok = [tokens(row['claim']) for row in rows]
    for i, a in enumerate(tok):
        for j in range(i):
            b = tok[j]
            if len(a & b) >= 5 and len(a & b) / len(a | b) >= .65:
                union(i, j)
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    result = []
    for group in groups.values():
        group.sort(key=lambda r:r['id'])
        group_id = 'G-' + digest('\n'.join(r['id'] for r in group).encode())[:16]
        for row in group:
            row['group_id'] = group_id
        result.append(group)
    return result


def assign_splits(groups):
    """Fixed class-stratified 60/20/20 target. Never split a component."""
    rng = random.Random(SEED)
    large = sorted((g for g in groups if len(g)>1), key=lambda g:(-len(g), rng.random()))
    single = sorted((g for g in groups if len(g)==1), key=lambda g:g[0]['id'])
    rng.shuffle(single)
    remaining = {s: Counter({c:n for c in CELLS}) for s,n in SPLITS.items()}
    for group in large+single:
        needed = Counter(row['cell'] for row in group)
        allowed = [s for s in SPLITS if all(remaining[s][k]>=v for k,v in needed.items())]
        if not allowed:
            raise ValueError('Group constraints cannot satisfy fixed split quotas')
        # Prefer splits still farthest from target in normalized terms; deterministic tie-breaker.
        split = max(allowed, key=lambda s:(sum(remaining[s][k] / SPLITS[s] for k in needed), rng.random()))
        remaining[split].subtract(needed)
        for row in group:
            row['split'] = split
    if any(v!=0 for c in remaining.values() for v in c.values()):
        raise ValueError('Incomplete split quotas')


def build(source, selection, related):
    raw=Path(source).read_bytes()
    if digest(raw)!=SOURCE_SHA:
        raise ValueError('Unexpected source SHA-256')
    source_rows=[json.loads(line) for line in raw.splitlines()]
    if len(source_rows)!=21152:
        raise ValueError('Unexpected source size')
    selected=json.loads(Path(selection).read_text())
    tags=json.loads(Path(related).read_text())
    if set(selected)!=set(CELLS) or any(len(selected[c])!=50 for c in CELLS):
        raise ValueError('Expected exactly 50 manually curated rows per cell')
    all_idx=sum(selected.values(),[])
    if len(set(all_idx))!=200:
        raise ValueError('Duplicate source index')
    if any(i not in all_idx for ix in tags.values() for i in ix):
        raise ValueError('Related-event index is not selected')
    rows=[]
    for cell in CELLS:
        verdict, polarity=cell.split('_')
        for idx in selected[cell]:
            r=source_rows[idx]
            text=r['statement'].strip()
            source_url=r['factcheck_analysis_link']
            url=urlparse(source_url)
            if url.scheme!='https' or url.hostname!='www.politifact.com' or not url.path.startswith('/factchecks/'):
                raise ValueError('Unexpected review source')
            if r['verdict']!=verdict or bool(NEG.search(text))!=(polarity=='negative'):
                raise ValueError(f'Unexpected label/polarity in source index {idx}')
            rows.append({'id':claim_id(source_url),'claim':text,'source_row':idx,
                         'speaker':r['statement_originator'].strip(), 'claim_date':parse_date(r['statement_date']),
                         'source_medium':r['statement_source'],'factchecker':r['factchecker'],
                         'review_date':parse_date(r['factcheck_date']), 'review_url':source_url,
                         'verdict_original':verdict,'true':int(verdict=='true'), 'polarity':polarity,'cell':cell,
                         'related_event_tags':sorted(k for k,indices in tags.items() if idx in indices),
                         'transcript_url':None,'start_ms':None,'end_ms':None,
                         'media_status':'unverified','label_provenance':'PolitiFact editorial verdict (Misra 2022 corpus)'})
    if len({r['id'] for r in rows})!=200 or len({normalized(r['claim']) for r in rows})!=200:
        raise ValueError('Duplicate URL or claim')
    groups=group_rows(rows)
    assign_splits(groups)
    rows.sort(key=lambda r:r['id'])
    blind=[{'id':r['id'],'claim':r['claim'],'as_of':r['claim_date']} for r in rows]
    # The answer key deliberately excludes claim text: join only after freezing predictions.
    key=[{k:v for k,v in r.items() if k!='claim'} for r in rows]
    split=[{'id':r['id'],'split':r['split']} for r in rows]
    validate(blind,key,split)
    return blind,key,split


def validate(blind,key,split):
    if any(len(x)!=200 or len({r['id'] for r in x})!=200 for x in (blind,key,split)):
        raise ValueError('Expected 200 unique IDs in each file')
    b, k, s=({r['id']:r for r in xs} for xs in (blind,key,split))
    if b.keys()!=k.keys() or b.keys()!=s.keys():
        raise ValueError('IDs differ')
    if len({normalized(x['claim']) for x in b.values()})!=200:
        raise ValueError('Duplicate claim text')
    counts=Counter()
    medium=defaultdict(Counter)
    grouping=defaultdict(set)
    sp_count=Counter()
    for oid,row in k.items():
        x=b[oid]
        if set(x)!={'id','claim','as_of'} or x['as_of']!=row['claim_date'] or s[oid]!={'id':oid,'split':row['split']}:
            raise ValueError('Blind schema/date or split mismatch')
        cell=row['verdict_original']+'_'+row['polarity']
        if oid!=claim_id(row['review_url']) or cell!=row['cell'] or row['true']!=int(row['verdict_original']=='true'):
            raise ValueError('Invalid claim ID or label mapping')
        if bool(NEG.search(x['claim']))!=(row['polarity']=='negative'):
            raise ValueError('Polarity differs from manual selection rule')
        if normalized(row['speaker']) in normalized(x['claim']):
            raise ValueError('Exact full speaker name visible in input')
        counts[(row['split'],cell)]+=1
        medium[cell][row['source_medium']]+=1
        speaker=normalized(row['speaker'])
        sp_count[speaker]+=1
        for label in ('speaker:'+speaker,'date:'+row['claim_date'],'component:'+row['group_id'],*('related:'+t for t in row['related_event_tags'])):
            grouping[label].add(row['split'])
    if counts!=Counter({(s,c):n for s,n in SPLITS.items() for c in CELLS}):
        raise ValueError('Incorrect split counts')
    if any(v!=Counter(MEDIA) for v in medium.values()) or set(medium)!=set(CELLS):
        raise ValueError('Unequal media distribution across four cells')
    if any(len(v)!=1 for v in grouping.values()) or max(sp_count.values())>2:
        raise ValueError('Group leakage or speaker overrepresentation')
    # Rebuild lexical connected components independently to detect tampered group assignments.
    rebuilt=[dict(k[oid],claim=b[oid]['claim']) for oid in sorted(k)]
    for group in group_rows(rebuilt):
        if len({r['split'] for r in group})!=1:
            raise ValueError('Recomputed component crosses splits')
    return {'cases':len(k),'speakers':len(sp_count),'groups':len({r['group_id'] for r in k.values()}),
            'splits':dict(Counter(r['split'] for r in k.values())), 'cells':dict(Counter(r['cell'] for r in k.values())),
            'source_medium_per_cell':MEDIA, 'media_ready':sum(r['media_status']=='verified' for r in k.values())}


def baseline(blind,key):
    by_id={r['id']:r for r in blind}
    result={}
    for split in (*SPLITS,'all'):
        rows=[r for r in key if split=='all' or r['split']==split]
        models={
            'constant': [0.5 for r in rows],
            'explicit_negation': [int(not NEG.search(by_id[r['id']]['claim'])) for r in rows],
            'legacy_negation': [int(not LEGACY_NEG.search(by_id[r['id']]['claim'])) for r in rows]}
        result[split]={name:{'n':len(rows),'brier':sum((p-r['true'])**2 for p,r in zip(ps,rows))/len(rows),
                            'coverage':sum(p!=0.5 for p in ps)/len(rows),
                            'correct':sum(p!=0.5 and (p>0.5)==r['true'] for p,r in zip(ps,rows))} for name,ps in models.items()}
    return result


def output_data(out, blind, key, split):
    files={'blind/en.jsonl':jsonl(blind),'key/evidence.jsonl':jsonl(key),'split.jsonl':jsonl(split)}
    stats=validate(blind,key,split)
    stats['baselines']=baseline(blind,key)
    stats['source_sha256']=SOURCE_SHA
    stats['files_sha256']={name:digest(data) for name,data in files.items()}
    files['report.json']=(json.dumps(stats,indent=2,sort_keys=True)+'\n').encode()
    for name,data in files.items():
        p=out/name; p.parent.mkdir(parents=True,exist_ok=True)
        if p.exists() and p.read_bytes()!=data:
            raise ValueError(f'Refusing to overwrite differing frozen output {name}')
        p.write_bytes(data)
    return stats


def revision_files(original=DATA):
    """Deterministically repair known event leakage, preserving archived v3 bytes.

    The first 20 development IDs were already used in an LLM pilot. Never move
    them or any member of their connected components into either holdout.
    This is a new partition, not a retroactive correction of archived runs.
    """
    raw_report = (original/'report.json').read_bytes()
    if digest(raw_report) != ORIGINAL_REPORT_SHA:
        raise ValueError('Unexpected original v3 report')
    report = json.loads(raw_report)
    paths = ('blind/en.jsonl','key/evidence.jsonl','split.jsonl')
    if set(report['files_sha256']) != set(paths):
        raise ValueError('Unexpected original v3 file inventory')
    if any(digest((original/name).read_bytes()) != sha
           for name,sha in report['files_sha256'].items()):
        raise ValueError('Unexpected original v3 file hash')
    blind,key,split = [load_jsonl(original/p) for p in paths]
    validate(blind,key,split)
    before = {r['id']:r['split'] for r in key}
    exposed = set(sorted(oid for oid,s in before.items() if s=='development')[:20])
    # Conservative protection of all original components containing exposed IDs.
    exposed_groups = {r['group_id'] for r in key if r['id'] in exposed}
    protected = {r['id'] for r in key if r['group_id'] in exposed_groups}
    by_id = {r['id']:r for r in blind}
    if {r['source_row'] for r in key if r['source_row'] in OBAMA_RELATED_ROWS} != OBAMA_RELATED_ROWS:
        raise ValueError('Expected known Obama employment claim family')
    rows = [dict(r,claim=by_id[r['id']]['claim']) for r in key]
    for row in rows:
        if row['source_row'] in OBAMA_RELATED_ROWS:
            row['related_event_tags'] = sorted(set(row['related_event_tags'])|{'obama-business-employment'})
    groups = group_rows(rows)
    family = next(g for g in groups if any(r['source_row'] in OBAMA_RELATED_ROWS for r in g))
    if {r['source_row'] for r in family} != OBAMA_RELATED_ROWS:
        raise ValueError('Unexpected expanded claim family, review required')
    move_in = sorted(r['id'] for r in family if r['split']=='test')
    if len(move_in)!=2 or any(r['cell']!='false_negative' for r in family):
        raise ValueError('Unexpected claim-family cells or initial split')
    for row in family:
        row['split']='development'
    # Lexical ID ordering is fixed and independent of predictions / outcomes.
    # Preserve the exact quotas by swapping two untouched singleton dev cases.
    # These are not new unknown claims: the corpus is public and the new
    # holdout is only a partition, never an externally blinded test.
    candidates = sorted((g[0] for g in groups if len(g)==1 and
        g[0]['split']=='development' and g[0]['cell']=='false_negative' and
        g[0]['id'] not in protected|AUDIT_MISMATCH_IDS),key=lambda r:r['id'])
    if len(candidates)<len(move_in):
        raise ValueError('Insufficient eligible development swap candidates')
    selected=candidates[:len(move_in)]
    for row in selected:row['split']='test'
    rows.sort(key=lambda r:r['id'])
    revised_key=[{k:v for k,v in r.items() if k!='claim'} for r in rows]
    revised_split=[{'id':r['id'],'split':r['split']} for r in rows]
    stats=validate(blind,revised_key,revised_split)
    if any(r['split']!='development' for r in revised_split if r['id'] in protected):
        raise ValueError('Exposed development component moved to holdout')
    changed=[{'id':r['id'],'from':before[r['id']],'to':r['split']}
             for r in revised_split if r['split']!=before[r['id']]]
    files={'blind/en.jsonl':jsonl(blind),'key/evidence.jsonl':jsonl(revised_key),
           'split.jsonl':jsonl(revised_split)}
    # Preserve exact historical blind inputs and labels, dates, source IDs.
    if files['blind/en.jsonl']!=(original/'blind/en.jsonl').read_bytes():
        raise ValueError('Frozen blind input changed')
    stats.update(baselines=baseline(blind,revised_key),source_sha256=SOURCE_SHA,
                 files_sha256={k:digest(v) for k,v in files.items()},
                 revision={'version':'3.1','original_report_sha256':ORIGINAL_REPORT_SHA,
                           'original_files_sha256':report['files_sha256'],
                           'reason':'Known Obama business/employment claim-family leakage',
                           'protected_experiment_ids':sorted(exposed),
                           'protected_experiment_components_ids':sorted(protected),
                           'split_changes':changed})
    files['report.json']=(json.dumps(stats,indent=2,sort_keys=True)+'\n').encode()
    return files


def revise(original, output):
    files=revision_files(original)
    # Check all existing files before writing any replacement.
    for name,data in files.items():
        path=output/name
        if path.exists() and path.read_bytes()!=data:
            raise ValueError(f'Refusing to overwrite differing frozen output {name}')
    for name,data in files.items():
        path=output/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data)
    return json.loads(files['report.json'])


def validate_revision(data=LATEST_DATA, original=DATA):
    files=revision_files(original)
    for name,raw in files.items():
        if (data/name).read_bytes()!=raw:
            raise ValueError(f'Revised v3.1 frozen bytes differ: {name}')
    return json.loads(files['report.json'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    b=sub.add_parser('build'); b.add_argument('source',type=Path); b.add_argument('--selection',type=Path,default=DATA/'selection.json'); b.add_argument('--related',type=Path,default=DATA/'related-events.json'); b.add_argument('--output',type=Path,required=True)
    r=sub.add_parser('revise'); r.add_argument('--original',type=Path,default=DATA); r.add_argument('--output',type=Path,required=True)
    v=sub.add_parser('validate'); v.add_argument('--data',type=Path,default=DATA)
    vr=sub.add_parser('validate-revision'); vr.add_argument('--data',type=Path,default=LATEST_DATA); vr.add_argument('--original',type=Path,default=DATA)
    prep=sub.add_parser('prepare'); prep.add_argument('--data',type=Path,default=LATEST_DATA); prep.add_argument('--split',choices=SPLITS,required=True)
    args=p.parse_args()
    if args.command=='build':
        print(json.dumps(output_data(args.output,*build(args.source,args.selection,args.related)),sort_keys=True))
    elif args.command=='revise':
        print(json.dumps(revise(args.original,args.output),sort_keys=True))
    elif args.command=='validate-revision':
        print(json.dumps(validate_revision(args.data,args.original),sort_keys=True))
    elif args.command=='validate':
        x,y,z=[load_jsonl(args.data/p) for p in ('blind/en.jsonl','key/evidence.jsonl','split.jsonl')]
        report=validate(x,y,z); print(json.dumps(report,sort_keys=True))
        frozen=json.loads((args.data/'report.json').read_text())
        if any(digest((args.data/name).read_bytes())!=expected for name,expected in frozen['files_sha256'].items()):
            raise ValueError('Frozen bytes differ from report')
    else:
        if args.data.resolve()==DATA.resolve() and args.split!='development':
            raise ValueError('v3 holdouts are retired due to a known event-family overlap; use v3.1')
        # This path deliberately has no key access, and does not include speaker/label/URL/group metadata.
        prompt=(ROOT/'prompts/claim-only-v1.txt').read_text().strip()
        assignments=load_jsonl(args.data/'split.jsonl')
        rows=load_jsonl(args.data/'blind/en.jsonl')
        if (len(assignments)!=200 or len({r['id'] for r in assignments})!=200 or
                any(set(r)!={'id','split'} or r['split'] not in SPLITS for r in assignments) or
                len(rows)!=200 or len({r['id'] for r in rows})!=200 or
                any(set(r)!={'id','claim','as_of'} or any(type(v) is not str or not v.strip() for v in r.values()) for r in rows) or
                {r['id'] for r in rows}!={r['id'] for r in assignments}):
            raise ValueError('Unexpected blind or split schema/IDs')
        selected={r['id'] for r in assignments if r['split']==args.split}
        if len(selected)!=4*SPLITS[args.split]:
            raise ValueError('Unexpected split size')
        for row in rows:
            if row['id'] in selected:
                print(json.dumps({'id':row['id'],'prompt':prompt+'\n'+json.dumps(row,ensure_ascii=False)}, ensure_ascii=False))


if __name__=='__main__':
    main()
