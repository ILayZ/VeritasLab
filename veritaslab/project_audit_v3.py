"""Reproduce the 2026-12-24 public audit projection from its pinned ZIP.

Offline only; never prints or writes the unfiltered cited URLs/ZIP members.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit, parse_qs
from zipfile import ZipFile

from .dataset_v3 import DATA, load_jsonl

ARCHIVE_SHA256='b541a27b0df1bcf4713b0e80e386f05aebd78645fc4505385e48742132fc0b7b'
RAW_AUDIT_SHA256='90f444dfe4c47ca51f94b8246a8b40a36130f9c98cc64ae57f9db2abc11dbd64'
SUSPECT={'key','authkey','ijkey','sig','sig2','sid','sessionid','p_sid','thid',
         'attid','usg','adxnnlx','_hsenc','fbclid','sessionindex','dockey'}

def digest(data):
    return hashlib.sha256(data).hexdigest()

def safe(url):
    return not (set(k.casefold() for k in parse_qs(urlsplit(url).query)) & SUSPECT)

def project(archive, data=DATA):
    if digest(archive.read_bytes())!=ARCHIVE_SHA256:
        raise ValueError('Unexpected original audit archive')
    with ZipFile(archive) as z:
        if sorted(z.namelist())!=['audit.jsonl','summary.json']:
            raise ValueError('Unexpected archive members')
        raw=z.read('audit.jsonl')
        summary=json.loads(z.read('summary.json'))
    if digest(raw)!=RAW_AUDIT_SHA256 or summary['audit_sha256']!=RAW_AUDIT_SHA256:
        raise ValueError('Unexpected original journal hash')
    rows=[json.loads(line) for line in raw.splitlines()]
    keys={r['id']:r for r in load_jsonl(data/'key/evidence.jsonl')}
    if len(rows)!=200 or len({r['id'] for r in rows})!=200 or {r['id'] for r in rows}!=keys.keys():
        raise ValueError('Unexpected original audit IDs')
    if Counter(r['status'] for r in rows)!=summary['statuses'] or summary['cases']!=200:
        raise ValueError('Unexpected status counts')
    omitted=affected=ratings=0
    by_split=defaultdict(Counter)
    last=None
    for r in rows:
        k=keys[r['id']]
        if r['review_url']!=k['review_url'] or r['original_media_verified'] is not False:
            raise ValueError('Unexpected source review or media claim')
        current=datetime.fromisoformat(r['checked_utc'])
        if last is not None and (current-last).total_seconds()<10.1:
            raise ValueError('Unexpected crawl interval')
        last=current
        if not set(r['transcript_candidate_urls'])<=set(r['cited_urls']):
            raise ValueError('Candidate URL not present in cited URLs')
        before=len(r['cited_urls'])
        r['cited_urls']=[u for u in r['cited_urls'] if safe(u)]
        r['transcript_candidate_urls']=[u for u in r['transcript_candidate_urls'] if safe(u)]
        n=before-len(r['cited_urls'])
        omitted+=n
        affected+=bool(n)
        ratings+=r['observed_rating']==k['verdict_original']
        by_split[k['split']][r['status']]+=1
    filtered=''.join(json.dumps(r,ensure_ascii=False,sort_keys=True)+'\n' for r in rows).encode()
    summary.update(
        original_audit_sha256=summary['audit_sha256'],
        audit_sha256=digest(filtered),
        original_artifact_zip_sha256=ARCHIVE_SHA256,
        run_id=51477614212, artifact_id=17725119109,
        run_head='5ed47eb92bf2fed276b7e493d00f78fce7ae10a3',
        projection='Public metadata projection; URLs with opaque access, session or tracking query keys omitted, no verdict/status changes.',
        link_omissions=omitted, rows_with_link_omissions=affected,
        rating_matches=ratings,
        cases_with_transcript_candidate_urls=sum(bool(r['transcript_candidate_urls']) for r in rows),
        transcript_candidate_urls=sum(len(r['transcript_candidate_urls']) for r in rows),
        status_by_split={k:dict(v) for k,v in by_split.items()},
    )
    return {'audit.jsonl': filtered,
            'summary.json': (json.dumps(summary,indent=2,sort_keys=True)+'\n').encode()}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    files=project(args.archive)
    if args.output.exists():
        raise ValueError('Refusing to overwrite audit projection')
    args.output.mkdir(parents=True,exist_ok=False)
    for name,data in files.items():
        (args.output/name).write_bytes(data)

if __name__=='__main__':
    main()
