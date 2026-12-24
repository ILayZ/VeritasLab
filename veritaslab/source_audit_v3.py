"""Bounded review metadata audit. No models, no article bodies saved, no retries."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from html import unescape
from html.parser import HTMLParser
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse, urlsplit, urlunsplit
from urllib.request import build_opener, HTTPRedirectHandler, Request
from urllib.robotparser import RobotFileParser

HOST = 'https://politifact.com'
AGENT = 'VeritasLab research corpus metadata audit/1.0'
MAX_BYTES=2 * 1024 * 1024
MIN_DELAY=10.1  # the observed robots.txt requests 10 seconds between crawls
MAX_CASES=200


class StopAudit(Exception):
    pass


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts=[]
        self.links=[]
    def handle_data(self,data):
        self.parts.append(data)
    def handle_starttag(self,tag,attrs):
        if tag=='a':
            value=dict(attrs).get('href')
            if value:
                self.links.append(value)


def clean_text(html):
    parser=Text(); parser.feed(html)
    return ' '.join(' '.join(parser.parts).split())


def normalized(text):
    # Compare quote formatting without altering the benchmark text itself.
    text = text.translate(str.maketrans({'“':'"','”':'"','’':"'",'‘':"'",'–':'-','—':'-','…':'...'}))
    # Older corpus pages use a spaced ASCII double-hyphen for typographic
    # em/en dashes. Only fold that separator; don't delete or fold signs or
    # hyphens embedded in words/numeric intervals.
    text = re.sub(r'(?<=\s)--(?=\s)', '-', text)
    return ' '.join(text.split()).casefold()


def source_links(page):
    section=re.search(r'<section\b[^>]*\bid=["\']sources["\'][^>]*>(.*?)</section>',page,re.I|re.S)
    if not section:
        return []
    doc=Text(); doc.feed(section[1]); result=[]
    for value in doc.links:
        value=unescape(value).strip(); url=urlsplit(value)
        if url.scheme not in ('http','https') or not url.hostname or url.username or url.password or re.search(r'(?i)(?:token|secret|password|signature|api[_-]?key|authorization)=',url.query):
            continue
        value=urlunsplit((url.scheme,url.netloc,url.path,url.query,''))
        if value not in result:
            result.append(value)
    return result[:30]


def field(page,tag,cls):
    # Scope is the first claim header, not related-story cards.
    m=re.search(r'<'+tag+r'\b[^>]*\bclass=["\'][^"\']*\b'+re.escape(cls)+r'\b[^"\']*["\'][^>]*>(.*?)</'+tag+r'>',page,re.I|re.S)
    return clean_text(m[1]) if m else None


def extract(page,expected,claim):
    # Current PolitiFact layout has an explicit, first main statement and meter.
    # Source bodies and copied claim text are not returned.
    header=re.search(r'<div\b[^>]*class=["\'][^"\']*\bpf-statement-lg\b[^"\']*["\'][^>]*>(.*?)(?:<section\b|<h1\b)',page,re.I|re.S)
    if not header:
        return {'status':'layout_unrecognized'}
    block=header[0]
    meter=re.search(r'\bpf-statement-lg\s+pf-statement-([a-z-]+)\b',block,re.I)
    verdict=meter[1].lower() if meter else None
    speaker=field(block,'a','pf-statement-person')
    context=field(block,'span','pf-statement-date')
    quote=field(block,'div','pf-statement-quote')
    links=source_links(page)
    candidates=[u for u in links if re.search(r'(?:transcript|youtube\.com/watch|youtu\.be/|c-span\.org/video)',u,re.I)]
    same_quote=quote is not None and normalized(quote)==normalized(claim)
    same_speaker=speaker is not None and normalized(speaker)==normalized(expected['speaker'])
    same_verdict=verdict==expected['verdict_original']
    match=bool(same_quote and same_speaker and same_verdict)
    return {'status':'verified_review_metadata' if match else 'review_metadata_mismatch',
            'observed_rating':verdict,'speaker_matches':same_speaker,'claim_matches':same_quote,
            'context':context,'cited_urls':links,'transcript_candidate_urls':candidates,
            'original_media_verified':False,'start_ms':None,'end_ms':None}


def read_case_files(data):
    blind=[json.loads(line) for line in (data/'blind/en.jsonl').read_text().splitlines()]
    keys=[json.loads(line) for line in (data/'key/evidence.jsonl').read_text().splitlines()]
    mapping={r['id']:r['claim'] for r in blind}
    if len(keys)!=MAX_CASES or len(mapping)!=MAX_CASES or {r['id'] for r in keys}!=mapping.keys() or len({r['review_url'] for r in keys})!=MAX_CASES:
        raise ValueError('Expected the frozen 200 distinct cases')
    for r in keys:
        u=urlparse(r['review_url'])
        if u.scheme!='https' or u.netloc!='www.politifact.com' or not u.path.startswith('/factchecks/') or u.query or u.fragment:
            raise ValueError('Unapproved source URL')
    return keys,mapping


def fetch(opener,url):
    request=Request(url,headers={'User-Agent':AGENT,'Accept-Encoding':'identity'})
    with opener.open(request,timeout=20) as resp:
        if resp.geturl()!=url:
            raise StopAudit('unexpected_redirect')
        raw=resp.read(MAX_BYTES+1)
        if len(raw)>MAX_BYTES:
            raise ValueError('response_too_large')
        return raw.decode('utf-8','replace')


def run(data, output, max_cases=MAX_CASES, sleep=time.sleep):
    keys,mapping=read_case_files(data)
    if not 1<=max_cases<=MAX_CASES:
        raise ValueError('max-cases must be between 1 and 200')
    opener=build_opener(NoRedirect())
    output.mkdir(parents=True,exist_ok=False)
    stop_reason=None
    delay=MIN_DELAY
    robot=RobotFileParser()
    try:
        robot.parse(fetch(opener,HOST+'/robots.txt').splitlines())
        delay=max(MIN_DELAY,float(robot.crawl_delay(AGENT) or robot.crawl_delay('*') or 0))
        if delay>60:
            raise StopAudit('crawl_delay_too_long_for_bounded_job')
    except (HTTPError,URLError,OSError,ValueError,StopAudit) as e:
        stop_reason='robots_unavailable_or_disallowed:'+type(e).__name__
    results=[]
    consecutive_failures=0
    with (output/'audit.jsonl').open('x',encoding='utf-8') as journal:
        for index,row in enumerate(keys):
            record={'id':row['id'],'review_url':row['review_url'],'checked_utc':None}
            url=HOST+urlparse(row['review_url']).path
            if stop_reason or index>=max_cases:
                record.update(status='not_attempted',reason=stop_reason or 'explicit_case_cap')
            elif not robot.can_fetch(AGENT,url):
                record.update(status='not_attempted',reason='robots_disallow')
            else:
                sleep(delay)
                record['checked_utc']=datetime.now(timezone.utc).isoformat()
                try:
                    page=fetch(opener,url)
                    record.update(extract(page,row,mapping[row['id']]))
                    consecutive_failures=0
                except HTTPError as e:
                    record.update(status='http_error',http_status=e.code)
                    consecutive_failures+=1
                    if e.code in (403,429,503):
                        stop_reason='source_denial_or_rate_limit'
                except (URLError,OSError,ValueError,StopAudit) as e:
                    record.update(status='transport_or_parse_error',reason=type(e).__name__)
                    consecutive_failures+=1
                    if isinstance(e,StopAudit):
                        stop_reason='unexpected_redirect'
            if consecutive_failures>=3 and stop_reason is None:
                stop_reason='three_consecutive_source_failures'
            journal.write(json.dumps(record,ensure_ascii=False,sort_keys=True)+'\n')
            journal.flush()
            results.append(record)
    summary={'cases':len(results),'statuses':dict(Counter(r['status'] for r in results)),
             'delay_seconds':delay,'stop_reason':stop_reason,
             'audit_sha256':hashlib.sha256((output/'audit.jsonl').read_bytes()).hexdigest(),
             'note':'Review metadata checks only; original media and independent factual adjudication not verified.'}
    (output/'summary.json').write_text(json.dumps(summary,indent=2,sort_keys=True)+'\n')
    print(json.dumps(summary,sort_keys=True))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-cases',type=int,required=True)
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    if not args.execute:
        keys,_=read_case_files(args.data)
        print(json.dumps({'planned':min(len(keys),args.max_cases),'network_calls':0,'explicit_execute_required':True}))
    else:
        run(args.data,args.output,args.max_cases)


if __name__=='__main__':
    main()
