"""Private metadata-only audit of author-provided POLLY tables/transcripts.

No downloads in this script. No raw third-party records in output; use only
authorized local research inputs. Exact and conservative candidate overlap
checks are not independent claim verification, semantic dedup or alignment.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit, parse_qs

FIELDS={"subject_name","video_url","clip_start","clip_end","label","verification_url","country","language"}


def normalize(s):
    return "".join(c for c in unicodedata.normalize("NFKD",s.casefold()) if not unicodedata.combining(c))


def speaker(s):
    return re.sub(r"[^a-z0-9]", "", normalize(s))


def tokens(s):
    return re.findall(r"\w+",normalize(s),flags=re.UNICODE)


def seconds(s):
    if not re.fullmatch(r"\d+:\d{2}(?::\d{2})?",s):
        return None
    numbers=list(map(int,s.split(":")))
    if any(n>=60 for n in numbers[1:]):
        return None
    return sum(n*60**i for i,n in enumerate(reversed(numbers)))


def location(url):
    if not url or not url.strip():
        return None
    u=urlsplit(url.strip())
    host=(u.hostname or "").removeprefix("www.")
    if u.scheme not in ("http","https") or not host or u.username or u.password:
        return None
    if host in ("youtube.com","m.youtube.com") and u.path=="/watch":
        return ("youtube",parse_qs(u.query).get("v",[""])[0])
    if host=="youtu.be":
        return ("youtube",u.path.strip("/"))
    # Keep path + query except tracking keys, avoid treating distinct clips as same.
    query=tuple(sorted((k,tuple(v)) for k,v in parse_qs(u.query).items() if not k.startswith("utm_")))
    return host,u.path.rstrip("/"),query


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def audit(table,transcripts,root):
    with Path(table).open(encoding="utf-8-sig",newline="") as stream:
        csv_rows=list(csv.DictReader(stream))
    if not csv_rows or any(set(r)!=FIELDS or any(v is None for v in r.values()) or r["label"] not in ("T","F") for r in csv_rows):
        raise ValueError("Unexpected POLLY metadata schema")
    e=jsonl(root/"datasets/v3.1/key/evidence.jsonl")
    blind=jsonl(root/"datasets/v3.1/blind/en.jsonl")
    audit_rows=jsonl(root/"datasets/v3/source-audit/audit.jsonl")
    e_by_id={r["id"]:r for r in e}
    source_ids=defaultdict(set)
    for r in e:
        for field in ("review_url","transcript_url"):
            if v:=location(r.get(field)):
                source_ids[v].add(r["id"])
    for r in audit_rows:
        for url in r.get("transcript_candidate_urls",[]):
            if v:=location(url):
                source_ids[v].add(r["id"])
    named=defaultdict(set)
    for r in e:
        named[speaker(r["speaker"])].add(r["id"])
    # Fingerprints calculated only in memory. Compare exact normalized speaker,
    # source pointers and >=8 token text overlap. No semantic matches asserted.
    claim_tokens={r["id"]:tokens(r["claim"]) for r in blind}
    by_key={(speaker(r["subject_name"]),r["label"]):r for r in csv_rows}
    if len(by_key)!=len(csv_rows):
        raise ValueError("Duplicate subject-label key needs manual review")
    trans=defaultdict(lambda:defaultdict(list))
    other=0
    with zipfile.ZipFile(transcripts) as z:
        if sum(i.file_size for i in z.infolist())>10_000_000 or z.testzip() is not None:
            raise ValueError("Invalid or oversized transcript ZIP")
        for i in z.infolist():
            if i.is_dir():
                continue
            p=PurePosixPath(i.filename)
            if p.parts[0]=="__MACOSX":
                other+=1; continue
            if len(p.parts)!=3 or p.parts[0]!="Transcripts" or p.suffix!=".txt" or p.parent.name not in ("automated_translation","mturk_translation"):
                raise ValueError("Unexpected archive member")
            m=re.fullmatch(r"(.+)_([FT])",p.stem)
            if not m:
                raise ValueError("Unrecognized transcript file naming")
            content=z.read(i).decode("utf-8-sig",errors="strict")
            trans[p.parent.name][(speaker(m.group(1)),m.group(2))].append(tokens(content))
    keyset=set(by_key)
    p_speakers={speaker(r["subject_name"]) for r in csv_rows}
    flags=defaultdict(set)
    for k,r in by_key.items():
        flags["speaker"].update((k,i) for i in named.get(k[0],()))
        for field in ("video_url","verification_url"):
            flags["source_pointer"].update((k,i) for i in source_ids.get(location(r[field]),()))
        for mode, files in trans.items():
            for t in files.get(k,[]):
                ts=set(t)
                joined=" "+" ".join(t)+" "
                for i, words in claim_tokens.items():
                    if len(words)<8 or not t:
                        continue
                    ws=set(words)
                    exact=" "+" ".join(words)+" " in joined
                    jaccard=len(ws & ts)/len(ws | ts)
                    if exact or jaccard>=0.7:
                        flags["text_candidate"].add((k,i))
    candidate_rows=set().union(*(v for v in flags.values())) if flags else set()
    good=[]; malformed=0; nonpositive=0
    for r in csv_rows:
        a,b=seconds(r["clip_start"]),seconds(r["clip_end"])
        if a is None or b is None: malformed+=1
        elif a>=b: nonpositive+=1
        else:good.append((r,a,b))
    speaker_labels=defaultdict(set); speaker_sources=defaultdict(set)
    for r in csv_rows:
        k=speaker(r["subject_name"]);speaker_labels[k].add(r["label"]);speaker_sources[k].add(location(r["video_url"]))
    return {"schema_version":1,"status":"METADATA_SCREEN_ONLY_NO_REAL_EVALUATION",
            "source_urls":{"dataset":"https://www.mbolonkin.info/research/polly/","readme":"https://www.mbolonkin.info/research/polly/dataset/README.txt","table":"https://www.mbolonkin.info/research/polly/dataset/dataset.csv","transcripts":"https://www.mbolonkin.info/research/polly/dataset/Transcripts.zip"},
            "input_sha256":{"polly_table":sha(table),"polly_transcripts":sha(transcripts),
                "v3.1_keys":sha(root/"datasets/v3.1/key/evidence.jsonl"),
                "v3.1_blind":sha(root/"datasets/v3.1/blind/en.jsonl"),
                "v3_audit":sha(root/"datasets/v3/source-audit/audit.jsonl")},
            "rows":len(csv_rows),"labels":dict(Counter(r["label"] for r in csv_rows)),
            "distinct_raw_speakers":len({r["subject_name"] for r in csv_rows}),
            "normalized_speakers":len(p_speakers),
            "countries":len({r["country"] for r in csv_rows}),
            "language":dict(Counter(r["language"] for r in csv_rows)),
            "paired_speakers":sum(v=={"T","F"} for v in speaker_labels.values()),
            "paired_same_canonical_source":sum(v=={"T","F"} and len(speaker_sources[k])==1 for k,v in speaker_labels.items()),
            "distinct_raw_sources":len({r["video_url"] for r in csv_rows}),
            "verification_url_counts":{label:sum(r["label"]==label and bool(r["verification_url"].strip()) for r in csv_rows) for label in ("T","F")},
            "valid_time_spans":len(good),"malformed_time_spans":malformed,"nonpositive_time_spans":nonpositive,
            "duration_range_seconds":[min(b-a for _,a,b in good),max(b-a for _,a,b in good)] if good else None,
            "transcripts":{mode:{"files":sum(len(xs) for xs in files.values()),
                "matched_metadata_keys":len(set(files)&keyset),"unmatched_metadata_keys":len(keyset-set(files)),
                "unmatched_file_keys":len(set(files)-keyset),
                "duplicate_keys":sum(len(xs)>1 for xs in files.values())} for mode,files in trans.items()},
            "ignored_macos_metadata":other,
            "overlap_candidate_pairs":{k:len(flags[k]) for k in ("speaker","source_pointer","text_candidate")},
            "overlap_candidates_by_v3_1_split":dict(Counter(e_by_id[i]["split"] for _,i in candidate_rows)),
            "quarantined_external_rows_from_overlap":len({k for k,_ in candidate_rows}),
            "actual_media_hashes_available":0,"independently_reviewed_complete_question_answer":0,
            "eligible_confirmatory_cases":0,
            "limits":["research-only terms; no raw materials in Git",
                "Name normalization, URL matching and text fingerprints miss aliases, translations, paraphrases and events; zero matches is not proof of disjointness.",
                "No recording bytes; no clip verification, event linkage, speaker verification or alignment.",
                "Filename association is not independent validation; fact-check links mainly false claims.",
                "All candidates quarantined from confirmatory evaluation pending rights and independent evidence."]}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--table",type=Path,required=True)
    p.add_argument("--transcripts",type=Path,required=True)
    p.add_argument("--repo-root",type=Path,required=True)
    args=p.parse_args()
    print(json.dumps(audit(args.table,args.transcripts,args.repo_root),indent=2,sort_keys=True,allow_nan=False))

if __name__=="__main__":
    main()
