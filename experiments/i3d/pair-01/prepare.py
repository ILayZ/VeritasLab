"""Prepare and verify private paired manifests. Never publish output rows or key."""
import argparse
from collections import Counter,defaultdict
import csv
import hashlib
import hmac
import json
from pathlib import Path
from policy import QUESTIONS, pair_id, groups, order_pair, complete, difference, support, digest

ROOT=Path(__file__).resolve().parent
PROTO=json.loads((ROOT/"protocol.json").read_text())
SPLITS={"A":(77,23,51),"B":(23,7,15)}

def check(ok,msg):
    if not ok: raise ValueError(msg)
def load(p): return json.loads(p.read_text())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):
    with p.open("x") as f:
        json.dump(v,f,sort_keys=True,allow_nan=False,indent=2);f.write("\n")
def opaque(secret,kind,value):
    return hmac.new(secret,(kind+"|"+value).encode(),"sha256").hexdigest()

def build(source, blind, keydir, dest):
    check(sha(source)==PROTO["source_full_sha256"],"Source digest mismatch")
    check(sha(keydir/"test-key.json")==PROTO["test_key_sha256"],"Evidence key digest mismatch")
    secret=(keydir/"pseudonym-key.bin").read_bytes()
    check(len(secret)==32,"Invalid pseudonym key")
    rows={}
    for s,expected in PROTO["blind_sha256"].items():
        check(sha(blind/(s+".json"))==expected,"Frozen manifest digest mismatch")
        rows[s]=load(blind/(s+".json"))
    original=list(csv.DictReader(source.open()))
    check(len(original)==1568,"Source planned count mismatch")
    speaker_sides=defaultdict(set)
    conditions=defaultdict(list)
    by_case={}
    for r in original:
        speaker=r["participant_id"]; side=r["side"]; q=int(r["question_number"]); label=int(r["label"])
        check(side in SPLITS and q in QUESTIONS and label in (0,1),"Invalid source metadata")
        speaker_sides[speaker].add(side)
        conditions[(speaker,q)].append(label)
        cid=opaque(secret,"case",r["filename"])
        check(cid not in by_case,"Duplicated source case")
        check(r["filename"].startswith("LIE_" if label else "TRUTH_"),"Source filename/label mismatch")
        by_case[cid]=(opaque(secret,"speaker",speaker),q,side,label,speaker)
    check(len(speaker_sides)==196 and all(len(v)==1 for v in speaker_sides.values()),"Invalid source speakers")
    check(len(conditions)==784 and all(sorted(v)==[0,1] for v in conditions.values()),"Missing planned condition")
    split_of={}
    for side,counts in SPLITS.items():
        ids=sorted((s for s,v in speaker_sides.items() if v=={side}),
                   key=lambda s:digest("veritaslab-i3d-v1-20261224|"+s))
        check(len(ids)==sum(counts),"Frozen side split mismatch")
        for split,n in zip(("fit","cal","test"),counts):
            for speaker in ids[:n]: split_of[speaker]=split
            ids=ids[n:]
    test_key={r["id"]:r for r in load(keydir/"test-key.json")}
    check(len(test_key)==528,"Test key count mismatch")
    check(set(test_key)=={r["id"] for r in rows["test"]},"Test key IDs mismatch")
    all_ids=set(); used_speakers=set(); manifest=[]; pair_rows={}; key=[]; totals={}
    for s,rs in rows.items():
        people=defaultdict(list)
        for r in rs:
            expected={"id","speaker","question","side","features","exclusions"}|({"label"} if s!="test" else set())
            check(set(r)==expected,"Unexpected input schema")
            check(r["id"] not in all_ids,"Duplicate across split")
            all_ids.add(r["id"])
            source_speaker,q,side,label,person=by_case[r["id"]]
            check((r["speaker"],r["question"],r["side"])==(source_speaker,q,side),"Source metadata mismatch")
            check(split_of[person]==s,"Frozen speaker split mismatch")
            evidence=r if s!="test" else test_key[r["id"]]
            check(all(evidence[k]==r[k] for k in ("id","speaker","question","side")),"Evidence join mismatch")
            check(evidence["label"]==label,"Source condition mismatch")
            check((r["features"] is not None)==(not r["exclusions"]),"Exclusion mismatch")
            people[r["speaker"]].append(r)
        check(not used_speakers.intersection(people),"Speaker overlap")
        used_speakers.update(people)
        check(all(len(v)==8 for v in people.values()),"Incomplete planned speaker")
        pair_rows[s]=[]
        totals[s]={}
        for (speaker,q), members in sorted(groups(rs).items()):
            pid=pair_id(speaker,q);a,b=order_pair(members,pid)
            ya=by_case[a["id"]][3];yb=by_case[b["id"]][3]
            check(ya+yb==1,"Pair requires one response per condition")
            eligible=complete(a,b)
            shared=[held for held in QUESTIONS if eligible and support(people[speaker],q,held)]
            meta={"id":pid,"speaker":speaker,"question":q,"split":s,"a_case":a["id"],"b_case":b["id"],
                  "eligible":eligible,"shared_held_questions":shared,"a_exclusions":a["exclusions"],"b_exclusions":b["exclusions"]}
            manifest.append(meta)
            row={"id":pid,"speaker":speaker,"question":q,"features":difference(a,b),
                 "shared_held_questions":shared}
            evidence={"id":pid,"speaker":speaker,"question":q,"label":ya}
            if s=="test": key.append(evidence)
            else:row["label"]=ya
            pair_rows[s].append(row)
            cell=totals[s].setdefault(str(q),{"planned":0,"complete":0,"one_missing":0,"both_missing":0,"excluded_response_reasons":Counter(),"shared_held_questions":Counter()})
            cell["planned"]+=1
            if eligible: cell["complete"]+=1
            else:
                cell["one_missing" if (a["features"] is None)!=(b["features"] is None) else "both_missing"]+=1
            cell["excluded_response_reasons"].update(a["exclusions"]+b["exclusions"])
            cell["shared_held_questions"].update(map(str,shared))
    check(all_ids==set(by_case),"Missing source cases")
    check(len(manifest)==784 and len(key)==264,"Pair inventory mismatch")
    dest.mkdir(mode=0o700,parents=True,exist_ok=False)
    for s,records in pair_rows.items(): dump(dest/(s+".json"),sorted(records,key=lambda r:r["id"]))
    dump(dest/"manifest.json",sorted(manifest,key=lambda r:r["id"]))
    dump(dest/"test-pair-key.json",sorted(key,key=lambda r:r["id"]))
    audit={"protocol_sha256":sha(ROOT/"protocol.json"),"manifest_sha256":sha(dest/"manifest.json"),
           "test_pair_key_sha256":sha(dest/"test-pair-key.json"),"pair_sha256":{s:sha(dest/(s+".json")) for s in pair_rows},
           "counts":totals,"source_rows":len(original),"source_speakers":len(speaker_sides),"strict_raw_media_eligible":0}
    dump(dest/"audit.json",audit)
    print(json.dumps(audit,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for x in ("source","blind","keydir","dest"):p.add_argument(x,type=Path)
    a=p.parse_args();build(**vars(a))
