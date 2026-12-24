"""Aggregate candidate-screen for the private DATA-05 staged annotations.

No model input, score, label inference, or row-level output. Annotation
timestamps are not synchronized physical media timestamps.
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from veritaslab.media_alignment import read_json, rows, sha

AFFIRM_DENY = re.compile(r"^\s*(?:yes|yeah|yep|no|nope)\b", re.IGNORECASE)
HEAD_LABELS = {"Single Nod (Down)", "Repeated Nods (Down)", "Shake (repeated)"}
MIN_OVERLAP_MS = 60


def scan(manifest, gestures, orphans, stage):
    if (manifest.get("schema")!="veritaslab.box-of-lies.v1" or
        stage.get("status")!="review_required_not_model_input" or
        stage.get("scoreable_targets")!=0 or stage.get("source_media_alignment_verified")!=0):
        raise ValueError("Expected unreviewed DATA-05 staging outputs")
    archive_hash=sha(stage.get("source_archive_sha256"))
    roles={}
    candidate_turns=[]
    seen_episodes=set()
    for ep in manifest["episodes"]:
        i=ep["episode_id"]
        if i in seen_episodes:
            raise ValueError("Duplicate episode")
        seen_episodes.add(i)
        for participant in ep["participants"]:
            key=(i,participant["speaker_id"])
            if key in roles or participant["role"] not in ("host","guest"):
                raise ValueError("Invalid participant")
            roles[key]=participant["role"]
        for rnd in ep["rounds"]:
            for turn in rnd["turns"]:
                candidate_turns.append((i,turn,True))
    for orphan in orphans:
        candidate_turns.append((orphan["episode_id"],orphan["turn"],False))
    head=defaultdict(list)
    head_counts=Counter()
    for g in gestures:
        key=(g["episode_id"],g["speaker_id"])
        a,b=g["annotation_start_ms"],g["annotation_end_ms"]
        if key not in roles or type(a)is not int or type(b)is not int or not 0<=a<b or g["alignment_status"]!="unverified":
            raise ValueError("Unexpected gesture stage row")
        if g["category"]=="Head":
            role=roles[key];head_counts[(role,"head_nonempty")]+=1
            if g["observable_annotation"] in HEAD_LABELS:
                head[key].append((a,b))
                head_counts[(role,"nod_or_shake_span")]+=1
    counts=Counter()
    ids=set()
    for i, t, inside in candidate_turns:
        key=(i,t["speaker_id"])
        a,b=t["start_ms"],t["end_ms"]
        turn_id=(i,t["turn_id"])
        if (key not in roles or turn_id in ids or t["alignment_status"]!="unverified" or
            type(a)is not int or type(b)is not int or not 0<=a<b or not isinstance(t["text"],str)):
            raise ValueError("Unexpected turn stage row")
        ids.add(turn_id)
        role=roles[key]
        partition="inside_one_round" if inside else "outside_or_crossing"
        counts[(role,partition,"turns")]+=1
        if AFFIRM_DENY.search(t["text"]):
            counts[(role,partition,"lexical_candidates")]+=1
            if any(min(b,y)-max(a,x)>=MIN_OVERLAP_MS for x,y in head[key]):
                counts[(role,partition,"cooccurrence_candidates")]+=1
    return {"schema_version":1,"source_archive_sha256":archive_hash,
            "status":"UNREVIEWED_ANNOTATION_CLOCK_CANDIDATES_ONLY",
            "episodes":len(seen_episodes),"turns":len(ids),
            "head_counts":{r:{k:head_counts[r,k] for k in ("head_nonempty","nod_or_shake_span")} for r in ("host","guest")},
            "turn_counts":{r:{p:{k:counts[r,p,k] for k in ("turns","lexical_candidates","cooccurrence_candidates")}
                       for p in ("inside_one_round","outside_or_crossing")} for r in ("host","guest")},
            "minimum_annotation_clock_overlap_ms":MIN_OVERLAP_MS,
            "verified_pre_reveal_cases":0,"independent_reviewed_mismatch_labels":0,"scoreable_cases":0,
            "limits":"Lexical first-token candidates and original head annotations only. No clause semantics, gesture mismatch, truth, media synchronization, reveal boundary, or identity validation."}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--private-stage",type=Path,required=True)
    args=p.parse_args()
    d=args.private_stage
    report=scan(read_json(d/"review_manifest.json"),rows(d/"review_gestures.jsonl"),
                rows(d/"review_orphans.jsonl"),read_json(d/"report.json"))
    print(json.dumps(report,indent=2,sort_keys=True,allow_nan=False))

if __name__=="__main__":
    main()
