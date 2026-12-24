"""Reproducible synthetic stress test and archived CNBC quality-only audit.

No media decoding, no real event accuracy, no network. Controlled temporal
downsampling uses the exact input samples. Spatial stress changes the declared
native face width metadata; it is NOT a rendered pixel/downsampling detector
experiment and cannot validate the threshold. Actual footage validation remains
blocked pending authorized synchronized, independently reviewed inventories.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import statistics
from pathlib import Path

from veritaslab.face_features import CHANNELS, canonical, digest
from veritaslab.face_events import extract_all, compare, write_jsonl, POLICY

CH = "AU01_r"
SCHEMA = "openface_au_v1"
SOURCE = hashlib.sha256(b"synthetic-face-event-source").hexdigest()
RUN = hashlib.sha256(b"synthetic-face-event-tracking").hexdigest()


def make(name, *, positive=True, observed="normal", spatial=120, stamps=None):
    """Known reference excursion, optionally different numerical trace."""
    if stamps is None:
        stamps = list(range(0,600_000,20_000))
    w = {"id":"SYNTHETIC_"+name,"media_sha256":SOURCE,"tracking_run_sha256":RUN,
         "schema":SCHEMA,"start_us":0,"end_us":600_000,"target_track":"target",
         "source_kind":"synthetic","native_width_px":640,"native_height_px":360,
         "inventory_reviewed":True,"physical_timestamps_reviewed":True,"alignment_reviewed":True}
    frames = []
    for i,t in enumerate(stamps):
        v = 0.1
        if observed != "quiet" and 120_000 <= t < 280_000:
            v = 0.9 if 180_000 <= t < 220_000 else 0.7
        scores = {n: (v*5 if n == CH else 0.0) for n in CHANNELS[SCHEMA]}
        frames.append({"id":w["id"],"media_sha256":SOURCE,"frame_index":i,
                       "physical_timestamp_us":t,"track_id":"target","face_count":1,
                       "target_tracked":True,"tracking_confidence":0.95,
                       "native_face_width_px":spatial,"cut":False,"occluded":False,
                       "discontinuity":False,"scores":scores})
    r = {k:w[k] for k in ("id","media_sha256","tracking_run_sha256","schema","source_kind",
                           "start_us","end_us")}
    r.update(channel=CH,review_complete=True,independent_review=True,
             reviewer_ids=["synthetic_reference_a","synthetic_reference_b"],
             evidence_ref="analytic_fixture_no_human_review",
             spans=[{"onset_us":110_000,"peak_us":190_000,"offset_us":270_000}] if positive else [])
    return w,frames,r


def fixtures():
    groups = [
        make("50fps"), make("variable",stamps=[0,19_000,41_000,64_000,89_000,112_000,
            135_000,161_000,180_000,207_000,230_000,252_000,283_000,310_000,346_000,
            380_000,411_000,441_000,479_000,512_000,552_000,581_000]),
        make("25fps",stamps=list(range(0,600_000,40_000))),
        make("12_5fps",stamps=list(range(0,600_000,80_000))),
        make("face_80",spatial=80), make("face_79",spatial=79),
        make("face_30",spatial=30), make("quiet_true_negative",positive=False,observed="quiet"),
        make("false_positive",positive=False), make("miss",observed="quiet"),
    ]
    for name,key,value in [("duplicate_pts","physical_timestamp_us",180_000),
                           ("cut","cut",True),("occlusion","occluded",True),
                           ("second_face","face_count",2),("switch","track_id","other"),
                           ("timestamp_discontinuity","discontinuity",True),
                           ("missing_face","face_count",0),("index_gap","frame_index",99)]:
        row=make(name)
        row[1][10][key]=value
        groups.append(row)
    # A boundary-active trace is detected as censored and removed from covered
    # inventory, not counted as either a negative or an ordinary missed event.
    w,f,r=make("boundary")
    for x in f:
        if x["physical_timestamp_us"]<280_000:
            x["scores"][CH]=4.0
    groups.append((w,f,r))
    w,f,r=make("incomplete_inventory")
    r["review_complete"]=False
    groups.append((w,f,r))
    return ([w for w,_,_ in groups],[f for _,fs,_ in groups for f in fs],[r for _,_,r in groups])


def archive_quality(repo):
    path=repo/"experiments/holmes/Holmes-Voice-Face-CPU/CNBC-face.csv"
    # Historical analysis clock (not packet PTS), target interval from archive
    # README. Crop rectangle from scripts/crop.py: 345..625 => 280 native px.
    start,end=467.698875,472.598875
    with path.open(newline="",encoding="utf-8") as file:
        rows=[r for r in csv.DictReader(file) if start<=float(r["time"])<end]
    widths=[float(r["width"])*280 for r in rows if r["width"]]
    timestamps=[float(r["time"]) for r in rows]
    gaps=[round((b-a)*1e6) for a,b in zip(timestamps,timestamps[1:])]
    return {"archive_sha256":digest(path),"source_kind":"archived_numeric_trace_only",
            "source_media_sha256":"ef6a9810a738f11273f4973efa5fa77b969ed466e3f30f5f1559c830c2e21573",
            "analysis_clock_start_s":start,"analysis_clock_end_s":end,"native_crop_width_px":280,
            "rows":len(rows),"width_observed_rows":len(widths),"median_native_face_width_px":statistics.median(widths),
            "min_native_face_width_px":min(widths),"max_native_face_width_px":max(widths),
            "median_gap_us":statistics.median(gaps),"max_gap_us":max(gaps),
            "hypothetical_v1_gate":["insufficient_native_face_width","insufficient_temporal_resolution",
                "all_face_inventory_unreviewed","physical_timestamps_unreviewed"],
            "status":"abstain_not_event_ready","reviewed_ground_truth_events":0}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--repo",type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    windows,frames,reviews=fixtures()
    for name,rows in [("windows",windows),("frames",frames),("reviews",reviews)]:
        write_jsonl(args.output/(name+".jsonl"),rows)
    results=extract_all(windows,frames)
    write_jsonl(args.output/"events.jsonl",results)
    report={"scope":"synthetic_pipeline_and_archived_quality_diagnostic_only","policy":POLICY,
            "metrics":compare(results,reviews),
            "cases":[{"id":r["id"],"status":r["status"],"events":len(r["events"]),
                       "reasons":r["quality"]["reasons"],"censored":r["censored_by_channel"].get(CH,{})}
                     for r in results],
            "archive_quality":archive_quality(args.repo),
            "input_output_sha256":{p.name:digest(p) for p in sorted(args.output.glob("*.jsonl"))},
            "real_event_benchmark":"BLOCKED_NO_INDEPENDENT_EXHAUSTIVE_ALIGNED_EVENT_SPANS"}
    (args.output/"report.json").write_text(canonical(report)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
