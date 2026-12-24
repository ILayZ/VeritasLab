"""Replay historical Holmes aggregate metrics from existing derived CSV frames.

This validates archived coordinates and arithmetic, NOT original media,
speaker timing, or an acoustic model run. No network or media reads.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics

from .audio import file_sha, quantile

ROOT = Path(__file__).resolve().parents[1]/"experiments/holmes"
WINDOWS = (
    ("WSJ","wsj.mkv",197.6955,5.533,553,"local WSJ MKV time"),
    ("CNBC","c.mkv",467.698875,4.9,490,
     "assembled CNBC audio time; approx broadcast +1560 s and uncertain joins"),
)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def replay(root=ROOT):
    source_dir = root/"Holmes-Voice-Face-CPU"
    hashes = {name:sha for sha,name in (
        line.split() for line in (root/"media.sha256").read_text().splitlines() if line.strip()
    )}
    results = []
    for name,media,start,duration,n,timeline in WINDOWS:
        audio_path = source_dir/f"{name}-audio.csv"
        windows_path = source_dir/f"{name}-separate.csv"
        rows = read_csv(audio_path)
        times = [float(r["t"]) for r in rows]
        if any(not math.isfinite(t) for t in times) or any(
            t2<=t1 for t1,t2 in zip(times,times[1:])
        ):
            raise ValueError("Archived frames not strictly monotonic")
        window = [r for r in rows if start<=float(r["t"])<start+duration]
        times = [float(r["t"]) for r in window]
        expected = [r for r in read_csv(windows_path) if r["role"]=="target"]
        if len(expected)!=1 or len(window)!=n or any(
            abs(t2-t1-.01)>2e-6 for t1,t2 in zip(times,times[1:])
        ) or not (0<=times[0]-start<=.01 and 0<start+duration-times[-1]<=.01):
            raise ValueError("Historical target-window frame count/coverage mismatch")
        expected = expected[0]
        if abs(float(expected["start"])-start)>1e-5 or float(expected["duration"])!=duration:
            raise ValueError("Historical target-window coordinates changed")
        pitches = [float(r["f0"]) for r in window if r["f0"]]
        cc = [float(r["cc"]) for r in window if r["cc"]]
        levels = [float(r["rms"]) for r in window]
        if not pitches or not cc or any(
            not math.isfinite(x) or x<0 for x in pitches+cc+levels
        ):
            raise ValueError("Invalid historical frame values")
        got = {
            "F0":statistics.median(pitches),"F0cc":statistics.median(cc),
            "spread":quantile(pitches,.90)-quantile(pitches,.10),
            "dBFS":10*math.log10(sum(x*x for x in levels)/len(levels)),
            "voiced":100*len(pitches)/n,"quiet":100*sum(x<.01 for x in levels)/n,
        }
        error = {k:abs(v-float(expected[k])) for k,v in got.items()}
        if max(error.values())>1e-4:
            raise ValueError("Historical aggregate replay mismatch")
        results.append({
            "clip":name,"archive_media_file":media,
            "original_media_sha256_from_archive":hashes[media],
            "original_media_reverified":False,"timeline":timeline,
            "target_start_s":start,"target_duration_s":duration,"frames":n,
            "first_frame_s":times[0],"last_frame_s":times[-1],
            "grid_step_s":.01,"archive_boundary_residual_ms":round(
                max(times[0]-start,start+duration-times[-1])*1000,3),
            "source_alignment_verified":False,"aggregate_values":{k:round(v,5) for k,v in got.items()},
            "max_absolute_aggregate_error":round(max(error.values()),9),
            "derived_audio_csv_sha256":file_sha(audio_path),
            "reference_window_csv_sha256":file_sha(windows_path),
            "speaker_baseline_validated":False,"timed_word_rate_on_this_window":None,
        })
    return {"algorithm":"historical-derived-frame-replay-v1","clips":results,
            "scope":"Archived numerical records only; original media, speaker alignment and valid prior reference not independently verified."}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    report = replay(a.root)
    with a.output.open("x",encoding="utf-8") as f:
        f.write(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps({"clips":len(report["clips"]),"original_media_reverified":False}))


if __name__=="__main__":
    main()

