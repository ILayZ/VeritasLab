"""Offline acoustic measurements and disjoint, prior-only speaker references.

These are observable measurements on explicitly reviewed speaker turns.
They do not estimate intent, honesty, emotion, or speaker identity.
"""
from __future__ import annotations

import argparse
from array import array
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import wave

SHA = re.compile(r"[0-9a-f]{64}")
FEATURES = (
    "duration_ms", "rms_dbfs", "clipped_fraction", "quiet_fraction",
    "leading_quiet_ms", "trailing_quiet_ms", "internal_pause_count",
    "internal_pause_total_ms", "internal_pause_max_ms", "pitch_voiced_fraction",
    "f0_median_hz", "f0_p90_p10_hz", "speaking_rate_wpm",
)
TURN_FIELDS = {
    "id", "speaker", "group_id", "split", "role", "media_sha256",
    "start_ms", "end_ms", "recorded_at_utc", "speaker_verified",
    "timing_verified", "overlap", "timed_word_count",
}
FEATURE_ROW_FIELDS = TURN_FIELDS - {"timed_word_count"} | {
    "features", "status", "quality_flags", "pcm_sha256", "audio_offset_ms",
    "sample_rate_hz", "algorithm", "timing_error_bound_ms", "word_count_provenance",
}
ALGORITHM = "pcm-energy-acf-v1"
QUIET_RMS = 0.01  # equivalent to -40 dBFS
MIN_WINDOW_MS = 1000
MAX_WINDOW_MS = 600_000
MIN_REFERENCE_WINDOWS = 5
MIN_REFERENCE_MS = 20_000
MIN_REFERENCE_GROUPS = 3
LOCAL_DEMUXERS = {
    ".mkv":"matroska", ".webm":"matroska", ".mp4":"mov", ".mov":"mov",
    ".m4a":"mov", ".wav":"wav", ".flac":"flac", ".ogg":"ogg", ".mp3":"mp3",
}
REFERENCE_SPLIT = "reference"
TARGET_SPLITS = {"development", "validation", "test"}
# Features remain observable; pacing and amplitude depend on microphone/setup.
BASELINE_FEATURES = tuple(k for k in FEATURES if k != "duration_ms")
HARD_FLAGS = {
    "speaker_not_verified", "timing_not_verified", "overlapping_speech",
    "window_outside_audio", "window_too_short", "clipping",
    "insufficient_active_audio",
}


def file_sha(path):
    d = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            d.update(chunk)
    return d.hexdigest()


def strict_loads(line):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError(f"Duplicate JSON key: {k}")
            result[k] = v
        return result

    def reject(s):
        raise ValueError(f"Invalid JSON constant: {s}")
    return json.loads(line, object_pairs_hook=pairs, parse_constant=reject)


def load_lines(path):
    rows = [strict_loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Expected nonempty JSONL objects")
    return rows


def write_lines(path, rows):
    data = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
                   for r in rows).encode("utf-8")
    # Exclusive publication: refuse to overwrite a previous result.
    with Path(path).open("xb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def sha(value):
    return isinstance(value, str) and SHA.fullmatch(value) is not None


def number(value):
    try:
        return type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        return False


def integer(value, minimum=0):
    return type(value) is int and value >= minimum


def text(value):
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 200


def recording_time(value):
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(
            r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?Z", value):
        raise ValueError("recorded_at_utc must be exact UTC ISO-8601 or null")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def validate_turn(row):
    if set(row) != TURN_FIELDS:
        raise ValueError("Unexpected turn schema")
    if any(not text(row[k]) for k in ("id", "speaker", "group_id")):
        raise ValueError("Missing id, speaker, or group")
    if not sha(row["media_sha256"]):
        raise ValueError("Invalid media_sha256")
    if row["role"] not in ("prior", "target") or (
        row["role"] == "prior" and row["split"] != REFERENCE_SPLIT
    ) or (row["role"] == "target" and row["split"] not in TARGET_SPLITS):
        raise ValueError("Prior turns require reference split; targets require a benchmark split")
    if not integer(row["start_ms"]) or not integer(row["end_ms"]) or not (
        0 < row["end_ms"] - row["start_ms"] <= MAX_WINDOW_MS
    ):
        raise ValueError("Invalid or oversized turn interval")
    recording_time(row["recorded_at_utc"])
    if any(type(row[k]) is not bool for k in ("speaker_verified", "timing_verified", "overlap")):
        raise ValueError("Explicit reviewed speaker/timing/overlap flags required")
    word = row["timed_word_count"]
    if word is not None:
        if not isinstance(word, dict) or set(word) != {
            "count", "start_ms", "end_ms", "method", "transcript_sha256",
        } or not integer(word["count"]) or not integer(word["start_ms"]) or not integer(word["end_ms"]) or not sha(word["transcript_sha256"]) or (
            word["start_ms"], word["end_ms"]
        ) != (row["start_ms"], row["end_ms"]) or word["method"] not in (
            "reviewed_word_timestamps", "reviewed_caption_interval",
        ):
            raise ValueError("Timed word count must refer to the exact reviewed turn")
    return row


def validate_unique(rows):
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate turn IDs")
    origins = defaultdict(set)
    for r in rows:
        origins[r["media_sha256"]].add(r["recorded_at_utc"])
    if any(len(x) > 1 for x in origins.values()):
        raise ValueError("Inconsistent source recording origin")


def quantile(values, q):
    a = sorted(values)
    i = q * (len(a) - 1)
    n = math.floor(i)
    return a[n] + (a[min(n+1, len(a)-1)] - a[n]) * (i-n)


def rms(samples):
    return math.sqrt(sum(x*x for x in samples) / len(samples)) if samples else 0.0


def pitch_frame(samples, rate=8000):
    """Normalized autocorrelation peaks, energetic periodic frames only."""
    if len(samples) < rate * 40 // 1000 or rms(samples) < QUIET_RMS:
        return None
    mean = sum(samples) / len(samples)
    x = [v - mean for v in samples]
    if rms(x) < QUIET_RMS:
        return None
    low, high = math.ceil(rate / 400), math.floor(rate / 80)
    energy = [0.0]
    for v in x:
        energy.append(energy[-1]+v*v)
    scores = {}
    for lag in range(low - 1, high + 2):
        a, b = x[:-lag], x[lag:]
        den = math.sqrt(max(0.0,energy[len(x)-lag] * (energy[-1]-energy[lag])))
        scores[lag] = sum(v*w for v,w in zip(a,b)) / den if den else 0.0
    peaks = [lag for lag in range(low, high+1)
             if scores[lag] >= scores[lag-1] and scores[lag] >= scores[lag+1]]
    if not peaks:
        return None
    best = max(scores[l] for l in peaks)
    if best < 0.75:
        return None
    # Prefer the earliest comparably strong peak to reduce period doubling.
    lag = min(l for l in peaks if scores[l] >= max(0.75, 0.9*best))
    a, b, c = scores[lag-1], scores[lag], scores[lag+1]
    denom = a - 2*b + c
    delta = max(-0.5, min(0.5, 0.5*(a-c)/denom)) if denom else 0.0
    hz = rate / (lag + delta)
    return hz if 80 <= hz <= 400 else None


def acoustic_features(samples, rate):
    """Measure samples normalized to [-1,1]; no automatic speaker diarization."""
    if not samples or rate not in (8000,16000):
        raise ValueError("Expected mono PCM samples at 8k or 16k")
    features = dict.fromkeys(FEATURES)
    features["duration_ms"] = 1000 * len(samples) / rate
    level = rms(samples)
    features["rms_dbfs"] = 20*math.log10(level) if level else None
    features["clipped_fraction"] = sum(abs(v) >= 32767/32768 for v in samples) / len(samples)
    stride = rate * 20 // 1000
    frames = [samples[i:i+stride] for i in range(0,len(samples),stride)]
    quiet = [rms(f) < QUIET_RMS for f in frames]
    lengths = [1000*len(f)/rate for f in frames]
    features["quiet_fraction"] = sum(n for q,n in zip(quiet,lengths) if q)/features["duration_ms"]
    active = [i for i,q in enumerate(quiet) if not q]
    pauses = []
    if active:
        first,last = active[0],active[-1]
        features["leading_quiet_ms"] = sum(lengths[:first])
        features["trailing_quiet_ms"] = sum(lengths[last+1:])
        run = 0.0
        for i in range(first+1,last+1):
            if quiet[i]:
                run += lengths[i]
            else:
                if run >= 200:
                    pauses.append(run)
                run = 0.0
        features["internal_pause_count"] = len(pauses)
        features["internal_pause_total_ms"] = sum(pauses)
        features["internal_pause_max_ms"] = max(pauses,default=0.0)
    # Downsample 16k PCM by averaging neighboring samples for the ACF stage.
    pitch_samples = samples if rate == 8000 else [
        (samples[i]+samples[i+1])/2 for i in range(0,len(samples)-1,2)
    ]
    n = 0
    voiced = []
    width,hop = 320,160
    for i in range(0,len(pitch_samples)-width+1,hop):
        n += 1
        hz = pitch_frame(pitch_samples[i:i+width])
        if hz is not None:
            voiced.append(hz)
    features["pitch_voiced_fraction"] = len(voiced)/n if n else None
    if len(voiced)>=5 and features["pitch_voiced_fraction"]>=0.2:
        features["f0_median_hz"] = statistics.median(voiced)
        features["f0_p90_p10_hz"] = quantile(voiced,.90)-quantile(voiced,.10)
    return features


def verify_pcm(w):
    if w.getnchannels()!=1 or w.getsampwidth()!=2 or w.getcomptype()!="NONE" or (
        w.getframerate() not in (8000,16000)
    ):
        raise ValueError("Expected uncompressed mono PCM16 WAV at 8 or 16 kHz; use --decode")


def measure(w, turn, media_sha, pcm_sha, audio_offset_ms):
    if turn["media_sha256"]!=media_sha:
        raise ValueError("Turn media SHA does not match local media")
    rate = w.getframerate()
    start = (turn["start_ms"]-audio_offset_ms)*rate//1000
    end = (turn["end_ms"]-audio_offset_ms)*rate//1000
    flags = []
    if not turn["speaker_verified"]: flags.append("speaker_not_verified")
    if not turn["timing_verified"]: flags.append("timing_not_verified")
    if turn["overlap"]: flags.append("overlapping_speech")
    if start<0 or end>w.getnframes() or end<=start:
        flags.append("window_outside_audio")
    if turn["end_ms"]-turn["start_ms"]<MIN_WINDOW_MS:
        flags.append("window_too_short")
    features = dict.fromkeys(FEATURES)
    provenance = None
    if not set(flags)&HARD_FLAGS:
        w.setpos(start)
        raw = w.readframes(end-start)
        if len(raw)!=(end-start)*2:
            raise ValueError("PCM WAV truncated")
        signal = array("h",raw)
        if sys.byteorder!="little":
            signal.byteswap()
        features = acoustic_features([v/32768 for v in signal],rate)
        if features["clipped_fraction"]>0.01:
            flags.append("clipping")
        if features["rms_dbfs"] is None or features["quiet_fraction"]>0.8:
            flags.append("insufficient_active_audio")
        if features["f0_median_hz"] is None:
            flags.append("pitch_insufficient")
        word = turn["timed_word_count"]
        if word is None:
            flags.append("timed_words_missing")
        else:
            features["speaking_rate_wpm"] = word["count"]*60000/features["duration_ms"]
            provenance = {"method":word["method"],"transcript_sha256":word["transcript_sha256"]}
    # Poor/overlap/unreviewed recording windows do not expose usable features.
    if set(flags)&HARD_FLAGS:
        status = "blocked"
        features = dict.fromkeys(FEATURES)
        provenance = None
    elif flags:
        status = "partial"
    else:
        status = "valid"
    return {**{k:v for k,v in turn.items() if k!="timed_word_count"},
            "features":features,"status":status,"quality_flags":sorted(flags),
            "pcm_sha256":pcm_sha,"audio_offset_ms":audio_offset_ms,
            "sample_rate_hz":rate,"algorithm":ALGORITHM,
            "timing_error_bound_ms":1000/rate,"word_count_provenance":provenance}


def extract(media_path, turns_path, output_path, decode=False, audio_offset_ms=None):
    media_path = Path(media_path).resolve(strict=True)
    if not media_path.is_file():
        raise ValueError("Media must be a local regular file")
    if decode and audio_offset_ms is None:
        raise ValueError("Decode requires reviewed audio_offset_ms (0 only if verified)")
    if audio_offset_ms is None:
        audio_offset_ms = 0
    if type(audio_offset_ms) is not int:
        raise ValueError("audio_offset_ms must be an integer")
    rows = [validate_turn(r) for r in load_lines(turns_path)]
    validate_unique(rows)
    media_sha = file_sha(media_path)
    if any(r["media_sha256"]!=media_sha for r in rows):
        raise ValueError("Turn media SHA does not match local media")

    def from_pcm(pcm):
        pcm_sha = file_sha(pcm)
        with wave.open(str(pcm),"rb") as w:
            verify_pcm(w)
            result = [measure(w,r,media_sha,pcm_sha,audio_offset_ms) for r in rows]
        return result

    if decode:
        # Select a known audio/video demuxer explicitly; do not allow arbitrary
        # playlists/concat inputs. ffmpeg receives only a local file protocol.
        demuxer = LOCAL_DEMUXERS.get(media_path.suffix.lower())
        if demuxer is None:
            raise ValueError("Unsupported local media extension for decoder")
        with tempfile.TemporaryDirectory() as tmp:
            pcm = Path(tmp)/"source.wav"
            subprocess.run(
                ["ffmpeg","-nostdin","-hide_banner","-loglevel","error",
                 "-protocol_whitelist","file","-f",demuxer,"-i",str(media_path),"-map","0:a:0",
                 "-vn","-ac","1","-ar","16000","-c:a","pcm_s16le",str(pcm)],
                check=True,timeout=600,
            )
            result = from_pcm(pcm)
    else:
        result = from_pcm(media_path)
    if file_sha(media_path)!=media_sha:
        raise ValueError("Source media changed while extracting")
    # Guard the partition boundary before publishing extracted rows, and again
    # when independently extracted source files are combined for baselines.
    check_disjoint(result)
    digest = write_lines(output_path,result)
    return {"rows":len(result),"status_counts":{s:sum(r["status"]==s for r in result)
            for s in ("valid","partial","blocked")},"output_sha256":digest}


def validate_feature_row(r):
    if set(r)!=FEATURE_ROW_FIELDS or r["algorithm"]!=ALGORITHM:
        raise ValueError("Unexpected acoustic feature row schema/version")
    check = {k:v for k,v in r.items() if k in TURN_FIELDS}
    check["timed_word_count"] = None
    validate_turn(check)
    if not sha(r["pcm_sha256"]) or type(r["audio_offset_ms"]) is not int or (
        r["sample_rate_hz"] not in (8000,16000)
    ) or r["timing_error_bound_ms"]!=1000/r["sample_rate_hz"]:
        raise ValueError("Invalid PCM provenance")
    flags = r["quality_flags"]
    if not isinstance(flags,list) or any(
        flag not in HARD_FLAGS|{"pitch_insufficient","timed_words_missing"} for flag in flags
    ) or len(set(flags))!=len(flags):
        raise ValueError("Invalid quality flags")
    expected = "blocked" if set(flags)&HARD_FLAGS else "partial" if flags else "valid"
    if r["status"]!=expected or (not r["speaker_verified"] and "speaker_not_verified" not in flags
            or not r["timing_verified"] and "timing_not_verified" not in flags
            or r["overlap"] and "overlapping_speech" not in flags):
        raise ValueError("Quality status/flags inconsistent")
    f = r["features"]
    if not isinstance(f,dict) or set(f)!=set(FEATURES) or any(
        v is not None and not number(v) for v in f.values()
    ):
        raise ValueError("Feature schema/values invalid")
    if expected=="blocked":
        if any(v is not None for v in f.values()) or r["word_count_provenance"] is not None:
            raise ValueError("Blocked windows must remain missing")
    else:
        missing = set(k for k,v in f.items() if v is None)
        permitted = ({"f0_median_hz","f0_p90_p10_hz"} if "pitch_insufficient" in flags else set()) | (
            {"speaking_rate_wpm"} if "timed_words_missing" in flags else set()
        )
        if missing!=permitted or abs(f["duration_ms"]-(r["end_ms"]-r["start_ms"]))>r["timing_error_bound_ms"]:
            raise ValueError("Unexpected missing features or timing inconsistent")
        if (not 0<=f["clipped_fraction"]<=0.01 or not 0<=f["quiet_fraction"]<=0.8
                or not 0<=f["pitch_voiced_fraction"]<=1 or f["rms_dbfs"]>0
                or any(not 0<=f[k]<=f["duration_ms"] for k in
                       ("leading_quiet_ms","trailing_quiet_ms","internal_pause_total_ms","internal_pause_max_ms"))
                or not integer(f["internal_pause_count"])
                or f["internal_pause_max_ms"]>f["internal_pause_total_ms"]
                or (f["f0_median_hz"] is not None and not (
                    80<=f["f0_median_hz"]<=400 and 0<=f["f0_p90_p10_hz"]<=320
                    and f["pitch_voiced_fraction"]>=0.2
                ))
                or (f["speaking_rate_wpm"] is not None and f["speaking_rate_wpm"]<0)):
            raise ValueError("Acoustic feature or quality range invalid")
        prov = r["word_count_provenance"]
        if ("timed_words_missing" in flags and prov is not None) or (
            "timed_words_missing" not in flags and (
                not isinstance(prov,dict) or set(prov)!={"method","transcript_sha256"}
                or prov["method"] not in ("reviewed_word_timestamps","reviewed_caption_interval")
                or not sha(prov["transcript_sha256"])
            )
        ):
            raise ValueError("Timed word provenance inconsistent")
    return r


def prior_to(prior,target):
    """Timestamp order: within a source use media offsets, else reviewed UTC origins."""
    if prior["media_sha256"]==target["media_sha256"]:
        return prior["end_ms"]<=target["start_ms"]
    p,t = recording_time(prior["recorded_at_utc"]),recording_time(target["recorded_at_utc"])
    if p is None or t is None:
        return False
    delta = p-t
    delta_us = (delta.days*86400+delta.seconds)*1_000_000+delta.microseconds
    return delta_us+1000*prior["end_ms"]<=1000*target["start_ms"]


def check_disjoint(rows):
    validate_unique(rows)
    prior_groups = {r["group_id"] for r in rows if r["role"]=="prior"}
    target_groups = {r["group_id"] for r in rows if r["role"]=="target"}
    if prior_groups & target_groups:
        raise ValueError("Reference and target groups must be disjoint")
    split_groups = defaultdict(set)
    by_media = defaultdict(list)
    by_pcm = defaultdict(list)
    for r in rows:
        split_groups[r["group_id"]].add(r["split"])
        by_media[r["media_sha256"]].append(r)
        by_pcm[r["pcm_sha256"]].append(r)
    if any(len(s)>1 for s in split_groups.values()):
        raise ValueError("A group crosses benchmark splits")
    for windows in by_media.values():
        provenances = {(w["pcm_sha256"],w["audio_offset_ms"],w["sample_rate_hz"]) for w in windows}
        if len(provenances)>1:
            raise ValueError("Inconsistent decoded PCM provenance for one media source")

    def reject_overlap(buckets, coordinate_offset):
        for windows in buckets.values():
            # No overlapping prior turns or cross-partition target windows
            # (even different speakers); exact decoded PCM reused in a new
            # container also shares its audio clock.
            ordered = sorted(windows,key=lambda r:r["start_ms"]-coordinate_offset(r))
            for i,a in enumerate(ordered):
                for b in ordered[i+1:]:
                    if b["start_ms"]-coordinate_offset(b)>=a["end_ms"]-coordinate_offset(a):
                        break
                    if a["role"]=="prior" or b["role"]=="prior":
                        raise ValueError("Reference windows overlap another window")
                    if a["split"]!=b["split"]:
                        raise ValueError("Target windows overlap across benchmark splits")
    reject_overlap(by_media,lambda r:0)
    reject_overlap(by_pcm,lambda r:r["audio_offset_ms"])


def baseline_reference(priors, feature):
    observed = [r for r in priors if r["status"]!="blocked" and r["features"][feature] is not None]
    # Group medians prevent many short windows of a single event dominating.
    groups = defaultdict(list)
    for r in observed:
        groups[r["group_id"]].append(r["features"][feature])
    duration = sum(r["end_ms"]-r["start_ms"] for r in observed)
    support = {"windows":len(observed),"duration_ms":duration,"groups":len(groups),
               "reference_ids":sorted(r["id"] for r in observed)}
    if len(observed)<MIN_REFERENCE_WINDOWS or duration<MIN_REFERENCE_MS or len(groups)<MIN_REFERENCE_GROUPS:
        return {"status":"insufficient_reference","median":None,"mad_scale":None,**support}
    group_values = [statistics.median(v) for v in groups.values()]
    med = statistics.median(group_values)
    scale = 1.4826 * statistics.median(abs(x-med) for x in group_values)
    return {"status":"valid" if scale>0 else "constant_reference",
            "median":med,"mad_scale":scale,**support}


def make_baselines(rows):
    rows = [validate_feature_row(r) for r in rows]
    check_disjoint(rows)
    priors = [r for r in rows if r["role"]=="prior"]
    targets = [r for r in rows if r["role"]=="target"]
    if not targets:
        raise ValueError("No targets")
    results = []
    for t in sorted(targets,key=lambda r:r["id"]):
        same = [r for r in priors if r["speaker"]==t["speaker"]]
        eligible = [r for r in same if prior_to(r,t)]
        ref, z = {},{}
        for feature in BASELINE_FEATURES:
            entry = baseline_reference(eligible,feature)
            ref[feature] = entry
            value = t["features"][feature]
            z[feature] = (value-entry["median"])/entry["mad_scale"] if (
                t["status"]!="blocked" and value is not None and entry["status"]=="valid"
            ) else None
        if t["status"]=="blocked":
            status = "blocked"
        elif not any(x is not None for x in z.values()):
            status = "no_reference"
        else:
            status = "valid" if all(x is not None for x in z.values()) else "partial"
        results.append({"id":t["id"],"speaker":t["speaker"],"group_id":t["group_id"],
                        "split":t["split"],"media_sha256":t["media_sha256"],
                        "start_ms":t["start_ms"],"end_ms":t["end_ms"],
                        "status":status,"reference":ref,"features":z,
                        "excluded_not_prior":len(same)-len(eligible),
                        "reference_policy":{"min_windows":MIN_REFERENCE_WINDOWS,
                          "min_duration_ms":MIN_REFERENCE_MS,"min_groups":MIN_REFERENCE_GROUPS}})
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmds = p.add_subparsers(dest="command",required=True)
    e = cmds.add_parser("extract")
    e.add_argument("--media",type=Path,required=True)
    e.add_argument("--turns",type=Path,required=True)
    e.add_argument("--output",type=Path,required=True)
    e.add_argument("--decode",action="store_true",help="Decode local first audio stream to PCM16")
    e.add_argument("--audio-offset-ms",type=int,help="Reviewed location of decoded audio zero in media timeline")
    b = cmds.add_parser("baseline")
    b.add_argument("--input",type=Path,required=True)
    b.add_argument("--output",type=Path,required=True)
    a = p.parse_args()
    if a.command=="extract":
        if a.decode and a.audio_offset_ms is None:
            p.error("--decode requires reviewed --audio-offset-ms (0 only if verified)")
        result = extract(a.media,a.turns,a.output,a.decode,a.audio_offset_ms or 0)
    else:
        rows = make_baselines(load_lines(a.input))
        result = {"rows":len(rows),"output_sha256":write_lines(a.output,rows)}
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()

