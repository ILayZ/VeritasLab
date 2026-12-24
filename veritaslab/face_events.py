"""Conservative, timestamped movement-event extraction (FACE-02).

Events describe detector-channel excursions, not emotions, truth or intent.
The v1 thresholds are preregistered pilot quality/shape gates, not empirically
established minimums. Require a reviewed native-resolution all-face inventory
and physical timestamp provenance; never infer that absent scores mean no cue.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import re
import statistics
from pathlib import Path

from veritaslab.face_features import CHANNELS, MAX_SCORE, canonical, digest, finite_number, read_jsonl, sha, text

# Versioned and intentionally not configurable on evaluation data.
POLICY = {
    "version": "face-events-v1",
    "onset_normalized": 0.60, "offset_normalized": 0.35,
    "min_duration_us": 80_000, "max_duration_us": 500_000,
    "min_active_samples": 3, "max_gap_us": 40_000,
    "min_native_face_width_px": 80, "min_tracking_confidence": 0.80,
    "match_tolerance_us": 60_000,
}
WINDOW_FIELDS = {
    "id", "media_sha256", "schema", "tracking_run_sha256", "start_us", "end_us",
    "target_track", "source_kind", "native_width_px", "native_height_px",
    "inventory_reviewed", "physical_timestamps_reviewed", "alignment_reviewed",
}
FRAME_FIELDS = {
    "id", "media_sha256", "frame_index", "physical_timestamp_us", "track_id",
    "face_count", "target_tracked", "tracking_confidence", "native_face_width_px",
    "cut", "occluded", "discontinuity", "scores",
}
REVIEW_FIELDS = {
    "id", "media_sha256", "tracking_run_sha256", "schema", "source_kind",
    "channel", "start_us", "end_us", "review_complete", "independent_review",
    "reviewer_ids", "evidence_ref", "spans",
}


def integer(x, minimum=0):
    return type(x) is int and minimum <= x <= 10**12


def boolean(x):
    return type(x) is bool


def number(x, low, high):
    return finite_number(x) and low <= x <= high


def validate_window(w):
    if (not isinstance(w, dict) or set(w) != WINDOW_FIELDS or
        not text(w["id"]) or not sha(w["media_sha256"]) or not sha(w["tracking_run_sha256"]) or
        not isinstance(w["schema"], str) or w["schema"] not in CHANNELS or
        not text(w["target_track"]) or w["source_kind"] not in ("synthetic", "authorized_local") or
        not integer(w["native_width_px"], 1) or not integer(w["native_height_px"], 1) or
        not integer(w["start_us"]) or not integer(w["end_us"], 1) or
        not 0 < w["end_us"] - w["start_us"] <= 120_000_000 or
        not all(boolean(w[k]) for k in ("inventory_reviewed", "physical_timestamps_reviewed",
                                        "alignment_reviewed"))):
        raise ValueError("Malformed event window")


def validate_frame(r):
    if (not isinstance(r, dict) or set(r) != FRAME_FIELDS or not text(r["id"]) or
        not sha(r["media_sha256"]) or not integer(r["frame_index"]) or
        not integer(r["physical_timestamp_us"]) or not integer(r["face_count"]) or
        not (r["track_id"] is None or text(r["track_id"])) or
        not (r["native_face_width_px"] is None or number(r["native_face_width_px"], 0, 10**6)) or
        not number(r["tracking_confidence"], 0, 1) or
        not all(boolean(r[k]) for k in ("target_tracked", "cut", "occluded", "discontinuity")) or
        not isinstance(r["scores"], dict)):
        raise ValueError("Malformed event frame")


def _channel_events(w, frames, name):
    """Hysteresis with actual sample times and bounded complete episodes.

    Begin only after an observed inactive sample. Offset is the first
    subsequent observed sample at/below the off threshold. A clip-edge active
    excursion is not a complete event. Return explicit censor counts rather
    than interpreting missing boundaries as negative observations.
    """
    maximum = MAX_SCORE[w["schema"]]
    on = POLICY["onset_normalized"] * maximum
    off = POLICY["offset_normalized"] * maximum
    previous_low = None
    active = None
    censored = Counter()
    events = []
    stamp = lambda f: f["physical_timestamp_us"]
    val = lambda f: f["scores"][name]
    for i, frame in enumerate(frames):
        v = val(frame)
        if active is None:
            if v <= off:
                previous_low = i
            elif v >= on:
                # Require an observed preceding inactive state; the local
                # onset threshold crossing is bracketed by adjacent samples.
                if previous_low is None:
                    active = (i, None)
                else:
                    active = (i, previous_low)
            continue
        if v > off:
            continue
        start, low = active
        duration = stamp(frame) - stamp(frames[start])
        samples = frames[start:i]
        peak = max(samples, key=val)   # earliest observed peak on ties
        if low is None:
            censored["missing_onset_boundary"] += 1
        elif duration < POLICY["min_duration_us"] or len(samples) < POLICY["min_active_samples"]:
            censored["below_event_duration_or_samples"] += 1
        elif duration > POLICY["max_duration_us"]:
            censored["above_event_duration"] += 1
        else:
            events.append({
                "channel": name, "onset_us": stamp(frames[start]), "peak_us": stamp(peak),
                "offset_us": stamp(frame), "duration_us": duration,
                "amplitude": val(peak) - val(frames[low]),
                "peak_value": val(peak), "baseline_value": val(frames[low]),
                "active_samples": len(samples),
                "onset_bracket_us": [stamp(frames[start-1]), stamp(frames[start])],
                "offset_bracket_us": [stamp(frames[i-1]), stamp(frame)],
                "min_tracking_confidence": min(r["tracking_confidence"] for r in frames[start-1:i+1]),
                "min_native_face_width_px": min(r["native_face_width_px"] for r in frames[start-1:i+1]),
                "source": w["source_kind"], "media_sha256": w["media_sha256"],
                "tracking_run_sha256": w["tracking_run_sha256"], "schema": w["schema"],
                "timing": "physical_observed_samples_no_interpolation",
            })
        active = None
        previous_low = i
    if active is not None:
        censored["missing_offset_boundary"] += 1
    return events, dict(sorted(censored.items()))


def extract(window, frames):
    """Extract eligible short excursions from a single reviewed window.

    No sorting, gap filling, resampling, or extrapolating. A hard quality gate
    invalidates the entire window, to avoid falsely declaring negatives in gaps.
    """
    validate_window(window)
    w = window
    for frame in frames:
        validate_frame(frame)
        if frame["id"] != w["id"] or frame["media_sha256"] != w["media_sha256"]:
            raise ValueError("Frame/window id or source mismatch")
        if frame["native_face_width_px"] is not None and frame["native_face_width_px"] > w["native_width_px"]:
            raise ValueError("Face width exceeds native source width")
    stamps = [r["physical_timestamp_us"] for r in frames]
    indices = [r["frame_index"] for r in frames]
    gaps = [b-a for a,b in zip(stamps, stamps[1:])]
    reasons = []
    if not w["inventory_reviewed"]:
        reasons.append("all_face_inventory_unreviewed")
    if not w["physical_timestamps_reviewed"]:
        reasons.append("physical_timestamps_unreviewed")
    if not w["alignment_reviewed"]:
        reasons.append("alignment_unreviewed")
    if len(frames) < POLICY["min_active_samples"] + 2:
        reasons.append("insufficient_frames")
    if any(not w["start_us"] <= t < w["end_us"] for t in stamps):
        reasons.append("frame_outside_window")
    if any(g <= 0 for g in gaps):
        reasons.append("nonmonotonic_physical_timestamps")
    if any(b != a+1 for a,b in zip(indices, indices[1:])):
        reasons.append("missing_duplicate_or_reordered_frame_indices")
    limit = POLICY["max_gap_us"]
    if stamps and (stamps[0] - w["start_us"] > limit or
                   w["end_us"] - stamps[-1] > limit or any(g > limit for g in gaps)):
        reasons.append("insufficient_temporal_resolution")
    if any(f["discontinuity"] for f in frames):
        reasons.append("timing_discontinuity")
    if any(f["cut"] for f in frames):
        reasons.append("cut_in_window")
    if any(f["occluded"] for f in frames):
        reasons.append("target_occluded")
    if any(f["face_count"] != 1 for f in frames):
        reasons.append("missing_or_multiple_faces")
    if any(not f["target_tracked"] or f["track_id"] != w["target_track"] for f in frames):
        reasons.append("target_track_not_continuous")
    if any(f["tracking_confidence"] < POLICY["min_tracking_confidence"] for f in frames):
        reasons.append("low_tracking_confidence")
    if any(f["native_face_width_px"] is None or f["native_face_width_px"] <
           POLICY["min_native_face_width_px"] for f in frames):
        reasons.append("insufficient_native_face_width")
    channels = CHANNELS[w["schema"]]
    if any(set(f["scores"]) != set(channels) or
           any(not number(v, 0, MAX_SCORE[w["schema"]]) for v in f["scores"].values())
           for f in frames):
        reasons.append("missing_or_invalid_movement_scores")
    quality = {
        "reasons": reasons, "frame_count": len(frames),
        "first_timestamp_us": stamps[0] if stamps else None,
        "last_timestamp_us": stamps[-1] if stamps else None,
        "max_gap_us": max(gaps, default=None),
        "median_gap_us": statistics.median(gaps) if gaps else None,
        "minimum_face_width_px": min((f["native_face_width_px"] for f in frames
                                      if f["native_face_width_px"] is not None), default=None),
    }
    out = {k:w[k] for k in ("id", "media_sha256", "tracking_run_sha256", "schema",
                           "source_kind", "start_us", "end_us")}
    out.update(status="blocked" if reasons else "valid", quality=quality, events=[],
               censored_by_channel={}, policy=POLICY["version"])
    if not reasons:
        for name in channels:
            events, censored = _channel_events(w, frames, name)
            out["events"].extend(events)
            out["censored_by_channel"][name] = censored
    return out


def extract_all(windows, frames):
    index = {}
    grouped = defaultdict(list)
    for w in windows:
        validate_window(w)
        if w["id"] in index:
            raise ValueError("Duplicate event window")
        index[w["id"]] = w
    if not index:
        raise ValueError("No event windows")
    for frame in frames:
        validate_frame(frame)
        if frame["id"] not in index:
            raise ValueError("Frame without event window")
        grouped[frame["id"]].append(frame)
    return [extract(w, grouped[w["id"]]) for w in windows]


def reviewer_id(value):
    """Opaque ASCII reviewer IDs; case aliases cannot establish independence."""
    return (isinstance(value, str) and value.isascii() and
            re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,95}", value.casefold()) is not None)


def validate_review(r):
    if (not isinstance(r, dict) or set(r) != REVIEW_FIELDS or not text(r["id"]) or
        not sha(r["media_sha256"]) or not sha(r["tracking_run_sha256"]) or
        not isinstance(r["schema"], str) or r["schema"] not in CHANNELS or
        r["channel"] not in CHANNELS[r["schema"]] or
        r["source_kind"] not in ("synthetic", "authorized_local") or
        not integer(r["start_us"]) or not integer(r["end_us"], 1) or
        r["start_us"] >= r["end_us"] or
        not boolean(r["review_complete"]) or not boolean(r["independent_review"]) or
        not isinstance(r["reviewer_ids"], list) or not all(reviewer_id(s) for s in r["reviewer_ids"]) or
        len(r["reviewer_ids"]) != len({s.casefold() for s in r["reviewer_ids"]}) or
        not text(r["evidence_ref"]) or not isinstance(r["spans"], list)):
        raise ValueError("Malformed review inventory")
    last = r["start_us"]
    for s in r["spans"]:
        if (not isinstance(s, dict) or set(s) != {"onset_us","peak_us","offset_us"} or
            not all(integer(v) for v in s.values()) or
            not last <= s["onset_us"] <= s["peak_us"] < s["offset_us"] < r["end_us"] or
            not POLICY["min_duration_us"] <= s["offset_us"]-s["onset_us"] <= POLICY["max_duration_us"]):
            raise ValueError("Overlapping, unsorted or out-of-window review span")
        last = s["offset_us"]


def _match(predictions, references):
    """Maximum cardinality, then minimum total absolute endpoint error.

    Nonoverlapping intervals preserve chronological order. DP avoids greedy
    double-credit or choosing a nearby ambiguous event at another's expense.
    """
    p = predictions
    r = references
    tol = POLICY["match_tolerance_us"]
    # DP with an iterative table; modest 120s windows and minimum duration.
    # Record only best count/error and a step, not the whole matching path.
    n, m = len(p), len(r)
    if n*m > 100_000:
        raise ValueError("Excessive matching inventory")
    dp = [[(0,0,"end") for _ in range(m+1)] for _ in range(n+1)]
    for i in range(n-1,-1,-1):
        for j in range(m-1,-1,-1):
            a = dp[i+1][j]
            b = dp[i][j+1]
            choices = [(a[0],a[1],"p"),(b[0],b[1],"r")]
            errors = [abs(p[i][f]-r[j][f]) for f in ("onset_us","offset_us")]
            if max(errors) <= tol:
                c = dp[i+1][j+1]
                choices.insert(0,(c[0]+1,c[1]+sum(errors),"match"))
            dp[i][j] = max(choices,key=lambda x:(x[0],-x[1]))
    pairs = []
    i = j = 0
    while i<n and j<m:
        step = dp[i][j][2]
        if step == "match":
            pairs.append((p[i],r[j]))
            i += 1
            j += 1
        elif step == "p":
            i += 1
        else:
            j += 1
    return pairs


def compare(results, reviews):
    """Score only complete, separately reviewed window/channel inventories.

    Synthetic inventories are never mixed with authorized_local data. Report
    coverage over independently review-eligible inventories and recall both
    conditional and including blocked reviewed positives.
    """
    index = {x["id"]:x for x in results}
    if len(index) != len(results):
        raise ValueError("Duplicate event result")
    seen = set()
    domains = defaultdict(list)
    for review in reviews:
        validate_review(review)
        key = (review["id"], review["channel"])
        if key in seen or review["id"] not in index:
            raise ValueError("Duplicate or unknown review window/channel")
        seen.add(key)
        o = index[key[0]]
        for k in ("media_sha256","tracking_run_sha256","schema","source_kind","start_us","end_us"):
            if review[k] != o[k]:
                raise ValueError("Review does not match exact event window/source")
        domains[review["source_kind"]].append((review,o))
    report = {}
    for domain, rows in sorted(domains.items()):
        tp = fp = fn = eligible = covered = blocked_pos = 0
        errors = defaultdict(list)
        excluded = Counter()
        for r,o in rows:
            if not r["review_complete"] or not r["independent_review"] or len(r["reviewer_ids"]) < 2:
                excluded["incomplete_or_nonindependent_review"] += 1
                continue
            eligible += 1
            # Boundary-censored active events are unsupported, not negatives.
            censored = o["censored_by_channel"].get(r["channel"],{})
            if o["status"] != "valid" or any(censored.get(k,0) for k in
                ("missing_onset_boundary","missing_offset_boundary")):
                excluded["blocked_or_boundary_censored"] += 1
                blocked_pos += len(r["spans"])
                continue
            covered += 1
            pred = [e for e in o["events"] if e["channel"] == r["channel"]]
            pairs = _match(pred,r["spans"])
            tp += len(pairs)
            fp += len(pred)-len(pairs)
            fn += len(r["spans"])-len(pairs)
            for a,b in pairs:
                for k in ("onset_us","peak_us","offset_us"):
                    errors[k].append(abs(a[k]-b[k]))
        ratio = lambda n,d: n/d if d else None
        report[domain] = {
            "scope": "synthetic_pipeline_only" if domain == "synthetic" else "observable_event_review_only",
            "review_rows": len(rows), "review_eligible": eligible, "covered": covered,
            "coverage": ratio(covered,eligible), "tp":tp, "fp":fp, "fn_covered":fn,
            "blocked_reference_events":blocked_pos,
            "precision_covered":ratio(tp,tp+fp), "recall_covered":ratio(tp,tp+fn),
            "recall_all_review_eligible":ratio(tp,tp+fn+blocked_pos),
            "mean_absolute_timing_error_us":{k:statistics.fmean(errors[k]) if errors[k] else None
                                              for k in ("onset_us","peak_us","offset_us")},
            "excluded":dict(sorted(excluded.items())),
        }
    return report


def scripted_spans(scenes, catalog_ids, channel, schema):
    """Adapt #32 consensus-reviewed observations, not exhaustive inventory.

    Validate the full scripted partition first. AU names map exactly to
    OpenFace intensity channels; no mapping between anatomical AU codes and
    blendshape outputs is assumed. The annotation clock is episode start,
    not automatically the detector packet clock. A separate reviewed clock
    map, peak_us and completeness attestation are required before compare().
    """
    from veritaslab.scripted_scenes import validate_annotations
    validate_annotations(scenes,catalog_ids)
    if schema != "openface_au_v1" or channel not in CHANNELS[schema]:
        raise ValueError("Cannot infer blendshape correspondence from AU annotation")
    au = channel.removesuffix("_r")
    spans = []
    for scene in scenes:
        for obs in scene["observations"]:
            if (obs["status"] == "present" and obs["review_status"] == "reviewed" and
                au in obs["action_units"]):
                spans.append({"id":scene["id"],"source_kind":scene["source_kind"],
                              "media_sha256":scene["timebase"]["media_sha256"],"channel":channel,
                              "cue_id":obs["cue_id"],"technique_id":obs["technique_id"],
                              "episode_onset_us":obs["start_ms"]*1000,
                              "episode_offset_us":obs["end_ms"]*1000,"peak_us":None,
                              "review_complete":False,"physical_clock_verified":False})
    return spans


def write_jsonl(path, rows):
    path.write_text("".join(canonical(r)+"\n" for r in rows),encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows",type=Path,required=True)
    parser.add_argument("--frames",type=Path,required=True)
    parser.add_argument("--reviews",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--authorized-local-copy",action="store_true",
                        help="Declare that local recording permissions have been verified separately")
    args = parser.parse_args()
    windows = read_jsonl(args.windows)
    if any(w.get("source_kind") == "authorized_local" for w in windows):
        if not args.authorized_local_copy:
            parser.error("Authorized local data requires an explicit rights declaration")
        repo = Path(__file__).resolve().parents[1]
        paths = [args.windows,args.frames,args.output] + ([args.reviews] if args.reviews else [])
        if any(p.resolve().is_relative_to(repo) for p in paths):
            parser.error("Real recording metadata/results must remain outside the repository")
    results = extract_all(windows,read_jsonl(args.frames,allow_empty=True))
    report = compare(results,read_jsonl(args.reviews,allow_empty=True)) if args.reviews else {}
    args.output.mkdir(parents=True,exist_ok=False)
    path = args.output/"events.jsonl"
    write_jsonl(path,results)
    manifest = {"policy":POLICY,"counts":dict(Counter(r["status"] for r in results)),
                "quality_reasons":dict(Counter(k for r in results for k in r["quality"]["reasons"])),
                "review_metrics":report,"input_sha256":{"windows":digest(args.windows),"frames":digest(args.frames)},
                "events_sha256":digest(path),"scope":"observable_movement_only_no_mental_state_or_truth_inference"}
    if args.reviews:
        manifest["input_sha256"]["reviews"] = digest(args.reviews)
    (args.output/"report.json").write_text(canonical(manifest)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
