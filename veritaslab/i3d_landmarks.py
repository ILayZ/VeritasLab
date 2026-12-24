"""FACE-03: synthetic-only adapter for reviewed facial movement tracks.

Not a detector, identity/intent estimator, or I3D download/parser. V1/V2
clock, provenance, tracking quality and clip joins are not yet established.
IDs and absolute geometry are never returned as predictor values.
"""
from __future__ import annotations

import argparse
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from veritaslab.face_features import (
    canonical, digest, finite_number, read_jsonl, sha, text, MIN_CONFIDENCE,
    MIN_WINDOW_MS, MAX_WINDOW_MS, MIN_FRAMES_PER_SEC,
)

# Semantic names in a REVIEWED intermediate schema, not guessed CSV columns.
# Isotropic image-plane coordinates required; raw MediaPipe XYZ is not this schema.
MEASURES = {
    "mouth_open": ("upper_lip", "lower_lip"),
    "left_eye_open": ("left_upper_lid", "left_lower_lid"),
    "right_eye_open": ("right_upper_lid", "right_lower_lid"),
}
ANCHORS = ("left_eye_outer", "right_eye_outer")
LANDMARKS = set(ANCHORS) | {point for names in MEASURES.values() for point in names}
FEATURES = tuple(f"{name}.{stat}" for name in MEASURES
                 for stat in ("velocity_sd_per_s", "mean_abs_velocity_per_s"))
ID_FIELDS = {"clip_id", "speaker_id", "pair_id", "question", "fold"}
JOIN_FIELDS = ID_FIELDS | {"media_sha256", "start_ms", "end_ms"}
WINDOW_FIELDS = JOIN_FIELDS | {
    "track_id", "fps_num", "fps_den", "frame_count", "tracking_run_sha256",
    "all_faces_reviewed", "clock_reviewed", "shot_inventory_reviewed",
    "speaker_reviewed", "coordinate_reviewed",
}
FRAME_FIELDS = {"clip_id", "speaker_id", "media_sha256", "track_id", "frame_index",
                "timestamp_ms", "face_count", "target_tracked", "confidence",
                "cut", "points"}
FOLDS = ("fit", "cal", "test")
PAIR_FIELDS = {"id", "speaker", "question", "split", "a_case", "b_case",
               "eligible", "shared_held_questions", "a_exclusions", "b_exclusions"}
TOLERANCE_MS = 2


def synthetic_id(value):
    return text(value) and value.startswith("SYNTHETIC_")


def validate_cases(cases):
    """Reviewed, frozen pair membership is input, never inferred from file names."""
    if not cases:
        raise ValueError("No frozen cases")
    clips, pairs, speaker_folds, source_folds = {}, defaultdict(list), {}, {}
    source_intervals = defaultdict(list)
    for c in cases:
        if (set(c) != JOIN_FIELDS or
                not all(synthetic_id(c[k]) for k in ("clip_id","speaker_id","pair_id")) or
                not sha(c["media_sha256"]) or type(c["question"]) is not int or
                c["question"] not in (1, 2, 3, 4) or c["fold"] not in FOLDS or
                type(c["start_ms"]) is not int or type(c["end_ms"]) is not int or
                not 0 <= c["start_ms"] < c["end_ms"] <= 10**12):
            raise ValueError("Invalid or non-synthetic frozen case")
        if c["clip_id"] in clips:
            raise ValueError("Duplicate clip")
        clips[c["clip_id"]] = c
        pairs[c["pair_id"]].append(c)
        source_intervals[c["media_sha256"]].append((c["start_ms"],c["end_ms"]))
        for k, seen in (("speaker_id",speaker_folds), ("media_sha256",source_folds)):
            if seen.setdefault(c[k], c["fold"]) != c["fold"]:
                raise ValueError("Cross-fold speaker/source leakage")
    for intervals in source_intervals.values():
        ordered = sorted(intervals)
        if any(a[1] > b[0] for a,b in zip(ordered,ordered[1:])):
            raise ValueError("Duplicate or overlapping source intervals")
    speaker_questions = set()
    for pair in pairs.values():
        if len(pair) != 2 or any(pair[0][k] != pair[1][k] for k in
                                 ("speaker_id", "question", "fold")):
            raise ValueError("Pair must contain two clips of one speaker/question/fold")
        key = (pair[0]["speaker_id"], pair[0]["question"])
        if key in speaker_questions:
            raise ValueError("Duplicate speaker/question pair")
        speaker_questions.add(key)
    return clips, pairs


def validate_window(w, cases):
    if (set(w) != WINDOW_FIELDS or w["clip_id"] not in cases or
            any(w[k] != cases[w["clip_id"]][k] for k in JOIN_FIELDS) or
            not sha(w["tracking_run_sha256"]) or not synthetic_id(w["track_id"]) or
            any(type(w[k]) is not bool for k in WINDOW_FIELDS if k.endswith("_reviewed")) or
            any(type(w[k]) is not int or w[k] <= 0 for k in
                ("frame_count","fps_num","fps_den")) or
            not MIN_FRAMES_PER_SEC <= w["fps_num"]/w["fps_den"] <= 120):
        raise ValueError("Invalid window or frozen clip/source/speaker/clock join")


def point_ok(p):
    # All-zero landmarks in I3D mean missing, not neutral position.
    return (isinstance(p, list) and len(p) == 2 and
            all(finite_number(v) for v in p) and p != [0, 0])


def motion(w, frames):
    """Fail closed: every planned frame must be present, valid and in order."""
    duration = w["end_ms"] - w["start_ms"]
    period = 1000*w["fps_den"]/w["fps_num"]
    if not all(w[k] for k in WINDOW_FIELDS if k.endswith("_reviewed")):
        return None, "unreviewed_tracking_or_clock"
    if not MIN_WINDOW_MS <= duration <= MAX_WINDOW_MS:
        return None, "window_duration"
    if (len(frames) != w["frame_count"] or len(frames) < 2 or
            abs(len(frames)*period-duration) > TOLERANCE_MS):
        return None, "missing_or_extra_frames"
    times, values = [], defaultdict(list)
    for i, f in enumerate(frames):
        if (set(f) != FRAME_FIELDS or any(f[k] != w[k] for k in
                ("clip_id", "speaker_id", "media_sha256", "track_id"))):
            return None, "clip_source_speaker_or_track_mismatch"
        if (type(f["frame_index"]) is not int or f["frame_index"] != i or
                type(f["timestamp_ms"]) is not int or
                not w["start_ms"] <= f["timestamp_ms"] < w["end_ms"] or
                abs(f["timestamp_ms"]-(w["start_ms"]+i*period)) > TOLERANCE_MS or
                (times and f["timestamp_ms"] <= times[-1])):
            return None, "invalid_frame_clock"
        if (f["cut"] is not False or f["target_tracked"] is not True or
                type(f["face_count"]) is not int or f["face_count"] != 1 or
                not finite_number(f["confidence"]) or
                not MIN_CONFIDENCE <= f["confidence"] <= 1):
            return None, "tracking_quality_or_cut"
        pts = f["points"]
        if (not isinstance(pts,dict) or set(pts) != LANDMARKS or
                not all(point_ok(p) for p in pts.values())):
            return None, "missing_or_invalid_landmark"
        scale = math.dist(*(pts[a] for a in ANCHORS))
        if scale <= 1e-8:
            return None, "degenerate_scale"
        for name, (a,b) in MEASURES.items():
            ratio = math.dist(pts[a],pts[b])/scale
            if not math.isfinite(ratio) or not 0 <= ratio <= 2:
                return None, "invalid_normalized_distance"
            values[name].append(ratio)
        times.append(f["timestamp_ms"])
    features = {}
    elapsed = (times[-1]-times[0])/1000
    for name in MEASURES:
        # Only first differences of scale/translation/rotation-invariant
        # distances. No means of positions, static distances, track metadata,
        # IDs, demographics or quality flags in feature vectors.
        changes = [b-a for a,b in zip(values[name],values[name][1:])]
        velocities = [1000*d/(b-a) for d,a,b in zip(changes,times,times[1:])]
        features[f"{name}.velocity_sd_per_s"] = statistics.pstdev(velocities)
        features[f"{name}.mean_abs_velocity_per_s"] = math.fsum(map(abs,changes))/elapsed
    return features, None


def validate_pair_manifest(manifest, pairs, clips):
    """Match #55's private label-free pair schema exactly, synthetic IDs only."""
    indexed = {}
    for p in manifest:
        if (set(p) != PAIR_FIELDS or p["id"] not in pairs or p["id"] in indexed or
                p["a_case"] == p["b_case"] or {p["a_case"], p["b_case"]} !=
                {c["clip_id"] for c in pairs[p["id"]]} or
                type(p["eligible"]) is not bool or type(p["question"]) is not int or
                not isinstance(p["shared_held_questions"],list) or
                any(type(q) is not int or q not in (1,2,3,4)
                    for q in p["shared_held_questions"]) or
                len(set(p["shared_held_questions"])) != len(p["shared_held_questions"]) or
                any(not isinstance(p[k],list) or any(not text(x) for x in p[k])
                    for k in ("a_exclusions","b_exclusions")) or
                p["eligible"] != (not p["a_exclusions"] and not p["b_exclusions"])):
            raise ValueError("Invalid pair manifest")
        c = clips[p["a_case"]]
        if (p["speaker"],p["question"],p["split"]) != (
                c["speaker_id"],c["question"],c["fold"]):
            raise ValueError("Pair/speaker/question/fold mismatch")
        indexed[p["id"]] = p
    if set(indexed) != set(pairs):
        raise ValueError("Incomplete frozen pair manifest")
    return indexed


def adapt(cases, pair_manifest, windows, frames):
    clips, pairs = validate_cases(cases)
    manifest = validate_pair_manifest(pair_manifest, pairs, clips)
    track_windows, grouped = {}, defaultdict(list)
    for w in windows:
        validate_window(w, clips)
        if w["clip_id"] in track_windows:
            raise ValueError("Duplicate tracking window")
        track_windows[w["clip_id"]] = w
    for f in frames:
        if not isinstance(f,dict) or f.get("clip_id") not in track_windows:
            raise ValueError("Orphan frame or missing window")
        grouped[f["clip_id"]].append(f)
    results, reasons = {}, Counter()
    for clip in clips:
        if clip in track_windows:
            result, reason = motion(track_windows[clip], grouped[clip])
        else:
            result, reason = None, "missing_tracking_window"
        results[clip] = result
        if reason:
            reasons[reason] += 1
    # Mask both clips if either fails. This is coverage, not an outcome-based
    # selection; all planned pairs remain counted. No zero-fill or availability
    # indicator as predictor. Pair/speaker metadata is a private join only.
    valid_pairs = [p for p in manifest.values() if p["eligible"] and
                   all(results[p[k]] is not None for k in ("a_case","b_case"))]
    # Signed A-B values in the manifest's frozen order. No labels read.
    features = [{"id": p["id"], "features": {
        name: results[p["a_case"]][name]-results[p["b_case"]][name]
        for name in FEATURES}} for p in valid_pairs]
    questions = (1, 2, 3, 4)
    valid_ids = {p["id"] for p in valid_pairs}
    def planned_in_fold(p, held):
        # #55 run.select(): planned denominator is the question relation only.
        return (p["question"] == held) == (p["split"] == "test")

    def supported_in_fold(p, held):
        # #55 actual support requires both baseline eligibility and held
        # reference support in every partition, including test.
        return (planned_in_fold(p, held) and p["eligible"] and
                held in p["shared_held_questions"])

    def counts(planned, eligible, baseline, complete):
        # Mutually exclusive removals from the planned denominator: baseline
        # exclusion, held-question reference support, then landmark attrition.
        return {
            "planned_pairs": planned,
            "baseline_eligible_pairs": eligible,
            "baseline_excluded_pairs": planned - eligible,
            "reference_unsupported_pairs": eligible - baseline,
            "baseline_pairs": baseline,
            "landmark_attrition_pairs": baseline - complete,
            "complete_pairs": complete,
        }

    coverage = {}
    for held in questions:
        coverage[str(held)] = {}
        for split in FOLDS:
            planned = [p for p in manifest.values()
                       if p["split"] == split and planned_in_fold(p, held)]
            baseline = [p for p in planned if supported_in_fold(p, held)]
            coverage[str(held)][split] = counts(
                len(planned), sum(p["eligible"] for p in planned), len(baseline),
                sum(p["id"] in valid_ids for p in baseline),
            )
    eligible = sum(p["eligible"] for p in manifest.values())
    return features, {
        "scope": "synthetic_adapter_only", "planned_pairs": len(pairs),
        "complete_pairs": len(valid_pairs), "blocked_pairs": len(pairs)-len(valid_pairs),
        # Global availability before fold-specific reference support is not
        # scoreability. Expose both loss categories and unsupported exports.
        "baseline_eligible_pairs": eligible,
        "baseline_excluded_pairs": len(pairs)-eligible,
        "landmark_attrition_pairs": eligible-len(valid_pairs),
        "exported_pairs_without_held_fold_support": sum(
            not any(supported_in_fold(p, held) for held in questions)
            for p in valid_pairs
        ),
        "planned_clips": len(clips), "valid_tracks": sum(v is not None for v in results.values()),
        "complete_pair_clips": 2*len(features),
        "held_fold_coverage": coverage, "quality_reasons": dict(reasons),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases","pairs","windows","frames","output"):
        parser.add_argument("--"+name, type=Path, required=True)
    args = parser.parse_args()
    features, report = adapt(read_jsonl(args.cases), read_jsonl(args.pairs),
                             read_jsonl(args.windows,allow_empty=True),
                             read_jsonl(args.frames,allow_empty=True))
    args.output.mkdir(mode=0o700,parents=False,exist_ok=False)
    out = args.output/"features.synthetic.jsonl"
    out.write_text("".join(canonical(r)+"\n" for r in features),encoding="utf-8")
    report.update(input_sha256={k:digest(getattr(args,k)) for k in
                                ("cases","pairs","windows","frames")}, output_sha256=digest(out))
    (args.output/"report.aggregate.json").write_text(canonical(report)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
