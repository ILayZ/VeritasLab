"""Reviewed speech/gesture alignment diagnostic, not a veracity classifier.

Works on metadata only; never decodes or transmits recordings. Physical clocks
are mapped per reviewed uninterrupted segment; no inferred lip sync, no reuse of
historical offsets. Label key is loaded only after producing predictions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

from veritaslab.media_alignment import strict_loads, sha

VERSION = 1
SHIFTS = (-100, 0, 100)
MIN_OVERLAP_MS = 60
MAX_SYNC_ERROR_MS = 100
MAX_FRAME_GAP_MS = 100
CLOCK_SCALE_RANGE = (0.95, 1.05)
CASE_FIELDS = {"id", "domain", "source_kind", "media_sha256", "speaker_id",
               "utterance", "gesture", "clocks", "review"}
DOMAINS = {"scripted", "game_object_description", "controlled", "interview", "trial"}
REVIEW_FIELDS = {"reviewer_ids", "speaker_verified", "question_verified",
                 "complete_answer_verified", "av_sync_verified", "shot_inventory_verified"}
SEGMENT_FIELDS = {"native_start_ms", "native_end_ms", "common_start_ms",
                  "common_end_ms", "error_bound_ms", "reviewed"}
CUE_FIELDS = {"speaker_id", "start_ms", "end_ms", "label", "evidence_ref"}
SPEECH_FIELDS = CUE_FIELDS | {"mode"}
GESTURE_FIELDS = CUE_FIELDS | {"frame_pts_ms", "track_verified", "single_target",
                               "occluded", "cut", "discontinuous", "confidence"}


def finite(x):
    return type(x) in (int, float) and abs(x) <= 1e9 and math.isfinite(x)


def span(a, b):
    return finite(a) and finite(b) and a < b


def identifier(x):
    return isinstance(x, str) and bool(x.strip()) and len(x) <= 512


def reviewer_id(x):
    return isinstance(x, str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,95}", x.casefold()) is not None and x==x.strip() and x.isascii()


def reviewer_token(x):
    return x.casefold()


def reviewed_ids(xs):
    return (isinstance(xs, list) and all(reviewer_id(s) for s in xs)
            and len(xs) >= 2 and len({reviewer_token(s) for s in xs}) == len(xs))


def boolfields(obj, names):
    return all(type(obj.get(k)) is bool for k in names)


def validate(case):
    if (not isinstance(case, dict) or set(case) != CASE_FIELDS or
        not identifier(case["id"]) or not identifier(case["speaker_id"]) or
        not isinstance(case["domain"], str) or case["domain"] not in DOMAINS or
        case["source_kind"] not in ("synthetic", "authorized_local")):
        raise ValueError("Malformed case")
    sha(case["media_sha256"])
    if (case["source_kind"] == "synthetic") != case["id"].startswith("SYNTHETIC_"):
        raise ValueError("Synthetic namespace mismatch")
    review = case["review"]
    if (not isinstance(review, dict) or set(review) != REVIEW_FIELDS or
        not isinstance(review["reviewer_ids"], list) or
        not all(reviewer_id(x) for x in review["reviewer_ids"]) or
        len(review["reviewer_ids"]) != len({reviewer_token(x) for x in review["reviewer_ids"]}) or
        not boolfields(review, REVIEW_FIELDS - {"reviewer_ids"})):
        raise ValueError("Invalid review record")
    for name, fields, labels in (
        ("utterance", SPEECH_FIELDS, {"affirm", "deny", "unknown"}),
        ("gesture", GESTURE_FIELDS, {"nod", "shake", "unknown"})
    ):
        cue = case[name]
        if cue is None:
            continue
        if (not isinstance(cue, dict) or set(cue) != fields or
            not span(cue["start_ms"], cue["end_ms"]) or
            not identifier(cue["speaker_id"]) or not identifier(cue["evidence_ref"]) or
            not isinstance(cue["label"], str) or cue["label"] not in labels):
            raise ValueError(f"Malformed {name}")
        if name == "utterance" and cue["mode"] not in (
            "explicit", "quotation", "double_negation", "backchannel", "uncertain"):
            raise ValueError("Unknown speech mode")
        if name == "gesture":
            if (not boolfields(cue, {"track_verified", "single_target", "occluded", "cut", "discontinuous"})
                or not finite(cue["confidence"]) or not 0 <= cue["confidence"] <= 1 or
                not isinstance(cue["frame_pts_ms"], list) or
                not all(finite(x) for x in cue["frame_pts_ms"])):
                raise ValueError("Malformed gesture quality")
    clocks = case["clocks"]
    if not isinstance(clocks, dict) or set(clocks) != {"speech", "gesture"}:
        raise ValueError("Expected both clocks")
    for segments in clocks.values():
        if not isinstance(segments, list):
            raise ValueError("Expected segment list")
        prior = None
        for seg in segments:
            if (not isinstance(seg, dict) or set(seg) != SEGMENT_FIELDS or
                not span(seg["native_start_ms"], seg["native_end_ms"]) or
                not span(seg["common_start_ms"], seg["common_end_ms"]) or
                not finite(seg["error_bound_ms"]) or seg["error_bound_ms"] < 0 or
                type(seg["reviewed"]) is not bool):
                raise ValueError("Invalid segment")
            if prior and (seg["native_start_ms"] < prior["native_end_ms"] or
                          seg["common_start_ms"] < prior["common_end_ms"]):
                raise ValueError("Overlapping or reversed segments")
            prior = seg


def project(cue, segments):
    """Never interpolate between independently reviewed uninterrupted segments."""
    for seg in segments:
        if seg["native_start_ms"] <= cue["start_ms"] < cue["end_ms"] <= seg["native_end_ms"]:
            if not seg["reviewed"] or seg["error_bound_ms"] > MAX_SYNC_ERROR_MS:
                return None, "clock_unreviewed_or_uncertain"
            scale = ((seg["common_end_ms"] - seg["common_start_ms"]) /
                     (seg["native_end_ms"] - seg["native_start_ms"]))
            if not CLOCK_SCALE_RANGE[0] <= scale <= CLOCK_SCALE_RANGE[1]:
                return None, "clock_scale_outside_frozen_bounds"
            base = seg["common_start_ms"]
            start, end = (base + (cue[k] - seg["native_start_ms"])*scale
                          for k in ("start_ms", "end_ms"))
            if not span(start, end):
                return None, "degenerate_common_clock_span"
            return {"start_ms": start, "end_ms": end,
                    "native_start_ms": cue["start_ms"], "native_end_ms": cue["end_ms"],
                    "evidence_ref": cue["evidence_ref"],
                    "error_bound_ms": seg["error_bound_ms"]}, None
    return None, "outside_segment_or_join_spanning"


def detect(case):
    validate(case)
    out = {"id": case["id"], "domain": case["domain"], "source_kind": case["source_kind"],
           "media_sha256": case["media_sha256"], "speaker_id": case["speaker_id"],
           "status": "abstain", "reason": None, "mismatch": None,
           "speech_span": None, "gesture_span": None, "alignment_confidence": None,
           "sensitivity": None}
    def abstain(reason):
        out["reason"] = reason
        return out
    review = case["review"]
    if not reviewed_ids(review["reviewer_ids"]) or not all(
        review[k] for k in REVIEW_FIELDS - {"reviewer_ids"}):
        return abstain("independent_speaker_question_answer_sync_or_shot_review_missing")
    s, g = case["utterance"], case["gesture"]
    if s is None or g is None:
        return abstain("missing_modality")
    if s["speaker_id"] != case["speaker_id"] or g["speaker_id"] != case["speaker_id"]:
        return abstain("wrong_speaker")
    if s["mode"] != "explicit" or s["label"] == "unknown":
        return abstain("ambiguous_semantics_" + s["mode"])
    if g["label"] == "unknown":
        return abstain("ambiguous_gesture")
    if (not g["track_verified"] or not g["single_target"] or g["occluded"] or
        g["cut"] or g["discontinuous"] or g["confidence"] < 0.8):
        return abstain("gesture_quality")
    pts = g["frame_pts_ms"]
    if (len(pts) < 3 or pts[0] > g["start_ms"] or pts[-1] < g["end_ms"] or
        any(not 0 < b-a <= MAX_FRAME_GAP_MS for a,b in zip(pts, pts[1:]))):
        return abstain("duplicate_discontinuous_or_sparse_frame_pts")
    a, reason = project(s, case["clocks"]["speech"])
    if reason:
        return abstain("speech_" + reason)
    b, reason = project(g, case["clocks"]["gesture"])
    if reason:
        return abstain("gesture_" + reason)
    # The physical supporting frames, including edges, must not cross a join.
    support = {"start_ms":pts[0], "end_ms":pts[-1], "evidence_ref":g["evidence_ref"]}
    support_proj, reason = project(support, case["clocks"]["gesture"])
    if reason:
        return abstain("gesture_frame_support_" + reason)
    scale=(support_proj["end_ms"]-support_proj["start_ms"])/(pts[-1]-pts[0])
    if any((end-start)*scale > MAX_FRAME_GAP_MS for start,end in zip(pts,pts[1:])):
        return abstain("mapped_frame_gap_too_large")
    out["speech_span"], out["gesture_span"] = a,b
    error = a["error_bound_ms"]+b["error_bound_ms"]
    out["alignment_confidence"] = {"reviewed": True, "combined_error_bound_ms": error,
                                   "kind": "bounded_review_not_probability"}
    direction = s["label"] == "affirm"
    mismatch = direction != (g["label"] == "nod")
    def shifted(delta):
        overlap = min(a["end_ms"], b["end_ms"]+delta)-max(a["start_ms"], b["start_ms"]+delta)
        return ("mismatch" if mismatch else "match") if overlap >= MIN_OVERLAP_MS else "abstain"
    # Conservative extremes combine declared error and fixed stress shifts.
    shifts = sorted(set(SHIFTS + (-error, error, -error+SHIFTS[0], error+SHIFTS[-1])))
    out["sensitivity"] = [{"shift_ms": d, "result": shifted(d)} for d in shifts]
    nominal = shifted(0)
    if nominal == "abstain":
        return abstain("insufficient_overlap")
    if any(v["result"] != nominal for v in out["sensitivity"]):
        return abstain("alignment_shift_sensitive")
    out.update(status="valid", mismatch=mismatch)
    return out


def predict_all(cases, scripted_rows=None, catalog_ids=None):
    """Bind scripted cases to DATA-06 reviewed scene geometry, not cue/narrative labels."""
    registry = {}
    if scripted_rows is not None:
        from veritaslab.scripted_scenes import validate_annotations
        validate_annotations(scripted_rows, catalog_ids)
        registry={r["id"]:r for r in scripted_rows}
    predictions=[]
    for case in cases:
        out=detect(case)
        if case["domain"]=="scripted" and (registry or case["source_kind"]=="authorized_local"):
            scene=registry.get(case["id"])
            reason=None
            if scene is None:
                reason="scripted_scene_not_reviewed"
            elif (scene["source_kind"]!=case["source_kind"] or
                  scene["actor_id"]!=case["speaker_id"] or
                  scene["timebase"]["media_sha256"]!=case["media_sha256"] or
                  scene["question_context"]["status"]!="reviewed"):
                reason="scripted_registry_identity_or_question_mismatch"
            elif any(s is not None and not (scene["start_ms"]<=s["start_ms"]<s["end_ms"]<=scene["end_ms"])
                     for s in (out["speech_span"],out["gesture_span"])):
                reason="scripted_span_outside_scene"
            if reason:
                out.update(status="abstain",reason=reason,mismatch=None,speech_span=None,
                           gesture_span=None,alignment_confidence=None,sensitivity=None)
        predictions.append(out)
    return predictions


def evaluate(cases, predictions, key_rows):
    """No label guessing: independent mismatch annotations, explicit unknowns."""
    if len(cases) != len(predictions):
        raise ValueError("Prediction count differs")
    case_by_id = {r["id"]:r for r in cases}
    if len(case_by_id) != len(cases):
        raise ValueError("Duplicate case")
    pred = {r["id"]:r for r in predictions}
    if set(pred) != set(case_by_id):
        raise ValueError("Prediction IDs differ")
    # IDs alone cannot bind a cached prediction to the correct recording and
    # speaker. Check provenance even for abstentions before counting coverage.
    provenance_fields = ("media_sha256", "speaker_id", "domain", "source_kind")
    for i, case in case_by_id.items():
        if any(field not in pred[i] or pred[i][field] != case[field]
               for field in provenance_fields):
            raise ValueError(f"Prediction provenance differs for case {i}")
    keys = {}
    for r in key_rows:
        if (not isinstance(r,dict) or set(r) != {"id","mismatch","reviewer_ids","evidence_ref"}
            or r["id"] in keys or r["id"] not in case_by_id or
            (r["mismatch"] is not None and type(r["mismatch"]) is not bool) or
            not identifier(r["evidence_ref"]) or not reviewed_ids(r["reviewer_ids"]) or
            {reviewer_token(x) for x in r["reviewer_ids"]} &
            {reviewer_token(x) for x in case_by_id[r["id"]]["review"]["reviewer_ids"]}):
            raise ValueError("Invalid or non-independent mismatch review key")
        keys[r["id"]]=r
    if set(keys)!=set(case_by_id):
        raise ValueError("Explicit key including unknowns required")
    by_domain={}
    for domain, kind in sorted({(r["domain"],r["source_kind"]) for r in cases}):
        ids=[i for i,r in case_by_id.items() if (r["domain"],r["source_kind"])==(domain,kind)]
        known=[i for i in ids if keys[i]["mismatch"] is not None]
        valid=[i for i in known if pred[i]["status"]=="valid"]
        tp=sum(pred[i]["mismatch"] and keys[i]["mismatch"] for i in valid)
        fp=sum(pred[i]["mismatch"] and not keys[i]["mismatch"] for i in valid)
        positives=sum(keys[i]["mismatch"] for i in known)
        ratio=lambda a,b:a/b if b else None
        by_domain[f"{kind}:{domain}"]={"n":len(ids),"reviewed_known":len(known),
            "unknown":len(ids)-len(known),"decided":len(valid),"coverage":ratio(len(valid),len(known)),
            "precision":ratio(tp,tp+fp),"recall_all_reviewed_mismatch":ratio(tp,positives),
            "correct":sum(pred[i]["mismatch"]==keys[i]["mismatch"] for i in valid),
            "error_ids":[i for i in valid if pred[i]["mismatch"]!=keys[i]["mismatch"]],
            "abstention_reasons":dict(Counter(pred[i]["reason"] for i in ids if pred[i]["status"]!="valid"))}
    return {"schema_version":VERSION,"endpoint":"observable_speech_gesture_disagreement",
        "scope":"No claim truth, emotion or intent inference", "groups":by_domain,
        "real_evaluation_status":"reviewed_local_metadata_only" if any(r["source_kind"]=="authorized_local" for r in cases) else "BLOCKED_NO_INDEPENDENT_REAL_MISMATCH_LABELS",
        "settings":{"stress_shifts_ms":list(SHIFTS),"minimum_overlap_ms":MIN_OVERLAP_MS,
                    "maximum_frame_gap_ms":MAX_FRAME_GAP_MS,"maximum_sync_error_ms":MAX_SYNC_ERROR_MS,
                    "clock_scale_range":list(CLOCK_SCALE_RANGE)}}


def read_lines(path):
    return [strict_loads(line) for line in Path(path).read_bytes().splitlines()]


def canonical(obj):
    return json.dumps(obj,sort_keys=True,allow_nan=False,ensure_ascii=True,separators=(",",":"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cases",type=Path,required=True)
    p.add_argument("--key",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--authorized-local-copy",action="store_true")
    p.add_argument("--scripted-scenes",type=Path)
    p.add_argument("--catalog",type=Path)
    args=p.parse_args()
    cases=read_lines(args.cases)
    if not cases or len({r.get("id") for r in cases})!=len(cases):
        raise ValueError("Empty or duplicate cases")
    if any(r.get("source_kind")!="synthetic" for r in cases) and not args.authorized_local_copy:
        raise ValueError("Real metadata requires authorized local copy")
    if bool(args.scripted_scenes)!=bool(args.catalog):
        raise ValueError("Scripted registry and catalog must be supplied together")
    if args.scripted_scenes:
        from veritaslab.scripted_scenes import load_catalog
        predictions=predict_all(cases,read_lines(args.scripted_scenes),load_catalog(args.catalog))
    else:
        predictions=predict_all(cases)
    raw="".join(canonical(r)+"\n" for r in predictions).encode()
    report=evaluate(cases,predictions,read_lines(args.key))
    report["input_sha256"]={"cases":hashlib.sha256(args.cases.read_bytes()).hexdigest(),
                            "key":hashlib.sha256(args.key.read_bytes()).hexdigest()}
    if args.scripted_scenes:
        report["input_sha256"].update(scripted_scenes=hashlib.sha256(args.scripted_scenes.read_bytes()).hexdigest(),
                                      catalog=hashlib.sha256(args.catalog.read_bytes()).hexdigest())
    report["predictions_sha256"]=hashlib.sha256(raw).hexdigest()
    args.output.mkdir(mode=0o700,parents=True,exist_ok=False)
    (args.output/"predictions.jsonl").write_bytes(raw)
    (args.output/"report.json").write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n")
    print(json.dumps(report,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
