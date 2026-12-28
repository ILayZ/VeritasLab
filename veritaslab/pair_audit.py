"""Label-free pair comparability audit; emits aggregate metadata, never admissions."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re

SCHEMA = "veritaslab.pair-audit.v1"
FIELDS = {
    "clip_sha256", "source_key", "source_span_us", "clip_duration_us",
    "draft_word_count", "language", "target_span_us", "original_word_count",
    "source_interval_reviewed", "target_interval_reviewed",
    "original_text_reviewed", "comparability_key", "comparability_reviewed",
}
DIGESTS = {"clip_sha256", "source_key", "comparability_key"}
NUMBERS = {"clip_duration_us", "draft_word_count", "original_word_count"}
SPANS = {"source_span_us", "target_span_us"}
FLAGS = {
    "source_interval_reviewed", "target_interval_reviewed",
    "original_text_reviewed", "comparability_reviewed",
}


def _integer(value):
    return type(value) is int


def _span(value):
    return (
        isinstance(value, list) and len(value) == 2
        and all(_integer(v) for v in value)
        and 0 <= value[0] < value[1]
    )


def _digest(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _side(row):
    """Missing or null information stays unknown; malformed values are rejected."""
    if not isinstance(row, dict) or set(row) - FIELDS:
        raise ValueError("invalid audit side")
    result = {k: row.get(k) for k in FIELDS}
    for k in DIGESTS:
        if result[k] is not None and not _digest(result[k]):
            raise ValueError("invalid digest")
    for k in NUMBERS:
        v = result[k]
        if v is not None and (not _integer(v) or v <= 0):
            raise ValueError("invalid measurement")
    for k in SPANS:
        if result[k] is not None and not _span(result[k]):
            raise ValueError("invalid interval")
    for k in FLAGS:
        if result[k] is not None and type(result[k]) is not bool:
            raise ValueError("invalid review flag")
    language = result["language"]
    if language is not None:
        if not isinstance(language, str) or not language.strip():
            raise ValueError("invalid language")
        result["language"] = None if language.strip().lower() == "unknown" else language.strip().lower()
    return result


def within_caliper(a, b):
    """Inclusive 5/4 ratio using exact integer arithmetic, never rounded floats."""
    if a is None or b is None:
        return None
    if not all(_integer(v) and v > 0 for v in (a, b)):
        raise ValueError("nonpositive or nonintegral caliper input")
    return 4 * max(a, b) <= 5 * min(a, b)


def _screen(duration, words):
    if duration is None or words is None:
        return "unknown"
    if duration:
        return "both" if words else "duration_only"
    return "words_only" if words else "neither"


def _eq(a, b):
    return None if a is None or b is None else a == b


def _disjoint(a, b):
    return None if a is None or b is None else a[1] <= b[0] or b[1] <= a[0]


def _inside(a, b):
    return a is not None and b is not None and b[0] <= a[0] < a[1] <= b[1]


def _length(span):
    return None if span is None else span[1] - span[0]


def compare_pair(left, right):
    """Symmetric, label-free checks. A reviewed match is not sample eligibility."""
    a, b = _side(left), _side(right)
    preliminary_duration = within_caliper(a["clip_duration_us"], b["clip_duration_us"])
    preliminary_words = within_caliper(a["draft_word_count"], b["draft_word_count"])
    reasons = set()

    same_clip = _eq(a["clip_sha256"], b["clip_sha256"])
    if same_clip is None:
        reasons.add("clip_digest_unknown")
    elif same_clip:
        reasons.add("duplicate_clip")

    same_source = _eq(a["source_key"], b["source_key"])
    if same_source is None:
        reasons.add("source_unknown")
    elif not same_source:
        reasons.add("different_source")
    if a["source_span_us"] is None or b["source_span_us"] is None:
        reasons.add("source_interval_unknown")
    elif same_source is True and not _disjoint(a["source_span_us"], b["source_span_us"]):
        reasons.add("overlapping_source_intervals")

    for label, field in (
        ("source_interval_not_reviewed", "source_interval_reviewed"),
        ("target_interval_not_reviewed", "target_interval_reviewed"),
        ("original_text_not_reviewed", "original_text_reviewed"),
        ("comparability_not_reviewed", "comparability_reviewed"),
    ):
        if not all(side[field] is True for side in (a, b)):
            reasons.add(label)

    same_context = _eq(a["comparability_key"], b["comparability_key"])
    if same_context is None:
        reasons.add("comparability_key_unknown")
    elif not same_context:
        reasons.add("different_comparability_key")
    same_language = _eq(a["language"], b["language"])
    if same_language is None:
        reasons.add("language_unknown")
    elif not same_language:
        reasons.add("different_language")

    for side in (a, b):
        if side["target_span_us"] is None:
            reasons.add("target_interval_unknown")
        elif side["source_span_us"] is not None and not _inside(
            side["target_span_us"], side["source_span_us"]
        ):
            reasons.add("target_outside_source_interval")
    # Verified calipers observe the actual target span and the count in
    # original speech, never the container duration or draft transcript.
    vd = (
        within_caliper(_length(a["target_span_us"]), _length(b["target_span_us"]))
        if all(side["target_interval_reviewed"] is True for side in (a, b))
        else None
    )
    vw = (
        within_caliper(a["original_word_count"], b["original_word_count"])
        if all(side["original_text_reviewed"] is True for side in (a, b))
        else None
    )
    if vd is None:
        reasons.add("verified_duration_unknown")
    elif not vd:
        reasons.add("verified_duration_caliper")
    if vw is None:
        reasons.add("verified_original_words_unknown")
    elif not vw:
        reasons.add("verified_words_caliper")

    return {
        "preliminary_duration": preliminary_duration,
        "preliminary_words": preliminary_words,
        "preliminary_screen": _screen(preliminary_duration, preliminary_words),
        "verified_duration": vd,
        "verified_words": vw,
        "reviewed_comparability": not reasons,
        "blockers": sorted(reasons),
    }


def aggregate(data):
    """One aggregate with fixed labels; no input identities or inferred labels."""
    if not isinstance(data, dict) or set(data) != {"schema", "pairs"} or data["schema"] != SCHEMA:
        raise ValueError("invalid audit schema")
    pairs = data["pairs"]
    if not isinstance(pairs, list):
        raise ValueError("invalid pair list")
    preliminary = Counter({k: 0 for k in ("both", "duration_only", "words_only", "neither", "unknown")})
    blockers = Counter()
    seen_pairs = set()
    seen_clips = Counter()
    reviewed = duration_known = words_known = 0
    for pair in pairs:
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("invalid pair")
        a, b = map(_side, pair)
        digests = [a["clip_sha256"], b["clip_sha256"]]
        if all(v is not None for v in digests):
            key = tuple(sorted(digests))
            if key in seen_pairs:
                raise ValueError("repeated unordered pair")
            seen_pairs.add(key)
        seen_clips.update(set(v for v in digests if v is not None))
        result = compare_pair(a, b)
        preliminary[result["preliminary_screen"]] += 1
        blockers.update(result["blockers"])
        duration_known += result["verified_duration"] is not None
        words_known += result["verified_words"] is not None
        reviewed += result["reviewed_comparability"]
    return {
        "schema": "veritaslab.pair-audit.aggregate.v1",
        "candidate_pairs": len(pairs),
        "preliminary_screen_counts": dict(sorted(preliminary.items())),
        "verified_duration_pairs": duration_known,
        "verified_original_word_pairs": words_known,
        "reviewed_comparability_pairs": reviewed,
        "blocked_reviewed_pairs": len(pairs) - reviewed,
        "blockers_nonexclusive": dict(sorted(blockers.items())),
        "clips_in_multiple_candidate_pairs": sum(n > 1 for n in seen_clips.values()),
        "admission_evaluated": False,
        "independence_evaluated": False,
        "scored": False,
    }


def _unique_json_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("duplicate JSON field")
        result[key] = value
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_pairs", type=Path)
    args = parser.parse_args(argv)
    try:
        data = json.loads(args.private_pairs.read_bytes(), object_pairs_hook=_unique_json_object)
        report = aggregate(data)
    except (OSError, ValueError, TypeError, RecursionError):
        raise SystemExit("invalid private pair audit input") from None
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
