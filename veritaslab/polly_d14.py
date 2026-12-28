"""D-14: separate synthetic-only admission rehearsal for D-13 (A-14 candidate).

No real-data CLI or API is enabled. Receipt checks are structural rehearsals,
not authentication or a substitute for C-07 and written admission.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from math import comb
from pathlib import Path
import re
import unicodedata
from urllib.parse import parse_qs, urlsplit

PROTOCOL_HEAD = "1e78788507928c4e89a12c47a13508ec6af6f70c"
PROTOCOL_SHA256 = "e7c4eac6986003ef913dab25678707706820ebcff4b53fa5b13950585ce732e9"
OFFICIAL_DATASET_SHA256 = "5cb2ea3fc9d47ed4e2d4c1b232ffafd0f75a155866636a78a58d024c1b5cd12c"
NUMPY_VERSION = "2.3.5"
SEED = 20261228
RESAMPLES = 10000
HEX = re.compile(r"[0-9a-f]{64}")
TIME = re.compile(r"[0-9]+:[0-5][0-9](?::[0-5][0-9])?")
VIDEO = re.compile(r"[A-Za-z0-9_-]{11}")
FIELDS = {"row_key", "subject_name", "video_url", "clip_start", "clip_end", "label", "verification_url"}
ROLES = ("executor_1", "executor_2", "c07_reviewer", "admission_author", "independence_reviewer")


class Blocked(ValueError):
    """Fixed aggregate reason only; do not expose private input in errors."""


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def implementation_sha256() -> str:
    try:
        return sha(Path(__file__).read_bytes())
    except OSError:
        raise Blocked("implementation_source_unreadable") from None


def verify_candidate(protocol: bytes, head: str) -> None:
    if head != PROTOCOL_HEAD or sha(protocol) != PROTOCOL_SHA256:
        raise Blocked("candidate_protocol_mismatch_re_review_required")


def parse_time(value: str) -> int | None:
    value = value.strip()
    if not TIME.fullmatch(value):
        return None
    result = 0
    for part in value.split(":"):
        # Avoid Python's max-digit conversion limit on otherwise valid fields.
        # First field may be arbitrarily large under the A-14 grammar.
        number = 0
        for digit in part:
            number = number * 10 + int(digit)
        result = result * 60 + number
    return result


def youtube_id(value: str) -> str | None:
    value = value.strip()
    if not value.isascii() or any(ord(c) <= 32 or ord(c) == 127 for c in value) or "\\" in value:
        return None
    try:
        p = urlsplit(value)
        if p.scheme not in {"http", "https"} or not p.hostname:
            return None
        # Exact ASCII authority, excluding credentials, colon (even empty port),
        # lookalike domains and unusual ambiguous authority syntax.
        h = p.hostname.lower()
        if p.netloc.lower() != h:
            return None
        h = h.removeprefix("www.")
        query = parse_qs(p.query, keep_blank_values=True, max_num_fields=100)
        if set(query) & {"url", "u", "redirect", "q", "next", "continue", "redirect_url"}:
            return None
        if "v=" in p.fragment or "http" in p.fragment.lower():
            return None
        # Reject malformed percent escapes; neither paths nor IDs are decoded.
        if re.search(r"%(?![0-9A-Fa-f]{2})", p.query):
            return None
        if h in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
            if p.path == "/watch":
                vs = query.get("v", [])
                if len(vs) != 1 or not re.search(r"(?:^|&)v=[A-Za-z0-9_-]{11}(?:&|$)", p.query):
                    return None
                vid = vs[0]
            else:
                m = re.fullmatch(r"/(?:shorts|live|embed)/([A-Za-z0-9_-]{11})", p.path)
                if not m or "v" in query:
                    return None
                vid = m[1]
        elif h == "youtube-nocookie.com":
            m = re.fullmatch(r"/embed/([A-Za-z0-9_-]{11})", p.path)
            if not m or "v" in query:
                return None
            vid = m[1]
        elif h == "youtu.be":
            m = re.fullmatch(r"/([A-Za-z0-9_-]{11})", p.path)
            if not m or "v" in query:
                return None
            vid = m[1]
        else:
            return None
        return vid if VIDEO.fullmatch(vid) else None
    except (ValueError, UnicodeError):
        return None


def synthetic_video_url(value: str) -> bool:
    """Permit empty, reserved .invalid domains, or marked fictional YouTube IDs.

    Marked IDs are exactly SYNTH + six digits. This strict rehearsal boundary
    is distinct from A-14's broader canonical YouTube identity parser; it is
    never used as evidence that any actual source or person is independent.
    """
    value = value.strip()
    if not value:
        return True
    canonical = youtube_id(value)
    if canonical is not None:
        return bool(re.fullmatch(r"SYNTH[0-9]{6}", canonical))
    try:
        if not value.isascii() or any(ord(c) <= 32 or ord(c) == 127 for c in value) or "\\" in value:
            return False
        p = urlsplit(value)
        host = p.hostname
        return bool(p.scheme in {"http", "https"} and host
                    and host.endswith(".invalid") and p.netloc.lower() == host
                    and re.fullmatch(r"[a-z0-9-]+(?:\.[a-z0-9-]+)+", host))
    except (ValueError, UnicodeError):
        return False


@dataclass(frozen=True)
class SyntheticBundle:
    dataset: bytes
    derived: bytes
    manifest: bytes

    def hashes(self) -> dict[str, str]:
        return {key: sha(getattr(self, key)) for key in ("dataset", "derived", "manifest")}


def _decode(data: bytes) -> list[dict]:
    # Refuse duplicate JSON object keys rather than silently accepting collisions.
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise Blocked("duplicate_input_key")
            result[key] = value
        return result

    try:
        rows = json.loads(data, object_pairs_hook=unique)
    except (UnicodeError, json.JSONDecodeError):
        raise Blocked("invalid_synthetic_json") from None
    if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
        raise Blocked("invalid_synthetic_rows")
    return rows


def _index(rows, fields):
    result = {}
    for row in rows:
        if set(row) != fields or not all(isinstance(v, str) for v in row.values()):
            raise Blocked("unexpected_input_schema")
        key = row["row_key"]
        if not key.startswith("SYNTH-") or key in result:
            raise Blocked("non_synthetic_or_duplicate_row_key")
        result[key] = row
    return result


def validate_receipt(bundle: SyntheticBundle, receipt: dict, protocol: bytes, head: str) -> str:
    """Bind all synthetic receipt claims to exact bytes; no real path exists."""
    verify_candidate(protocol, head)
    expected = {
        "scope": "D-13",
        "mode": "SYNTHETIC_REHEARSAL_ONLY",
        "protocol_head": PROTOCOL_HEAD,
        "protocol_sha256": PROTOCOL_SHA256,
        "implementation_sha256": implementation_sha256(),
        "synthetic_input_sha256": bundle.hashes(),
    }
    if not isinstance(receipt, dict) or set(receipt) != {"binding", "attestations"}:
        raise Blocked("missing_or_invalid_receipt")
    if receipt["binding"] != expected:
        raise Blocked("receipt_binding_mismatch")
    attestations = receipt["attestations"]
    if not isinstance(attestations, dict) or set(attestations) != set(ROLES):
        raise Blocked("missing_attestations")
    people, refs = set(), set()
    for role in ROLES:
        a = attestations[role]
        if not isinstance(a, dict) or set(a) != {"name", "ref", "binding", "decision", "review_basis"}:
            raise Blocked("invalid_attestation")
        if a["binding"] != expected:
            raise Blocked("attestation_binding_mismatch")
        name, ref = a["name"], a["ref"]
        if not all(isinstance(v, str) and v.startswith("SYNTH-") and v.strip() == v
                   and len(v) > 6 for v in (name, ref)):
            raise Blocked("attestation_not_synthetic")
        name, ref = name.casefold(), ref.casefold()
        if name in people or ref in refs:
            raise Blocked("non_independent_attestation")
        people.add(name)
        refs.add(ref)
        decision = a["decision"]
        basis = "LABEL_BLIND_PERSON_AND_SOURCE_METADATA" if role == "independence_reviewer" else "SYNTHETIC_PROVENANCE_SCOPE_AND_BYTES"
        if a["review_basis"] != basis:
            raise Blocked("review_basis_mismatch")
        required = {"executor_1": "MATCHED_PROVENANCE_ACCESS_RIGHTS",
                    "executor_2": "MATCHED_PROVENANCE_ACCESS_RIGHTS",
                    "c07_reviewer": "SYNTHETIC_APPROVAL",
                    "admission_author": "SYNTHETIC_WRITTEN_ADMISSION"}
        if role in required and decision != required[role]:
            raise Blocked("access_provenance_or_approval_unconfirmed")
        if role == "independence_reviewer" and decision not in ("CONFIRMED", "UNKNOWN", "FAILED"):
            raise Blocked("invalid_independence_decision")
    return attestations["independence_reviewer"]["decision"]


def _verify_rows(bundle):
    raw = _index(_decode(bundle.dataset), FIELDS)
    derived = _index(_decode(bundle.derived), FIELDS | {"claim_factuality_status", "clip_sha256"})
    manifest = _index(_decode(bundle.manifest), {"row_key", "clip_sha256"})
    if raw.keys() != derived.keys() or raw.keys() != manifest.keys():
        raise Blocked("input_manifest_not_one_to_one")
    hashes = set()
    for k, row in derived.items():
        if any(row[f] != raw[k][f] for f in FIELDS):
            raise Blocked("derived_input_mismatch")
        if row["claim_factuality_status"] != "U" or row["label"] not in ("F", "T"):
            raise Blocked("invalid_selection_or_factuality_status")
        if not (row["subject_name"].strip().startswith("SYNTH-") or not row["subject_name"].strip()):
            raise Blocked("real_data_disabled")
        if not synthetic_video_url(row["video_url"]):
            raise Blocked("non_synthetic_video_source")
        h = row["clip_sha256"]
        if not HEX.fullmatch(h) or h != manifest[k]["clip_sha256"] or h in hashes:
            raise Blocked("missing_duplicate_or_conflicting_clip_hash")
        hashes.add(h)
    return list(derived.values())


def _summary(scores):
    count = Counter(scores)
    n = len(scores)
    return {"N": n, "F_later": count[1], "F_earlier": count[0],
            "ties": count[0.5], "contrast": ((count[1] - count[0]) / (2*n) if n else None)}


def _inference(scores, blocked):
    if blocked or not scores:
        return {"bootstrap_ci_95": None, "exact_sign_p": None}
    import numpy as np
    if np.__version__ != NUMPY_VERSION:
        raise Blocked("numpy_version_mismatch")
    n = len(scores)
    idx = np.random.default_rng(SEED).integers(0, n, size=(RESAMPLES, n))
    draws = np.asarray(scores, dtype=float)[idx].mean(axis=1) - 0.5
    later = scores.count(1)
    earlier = scores.count(0)
    nonzero = later + earlier
    p = min(1., 2 * sum(comb(nonzero, k) for k in range(min(later, earlier)+1)) / 2**nonzero) if nonzero else None
    return {"bootstrap_ci_95": [float(x) for x in np.percentile(draws, [2.5, 97.5], method="linear")],
            "exact_sign_p": p}


def _primary_decision(p: float | None, contrast: float | None) -> str:
    """A-14: exclusive exact-sign test decision, never the CI or sensitivity."""
    if p is None:
        return "DESCRIPTIVE_ONLY"
    if p > 0.05:
        return "INSUFFICIENT_EVIDENCE_OF_SHIFT"
    if contrast is None or contrast == 0:
        raise Blocked("inconsistent_primary_decision")
    return "SHIFT_F_LATER" if contrast > 0 else "SHIFT_F_EARLIER"


def _describe_interval(interval: list[float] | None) -> str:
    if interval is None:
        return "UNAVAILABLE"
    if interval[0] == interval[1]:
        return "UNINFORMATIVE_DEGENERATE"
    return "DESCRIPTIVE_ONLY"


def analyze_synthetic(bundle: SyntheticBundle, receipt: dict, *, protocol: bytes,
                      protocol_head: str) -> dict:
    """Only marked fictional JSON fixtures; no real CSV/manifest loading."""
    if not isinstance(bundle, SyntheticBundle):
        raise Blocked("real_data_disabled")
    independence = validate_receipt(bundle, receipt, protocol, protocol_head)
    rows = _verify_rows(bundle)
    subjects = defaultdict(list)
    verification = {label: {"present": 0, "absent": 0} for label in ("F", "T")}
    for row in rows:
        subject = row["subject_name"].strip()
        if subject:
            subjects[subject].append(row)
        verification[row["label"]]["present" if row["verification_url"].strip() else "absent"] += 1
    pairs = []
    blockers = set()
    if independence != "CONFIRMED":
        blockers.add("independence_" + independence.lower())
    sources = set()
    normalized_subjects = set()
    for subject, group in subjects.items():
        if len(group) != 2 or {r["label"] for r in group} != {"F", "T"}:
            continue
        f, t = sorted(group, key=lambda x: x["label"])
        literal = f["video_url"].strip()
        if not literal or literal != t["video_url"].strip():
            continue
        # Inspect structural pairs before time filtering, not only surviving pairs.
        normalized_subject = " ".join(unicodedata.normalize("NFKC", subject).casefold().split())
        if normalized_subject in normalized_subjects:
            blockers.add("possible_repeated_person")
        normalized_subjects.add(normalized_subject)
        source = youtube_id(literal)
        if source is None:
            blockers.add("unresolved_recording_identity")
        elif source in sources:
            blockers.add("repeated_recording_identity")
        else:
            sources.add(source)
        pairs.append((tuple(sorted((f["clip_sha256"], t["clip_sha256"]))), f, t))
    pairs.sort(key=lambda pair: pair[0])
    if len({key[0] for key, _, _ in pairs}) != len(pairs):
        raise Blocked("equal_minimum_clip_hash")
    primary, end, sep = [], [], []
    for _, f, t in pairs:
        fs, ts = parse_time(f["clip_start"]), parse_time(t["clip_start"])
        if fs is None or ts is None:
            continue
        score = 1 if fs > ts else 0 if fs < ts else 0.5
        primary.append(score)
        fe, te = parse_time(f["clip_end"]), parse_time(t["clip_end"])
        if fe is None or te is None or fe <= fs or te <= ts:
            continue
        end.append(score)
        if fe <= ts or te <= fs:
            sep.append(score)
    if not primary:
        blockers.add("no_primary_pairs")
    primary_summary = _summary(primary)
    inference = _inference(primary, blockers)
    decision = _primary_decision(inference["exact_sign_p"], primary_summary["contrast"])
    inference["bootstrap_ci_status"] = _describe_interval(inference["bootstrap_ci_95"])
    inference["bootstrap_ci_independence_caveat"] = (
        "Person matching using only metadata may be erroneous; "
        "recording independence also requires documented label-blind review."
    )
    return {
        "status": "SYNTHETIC_ONLY_REAL_D13_BLOCKED",
        "raw_label_is_ground_truth": False,
        "claim_factuality_status_all": "U",
        "total_rows": len(rows),
        "structural_pairs": len(pairs),
        "pairing_excluded_rows": len(rows) - 2*len(pairs),
        "invalid_start_pairs": len(pairs) - len(primary),
        "invalid_end_pairs": len(primary) - len(end),
        "overlap_pairs": len(end) - len(sep),
        "primary": primary_summary,
        "valid_end": _summary(end),
        "nonoverlap": _summary(sep),
        "independence_status": independence,
        "inference_blockers": sorted(blockers),
        "primary_inference": inference,
        "primary_decision": decision,
        "primary_decision_rule": "EXACT_TWO_SIDED_SIGN_TEST_P_LE_0_05",
        "primary_decision_note": "Insufficient evidence does not establish absence of shift.",
        "verification_url_presence_all_rows": verification,
    }


def _bytes(rows):
    return json.dumps(rows, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def make_bundle(rows):
    """Test fixture factory, not a real-data reader; strict validation precedes scoring."""
    raw, manifest, derived = [], [], []
    for row in rows:
        raw.append({k: row[k] for k in FIELDS})
        manifest.append({"row_key": row["row_key"], "clip_sha256": row["clip_sha256"]})
        derived.append({**row, "claim_factuality_status": "U"})
    return SyntheticBundle(_bytes(raw), _bytes(derived), _bytes(manifest))


def demo_rows():
    rows = []
    for i, starts, ends in [(1, ("2:00", "1:00"), ("2:20", "2:00")),
                            (2, ("60:00", "1:00:00"), ("60:20", "1:00:20")),
                            (3, ("1:00", "2:00"), ("0:59", "2:20")),
                            (4, ("1:60", "2:00"), ("2:20", "2:30"))]:
        for label, start, end in zip(("F", "T"), starts, ends):
            key = f"SYNTH-{i}-{label}"
            rows.append({"row_key": key, "subject_name": f"SYNTH-PERSON-{i}",
                         "video_url": f"https://youtu.be/SYNTH00000{i}",
                         "clip_start": start, "clip_end": end, "label": label,
                         "verification_url": "SYNTH-URL" if label == "F" else "",
                         "clip_sha256": sha(key.encode())})
    return rows


def synthetic_receipt(bundle, independence="CONFIRMED"):
    binding = {"scope": "D-13", "mode": "SYNTHETIC_REHEARSAL_ONLY",
               "protocol_head": PROTOCOL_HEAD, "protocol_sha256": PROTOCOL_SHA256,
               "implementation_sha256": implementation_sha256(),
               "synthetic_input_sha256": bundle.hashes()}
    decisions = ["MATCHED_PROVENANCE_ACCESS_RIGHTS", "MATCHED_PROVENANCE_ACCESS_RIGHTS",
                 "SYNTHETIC_APPROVAL", "SYNTHETIC_WRITTEN_ADMISSION", independence]
    return {"binding": binding, "attestations": {
        role: {"name": f"SYNTH-PERSON-{i}", "ref": f"SYNTH-RECEIPT-{i}",
               "binding": binding.copy(), "decision": decision,
               "review_basis": "LABEL_BLIND_PERSON_AND_SOURCE_METADATA" if role == "independence_reviewer" else "SYNTHETIC_PROVENANCE_SCOPE_AND_BYTES"}
        for i, (role, decision) in enumerate(zip(ROLES, decisions))}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", choices=["demo"], required=True)
    parser.add_argument("--protocol", type=Path, required=True, help="Exact candidate protocol file")
    parser.add_argument("--protocol-head", required=True, choices=[PROTOCOL_HEAD])
    args = parser.parse_args(argv)
    bundle = make_bundle(demo_rows())
    try:
        result = analyze_synthetic(bundle, synthetic_receipt(bundle),
                                   protocol=args.protocol.read_bytes(), protocol_head=args.protocol_head)
    except (Blocked, OSError):
        parser.exit(2, "D-14 admission blocked. Exact candidate and synthetic inputs required.\n")
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
