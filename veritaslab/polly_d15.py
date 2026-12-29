"""D-15: in-memory synthetic CSV adapter rehearsal, never real admission.

Fictional schemas deliberately include a SYNTH fixture marker and use only
reserved fixture.invalid sources. No path, network, real POLLY hash, model,
or contrast exists here. Structural receipt checks do not authenticate people.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import re
from typing import Iterable, Mapping

N_RECORDS = 148
MODE = "SYNTH-D15-CSV-REHEARSAL"
PROTOCOL_HEAD = "1e78788507928c4e89a12c47a13508ec6af6f70c"
PROTOCOL_SHA256 = "e7c4eac6986003ef913dab25678707706820ebcff4b53fa5b13950585ce732e9"
SCOPES = frozenset({"D-13", "M-13"})
SHA256 = re.compile(r"[0-9a-f]{64}")
RAW = ("fixture_tag", "subject_name", "video_url", "clip_start", "clip_end",
       "label", "verification_url", "fixture_note")
KEY = ("source_dataset_sha256", "source_logical_record")
DERIVED = KEY + RAW + ("claim_factuality_status", "clip_sha256")
MANIFEST = KEY + ("fixture_tag", "clip_sha256")
ROLES = ("executor_1", "executor_2", "independent_review", "written_scope_approval")


class Blocked(ValueError):
    """Fixed aggregate reason only. No raw fields or identifiers in errors."""


def _sha(data: bytes) -> str:
    if type(data) is not bytes:
        raise Blocked("in_memory_bytes_required")
    return hashlib.sha256(data).hexdigest()


def implementation_sha256() -> str:
    """Bind the receipt to the exact live implementation, not a version label."""
    try:
        # This is the module's own source, never an input/data path.
        return _sha(Path(__file__).read_bytes())
    except OSError:
        raise Blocked("implementation_source_unreadable") from None


def verify_candidate(protocol: bytes, protocol_head: str) -> None:
    if protocol_head != PROTOCOL_HEAD or type(protocol) is not bytes or _sha(protocol) != PROTOCOL_SHA256:
        raise Blocked("candidate_protocol_mismatch_re_review_required")


@dataclass(frozen=True)
class SyntheticCSV:
    original: bytes
    derived: bytes
    manifest: bytes

    def hashes(self) -> dict[str, str]:
        return {name: _sha(getattr(self, name)) for name in ("original", "derived", "manifest")}


def _verify_csv_grammar(text: str) -> None:
    """Reject malformed quoting even where Python csv.strict is permissive.

    Allow LF or CRLF record boundaries; single CR is allowed only in quoted
    content. Within quotes, escaped double quotes and embedded newlines are
    valid. No unchecked normalization is performed.
    """
    state = "start"
    i = 0
    while i < len(text):
        c = text[i]
        if state == "quoted":
            if c == '"':
                if i + 1 < len(text) and text[i + 1] == '"':
                    i += 2
                    continue
                state = "closed"
        elif c in "\r\n":
            if c == "\r":
                if i + 1 >= len(text) or text[i + 1] != "\n":
                    raise Blocked("invalid_csv_record_boundary")
                i += 1
            state = "start"
        elif c == ",":
            state = "start"
        elif c == '"':
            if state != "start":
                raise Blocked("invalid_csv_quote")
            state = "quoted"
        elif state == "closed":
            raise Blocked("invalid_csv_quote")
        else:
            state = "unquoted"
        i += 1
    if state == "quoted":
        raise Blocked("invalid_csv_quote")


def _parse(data: bytes, schema: tuple[str, ...]) -> list[dict[str, str]]:
    if type(data) is not bytes:
        raise Blocked("in_memory_bytes_required")
    try:
        text = data.decode("utf-8", errors="strict")
    except UnicodeError:
        raise Blocked("invalid_csv_encoding") from None
    if "\x00" in text:
        raise Blocked("invalid_csv_encoding")
    _verify_csv_grammar(text)
    try:
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        if tuple(next(reader, [])) != schema:
            raise Blocked("unexpected_csv_header")
        records = []
        for values in reader:
            if len(values) != len(schema) or not any(v.strip() for v in values):
                raise Blocked("empty_or_corrupt_csv_record")
            records.append(dict(zip(schema, values)))
            if len(records) > N_RECORDS:
                raise Blocked("unexpected_logical_record_count")
    except csv.Error:
        raise Blocked("corrupt_csv") from None
    if len(records) != N_RECORDS:
        raise Blocked("unexpected_logical_record_count")
    return records


def _encode(schema: tuple[str, ...], rows: Iterable[Mapping[str, str]]) -> bytes:
    buf = io.StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=schema, lineterminator="\r\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _fictional_raw(row: Mapping[str, str]) -> None:
    """Require artificial-domain schema throughout every logical row."""
    if not re.fullmatch(r"SYNTH-ROW-[0-9]{3}", row["fixture_tag"]):
        raise Blocked("non_synthetic_marker")
    if not re.fullmatch(r"SYNTH-PERSON-[0-9]{3}", row["subject_name"].strip()):
        raise Blocked("non_synthetic_subject")
    if not re.fullmatch(r"https://fixture\.invalid/SYNTH-VIDEO-[0-9]{3}", row["video_url"].strip()):
        raise Blocked("non_synthetic_source")
    if row["verification_url"].strip() not in ("", "https://fixture.invalid/SYNTH-EVIDENCE"):
        raise Blocked("non_synthetic_evidence")
    if not re.fullmatch(r'SYNTH-NOTE-[0-9]{3}(?:\r?\nSYNTH-SECOND-LINE, "quoted")?', row["fixture_note"]):
        raise Blocked("non_synthetic_note")
    if row["label"] not in ("F", "T"):
        raise Blocked("invalid_selection_label")
    # These are fictional timestamp strings, not parsed or normalized here.
    # Preserve edge whitespace exactly; the separate D-14 contrast owns time.
    for field in ("clip_start", "clip_end"):
        value = row[field].strip()
        if value not in ("", "SYNTH-INVALID-TIME") and not re.fullmatch(r"[0-9]+:[0-9]{2}(?::[0-9]{2})?", value):
            raise Blocked("non_synthetic_timestamp")


def _key(row: Mapping[str, str], raw_sha: str) -> tuple[str, int]:
    if row["source_dataset_sha256"] != raw_sha:
        raise Blocked("source_digest_key_mismatch")
    n = row["source_logical_record"]
    # Canonical, exact decimal form: no signs, prefixes, whitespace or re-numbering.
    if not re.fullmatch(r"[1-9][0-9]{0,2}", n) or not 1 <= int(n) <= N_RECORDS:
        raise Blocked("invalid_source_logical_record")
    return raw_sha, int(n)


def _index(rows, raw_sha):
    indexed = {}
    for row in rows:
        key = _key(row, raw_sha)
        if key in indexed:
            raise Blocked("duplicate_source_key")
        indexed[key] = row
    if len(indexed) != N_RECORDS:
        raise Blocked("source_key_not_bijective")
    return indexed


def _binding(bundle: SyntheticCSV, scope: str, protocol: bytes, protocol_head: str) -> dict:
    if type(bundle) is not SyntheticCSV:
        raise Blocked("in_memory_synthetic_bundle_required")
    if type(scope) is not str or scope not in SCOPES:
        raise Blocked("invalid_scope")
    verify_candidate(protocol, protocol_head)
    return {"mode": MODE, "scope": scope, "protocol_head": PROTOCOL_HEAD,
            "protocol_sha256": PROTOCOL_SHA256, "implementation_sha256": implementation_sha256(),
            "input_sha256": bundle.hashes()}


def _validate_receipt(bundle: SyntheticCSV, receipt: dict, scope: str, protocol: bytes, protocol_head: str) -> dict:
    expected = _binding(bundle, scope, protocol, protocol_head)
    if type(receipt) is not dict or set(receipt) != {"binding", "attestations"}:
        raise Blocked("missing_or_invalid_synthetic_receipt")
    if receipt["binding"] != expected:
        raise Blocked("receipt_binding_mismatch")
    attestations = receipt["attestations"]
    if type(attestations) is not dict or set(attestations) != set(ROLES):
        raise Blocked("missing_synthetic_attestation")
    refs, names = set(), set()
    for role, attestation in attestations.items():
        if type(attestation) is not dict or set(attestation) != {"name", "ref", "binding", "provenance", "access", "decision"}:
            raise Blocked("invalid_synthetic_attestation")
        if attestation["binding"] != expected:
            raise Blocked("attestation_binding_mismatch")
        name, ref = attestation["name"], attestation["ref"]
        if not all(type(v) is str and re.fullmatch(r"SYNTH-[A-Za-z0-9-]+", v) for v in (name, ref)):
            raise Blocked("non_synthetic_attestation")
        name, ref = name.casefold(), ref.casefold()
        if name in names or ref in refs:
            raise Blocked("non_independent_attestation")
        names.add(name)
        refs.add(ref)
        decision = {
            "executor_1": "MATCHED_FIXTURE",
            "executor_2": "MATCHED_FIXTURE",
            "independent_review": "SYNTHETIC_REVIEW_ONLY",
            "written_scope_approval": f"SYNTHETIC_{scope}_ONLY",
        }[role]
        if (attestation["provenance"] != "SYNTHETIC_KNOWN" or
                attestation["access"] != "SYNTHETIC_ACCESS_ONLY" or
                attestation["decision"] != decision):
            raise Blocked("unknown_provenance_access_or_scope")
    return expected


def validate_synthetic(bundle: SyntheticCSV, receipt: dict, *, scope: str,
                       protocol: bytes, protocol_head: str) -> dict:
    """Verify artificial logical rows and three input digests before handoff.

    Return aggregate-only receipt summary, not row keys, hashes, raw values,
    selection statistics, permission, or real input.
    """
    binding = _validate_receipt(bundle, receipt, scope, protocol, protocol_head)
    raw_sha = binding["input_sha256"]["original"]
    original = _parse(bundle.original, RAW)
    derived = _index(_parse(bundle.derived, DERIVED), raw_sha)
    manifest = _index(_parse(bundle.manifest, MANIFEST), raw_sha)
    original_keys = {(raw_sha, i) for i in range(1, N_RECORDS + 1)}
    if derived.keys() != original_keys or manifest.keys() != original_keys:
        raise Blocked("source_key_not_bijective")
    clip_hashes, fixture_tags = set(), set()
    # Keys originate only when reading the verified original's logical records.
    for number, row in enumerate(original, start=1):
        _fictional_raw(row)
        tag = row["fixture_tag"]
        if tag in fixture_tags:
            raise Blocked("duplicate_synthetic_fixture_tag")
        fixture_tags.add(tag)
        key = raw_sha, number
        d, m = derived[key], manifest[key]
        if any(d[field] != row[field] for field in RAW):
            raise Blocked("derived_original_field_mismatch")
        if d["claim_factuality_status"] != "U":
            raise Blocked("factuality_status_not_unknown")
        if m["fixture_tag"] != tag:
            raise Blocked("manifest_original_key_mismatch")
        clip = d["clip_sha256"]
        if not SHA256.fullmatch(clip) or clip != m["clip_sha256"] or clip in clip_hashes:
            raise Blocked("missing_duplicate_or_conflicting_clip_digest")
        # No clip bytes are ever read/hashed. This is a declared synthetic
        # fixture digest derived solely from a fictional text token. Keeping it
        # fixed also prevents cross-key substitution in both already fake inputs.
        if clip != _fixture_clip_digest(tag):
            raise Blocked("synthetic_fixture_clip_binding_mismatch")
        clip_hashes.add(clip)
    return {"status": "SYNTHETIC_CSV_REHEARSAL_ONLY", "scope": scope,
            "original_logical_records": N_RECORDS, "derived_logical_records": N_RECORDS,
            "manifest_logical_records": N_RECORDS, "bijective": True,
            "factuality_status_all": "U", "real_execution_authorized": False}


def _fixture_clip_digest(tag: str) -> str:
    return _sha(f"SYNTH-DECLARED-CLIP-{tag}".encode())


def synthetic_fixture() -> SyntheticCSV:
    """Generate fictional CSV bytes, including quoted multiline and edge spaces."""
    rows = []
    for n in range(1, N_RECORDS + 1):
        subject = f"SYNTH-PERSON-{(n+1)//2:03}"
        source = f"https://fixture.invalid/SYNTH-VIDEO-{(n+1)//2:03}"
        rows.append({
            "fixture_tag": f"SYNTH-ROW-{n:03}", "subject_name": f" \t{subject} " if n % 2 else subject,
            "video_url": f" {source}\t " if n % 2 else source,
            "clip_start": "" if n == 9 else "1:60" if n == 11 else " 1:00 " if n % 2 else "2:00",
            "clip_end": "SYNTH-INVALID-TIME" if n == 13 else "1:30" if n % 2 else " 2:30 ",
            "label": "F" if n % 2 else "T",
            "verification_url": " https://fixture.invalid/SYNTH-EVIDENCE " if n % 2 else "",
            "fixture_note": f'SYNTH-NOTE-{n:03}\r\nSYNTH-SECOND-LINE, "quoted"' if n == 7 else f"SYNTH-NOTE-{n:03}",
        })
    original = _encode(RAW, rows)
    raw_sha = _sha(original)
    derived, manifest = [], []
    for number, row in enumerate(rows, 1):
        key = {"source_dataset_sha256": raw_sha, "source_logical_record": str(number)}
        clip = _fixture_clip_digest(row["fixture_tag"])
        derived.append({**key, **row, "claim_factuality_status": "U", "clip_sha256": clip})
        manifest.append({**key, "fixture_tag": row["fixture_tag"], "clip_sha256": clip})
    return SyntheticCSV(original, _encode(DERIVED, derived), _encode(MANIFEST, manifest))


def synthetic_receipt(bundle: SyntheticCSV, *, scope: str, protocol: bytes, protocol_head: str) -> dict:
    """Fictional receipt generator; cannot attest real access or permissions."""
    import copy
    binding = _binding(bundle, scope, protocol, protocol_head)
    decisions = ("MATCHED_FIXTURE", "MATCHED_FIXTURE", "SYNTHETIC_REVIEW_ONLY", f"SYNTHETIC_{scope}_ONLY")
    return {"binding": binding, "attestations": {
        role: {"name": f"SYNTH-REVIEWER-{i}", "ref": f"SYNTH-RECEIPT-{i}",
               "binding": copy.deepcopy(binding), "provenance": "SYNTHETIC_KNOWN",
               "access": "SYNTHETIC_ACCESS_ONLY", "decision": decision}
        for i, (role, decision) in enumerate(zip(ROLES, decisions), start=1)
    }}
