"""Offline media provenance and caption-bound alignment, never a downloader.

A source pointer, a hash match, and a reviewed speech interval are distinct.
Caption matches are only candidates; they are not actual speaker/time reviews.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import re
import subprocess
import unicodedata
from urllib.parse import urlsplit
import wave

ROOT = Path(__file__).resolve().parents[1]
MEDIA = ROOT / "datasets/media-v1"
SHA = re.compile(r"[0-9a-f]{64}")
RIGHTS = {"user-authorized", "public-domain", "licensed"}


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def strict_loads(data):
    def pairs(xs):
        result = {}
        for key, value in xs:
            if key in result:
                raise ValueError(f"duplicate JSON key {key}")
            result[key] = value
        return result

    def reject(_):
        raise ValueError("nonfinite JSON value")
    parsed = json.loads(data, object_pairs_hook=pairs, parse_constant=reject)
    json.dumps(parsed, allow_nan=False, ensure_ascii=False).encode("utf-8")
    return parsed


def read_json(path):
    return strict_loads(Path(path).read_bytes())


def rows(path):
    return [strict_loads(line) for line in Path(path).read_bytes().splitlines()]


def public_url(s):
    if not isinstance(s, str):
        raise ValueError("invalid source URL")
    u = urlsplit(s)
    if u.scheme not in ("http", "https") or not u.hostname or u.username or u.password:
        raise ValueError("invalid public source URL")
    return s


def sha(s):
    if not isinstance(s, str) or not SHA.fullmatch(s):
        raise ValueError("invalid SHA-256")
    return s


def safe_basename(s):
    if (not isinstance(s, str) or s in ("", ".", "..")
            or "/" in s or "\\" in s or Path(s).name != s):
        raise ValueError("expected simple filename")
    return s


def legacy_expected(root):
    expected = {}
    for line in (root / "experiments/holmes/media.sha256").read_text().splitlines():
        h, name = line.split()
        name = safe_basename(name)
        if name in expected:
            raise ValueError("duplicate legacy media filename")
        expected[name] = sha(h)
    return expected


def validate_inventory(root=ROOT, media=MEDIA):
    root, media = Path(root), Path(media)
    try:
        report = _validate_inventory(root, media)
        committed = read_json(media / "inventory-report.json")
        if (not isinstance(committed, dict) or committed != report
                or any(type(value) is not int for value in committed.values())):
            raise ValueError("committed inventory report differs from recomputed report")
        return report
    except (KeyError, TypeError, OSError, InvalidOperation) as exc:
        raise ValueError("invalid or unavailable frozen inventory input") from exc


def _validate_inventory(root, media):
    m = read_json(media / "manifest.json")
    if m["schema_version"] != 1 or m["dataset_version"] != "v3.1":
        raise ValueError("wrong manifest version")
    paths = {
        "datasets/v3.1/key/evidence.jsonl", "datasets/v3.1/split.jsonl",
        "datasets/v3/source-audit/audit.jsonl", "experiments/holmes/media.sha256",
        "experiments/holmes/Holmes-Voice-Face-CPU/README.txt",
        "experiments/holmes/Holmes-Baseline/README.txt",
        *("experiments/holmes/Holmes-Voice-Face-CPU/" + stem + "-" + mode + ".csv"
          for stem in ("CNBC", "WSJ") for mode in ("separate", "sliding")),
        *("experiments/holmes/Holmes-Baseline/" + stem + ".csv"
          for stem in ("CNBC", "WSJ")),
    }
    if set(m["frozen_inputs"]) != paths:
        raise ValueError("wrong frozen input list")
    for path, h in m["frozen_inputs"].items():
        if digest(root / path) != sha(h):
            raise ValueError(f"frozen input mismatch: {path}")
    if m["historical_expected_sha256"] != legacy_expected(root):
        raise ValueError("historical checksum manifest mismatch")
    if {r["id"] for r in m["historical"]} != {"CNBC", "WSJ"} or len(m["historical"]) != 2:
        raise ValueError("wrong historical recording list")
    for record in m["historical"]:
        stem = record["id"]
        safe_basename(record["filename"])
        if record["filename"] != {"WSJ": "wsj.mkv", "CNBC": "c.mkv"}[stem] or record["filename"] not in m["historical_expected_sha256"]:
            raise ValueError("unknown historical source file")
        public_url(record["publisher_url"])
        public_url(record["archive_url"])
        if record["status"] != "historical_offsets_only" or record["verified_media"]:
            raise ValueError("historical offsets cannot establish fresh media verification")
        for mode in ("separate", "sliding"):
            p = root / "experiments/holmes/Holmes-Voice-Face-CPU" / f"{stem}-{mode}.csv"
            with p.open(newline="") as stream:
                targets = [row for row in csv.DictReader(stream) if row["role"] == "target"]
            # CSV retains 5 decimals, README may provide extra precision.
            if (len(targets) != 1 or
                abs(Decimal(targets[0]["start"]) - Decimal(record["historical_start_s"])) > Decimal("0.00001")
                or Decimal(targets[0]["duration"]) != Decimal(record["historical_duration_s"])):
                raise ValueError("historical target coordinate mismatch")
        with (root / "experiments/holmes/Holmes-Baseline" / f"{stem}.csv").open(newline="") as stream:
            targets = [row for row in csv.DictReader(stream) if row["role"] == "target"]
        if (len(targets) != 1 or
            Decimal(targets[0]["start_s"]) != Decimal(record["caption_start_s"]) or
            Decimal(targets[0]["end_s_exclusive"]) != Decimal(record["caption_end_s"])):
            raise ValueError("historical caption target mismatch")
    key = {r["id"]: r for r in rows(root / "datasets/v3.1/key/evidence.jsonl")}
    split = {r["id"]: r["split"] for r in rows(root / "datasets/v3.1/split.jsonl")}
    audit = {r["id"]: r for r in rows(root / "datasets/v3/source-audit/audit.jsonl")}
    if set(key) != set(split) or set(key) != set(audit):
        raise ValueError("frozen evidence, split and audit IDs differ")
    expected = {i: audit[i]["transcript_candidate_urls"] for i in key
                if split[i] == "development" and audit[i]["transcript_candidate_urls"]}
    candidates = rows(media / "development-candidates.jsonl")
    if len(candidates) != len(expected) or {r["id"] for r in candidates} != set(expected):
        raise ValueError("development candidate inventory differs from frozen audit")
    for candidate in candidates:
        i = candidate["id"]
        if (candidate["candidate_urls"] != expected[i] or
            candidate["review_url"] != key[i]["review_url"] or
            candidate["status"] != "unverified_candidate" or
            candidate["start_ms"] is not None or candidate["end_ms"] is not None):
            raise ValueError("candidate cannot be promoted or assigned exact offsets")
        for url in candidate["candidate_urls"]:
            public_url(url)
    target = m["government_candidate"]
    if target["id"] not in expected or target["approximate_seek_ms"] != 155000:
        raise ValueError("government candidate absent from development inventory")
    for name in ("official_event_url", "official_excerpt_url", "official_hearing_url",
                 "approximate_seek_source_url", "rights_reference_url"):
        public_url(target[name])
    if (target["status"] != "origin_confirmed_media_unverified"
            or target["start_ms"] is not None or target["end_ms"] is not None):
        raise ValueError("government candidate still lacks verified source bytes")
    return {"historical_recordings": 2, "historical_sha_entries": len(legacy_expected(root)),
            "historical_coordinate_rows_checked": 6, "development_cases": sum(s == "development" for s in split.values()),
            "development_candidates": len(candidates), "candidate_urls": sum(len(r["candidate_urls"]) for r in candidates),
            "publisher_origin_records_confirmed": 3, "recordings_verified": 0, "speech_intervals_verified": 0}


def verify_historical(directory, root=ROOT):
    try:
        directory = Path(directory).resolve(strict=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError("expected authorized media directory") from exc
    if not directory.is_dir():
        raise ValueError("expected authorized media directory")
    result = []
    for name, h in sorted(legacy_expected(root).items()):
        path = directory / name
        if path.is_symlink():
            raise ValueError("symlinked media input")
        if not path.exists():
            status = "missing"
        elif not path.is_file():
            raise ValueError("media path is not a regular file")
        else:
            status = "hash_match" if digest(path) == h else "hash_mismatch"
        result.append({"filename": name, "expected_sha256": h, "status": status})
    matches = sum(r["status"] == "hash_match" for r in result)
    return {"checks": result, "hash_matches": matches, "status": "hashes_verified" if matches == len(result) else "incomplete",
            "speech_intervals_verified": 0}


def positive_int(x):
    return type(x) is int and x > 0


def duration_ms(path):
    try:
        return _duration_ms(path)
    except (OSError, RuntimeError, subprocess.SubprocessError, KeyError, TypeError,
            InvalidOperation, wave.Error, EOFError) as exc:
        raise ValueError("cannot determine duration of local media file") from exc


def _duration_ms(path):
    path = Path(path).resolve(strict=True)
    if not path.is_file():
        raise ValueError("expected local media file")
    if path.suffix.casefold() == ".wav":
        with wave.open(str(path), "rb") as f:
            if f.getnframes() <= 0 or f.getframerate() <= 0:
                raise ValueError("empty WAV")
            return f.getnframes() * 1000 // f.getframerate()
    if path.suffix.casefold() not in {".mp4", ".mkv", ".mov", ".webm"}:
        raise ValueError("unsupported local media container")
    raw = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file",
                          "-show_entries", "format=duration", "-of", "json", str(path)],
                         capture_output=True, check=True, timeout=30).stdout
    seconds = Decimal(strict_loads(raw)["format"]["duration"])
    if not seconds.is_finite() or seconds <= 0:
        raise ValueError("invalid media duration")
    return int(seconds * 1000)


def tokens(text):
    if not isinstance(text, str):
        raise ValueError("expected transcript text")
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def align_caption(media_path, media_sha, cues_path, cues_sha, phrase_path, rights, target_track):
    """Match a unique contiguous phrase across explicitly labeled, timed cues.

    This yields cue boundaries, not word-accurate or independently reviewed times.
    No source text is emitted, no network access occurs, no truth labels are read.
    """
    if rights not in RIGHTS or not isinstance(target_track, str) or not target_track.strip():
        raise ValueError("explicit authorized rights basis and target track required")
    if digest(media_path) != sha(media_sha) or digest(cues_path) != sha(cues_sha):
        raise ValueError("pinned media or cue hash mismatch")
    duration = duration_ms(media_path)
    document = read_json(cues_path)
    if (not isinstance(document, dict) or set(document) != {"schema_version", "media_sha256", "cues"}
            or document.get("schema_version") != 1 or document.get("media_sha256") != media_sha
            or not isinstance(document["cues"], list)):
        raise ValueError("cue document is not bound to recording")
    phrase = tokens(Path(phrase_path).read_text(encoding="utf-8"))
    if not phrase:
        raise ValueError("empty phrase")
    chunks = []
    previous_end = 0
    # Cue timestamps are in the media's own coordinate system, [start, end).
    for cue in document["cues"]:
        if not isinstance(cue, dict) or set(cue) != {"start_ms", "end_ms", "track", "text"}:
            raise ValueError("unexpected cue fields")
        start, end = cue["start_ms"], cue["end_ms"]
        if (type(start) is not int or not positive_int(end) or
                not previous_end <= start < end <= duration or not isinstance(cue["track"], str)):
            raise ValueError("invalid or overlapping cue interval")
        # Do not align across a silent or unannotated gap > 1 second.
        if start - previous_end > 1000:
            chunks.append(None)
        previous_end = end
        chunk = tokens(cue["text"])
        if cue["track"] != target_track:
            chunks.append(None)
        else:
            chunks.extend((token, start, end) for token in chunk)
    found = []
    for n in range(len(chunks) - len(phrase) + 1):
        block = chunks[n:n + len(phrase)]
        if all(x is not None for x in block) and [x[0] for x in block] == phrase:
            found.append((block[0][1], block[-1][2]))
    matched = len(found) == 1
    return {"schema_version": 1, "media_sha256": media_sha, "cues_sha256": cues_sha,
            "phrase_sha256": digest(phrase_path), "duration_ms": duration,
            "rights_basis": rights, "target_track": target_track,
            "status": "caption_candidate" if matched else "ambiguous" if found else "not_found",
            "matches": len(found), "start_ms": found[0][0] if matched else None,
            "end_ms": found[0][1] if matched else None, "speech_interval_verified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate")
    verify = sub.add_parser("verify-historical")
    verify.add_argument("directory", type=Path)
    align = sub.add_parser("align-caption")
    for name in ("media", "cues", "phrase"):
        align.add_argument("--" + name, required=True, type=Path)
    align.add_argument("--media-sha256", required=True)
    align.add_argument("--cues-sha256", required=True)
    align.add_argument("--rights", choices=sorted(RIGHTS), required=True)
    align.add_argument("--target-track", required=True)
    args = parser.parse_args()
    if args.command == "validate":
        report = validate_inventory()
    elif args.command == "verify-historical":
        report = verify_historical(args.directory)
    else:
        report = align_caption(args.media, args.media_sha256, args.cues, args.cues_sha256,
                               args.phrase, args.rights, args.target_track)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    if report.get("status") in {"incomplete", "ambiguous", "not_found"}:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
