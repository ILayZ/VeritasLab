"""Private, offline MU3D intake. Instructed-condition labels are not factuality.

The original protected workbook is not distributed with this project. A reviewed
four-column CSV export is a deliberately narrow interface to that workbook.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import hmac
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys

VERSION = "mu3d-intake-v1"
DOMAIN = "mu3d"
SCOPE = "instructed_deception"
COLUMNS = ("source_speaker_id", "veracity", "emotional_valence", "relative_path")
CONDITIONS = tuple((v, e) for v in ("truth", "lie") for e in ("positive", "negative"))
SPLITS = (("development", 48), ("validation", 16), ("test", 16))
VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".m4v",
                  ".webm", ".mpg", ".mpeg", ".mts"}
SPEAKER_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")


def private_path(value):
    """Reject paths in a Git checkout, including symlink-resolved ancestors."""
    path = Path(value).expanduser().resolve()
    for part in (path, *path.parents):
        if (part / ".git").exists() or (part / ".git").is_symlink():
            raise ValueError("MU3D intake must stay outside Git worktrees")
    return path


def file_hash(path):
    if not path.is_file():
        raise ValueError("Expected a regular local file")
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            size += len(chunk)
            digest.update(chunk)
    return digest.hexdigest(), size


def identifier(key, namespace, *parts):
    message = json.dumps([VERSION, namespace, *parts], separators=(",", ":")).encode()
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def valid_media_path(value):
    path = PurePosixPath(value)
    return (bool(value) and not path.is_absolute()
            and not any(c in value for c in ("\\", ":", "\x00"))
            and all(part not in ("", ".", "..") for part in value.split("/"))
            and path.suffix.lower() in VIDEO_SUFFIXES)


def read_codebook(data):
    """Read an explicit normalization of an authorized codebook, no guessing."""
    if len(data) > 4 * 1024 * 1024:
        raise ValueError("Normalized CSV exceeds size limit")
    try:
        table = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), strict=True)
        if tuple(next(table, ())) != COLUMNS:
            raise ValueError("Codebook CSV header must match the documented contract")
        # No unreviewed columns, transcripts, demographics or ratings are ingested.
        rows = list(enumerate(table, start=2))
    except (UnicodeError, csv.Error):
        raise ValueError("Invalid UTF-8 CSV codebook") from None
    if len(rows) > 1000:
        raise ValueError("Too many codebook rows")
    return rows


def encoded_rows(rows):
    return "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n"
                   for r in rows).encode("utf-8")


def exclusive_write(path, data):
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "wb") as file:
        file.write(data)


def intake(*, codebook, media_root, key_file, output, mode,
           original_codebook=None, ethics_approved=False):
    """Return private aggregate audit. Emit benchmark files only on complete intake.

    Authorization is a caller declaration, not something software can verify.
    Real structural checks cannot by themselves verify codebook mapping or media
    labels/alignment. Caller must independently review those and record sign-off.
    """
    if mode not in ("synthetic", "authorized_local_copy"):
        raise ValueError("Declare synthetic fixture or owner-authorized local copy")
    codebook, media_root, key_file, output = map(
        private_path, (codebook, media_root, key_file, output))
    if mode == "authorized_local_copy" and original_codebook is None:
        raise ValueError("Authorized intake requires the original local workbook")
    if mode == "authorized_local_copy" and ethics_approved is not True:
        raise ValueError("Real data requires formal ethics-board approval")
    if mode == "synthetic" and (original_codebook is not None or ethics_approved):
        raise ValueError("Synthetic mode cannot declare real-data approvals or workbook")

    original_codebook = private_path(original_codebook) if original_codebook else None
    if not media_root.is_dir() or output == media_root or output.is_relative_to(media_root):
        raise ValueError("Expected separate existing media root and new private output")
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Expected new output directory with existing parent")
    if not key_file.is_file():
        raise ValueError("Expected local key file")
    if os.name == "posix" and key_file.stat().st_mode & 0o077:
        raise ValueError("Key file permissions must exclude group and other users")
    key = key_file.read_bytes()
    if len(key) != 32:
        raise ValueError("Key file must contain exactly 32 private random bytes")

    original_sha = None
    if original_codebook:
        if original_codebook == codebook or original_codebook.suffix.lower() not in (".xlsx", ".xls", ".xlsm"):
            raise ValueError("Original workbook must be distinct from the normalized CSV")
        original_sha, workbook_bytes = file_hash(original_codebook)
        if workbook_bytes == 0:
            raise ValueError("Original workbook is empty")
    data = codebook.read_bytes()
    rows = read_codebook(data)
    issues = []
    observed = defaultdict(list)
    speaker_spellings = {}
    ambiguous_speakers = set()
    paths = {}
    digests = {}
    valid_records = []
    count = Counter()

    def issue(kind, **details):
        count[kind] += 1
        issues.append({"reason": kind, **details})

    for number, row in rows:
        if len(row) != 4:
            issue("invalid_columns", row=number)
            continue
        speaker, veracity, valence, relative = row
        if not SPEAKER_PATTERN.fullmatch(speaker):
            issue("invalid_speaker_id", row=number)
            continue
        # The identifier contract is ASCII. Case variants must be reviewed,
        # never silently merged or allocated independently to different splits.
        folded = speaker.casefold()
        first_speaker, first_row = speaker_spellings.setdefault(folded, (speaker, number))
        if speaker != first_speaker and folded not in ambiguous_speakers:
            issue("ambiguous_speaker_id", row=number, first_row=first_row)
            ambiguous_speakers.add(folded)
        if (veracity, valence) not in CONDITIONS:
            issue("invalid_condition", row=number)
            continue
        case_id = "MUC-" + identifier(key, "case", speaker, veracity, valence)
        public_speaker = "MUS-" + identifier(key, "speaker", speaker)
        condition = (veracity, valence)
        if condition in observed[speaker]:
            issue("duplicate_condition", row=number, id=case_id)
        observed[speaker].append(condition)
        if not valid_media_path(relative):
            issue("invalid_media_path", row=number, id=case_id)
            continue
        candidate = media_root / relative
        media_path = candidate.resolve()
        if not media_path.is_relative_to(media_root) or media_path != candidate:
            issue("unsafe_media_path", row=number, id=case_id)
            continue
        if media_path in paths:
            issue("duplicate_media_path", row=number, id=case_id, first_id=paths[media_path])
        paths[media_path] = case_id
        if not media_path.is_file():
            issue("missing_media_file", row=number, id=case_id)
            continue
        # A Git worktree nested inside the media root could expose private files.
        try:
            private_path(media_path)
        except ValueError:
            issue("media_in_git", row=number, id=case_id)
            continue
        digest, size = file_hash(media_path)
        if size == 0:
            issue("empty_media_file", row=number, id=case_id)
            continue
        if digest in digests:
            issue("duplicate_media_content", row=number, id=case_id, first_id=digests[digest])
        digests[digest] = case_id
        valid_records.append((speaker, public_speaker, case_id, veracity, valence, relative, digest, size))

    if len(observed) != 80:
        issue("speaker_count_mismatch", expected=80, observed=len(observed))
    if len(rows) != 320:
        issue("row_count_mismatch", expected=320, observed=len(rows))
    for speaker, conditions in sorted(observed.items()):
        for v, e in sorted(set(CONDITIONS) - set(conditions)):
            issue("missing_condition", speaker="MUS-" + identifier(key, "speaker", speaker),
                  id="MUC-" + identifier(key, "case", speaker, v, e))
    # Do not silently drop extra video files from a media-only root.
    for path in sorted(media_root.rglob("*")):
        if path.suffix.lower() in VIDEO_SUFFIXES and (path.is_file() or path.is_symlink()):
            if path not in paths:
                issue("unmapped_media_file")  # raw path remains private
    if len({r[2] for r in valid_records}) != len(valid_records):
        issue("duplicate_case_id")
    if len({"MUS-" + identifier(key, "speaker", s) for s in observed}) != len(observed):
        issue("speaker_id_collision")

    audit = {
        "schema_version": VERSION,
        "domain": DOMAIN,
        "label_scope": SCOPE,
        "mode": mode,
        "status": "blocked" if issues else "structural_checks_passed",
        "expected": {"speakers": 80, "clips": 320, "conditions_per_speaker": 4},
        "observed": {"speakers": len(observed), "codebook_rows": len(rows),
                     "nonempty_media_rows": len(valid_records),
                     "unique_media_sha256": len(digests)},
        "issue_counts": dict(sorted(count.items())),
        "issues": issues,
        "normalized_codebook_sha256": hashlib.sha256(data).hexdigest(),
        "original_workbook_sha256": original_sha,
        "integration_complete": False,
        "real_data_audit": "not_performed_synthetic" if mode == "synthetic" else
                           "independent_review_required",
        "not_verified": ["access_authorization", "ethics_board_approval", "original_workbook_mapping",
                         "media_decodability", "speaker_identity_and_condition_alignment"],
        "split_policy": "keyed_sha256_rank_v1:48/16/16_speakers",
        "files_sha256": {},
        "splits": {},
    }
    output.mkdir(mode=0o700, exist_ok=False)
    if not issues:
        # Fixed-size rank split, independent of order, media paths, emotion and labels.
        ranked = sorted(observed, key=lambda s: identifier(key, "split", s))
        partitions = {}
        offset = 0
        for split, size in SPLITS:
            partitions.update((s, split) for s in ranked[offset:offset + size])
            offset += size
        blind, labels, media = [], [], []
        for s, pseudonym, case_id, v, e, relative, digest, size in sorted(
                valid_records, key=lambda r: r[2]):
            blind.append({"id": case_id, "speaker": pseudonym, "split": partitions[s],
                          "domain": DOMAIN, "label_scope": SCOPE})
            labels.append({"id": case_id, "instructed_deception": int(v == "lie"),
                           "emotional_valence": e})
            # Only the local loader may read this mapping. Never send source
            # filenames, paths, or hashes to the model: they can encode labels.
            media.append({"id": case_id, "relative_path": relative, "sha256": digest,
                          "bytes": size})
        for name, records in (("blind.jsonl", blind), ("labels.jsonl", labels),
                              ("media.jsonl", media)):
            payload = encoded_rows(records)
            exclusive_write(output / name, payload)
            audit["files_sha256"][name] = hashlib.sha256(payload).hexdigest()
        for split, size in SPLITS:
            ids = {row["id"] for row in blind if row["split"] == split}
            cells = Counter((r["instructed_deception"], r["emotional_valence"])
                            for r in labels if r["id"] in ids)
            audit["splits"][split] = {
                "speakers": size, "clips": len(ids),
                "cells": {f"{label}:{valence}": n
                          for (label, valence), n in sorted(cells.items())},
            }
    exclusive_write(output / "audit.json", (json.dumps(audit, indent=2, sort_keys=True) + "\n").encode())
    return audit


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codebook", required=True, help="reviewed four-column UTF-8 CSV")
    parser.add_argument("--original-codebook", help="original protected workbook (real data only)")
    parser.add_argument("--media-root", required=True)
    parser.add_argument("--key-file", required=True, help="private 32-byte binary pseudonym key")
    parser.add_argument("--output", required=True, help="new directory outside Git")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--synthetic", action="store_true")
    mode.add_argument("--authorized-local-copy", action="store_true",
                      help="caller declares valid owner-authorized local academic use")
    parser.add_argument("--ethics-approved", action="store_true",
                        help="caller attests existing formal ethics-board approval; not a request")
    args = parser.parse_args(argv)
    try:
        report = intake(codebook=args.codebook, media_root=args.media_root,
                        key_file=args.key_file, output=args.output,
                        mode="synthetic" if args.synthetic else "authorized_local_copy",
                        original_codebook=args.original_codebook, ethics_approved=args.ethics_approved)
    except ValueError as exc:
        # Do not print source rows, filenames, codebook contents or key bytes.
        print(str(exc), file=sys.stderr)
        return 2
    except OSError:
        print("Private local intake I/O failure", file=sys.stderr)
        return 2
    print(json.dumps({k: report[k] for k in ("status", "mode", "observed", "issue_counts",
                                             "integration_complete", "real_data_audit")}, sort_keys=True))
    return 0 if report["status"] == "structural_checks_passed" else 2


if __name__ == "__main__":
    raise SystemExit(main())
