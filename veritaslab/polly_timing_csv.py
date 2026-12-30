"""Fail-closed official POLLY CSV adapter.

This module only accepts caller-supplied bytes. It never opens paths, follows URLs,
or emits row-level values. Hash verification happens before decoding or parsing.
"""
from __future__ import annotations

import csv
import hashlib
import io
import re
from dataclasses import dataclass
from urllib.parse import urlsplit, parse_qs

from .polly_timing_synth import Blocked, Row, video_key

OFFICIAL_SHA256 = "5cb2ea3fc9d47ed4e2d4c1b232ffafd0f75a155866636a78a58d024c1b5cd12c"
OFFICIAL_ROW_COUNT = 148
MAX_FIELD_BYTES = 4096
MAX_CLOCK_LENGTH = 64
CLOCK = re.compile(r"^[0-9]+:[0-5][0-9](?::[0-5][0-9])?$", re.ASCII)

# The canonical names are required. The aliases are explicit legacy spellings
# accepted by the receipt, then normalized before any calculation.
ALIASES = {
    "source_row_key": {"source_row_key", "row", "row_key"},
    "subject_name": {"subject_name", "person", "person_name"},
    "video_url": {"video_url", "source", "source_url"},
    "label": {"label", "selection", "ft"},
    "start": {"start", "start_time"},
    "end": {"end", "end_time"},
    "verification_url": {"verification_url"},
}
REQUIRED = tuple(ALIASES)


@dataclass(frozen=True)
class OfficialRow:
    source_row_key: str
    subject_name: str
    video_url: str
    label: str
    start: str
    end: str
    verification_url: str


@dataclass(frozen=True)
class Receipt:
    sha256: str
    row_count: int
    verification_url_present: int
    verification_url_missing: int
    unsupported_video_url_count: int


def _blocked(code: str):
    raise Blocked(code)


def _header_map(header):
    if len(set(header)) != len(header):
        _blocked("csv_duplicate_header")
    chosen = {}
    for canonical, names in ALIASES.items():
        matches = [i for i, value in enumerate(header) if value.strip() in names]
        if len(matches) != 1 and canonical != "verification_url":
            _blocked("csv_missing_required_column")
        if matches:
            chosen[canonical] = matches[0]
    if len(chosen) != len(REQUIRED):
        _blocked("csv_missing_required_column")
    return chosen


def _clock(value: str) -> str:
    if type(value) is not str or len(value) > MAX_CLOCK_LENGTH or not CLOCK.fullmatch(value):
        _blocked("invalid_clock")
    pieces = value.split(":")
    if len(pieces) == 2:
        minutes, seconds = pieces
        total = int(minutes) * 60 + int(seconds)
    else:
        hours, minutes, seconds = pieces
        total = int(hours) * 3600 + int(minutes) * 60 + int(seconds)
    # D-17 consumes exact decimal strings. Integer seconds avoid float rounding.
    return str(total)


def _supported_video_url(value: str) -> bool:
    try:
        p = urlsplit(value)
        if p.scheme not in ("http", "https") or p.username or p.password or p.port is not None:
            return False
        host = (p.hostname or "").lower()
        if host.startswith("www."):
            host = host[4:]
        query = parse_qs(p.query, keep_blank_values=True)
        parts = p.path.split("/")
        if host == "youtu.be":
            return len(parts) == 2 and bool(parts[1]) and "v" not in query
        if host in {"youtube.com", "m.youtube.com", "music.youtube.com"}:
            if p.path == "/watch":
                return len(query.get("v", ())) == 1
            return len(parts) == 3 and parts[1] in {"shorts", "live", "embed"} and "v" not in query
        if host == "youtube-nocookie.com":
            return len(parts) == 3 and parts[1] == "embed" and "v" not in query
    except ValueError:
        return False
    return False


def parse_official_csv(raw: bytes, *, expected_sha256: str = OFFICIAL_SHA256,
                       expected_rows: int | None = OFFICIAL_ROW_COUNT) -> tuple[list[OfficialRow], Receipt]:
    """Verify bytes before decoding, then parse only the declared CSV schema."""
    if type(raw) is not bytes:
        _blocked("csv_bytes_required")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != expected_sha256:
        _blocked("official_digest_mismatch")
    if len(raw) > (MAX_FIELD_BYTES * 8 * max(expected_rows or 1, 1)):
        _blocked("csv_size_limit")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _blocked("csv_utf8")
    try:
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        header = next(reader)
        indexes = _header_map(header)
        rows = []
        for fields in reader:
            if len(fields) != len(header) or any(len(v.encode("utf-8")) > MAX_FIELD_BYTES for v in fields):
                _blocked("csv_row_shape")
            values = {name: fields[indexes[name]].strip() for name in REQUIRED}
            if values["label"] not in {"F", "T"} or not values["source_row_key"]:
                _blocked("csv_value")
            if not values["subject_name"] or not values["video_url"]:
                _blocked("csv_value")
            start, end = _clock(values["start"]), _clock(values["end"])
            if int(end) <= int(start):
                _blocked("invalid_interval")
            verification = fields[indexes["verification_url"]].strip()
            rows.append(OfficialRow(values["source_row_key"], values["subject_name"],
                                    values["video_url"], values["label"], start, end, verification))
    except (StopIteration, csv.Error, UnicodeError):
        _blocked("csv_parse")
    if expected_rows is not None and len(rows) != expected_rows:
        _blocked("csv_row_count")
    keys = [r.source_row_key for r in rows]
    if len(set(keys)) != len(keys):
        _blocked("csv_duplicate_row_key")
    unsupported = sum(not _supported_video_url(r.video_url) for r in rows)
    receipt = Receipt(digest, len(rows), sum(bool(r.verification_url) for r in rows),
                      sum(not r.verification_url for r in rows), unsupported)
    return rows, receipt


def to_timing_rows(rows: list[OfficialRow]) -> list[Row]:
    """Drop non-feature metadata before handing rows to D-17."""
    return [Row(r.source_row_key, r.subject_name, r.video_url, r.label, r.start, r.end)
            for r in rows]
