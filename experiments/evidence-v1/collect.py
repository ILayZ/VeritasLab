"""Collect the cited E1 sources from the Internet Archive into a private folder.

`collect` contacts web.archive.org only and can be stopped and resumed. `finish`
writes sources.jsonl once every URL has an outcome. The collector sees claim IDs,
URLs and dates. It never opens labels, and records a reason for every URL it loses.

Rule: take the latest capture with HTTP status 200 from before the claim's day. If
it cannot be used, try the next older one, up to CANDIDATES captures.
"""
import argparse
import base64
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from enum import Enum
import fcntl
import gzip
import hashlib
from html.parser import HTMLParser
import http.client
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from urllib.error import HTTPError
from urllib.parse import quote, unquote, urlencode
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from veritaslab.evidence_ranking import WAYBACK, Source, collection_worklist, load_sources, url_key
from veritaslab.evidence_run import private_directory, read_rows, require, write_private
from veritaslab.runner import NoRedirect, canonical, sha256, strict_json

ARCHIVE = "https://web.archive.org"
CANDIDATES = 5
MAX_BYTES = 50_000_000
TIMEOUT_SECONDS = 60
RETRY_WAITS = (30, 60, 120)
STOP_AFTER_UNREACHABLE = 5      # in a row: the archive is down or blocked, so stop asking


# --- Domain ------------------------------------------------------------------

class Outcome(str, Enum):
    COLLECTED = "collected"
    NO_CAPTURE = "no_capture_before_claim"
    NOT_SERVED = "capture_not_served"
    BLOCKED = "blocked_by_archive"
    UNSUPPORTED = "unsupported_file_type"
    NO_TEXT = "no_extractable_text"
    TOO_LARGE = "document_too_large"
    UNREACHABLE = "archive_unreachable"     # not final: tried again on the next run


class Unusable(Exception):
    def __init__(self, outcome):
        super().__init__(outcome.value)
        self.outcome = outcome


@dataclass(frozen=True)
class Wanted:
    claim_id: str
    url: str
    needed_before: date

    @property
    def id(self):
        """Fixed by the claim and URL, so the collector cannot influence the audit order."""
        return "S-" + sha256(f"{self.claim_id}|{url_key(self.url)}".encode())[:16]

    @property
    def page(self):
        """The page itself, if the citation already points to an archived copy."""
        wrapped = WAYBACK.fullmatch(self.url)
        return wrapped[2] if wrapped else self.url


@dataclass(frozen=True)
class Capture:
    timestamp: str
    original: str
    digest: str

    @property
    def day(self):
        return datetime.strptime(self.timestamp, "%Y%m%d%H%M%S").date()


@dataclass(frozen=True)
class Response:
    status: int
    headers: dict
    body: bytes


def same_page(a, b):
    """The archive ignores letter case, percent-encoding and query order; nothing else may differ."""
    def key(url):
        address, _, query = unquote(url_key(url)).lower().partition("?")
        return address, sorted(query.split("&"))
    try:
        return key(a) == key(b)
    except ValueError:
        return False


# --- Text extraction (the whole page: nobody picks excerpts) -----------------

class PageText(HTMLParser):
    HIDDEN = {"script", "style"}
    INLINE = {"abbr", "acronym", "b", "big", "cite", "code", "em", "font", "i", "mark", "q", "s", "small", "span",
              "strike", "strong", "sub", "sup", "tt", "u", "wbr"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.hidden = [], None

    def handle_starttag(self, tag, attrs):
        if tag in self.HIDDEN:
            self.hidden = tag
        if tag not in self.INLINE:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == self.hidden:
            self.hidden = None
        if tag not in self.INLINE:
            self.parts.append("\n")

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def decode(body, content_type):
    declared = (re.search(r"charset=[\"']?([\w-]+)", content_type, re.I)
                or re.search(rb"charset=[\"']?([\w-]+)", body[:4096], re.I))
    names = ["utf-8-sig"] if body.startswith(b"\xef\xbb\xbf") else []
    if declared:
        names.append(declared[1] if isinstance(declared[1], str) else declared[1].decode("ascii"))
    for name in (*names, "utf-8"):
        try:
            return body.decode(name)
        except (UnicodeDecodeError, LookupError):
            pass
    return body.decode("cp1252", errors="replace")


def pdf_text(body):
    try:
        result = subprocess.run(["pdftotext", "-q", "-enc", "UTF-8", "-nopgbrk", "-", "-"],
                                input=body, capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        return ""
    return result.stdout.decode("utf-8", errors="replace") if result.returncode == 0 else ""


def extract_text(response):
    body, kind = response.body, response.headers.get("content-type", "").lower()
    if body.startswith(b"\x1f\x8b"):
        try:
            with gzip.open(io.BytesIO(body)) as file:
                body = file.read(MAX_BYTES + 1)
        except (OSError, EOFError, zlib.error):
            raise Unusable(Outcome.NO_TEXT) from None
        if len(body) > MAX_BYTES:
            raise Unusable(Outcome.TOO_LARGE)
    if body[:1024].lstrip().startswith(b"%PDF"):
        text = pdf_text(body)
    elif "html" in kind or re.search(rb"<(?:!doctype\s+html|html|head|body)\b", body[:4096], re.I):
        parser = PageText()
        parser.feed(decode(body, kind))
        parser.close()
        text = "".join(parser.parts)
    elif kind.startswith("text/plain"):
        text = decode(body, kind)
    else:
        raise Unusable(Outcome.UNSUPPORTED)
    # Tidy spacing only, and drop characters that cannot be stored.
    text = text.replace("\0", " ").encode("utf-8", errors="ignore").decode()
    text = "\n".join(line for raw in text.splitlines() if (line := " ".join(raw.split())))
    if not text:
        raise Unusable(Outcome.NO_TEXT)
    return text


# --- Internet Archive --------------------------------------------------------

class Archive:
    """Slow, polite access to web.archive.org. Redirects are never followed."""

    def __init__(self, delay_seconds, opener=None, sleep=time.sleep):
        self.delay, self.sleep = delay_seconds, sleep
        self.opener = opener or urllib.request.build_opener(NoRedirect())

    def get(self, url):
        for wait in (*RETRY_WAITS, None):
            self.sleep(self.delay)
            request = urllib.request.Request(url, headers={
                "User-Agent": "e1-source-collector/1", "Accept-Encoding": "identity"})
            try:
                with self.opener.open(request, timeout=TIMEOUT_SECONDS) as reply:
                    body = reply.read(MAX_BYTES + 1)
                    if len(body) > MAX_BYTES:
                        raise Unusable(Outcome.TOO_LARGE)
                    return Response(reply.status, {k.lower(): v for k, v in reply.headers.items()}, body)
            except HTTPError as error:
                error.close()
                if error.code != 429 and error.code < 500:
                    return Response(error.code, {}, b"")
                asked = error.headers.get("Retry-After", "")
                if wait is not None and asked.isdigit():
                    wait = min(max(wait, int(asked)), 600)
            except (OSError, http.client.HTTPException):
                pass
            if wait is not None:
                self.sleep(wait)
        raise Unusable(Outcome.UNREACHABLE)

    def captures(self, wanted):
        """Successful captures from before the claim's day, latest first."""
        last_day = wanted.needed_before - timedelta(days=1)
        reply = self.get(f"{ARCHIVE}/cdx/search/cdx?" + urlencode({
            "url": wanted.page, "to": f"{last_day:%Y%m%d}235959", "output": "json", "filter": "statuscode:200",
            "fl": "timestamp,original,digest", "limit": -CANDIDATES}))
        if reply.status == 403:
            raise Unusable(Outcome.BLOCKED)
        try:
            require(reply.status == 200, "Capture search failed")
            rows = json.loads(reply.body or b"[]")[1:]
            found = [Capture(*row) for row in rows]
            usable = [c for c in found if c.day < wanted.needed_before and same_page(c.original, wanted.page)]
        except (ValueError, TypeError):
            raise Unusable(Outcome.UNREACHABLE) from None
        return sorted(usable, key=lambda c: c.timestamp, reverse=True)[:CANDIDATES]

    def document(self, wanted, capture):
        """The original bytes, without the archive's toolbar or rewritten links."""
        url = f"{ARCHIVE}/web/{capture.timestamp}id_/{wanted.page}"
        reply = self.get(quote(url, safe="%/:=&?~#+!$,;'@()*[]"))
        if reply.status != 200:
            raise Unusable(Outcome.BLOCKED if reply.status == 403 else Outcome.NOT_SERVED)
        return url, reply


def collect_one(wanted, archive, collector):
    """Return (outcome, source row, document bytes)."""
    outcome = Outcome.NO_CAPTURE
    try:
        for capture in archive.captures(wanted):
            try:
                url, reply = archive.document(wanted, capture)
                text = extract_text(reply)
            except Unusable as problem:
                if problem.outcome is Outcome.UNREACHABLE:
                    raise       # do not fall back to an older capture because of a network fault
                outcome = problem.outcome
                continue
            sha1 = base64.b32encode(hashlib.sha1(reply.body).digest()).decode()
            row = {"id": wanted.id, "claim_id": wanted.claim_id, "cited_url": wanted.url, "kind": "archive_capture",
                   "retrieved_url": url, "available_on": capture.day.isoformat(),
                   "date_evidence": f"Wayback capture {capture.timestamp}; archive digest "
                                    + ("matches" if sha1 == capture.digest else "differs"),
                   "document_sha256": sha256(reply.body), "text": text, "text_sha256": sha256(text.encode()),
                   "http_status": reply.status, "collector": collector, "reviewer": None}
            Source(**{**row, "available_on": capture.day})      # the experiment's own admission checks
            return Outcome.COLLECTED, row, reply.body
    except Unusable as problem:
        outcome = problem.outcome
    return outcome, None, None


# --- Resumable collection folder ---------------------------------------------

def worklist():
    return [Wanted(r["claim_id"], r["url"], date.fromisoformat(r["needed_before"])) for r in collection_worklist()]


def settings(items, collector):
    version = subprocess.run(["pdftotext", "-v"], capture_output=True, text=True).stderr.splitlines()
    return {"collector": collector, "candidates": CANDIDATES, "max_bytes": MAX_BYTES,
            "pdftotext": version[0] if version else "unknown",
            "code_sha256": sha256(Path(__file__).read_bytes()),
            "worklist_sha256": sha256(b"".join(
                canonical([i.claim_id, i.url, i.needed_before.isoformat()]) for i in items))}


def open_folder(output, wanted_settings):
    if not output.exists():
        output = private_directory(output)
        private_directory(output / "documents")
        private_directory(output / "collection")
        write_private(output / "collection/attempts.jsonl", b"")
        write_private(output / "collection/settings.json", canonical(wanted_settings))
    saved = strict_json((output / "collection/settings.json").read_text())
    require(saved == wanted_settings, "This folder was started with other settings, code or worklist")
    require(not (output / "sources.jsonl").exists(), "This collection is already finished")
    return output


def read_attempts(journal):
    """Latest attempt per source. A final line cut off by a crash is removed."""
    journal.seek(0)
    raw = journal.read()
    complete = raw[:raw.rfind(b"\n") + 1]
    if complete != raw:
        journal.truncate(len(complete))
    journal.seek(0, os.SEEK_END)
    return {row["id"]: row for row in read_rows(complete)}


def save_document(folder, body):
    path = folder / sha256(body)
    if not path.exists():
        partial = folder / "partial"
        partial.unlink(missing_ok=True)
        write_private(partial, body)
        partial.replace(path)


def collect(output, collector, archive, limit=None):
    require(shutil.which("pdftotext"), "Install pdftotext (poppler-utils) first: many cited sources are PDFs")
    require(collector.strip(), "Name the collector")
    items = worklist()
    output = open_folder(output, settings(items, collector))
    with open(output / "collection/attempts.jsonl", "r+b") as journal:
        try:
            fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another collector is using this folder") from None
        done = read_attempts(journal)
        todo = [i for i in items if done.get(i.id, {}).get("outcome") in (None, Outcome.UNREACHABLE.value)]
        failures = 0
        for number, wanted in enumerate(todo[:limit], 1):
            outcome, row, body = collect_one(wanted, archive, collector)
            if row:
                save_document(output / "documents", body)
            done[wanted.id] = {"id": wanted.id, "claim_id": wanted.claim_id, "url": wanted.url,
                               "outcome": outcome.value, "source": row}
            journal.write(canonical(done[wanted.id]))
            journal.flush()
            os.fsync(journal.fileno())
            print(f"{number}/{len(todo[:limit])} {outcome.value}", file=sys.stderr, flush=True)
            failures = failures + 1 if outcome is Outcome.UNREACHABLE else 0
            require(failures < STOP_AFTER_UNREACHABLE, "The archive cannot be reached; run the same command later")
    return progress(items, done)


def progress(items, done):
    """Counts only. Says nothing about labels, which this script never reads."""
    outcomes = Counter(done[i.id]["outcome"] if i.id in done else "pending" for i in items)
    return {"urls": len(items), "outcomes": dict(sorted(outcomes.items())),
            "claims": len({i.claim_id for i in items}),
            "claims_with_a_source": len({r["claim_id"] for r in done.values() if r["source"]})}


def finish(output, collector, accept_unreachable=False):
    """Write the frozen source list and the list of lost URLs."""
    items = worklist()
    output = open_folder(output, settings(items, collector))
    with open(output / "collection/attempts.jsonl", "r+b") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = read_attempts(journal)
    require(set(done) == {i.id for i in items}, "Some URLs have not been tried yet")
    lost = [{k: r[k] for k in ("claim_id", "url", "outcome")} for r in done.values() if not r["source"]]
    require(accept_unreachable or not any(r["outcome"] == Outcome.UNREACHABLE.value for r in lost),
            "Some URLs could not be reached: run collect again, or accept their loss explicitly")
    for digest in {r["source"]["document_sha256"] for r in done.values() if r["source"]}:
        document = output / "documents" / digest
        require(document.is_file() and sha256(document.read_bytes()) == digest, "A stored document is missing or changed")
    sources = b"".join(canonical(done[i.id]["source"]) for i in items if done[i.id]["source"])
    for name in ("sources.partial", "uncollected.jsonl", "summary.json"):
        (output / "collection" / name).unlink(missing_ok=True)      # left by an interrupted finish
    write_private(output / "collection/uncollected.jsonl", b"".join(map(canonical, lost)))
    result = {**progress(items, done), "sources_sha256": sha256(sources)}
    write_private(output / "collection/summary.json", canonical(result))
    write_private(output / "collection/sources.partial", sources)
    (output / "collection/sources.partial").replace(output / "sources.jsonl")
    load_sources(output)        # the experiment must accept its own input
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    collecting = commands.add_parser("collect", help="fetch captures from web.archive.org; safe to repeat")
    finishing = commands.add_parser("finish", help="write sources.jsonl once every URL has an outcome")
    for command in (collecting, finishing):
        command.add_argument("--output", type=Path, required=True, help="private folder outside any Git repository")
        command.add_argument("--collector", required=True, help="who is collecting; stored with every source")
    collecting.add_argument("--limit", type=int, help="try at most this many URLs now, for a small trial")
    collecting.add_argument("--delay", type=float, default=4, help="seconds before every request (default 4)")
    finishing.add_argument("--accept-unreachable", action="store_true", help="count unreachable URLs as lost")
    args = parser.parse_args()
    if args.command == "collect":
        require(args.delay >= 1 and (args.limit is None or args.limit > 0), "Use --delay >= 1 and a positive --limit")
        result = collect(args.output, args.collector, Archive(args.delay), args.limit)
    else:
        result = finish(args.output, args.collector, args.accept_unreachable)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
