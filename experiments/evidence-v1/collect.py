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
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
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
from urllib.parse import quote, urlencode, urlsplit
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from veritaslab.evidence_ranking import WAYBACK, Source, collection_worklist, url_key
from veritaslab.evidence_run import existing_private_directory, private_directory, read_rows, require, write_private
from veritaslab.runner import NoRedirect, canonical, sha256, strict_json

ARCHIVE = "https://web.archive.org"
CANDIDATES = 5
MAX_BYTES = 50_000_000
TIMEOUT_SECONDS = 60
RETRY_WAITS = (30, 60, 120)
LONGEST_WAIT = 600              # seconds; if the archive asks for more, stop until then
STOP_AFTER_UNREACHABLE = 5      # in a row: the archive is down, so stop asking
STOP_AFTER_REFUSED_SITES = 5    # different sites in a row: the archive is refusing us, not a site
REFUSED = (401, 403, 451)
SAFE = "%/:=&?~#+!$,;'@()*[]"


# --- Domain ------------------------------------------------------------------

class Outcome(str, Enum):
    COLLECTED = "collected"
    NO_CAPTURE = "no_capture_before_claim"
    NOT_SERVED = "capture_not_served"
    BLOCKED = "blocked_by_archive"
    UNVERIFIED = "capture_not_verified"
    UNSUPPORTED = "unsupported_file_type"
    NO_TEXT = "no_extractable_text"
    TOO_LARGE = "document_too_large"
    UNREACHABLE = "archive_unreachable"     # not final: tried again on the next run


class Unusable(Exception):
    def __init__(self, outcome):
        super().__init__(outcome.value)
        self.outcome = outcome


class Paused(Exception):
    """The archive asked for no requests before this time."""

    def __init__(self, until):
        super().__init__(f"The archive asked us to wait until {until:%Y-%m-%d %H:%M:%S} UTC; run collect again then")
        self.until = until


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
    """The archive's search is loose: it ignores letter case and query order. Such URLs can be other pages.

    Only `url_key` differences and two spellings of the same character (`~`, `%7E`) are allowed.
    """
    def spelled(url):
        def escape(match):
            character = chr(int(match[1], 16))
            return character if re.fullmatch(r"[A-Za-z0-9._~-]", character) else match[0].upper()
        return re.sub("%([0-9A-Fa-f]{2})", escape, quote(url_key(url), safe=SAFE))
    try:
        return spelled(a) == spelled(b)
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

def requested_wait(value):
    """Seconds asked for by a Retry-After header: a number or an HTTP date."""
    value = (value or "").strip()
    if re.fullmatch("[0-9]+", value):
        return min(int(value), 365 * 86400)
    try:
        until = parsedate_to_datetime(value)
    except ValueError:
        return 0
    until = until if until.tzinfo else until.replace(tzinfo=timezone.utc)
    return max(0, (until - datetime.now(timezone.utc)).total_seconds())


def check_replay(capture, reply):
    """Is this reply the listed capture? Returns how it was confirmed, for the record.

    The archive's digest can differ honestly, for example for compressed pages. Its capture
    time must then confirm the page. A conflicting time is always refused.
    """
    replayed = reply.headers.get("memento-datetime")
    digest = base64.b32encode(hashlib.sha1(reply.body).digest()).decode()
    listed = datetime.strptime(capture.timestamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    try:
        same_time = replayed is not None and parsedate_to_datetime(replayed) == listed
    except (ValueError, TypeError):
        same_time = False
    if not same_time and (replayed is not None or digest != capture.digest):
        raise Unusable(Outcome.UNVERIFIED)
    return {"timestamp": capture.timestamp, "original": capture.original, "listed_digest": capture.digest,
            "received_digest": digest, "headers": reply.headers}


class Archive:
    """Slow, polite access to web.archive.org. Redirects are never followed."""

    def __init__(self, delay_seconds, opener=None, sleep=time.sleep):
        self.delay, self.sleep = delay_seconds, sleep
        self.opener = opener or urllib.request.build_opener(NoRedirect())

    def get(self, url):
        for wait in (*RETRY_WAITS, 0):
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
                asked = requested_wait(error.headers.get("Retry-After"))
                if asked > LONGEST_WAIT:
                    raise Paused(datetime.now(timezone.utc) + timedelta(seconds=asked)) from None
                wait = max(wait, asked)
            except (OSError, http.client.HTTPException):
                pass
            if wait:
                self.sleep(wait)
        raise Unusable(Outcome.UNREACHABLE)

    def captures(self, wanted):
        """Successful captures from before the claim's day, latest first."""
        last_day = wanted.needed_before - timedelta(days=1)
        reply = self.get(f"{ARCHIVE}/cdx/search/cdx?" + urlencode({
            "url": wanted.page, "to": f"{last_day:%Y%m%d}235959", "output": "json", "filter": "statuscode:200",
            "fl": "timestamp,original,digest", "limit": -CANDIDATES}))
        if reply.status in REFUSED:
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
        reply = self.get(quote(url, safe=SAFE))
        if reply.status != 200:
            raise Unusable(Outcome.BLOCKED if reply.status in REFUSED else Outcome.NOT_SERVED)
        return url, reply


def collect_one(wanted, archive, collector):
    """Return (outcome, source row, replay record, document bytes)."""
    outcome = Outcome.NO_CAPTURE
    try:
        for capture in archive.captures(wanted):
            try:
                url, reply = archive.document(wanted, capture)
                replay = check_replay(capture, reply)
                text = extract_text(reply)
            except Unusable as problem:
                if problem.outcome is Outcome.UNREACHABLE:
                    raise       # do not fall back to an older capture because of a network fault
                outcome = problem.outcome
                continue
            matches = replay["received_digest"] == capture.digest
            row = {"id": wanted.id, "claim_id": wanted.claim_id, "cited_url": wanted.url, "kind": "archive_capture",
                   "retrieved_url": url, "available_on": capture.day.isoformat(),
                   "date_evidence": f"Wayback capture {capture.timestamp} of {capture.original}; listed digest "
                                    f"{capture.digest} {'matches' if matches else 'differs, capture time matches'}",
                   "document_sha256": sha256(reply.body), "text": text, "text_sha256": sha256(text.encode()),
                   "http_status": reply.status, "collector": collector, "reviewer": None}
            Source(**{**row, "available_on": capture.day})      # the experiment's own admission checks
            return Outcome.COLLECTED, row, replay, reply.body
    except Unusable as problem:
        outcome = problem.outcome
    return outcome, None, None, None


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


@contextmanager
def open_folder(output, wanted_settings):
    """Yield (folder, journal, latest attempts), locked against any other collect or finish."""
    if output.exists() or output.is_symlink():
        output = existing_private_directory(output)
    else:
        output = private_directory(output)
        private_directory(output / "documents")
        private_directory(output / "collection")
        write_private(output / "collection/attempts.jsonl", b"")
        write_private(output / "collection/settings.json", canonical(wanted_settings))
    with open(output / "collection/attempts.jsonl", "r+b") as journal:
        try:
            fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another collector is using this folder") from None
        saved = strict_json((output / "collection/settings.json").read_text())
        require(saved == wanted_settings, "This folder was started with other settings, code or worklist")
        require(not (output / "sources.jsonl").exists(), "This collection is already finished")
        yield output, journal, read_attempts(journal)


def read_attempts(journal):
    """Latest attempt per source, longest ago first. A final line cut off by a crash is removed."""
    journal.seek(0)
    raw = journal.read()
    complete = raw[:raw.rfind(b"\n") + 1]
    if complete != raw:
        journal.truncate(len(complete))
    journal.seek(0, os.SEEK_END)
    done = {}
    for row in read_rows(complete):
        done.pop(row["id"], None)       # move to the end: retries go by the latest attempt
        done[row["id"]] = row
    return done


def save_document(folder, body):
    path = folder / sha256(body)
    if not path.exists():
        partial = folder / "partial"
        partial.unlink(missing_ok=True)
        write_private(partial, body)
        partial.replace(path)


def record(journal, done, wanted, outcome, row=None, replay=None):
    done[wanted.id] = {"id": wanted.id, "claim_id": wanted.claim_id, "url": wanted.url,
                       "outcome": outcome.value, "source": row, "replay": replay}
    journal.write(canonical(done[wanted.id]))
    journal.flush()
    os.fsync(journal.fileno())


def collect(output, collector, archive, limit=None):
    require(shutil.which("pdftotext"), "Install pdftotext (poppler-utils) first: many cited sources are PDFs")
    require(collector.strip(), "Name the collector")
    items = worklist()
    with open_folder(output, settings(items, collector)) as (output, journal, done):
        pause = output / "collection/paused_until"
        if pause.exists():
            until = datetime.fromisoformat(pause.read_text())
            if datetime.now(timezone.utc) < until:
                raise Paused(until)
            pause.unlink()
        by_id = {i.id: i for i in items}
        # Untried URLs first, then the one tried longest ago, so lasting failures cannot block the rest.
        todo = [i for i in items if i.id not in done]
        todo += [by_id[key] for key, row in done.items() if row["outcome"] == Outcome.UNREACHABLE.value]
        failures, refused = 0, []
        for number, wanted in enumerate(todo[:limit], 1):
            try:
                outcome, row, replay, body = collect_one(wanted, archive, collector)
            except Paused as problem:
                write_private(pause, problem.until.isoformat().encode())
                raise
            if row:
                save_document(output / "documents", body)
            record(journal, done, wanted, outcome, row, replay)
            print(f"{number}/{len(todo[:limit])} {outcome.value}", file=sys.stderr, flush=True)
            failures = failures + 1 if outcome is Outcome.UNREACHABLE else 0
            require(failures < STOP_AFTER_UNREACHABLE, "The archive cannot be reached; run the same command later")
            refused = [*refused, wanted] if outcome is Outcome.BLOCKED else []
            if len({urlsplit(i.page).hostname for i in refused}) >= STOP_AFTER_REFUSED_SITES:
                for item in refused:        # says nothing about these pages, so try them again later
                    record(journal, done, item, Outcome.UNREACHABLE)
                raise ValueError("The archive is refusing requests; find out why before running collect again")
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
    with open_folder(output, settings(items, collector)) as (output, _, done):
        require(set(done) == {i.id for i in items}, "Some URLs have not been tried yet")
        lost = [{k: r[k] for k in ("claim_id", "url", "outcome")} for i in items if not (r := done[i.id])["source"]]
        require(accept_unreachable or not any(r["outcome"] == Outcome.UNREACHABLE.value for r in lost),
                "Some URLs could not be reached: run collect again, or accept their loss explicitly")
        rows = [done[i.id]["source"] for i in items if done[i.id]["source"]]
        for row in rows:        # everything the experiment will check, before anything is final
            Source(**{**row, "available_on": date.fromisoformat(row["available_on"])})
            document = output / "documents" / row["document_sha256"]
            require(document.is_file() and sha256(document.read_bytes()) == row["document_sha256"],
                    "A stored document is missing or changed")
        sources = b"".join(map(canonical, rows))
        for name in ("sources.partial", "uncollected.jsonl", "summary.json"):
            (output / "collection" / name).unlink(missing_ok=True)      # left by an interrupted finish
        write_private(output / "collection/uncollected.jsonl", b"".join(map(canonical, lost)))
        replays = [done[i.id]["replay"] for i in items if done[i.id]["source"]]
        result = {**progress(items, done), "sources_sha256": sha256(sources),
                  "sources_with_differing_digest": sum(r["listed_digest"] != r["received_digest"] for r in replays)}
        write_private(output / "collection/summary.json", canonical(result))
        write_private(output / "collection/sources.partial", sources)
        (output / "collection/sources.partial").replace(output / "sources.jsonl")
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
        try:
            result = collect(args.output, args.collector, Archive(args.delay), args.limit)
        except Paused as problem:
            parser.exit(1, f"{problem}\n")
    else:
        result = finish(args.output, args.collector, args.accept_unreachable)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
