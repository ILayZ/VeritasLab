"""E1 collector tests with an invented archive; nothing leaves this machine."""
import base64
from datetime import date, datetime, timedelta, timezone
from email.utils import format_datetime
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import threading
import unittest
from unittest import mock
from urllib.parse import parse_qs, unquote, urlsplit
import urllib.request

from veritaslab import evidence_ranking as e
from veritaslab.evidence_run import read_rows

PATH = Path(__file__).resolve().parents[1] / "experiments/evidence-v1/collect.py"
spec = importlib.util.spec_from_file_location("e1_collect", PATH)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)
O = c.Outcome


def page(text, status=200, kind="text/html; charset=utf-8"):
    return c.Response(status, {"content-type": kind}, text if type(text) is bytes else text.encode())


def wanted(n, url=None, day=date(2015, 1, 1)):
    return c.Wanted(f"C{n}", url or f"http://www.example.org/{n}", day)


class FakeArchive(c.Archive):
    """Maps a page URL to {timestamp: Response}; other methods are the real ones."""

    def __init__(self, pages):
        super().__init__(0, opener=object(), sleep=lambda s: None)
        self.pages, self.requests = pages, []

    def get(self, url):
        self.requests.append(url)
        if "/cdx/" in url:
            query = {k: v[0] for k, v in parse_qs(urlsplit(url).query).items()}
            held = self.pages.get(query["url"], {})
            if isinstance(held, c.Response):
                return held
            if held is None:
                raise c.Unusable(O.UNREACHABLE)
            # Like the real search, ignore letter case and apply the limit to everything found.
            rows = sorted([t, url, base64.b32encode(hashlib.sha1(r.body).digest()).decode()]
                          for url, pages in self.pages.items()
                          if url.lower() == query["url"].lower() and isinstance(pages, dict)
                          for t, r in pages.items() if t <= query["to"])[int(query["limit"]):]
            listing = [["timestamp", "original", "digest"], *rows] if rows else []
            return c.Response(200, {}, json.dumps(listing).encode())
        stamp, original = url.removeprefix(c.ARCHIVE + "/web/").split("id_/", 1)
        reply = next(held for page, held in self.pages.items() if unquote(page) == unquote(original))[stamp]
        if reply.status == 599:
            raise c.Unusable(O.UNREACHABLE)
        return reply


class OneSource(unittest.TestCase):
    def one(self, pages, item=None):
        item = item or wanted(1)
        self.archive = FakeArchive({item.page: pages})
        return c.collect_one(item, self.archive, "A")

    def test_takes_the_latest_capture_strictly_before_the_claim(self):
        outcome, row, replay, body, *_ = self.one({"20140101000000": page("old"),
                                                  "20141231235959": page("<p>right</p>"),
                                       "20150101000000": page("same day"), "20160101000000": page("late")})
        self.assertEqual((outcome, row["text"], row["available_on"]), (O.COLLECTED, "right", "2014-12-31"))
        self.assertEqual(row["retrieved_url"], "https://web.archive.org/web/20141231235959id_/http://www.example.org/1")
        self.assertTrue(row["date_evidence"].endswith(f"{replay['listed_digest']} matches"))
        self.assertEqual((replay["original"], replay["timestamp"]), ("http://www.example.org/1", "20141231235959"))
        self.assertEqual(replay["headers"], {"content-type": "text/html; charset=utf-8"})
        self.assertEqual(row["document_sha256"], c.sha256(body))
        self.assertEqual(len(self.archive.requests), 2)

    def test_dates_are_checked_even_if_the_archive_ignores_the_limit(self):
        attempt = self.listing(["20150101000000", "http://example.org/1"],
                               ["20160101000000", "http://example.org/other"])
        self.assertEqual((attempt.outcome, attempt.other_urls), (O.NO_CAPTURE, []))

    def listing(self, *rows):
        listed = [["timestamp", "original", "digest"], *([*row, "x"] for row in rows)]
        return self.one(c.Response(200, {}, json.dumps(listed).encode()))

    def test_captures_of_other_urls_are_a_separate_loss_and_are_named(self):
        attempt = self.listing(["20130101000000", "http://example.org/1?a=2"],
                               ["20140101000000", "http://example.org/1?A=2"],
                               ["20140201000000", "http://example.org/1?A=2"])
        self.assertEqual((attempt.outcome, attempt.row), (O.OTHER_URLS, None))
        self.assertEqual(attempt.other_urls, ["http://example.org/1?A=2", "http://example.org/1?a=2"])
        self.assertEqual(len(self.archive.requests), 1)

    def test_other_urls_beside_a_right_one_are_named_but_not_used(self):
        rows = [c.Capture("20140101000000", "http://example.org/1", "x"),
                c.Capture("20140601000000", "http://example.org/1?b", "x")]
        listed = json.dumps([["timestamp", "original", "digest"], *([r.timestamp, r.original, r.digest] for r in rows)])
        archive = FakeArchive({})
        archive.get = lambda url: c.Response(200, {}, listed.encode())
        self.assertEqual(archive.captures(wanted(1)), ([rows[0]], ["http://example.org/1?b"]))

    def test_newer_lookalikes_do_not_hide_an_exact_capture(self):
        item = wanted(1, "http://example.org/page?id=7")
        right = {"20130101000000": page("right")}
        for lookalikes, expected in ((6, O.COLLECTED), (99, O.COLLECTED), (100, O.OTHER_URLS)):
            newer = {f"20140101{n // 60:04d}{n % 60:02d}": page("wrong") for n in range(lookalikes)}
            archive = FakeArchive({item.page: right, "http://example.org/page?ID=7": newer})
            attempt = c.collect_one(item, archive, "A")
            self.assertEqual((attempt.outcome, attempt.other_urls), (expected, ["http://example.org/page?ID=7"]))
            self.assertEqual(attempt.row and attempt.row["text"], "right" if expected is O.COLLECTED else None)

    def test_no_more_than_five_exact_captures_are_tried(self):
        attempt = self.one({f"201401{day:02d}000000": page("", 404) if day > 1 else page("sixth")
                            for day in range(1, 7)})
        self.assertEqual((attempt.outcome, len(attempt.passed_over)), (O.NOT_SERVED, 5))
        self.assertEqual(len(self.archive.requests), 6)      # one search and five captures

    def test_cookies_and_other_reply_headers_are_not_recorded(self):
        reply = page("text")
        reply.headers.update({"set-cookie": "secret", "x-archive-orig-set-cookie": "secret", "server": "nginx",
                              "x-archive-src": "a.warc.gz"})
        attempt = self.one({"20140101000000": reply})
        self.assertEqual(attempt.replay["headers"],
                         {"content-type": "text/html; charset=utf-8", "x-archive-src": "a.warc.gz"})
        self.assertNotIn("secret", json.dumps([attempt.row, attempt.replay]))

    def test_falls_back_to_an_older_capture_only_when_the_newer_one_is_unusable(self):
        old = {"20130101000000": page("<p>older</p>")}
        for bad in (page("", 302), page("<script>x</script>"), page(b"\xd0\xcf", kind="application/msword")):
            self.assertEqual(self.one({**old, "20140101000000": bad})[1]["text"], "older")
        outcome, row, *_ = self.one({**old, "20140101000000": page("", 599)})
        self.assertEqual((outcome, row), (O.UNREACHABLE, None))

    def test_refused_capture_ends_the_url(self):
        for status in c.REFUSED:
            attempt = self.one({"20130101000000": page("older"), "20140101000000": page("", status)})
            self.assertEqual((attempt.outcome, attempt.row, len(self.archive.requests)), (O.BLOCKED, None, 2))

    def test_every_loss_has_a_reason(self):
        for pages, expected in (({}, O.NO_CAPTURE), (c.Response(403, {}, b""), O.BLOCKED),
                                (c.Response(200, {}, b""), O.NO_CAPTURE),
                                (c.Response(200, {}, b"<html>busy"), O.UNREACHABLE),
                                (c.Response(400, {}, b""), O.UNREACHABLE), (None, O.UNREACHABLE),
                                ({"20140101000000": page("", 404)}, O.NOT_SERVED),
                                ({"20140101000000": page("", 401)}, O.BLOCKED),
                                ({"20140101000000": page("", 451)}, O.BLOCKED), (c.Response(451, {}, b""), O.BLOCKED),
                                ({"20140101000000": page("  ")}, O.NO_TEXT),
                                ({"20140101000000": page(b"PK", kind="application/zip")}, O.UNSUPPORTED)):
            self.assertEqual(self.one(pages)[0], expected)

    def test_already_archived_citation_uses_the_page_inside(self):
        item = wanted(1, "https://web.archive.org/web/20140605000000/https://example.org/a")
        outcome, row, *_ = self.one({"20140101000000": page("text")}, item)
        self.assertEqual((outcome, row["cited_url"]), (O.COLLECTED, item.url))

    def test_same_page_allows_only_differences_the_archive_ignores(self):
        self.assertTrue(c.same_page("http://www.EXAMPLE.org:80/a%20b/%7ex/", "https://example.org/a b/~x"))
        self.assertTrue(c.same_page("http://example.org/a%2fb?q=\u00a7", "http://example.org/a%2Fb?q=%C2%A7"))
        for page, other in (("a", "b"), ("a", "A"), ("a", "a?x=1"), ("a?key=A", "a?key=a"), ("a%2Fb", "a/b"),
                            ("a?x=1&y=2", "a?y=2&x=1"), ("a?q=1%262", "a?q=1&2"), ("a%3Fb", "a?b")):
            self.assertFalse(c.same_page("http://example.org/" + page, "http://example.org/" + other), (page, other))
        for other in ("http://other.org/a", "ftp://example.org/a"):
            self.assertFalse(c.same_page("http://example.org/a", other), other)

    def test_replay_must_be_the_listed_capture(self):
        listed = c.Capture("20140101120000", "http://example.org/1", "LISTED")
        right, wrong = "Wed, 01 Jan 2014 12:00:00 GMT", "Fri, 01 Jan 2016 12:00:00 GMT"

        def check(digest, when):
            reply = c.Response(200, {"memento-datetime": when} if when is not None else {}, b"body")
            return c.check_replay(c.Capture(listed.timestamp, listed.original, digest), reply)
        body = base64.b32encode(hashlib.sha1(b"body").digest()).decode()
        for digest, when in ((body, right), (body, None), ("LISTED", right)):
            self.assertEqual(check(digest, when)["listed_digest"], digest)
        for digest, when in (("LISTED", None), ("LISTED", wrong), (body, wrong), (body, "junk"), (body, "")):
            with self.assertRaises(c.Unusable) as caught:
                check(digest, when)
            self.assertEqual(caught.exception.outcome, O.UNVERIFIED)


class Extraction(unittest.TestCase):
    def test_keeps_all_visible_text_and_word_boundaries(self):
        text = c.extract_text(page("<html><title>T</title><style>no</style><a>Home</a><a>News</a>"
                                   "<p>H<b>ell</b>o&nbsp;&amp;\n bye</p><script>if(a<b){'<p>no'}</script><p>end"))
        self.assertEqual(text.split(), ["T", "Home", "News", "Hello", "&", "bye", "end"])

    def test_decodes_declared_undeclared_and_compressed_pages(self):
        for body, kind in (("é".encode(), "text/plain"), ("é".encode("cp1252"), "text/plain"),
                           ("é".encode("latin-1"), "text/plain; charset=iso-8859-1"),
                           (gzip.compress("é".encode()), "text/plain"), ("é".encode(), "text/plain; charset=bogus"),
                           ('<meta charset="latin-1"><html>é'.encode("latin-1"), "text/html")):
            self.assertEqual(c.extract_text(page(body, kind=kind)), "é", (body, kind))

    def test_unsafe_or_broken_content_is_refused(self):
        with mock.patch.object(c, "MAX_BYTES", 1000):
            for body, outcome in ((gzip.compress(b"a" * 5000), O.TOO_LARGE), (b"\x1f\x8bbroken", O.NO_TEXT)):
                with self.assertRaises(c.Unusable) as caught:
                    c.extract_text(page(body))
                self.assertEqual(caught.exception.outcome, outcome)
        self.assertEqual(c.extract_text(page("a\0b", kind="text/plain")), "a b")

    def test_pdfs_are_recognized_by_content(self):
        done = subprocess.CompletedProcess([], 0, b"Table  1\n\n5 %\n", b"")
        with mock.patch.object(c.subprocess, "run", return_value=done) as run:
            self.assertEqual(c.extract_text(page(b"%PDF-1.4", kind="text/html")), "Table 1\n5 %")
        self.assertEqual(run.call_args.kwargs["input"], b"%PDF-1.4")
        for failure in ({"return_value": subprocess.CompletedProcess([], 1, b"x", b"")},
                        {"side_effect": subprocess.TimeoutExpired("pdftotext", 1)}):
            with mock.patch.object(c.subprocess, "run", **failure), self.assertRaises(c.Unusable):
                c.extract_text(page(b"%PDF-1.4"))


class Network(unittest.TestCase):
    """The real HTTP code against a server on this machine."""

    def setUp(self):
        replies = self.replies = []
        seen = self.seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                seen.append((self.path, self.headers["User-Agent"]))
                status, headers, body = replies.pop(0)
                self.send_response(status)
                for name, value in {**headers, "Content-Length": str(len(body))}.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass
        server = HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.url = f"http://127.0.0.1:{server.server_port}/"
        self.waits = []
        self.archive = c.Archive(4, urllib.request.build_opener(urllib.request.ProxyHandler({}), c.NoRedirect()),
                                 self.waits.append)

    def test_retries_busy_replies_politely(self):
        self.replies += [(429, {"Retry-After": "90"}, b""), (503, {}, b""), (200, {}, b"ok")]
        self.assertEqual(self.archive.get(self.url).body, b"ok")
        self.assertEqual(self.waits, [4, 90, 4, 60, 4])
        self.assertEqual({agent for _, agent in self.seen}, {"e1-source-collector/1"})

    def test_long_waits_stop_the_run_instead_of_being_shortened(self):
        later = datetime.now(timezone.utc) + timedelta(hours=2)
        for value in ("7200", format_datetime(later, usegmt=True)):
            self.seen.clear()
            self.replies.append((429, {"Retry-After": value}, b""))
            with self.assertRaises(c.Paused) as caught:
                self.archive.get(self.url)
            self.assertLess(abs(caught.exception.until - later), timedelta(seconds=30))
            self.assertEqual(len(self.seen), 1)

    def test_short_dates_are_waited_for_even_after_the_last_try(self):
        soon = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=300), usegmt=True)
        self.replies += [(503, {"Retry-After": soon}, b"")] * 4
        with self.assertRaises(c.Unusable):
            self.archive.get(self.url)
        self.assertTrue(all(280 < wait <= 300 for wait in self.waits[1::2]), self.waits)
        self.assertEqual(len(self.waits), 8)
        for ignored in (None, "", "soon", "-5", "Wed, 01 Jan 2014 12:00:00 GMT"):
            self.assertEqual(c.requested_wait(ignored), 0)

    def test_gives_up_after_the_last_retry(self):
        self.replies += [(500, {}, b"")] * 4
        with self.assertRaises(c.Unusable) as caught:
            self.archive.get(self.url)
        self.assertEqual((caught.exception.outcome, len(self.seen)), (O.UNREACHABLE, 4))

    def test_redirects_and_missing_pages_are_returned_not_followed(self):
        self.replies += [(302, {"Location": self.url + "elsewhere"}, b""), (404, {}, b"")]
        self.assertEqual([self.archive.get(self.url).status for _ in range(2)], [302, 404])
        self.assertEqual(len(self.seen), 2)

    def test_oversized_documents_are_not_kept(self):
        self.replies.append((200, {}, b"x" * 11))
        with mock.patch.object(c, "MAX_BYTES", 10), self.assertRaises(c.Unusable) as caught:
            self.archive.get(self.url)
        self.assertEqual(caught.exception.outcome, O.TOO_LARGE)


class Folder(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name) / "sources"
        self.items = [wanted(n) for n in range(4)]
        self.pages = {i.page: {"20140101000000": page(f"<p>text {i.claim_id}")} for i in self.items}
        self.pages[self.items[3].page] = {}
        for target, name, value in ((c, "worklist", lambda: self.items), (c.shutil, "which", lambda name: "/x"),
                                    (c.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0, "", "v1"))):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        quiet = mock.patch.object(c.sys, "stderr")
        quiet.start()
        self.addCleanup(quiet.stop)

    def collect(self, **options):
        self.archive = FakeArchive(self.pages)
        return c.collect(self.out, "A", self.archive, **options)

    def test_resumes_and_finishes_into_loadable_private_sources(self):
        self.assertEqual(self.collect(limit=2)["outcomes"], {"collected": 2, "pending": 2})
        with self.assertRaisesRegex(ValueError, "not been tried"):
            c.finish(self.out, "A")
        journal = self.out / "collection/attempts.jsonl"
        journal.write_bytes(journal.read_bytes() + b'{"id":"cut o')       # crash while writing
        self.assertEqual(self.collect()["outcomes"], {"collected": 3, "no_capture_before_claim": 1})
        self.assertEqual(len(self.archive.requests), 3)     # finished URLs are not fetched again
        summary = c.finish(self.out, "A")
        self.assertEqual((summary["claims"], summary["claims_with_a_source"]), (4, 3))
        _, sources = e.load_sources(self.out)
        self.assertEqual({s.claim_id for s in sources}, {"C0", "C1", "C2"})
        self.assertEqual(read_rows((self.out / "collection/uncollected.jsonl").read_bytes()),
                         [{"claim_id": "C3", "url": self.items[3].url, "outcome": "no_capture_before_claim"}])
        for path in (self.out, *self.out.rglob("*")):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700 if path.is_dir() else 0o600, path)
        for again in (self.collect, lambda: c.finish(self.out, "A")):
            with self.assertRaisesRegex(ValueError, "already finished"):
                again()

    def test_unreachable_urls_are_retried_or_accepted_explicitly(self):
        good = self.pages[self.items[1].page]
        self.pages[self.items[1].page] = None
        self.assertEqual(self.collect()["outcomes"]["archive_unreachable"], 1)
        with self.assertRaisesRegex(ValueError, "could not be reached"):
            c.finish(self.out, "A")
        self.pages[self.items[1].page] = good
        self.assertNotIn("archive_unreachable", self.collect()["outcomes"])
        self.assertEqual(c.finish(self.out, "A")["claims_with_a_source"], 3)

    def test_lasting_failures_do_not_block_untried_urls(self):
        self.items = [wanted(n) for n in range(20)]
        self.pages = {i.page: {"20140101000000": page("text")} for i in self.items}
        for n in (1, 3, 5, 7, 11):
            self.pages[self.items[n].page] = None
        for item in self.items[:12]:        # five failures spread over the first run
            self.collect(limit=1)
        result = self.collect(limit=8)
        self.assertEqual(result["outcomes"], {"collected": 15, "archive_unreachable": 5})

    def test_retries_start_with_the_url_tried_longest_ago(self):
        self.items = [wanted(n) for n in range(6)]
        self.pages = dict.fromkeys((i.page for i in self.items), None)
        for item in self.items:
            self.collect(limit=1)
        self.pages[self.items[5].page] = {"20140101000000": page("back")}
        with self.assertRaisesRegex(ValueError, "cannot be reached"):
            self.collect()
        self.assertEqual(self.collect(limit=1)["outcomes"], {"collected": 1, "archive_unreachable": 5})

    def test_differing_digests_are_counted(self):
        reply = page("text")
        reply.headers["memento-datetime"] = "Wed, 01 Jan 2014 00:00:00 GMT"
        self.pages = {self.items[0].page: {"20140101000000": reply}}
        listed = c.Capture("20140101000000", self.items[0].page, "OTHER")
        captures = lambda archive, item: ([listed] if item.claim_id == "C0" else [], [])
        with mock.patch.object(FakeArchive, "captures", captures):
            self.collect()
        self.assertEqual(c.finish(self.out, "A")["sources_with_differing_digest"], 1)

    def test_lasting_failure_of_one_capture_moves_to_the_next_after_three_counted_runs(self):
        broken = self.items[1]
        self.pages[broken.page] = {"20130101000000": page("older"), "20140101000000": page("", 599)}
        clock = datetime(2027, 1, 1, tzinfo=timezone.utc)
        with mock.patch.object(c, "now", lambda: clock):
            self.assertEqual(self.collect()["outcomes"]["archive_unreachable"], 1)       # counted: 1
            clock += timedelta(minutes=59)
            self.collect()                                                                # too soon
            good = {k: v for k, v in self.pages.items() if k != broken.page}
            clock += timedelta(minutes=1)
            self.pages = {**self.pages, **{k: {t: page("", 599) for t in v} for k, v in good.items()}}
            self.collect()                                                                # archive in trouble
            self.pages.update(good)
            self.collect()                                                                # counted: 2
            clock += timedelta(hours=1)
            row = read_rows((self.out / "collection/attempts.jsonl").read_bytes())[-1]
            self.assertEqual((row["outcome"], len(row["failures"]["20140101000000"])), ("archive_unreachable", 2))
            self.assertEqual(self.collect()["outcomes"]["collected"], 3)                  # counted: 3
        row = read_rows((self.out / "collection/attempts.jsonl").read_bytes())[-1]
        self.assertEqual((row["source"]["text"], row["source"]["available_on"]), ("older", "2013-01-01"))
        self.assertEqual(row["passed_over"], [{"timestamp": "20140101000000", "reason": "capture_kept_failing"}])
        self.assertEqual(c.finish(self.out, "A")["sources_after_a_failing_capture"], 1)

    def test_url_whose_only_capture_keeps_failing_is_lost_with_that_reason(self):
        self.pages[self.items[1].page] = {"20140101000000": page("", 599)}
        clock = datetime(2027, 1, 1, tzinfo=timezone.utc)
        with mock.patch.object(c, "now", lambda: clock):
            for _ in range(3):
                result = self.collect()
                clock += timedelta(hours=1)
        self.assertEqual(result["outcomes"]["capture_kept_failing"], 1)
        c.finish(self.out, "A")     # no loss to accept: this one is settled

    def test_broken_captures_do_not_stop_the_run_while_the_archive_works(self):
        self.items = [wanted(n) for n in range(9)]
        self.pages = {i.page: {"20140101000000": page("", 599) if n else page("text")}
                      for n, i in enumerate(self.items)}
        self.assertEqual(self.collect()["outcomes"], {"collected": 1, "archive_unreachable": 8})

    def test_accepting_the_loss_records_it(self):
        self.pages[self.items[1].page] = None
        self.collect()
        self.assertEqual(c.finish(self.out, "A", accept_unreachable=True)["outcomes"]["archive_unreachable"], 1)

    def test_stops_when_the_archive_is_down(self):
        self.items = [wanted(n) for n in range(9)]
        self.pages = dict.fromkeys((i.page for i in self.items), None)
        with self.assertRaisesRegex(ValueError, "cannot be reached"):
            self.collect()
        self.assertEqual(len(self.archive.requests), c.STOP_AFTER_UNREACHABLE)

    def test_other_settings_or_a_second_collector_are_refused(self):
        self.collect(limit=1)
        with self.assertRaisesRegex(ValueError, "other settings"):
            c.collect(self.out, "B", FakeArchive(self.pages))
        with open(self.out / "collection/attempts.jsonl", "r+b") as journal:
            c.fcntl.flock(journal, c.fcntl.LOCK_EX)
            with self.assertRaisesRegex(ValueError, "Another collector"):
                self.collect()

    def test_pause_is_remembered_by_the_next_run(self):
        until = datetime.now(timezone.utc) + timedelta(hours=1)
        with mock.patch.object(FakeArchive, "get", side_effect=c.Paused(until)), self.assertRaises(c.Paused):
            self.collect()
        with self.assertRaises(c.Paused):
            self.collect()
        self.assertEqual(self.archive.requests, [])
        (self.out / "collection/paused_until").write_text((until - timedelta(hours=2)).isoformat())
        self.assertEqual(self.collect()["outcomes"]["collected"], 3)

    def test_refusals_across_sites_stop_the_run_and_stay_final(self):
        for hosts, stops in ((["a", "b", "c", "d", "e", "f"], True), (["a"] * 6, False)):
            self.items = [wanted(n, f"http://{host}.org/{n}") for n, host in enumerate(hosts)]
            self.pages = {i.page: c.Response(403, {}, b"") for i in self.items}
            self.out = self.out.with_name(f"stops-{stops}")
            if stops:
                with self.assertRaisesRegex(ValueError, "refusing requests"):
                    self.collect()
                self.assertEqual(len(self.archive.requests), 5)
                self.pages = {i.page: {"20140101000000": page("text")} for i in self.items}
                self.assertEqual(self.collect()["outcomes"], {"blocked_by_archive": 5, "collected": 1})
                self.assertEqual(len(self.archive.requests), 2)     # only the sixth page
                self.assertIn(self.items[5].page, self.archive.requests[1])
            else:
                self.assertEqual(self.collect()["outcomes"], {"blocked_by_archive": 6})

    def test_moved_linked_or_opened_folder_is_refused_before_any_request(self):
        self.collect(limit=1)
        checkout = self.out.parent / "checkout"
        (checkout / ".git").mkdir(parents=True)
        (checkout / ".git/HEAD").write_text("ref: refs/heads/main")
        shutil.copytree(self.out, checkout / "sources")
        link = self.out.parent / "link"
        link.symlink_to(self.out)
        original = self.out

        def refused(folder, message):
            self.out = folder
            for command in (self.collect, lambda: c.finish(folder, "A")):
                with self.assertRaisesRegex(ValueError, message):
                    command()
                self.assertEqual(self.archive.requests, [])
        self.archive = FakeArchive({})
        refused(checkout / "sources", "outside a Git repository")
        refused(link, "not links")
        for path in (original, original / "documents", original / "collection/attempts.jsonl"):
            mode = stat.S_IMODE(path.stat().st_mode)
            path.chmod(mode | 0o040)
            refused(original, "closed to other users")
            path.chmod(mode)
        planted = original / "documents/planted"
        planted.symlink_to(checkout)
        refused(original, "not links")
        planted.unlink()
        with mock.patch.dict(os.environ, {"GIT_DIR": "/x"}):
            refused(original, "Git environment")
        self.out = original
        self.assertEqual(self.collect()["outcomes"]["collected"], 3)

    def test_finish_keeps_the_lock_until_the_result_is_final(self):
        self.collect()
        attempts, replace = [], Path.replace

        def interleave(path, target):
            for other in (self.collect, lambda: c.finish(self.out, "A")):
                with self.assertRaisesRegex(ValueError, "Another collector"):
                    other()
                attempts.append(path.name)
            return replace(path, target)
        with mock.patch.object(Path, "replace", interleave):
            c.finish(self.out, "A")
        self.assertEqual(attempts, ["sources.partial"] * 2)
        with self.assertRaisesRegex(ValueError, "already finished"):
            self.collect()

    def test_invalid_record_is_refused_before_the_list_is_final(self):
        self.collect()
        journal = self.out / "collection/attempts.jsonl"
        journal.write_bytes(journal.read_bytes().replace(b'"text":"text C0"', b'"text":"other"'))
        with self.assertRaisesRegex(ValueError, "Text digest"):
            c.finish(self.out, "A")
        self.assertFalse((self.out / "sources.jsonl").exists())

    def test_changed_document_is_noticed_at_the_end(self):
        self.collect()
        next((self.out / "documents").iterdir()).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            c.finish(self.out, "A")
        self.assertFalse((self.out / "sources.jsonl").exists())


class RealWorklist(unittest.TestCase):
    def test_every_cited_url_gives_a_unique_valid_request(self):
        items = c.worklist()
        self.assertEqual((len(items), len({i.id for i in items})), (743, 743))
        for item in items:
            archive = FakeArchive({item.page: {"20000101000000": page("text")}})
            outcome, row, *_ = c.collect_one(item, archive, "A")
            self.assertEqual(outcome, O.COLLECTED, item.url)
            self.assertEqual(e.url_key(row["retrieved_url"]), e.url_key(item.url))

    def test_labels_are_never_opened(self):
        opened, read = set(), Path.read_bytes
        with mock.patch.object(Path, "read_bytes", lambda path: opened.add(path.name) or read(path)):
            c.worklist()
        self.assertEqual(opened, {"protocol.json", "claims.jsonl", "citations.jsonl"})


if __name__ == "__main__":
    unittest.main()
