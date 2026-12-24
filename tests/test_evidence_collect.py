"""E1 collector tests with an invented archive; nothing leaves this machine."""
import base64
from datetime import date
import gzip
import hashlib
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
from pathlib import Path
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
            rows = [[t, query["url"], base64.b32encode(hashlib.sha1(r.body).digest()).decode()]
                    for t, r in sorted(held.items()) if t <= query["to"]][int(query["limit"]):]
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
        outcome, row, body = self.one({"20140101000000": page("old"), "20141231235959": page("<p>right</p>"),
                                       "20150101000000": page("same day"), "20160101000000": page("late")})
        self.assertEqual((outcome, row["text"], row["available_on"]), (O.COLLECTED, "right", "2014-12-31"))
        self.assertEqual(row["retrieved_url"], "https://web.archive.org/web/20141231235959id_/http://www.example.org/1")
        self.assertIn("digest matches", row["date_evidence"])
        self.assertEqual(row["document_sha256"], c.sha256(body))
        self.assertEqual(len(self.archive.requests), 2)

    def test_dates_are_checked_even_if_the_archive_ignores_the_limit(self):
        reply = [["timestamp", "original", "digest"], ["20150101000000", "http://example.org/1", "x"],
                 ["20140101000000", "http://example.org/other", "x"]]
        self.assertEqual(self.one(c.Response(200, {}, json.dumps(reply).encode()))[0], O.NO_CAPTURE)

    def test_falls_back_to_an_older_capture_only_when_the_newer_one_is_unusable(self):
        old = {"20130101000000": page("<p>older</p>")}
        for bad in (page("", 302), page("<script>x</script>"), page(b"\xd0\xcf", kind="application/msword")):
            self.assertEqual(self.one({**old, "20140101000000": bad})[1]["text"], "older")
        outcome, row, _ = self.one({**old, "20140101000000": page("", 599)})
        self.assertEqual((outcome, row), (O.UNREACHABLE, None))

    def test_every_loss_has_a_reason(self):
        for pages, expected in (({}, O.NO_CAPTURE), (c.Response(403, {}, b""), O.BLOCKED),
                                (c.Response(200, {}, b""), O.NO_CAPTURE),
                                (c.Response(200, {}, b"<html>busy"), O.UNREACHABLE),
                                (c.Response(400, {}, b""), O.UNREACHABLE), (None, O.UNREACHABLE),
                                ({"20140101000000": page("", 404)}, O.NOT_SERVED),
                                ({"20140101000000": page("  ")}, O.NO_TEXT),
                                ({"20140101000000": page(b"PK", kind="application/zip")}, O.UNSUPPORTED)):
            self.assertEqual(self.one(pages)[0], expected)

    def test_already_archived_citation_uses_the_page_inside(self):
        item = wanted(1, "https://web.archive.org/web/20140605000000/https://example.org/a")
        outcome, row, _ = self.one({"20140101000000": page("text")}, item)
        self.assertEqual((outcome, row["cited_url"]), (O.COLLECTED, item.url))

    def test_same_page_allows_only_differences_the_archive_ignores(self):
        self.assertTrue(c.same_page("http://www.example.org:80/A%20b/?y=2&x=1", "https://example.org/a b?x=1&y=2"))
        for other in ("http://example.org/b", "http://example.org/a?x=1", "http://other.org/a", "ftp://example.org/a"):
            self.assertFalse(c.same_page("http://example.org/a", other), other)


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
            outcome, row, _ = c.collect_one(item, archive, "A")
            self.assertEqual(outcome, O.COLLECTED, item.url)
            self.assertEqual(e.url_key(row["retrieved_url"]), e.url_key(item.url))

    def test_labels_are_never_opened(self):
        opened, read = set(), Path.read_bytes
        with mock.patch.object(Path, "read_bytes", lambda path: opened.add(path.name) or read(path)):
            c.worklist()
        self.assertEqual(opened, {"protocol.json", "claims.jsonl", "citations.jsonl"})


if __name__ == "__main__":
    unittest.main()
