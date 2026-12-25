"""The human review page for E1 sheets, with invented claims and sources."""
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from tests.test_evidence_ranking import claim, source
from veritaslab import evidence_ranking as e
from veritaslab.evidence_run import private_directory, read_rows, write_private
from veritaslab.runner import canonical

PATH = Path(__file__).resolve().parents[1] / "experiments/evidence-v1/review.py"
spec = importlib.util.spec_from_file_location("e1_review", PATH)
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


class ReviewPage(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        claims = [claim(n) for n in range(6)]
        texts = [f"Menu\nPolitiFact\nReport {n}</script><b>{c.text}\n according to data." for n, c in enumerate(claims)]
        texts[4:] = [f"Report {c.id}: {c.text} according to data." for c in claims[4:]]
        self.sources = [source(c, text=t, document_sha256=e.sha256(t.encode())) for c, t in zip(claims, texts)]
        base = self.store("sources", self.sources)
        patch = mock.patch.object(e, "load_claims", lambda: claims)
        patch.start()
        self.addCleanup(patch.stop)
        self.base, self.flags, self.audit = base, self.root / "flags", self.root / "audit"
        e.write_flags(base, self.flags)

    def store(self, name, sources):
        base = private_directory(self.root / name)
        private_directory(base / "documents")
        for s in sources:
            write_private(base / "documents" / s.document_sha256, s.text.encode())
        write_private(base / "sources.jsonl", b"".join(
            canonical({**vars(s), "available_on": s.available_on.isoformat()}) for s in sources))
        return base

    def page(self, kind, folder):
        v.write_page(kind, self.base, folder)
        html = (folder / "review.html").read_text()
        return html, json.loads(re.search(r'id="data">(.*?)</script>', html, re.S)[1])

    def save(self, data, mark=lambda n: True, **changes):
        path = self.root / "marks.json"
        path.write_text(json.dumps({"kind": data["kind"], "review_id": data["review_id"],
                                    "sheet_sha256": data["sheet_sha256"], "attested": True,
                                    "statement": data["statement"],
                                    "marks": {i["id"]: mark(n) for n, i in enumerate(data["items"])}, **changes}))
        return path

    def test_both_sheets_go_through_the_page_into_the_audit(self):
        _, data = self.page("flags", self.flags)
        self.assertEqual((len(data["items"]), data["first"]), (4, 4))
        receipt = v.apply_marks("flags", self.flags, self.save(data, lambda n: n != 0))
        marked = (self.flags / "flags.jsonl").read_bytes()
        self.assertEqual((receipt["true"], receipt["marked_sheet_sha256"]), (3, e.sha256(marked)))
        self.assertEqual([r["keep"] for r in read_rows(marked)], [False, True, True, True])

        self.assertEqual(e.write_audit(self.base, self.audit, self.flags)["rows"], 5)
        _, data = self.page("audit", self.audit)
        v.apply_marks("audit", self.audit, self.save(data, lambda n: n < 3))
        self.assertEqual(e.audit_report(self.base, self.audit)["relevant_in_rows_used"], 3)

    def test_reviewer_sees_text_but_no_scores_ids_or_urls(self):
        v.apply_marks("flags", self.flags, self.save(self.page("flags", self.flags)[1]))
        e.write_audit(self.base, self.audit, self.flags)
        html, data = self.page("audit", self.audit)
        self.assertEqual(set(data["items"][0]), {"id", "claim", "excerpts", "text"})
        for hidden in ("example.org", "web.archive.org", "min_claim_coverage", "document_sha256", '"claim_id"'):
            self.assertNotIn(hidden, html)
        for item in data["items"]:
            parts, passage = data["texts"][item["text"]], item["excerpts"][0][0]
            self.assertIn("".join(parts), {s.text for s in self.sources})
            self.assertEqual([" ".join(p.split()) for p in parts[1::2]], [passage])

    def test_page_text_cannot_become_markup(self):
        html, data = self.page("flags", self.flags)
        self.assertEqual(html.count("</script>"), 2)
        self.assertIn("</script><b>", "".join(data["texts"][0]))
        self.assertIn("default-src 'none'", html)
        self.assertNotIn("innerHTML", html)

    def test_mentions_are_highlighted(self):
        self.assertEqual(v.highlighted("a PolitiFact b fact check", "politifact|fact check"),
                         ["a ", "PolitiFact", " b ", "fact check", ""])
        self.assertEqual(self.page("flags", self.flags)[1]["items"][0]["excerpts"][0][1], "PolitiFact")

    def test_unconfirmed_incomplete_or_foreign_marks_are_refused(self):
        _, data = self.page("flags", self.flags)
        before = (self.flags / "flags.jsonl").read_bytes()
        some = {data["items"][0]["id"]: True}
        every = {i["id"]: True for i in data["items"]}
        for change, message in (({"attested": False}, "not confirmed"), ({"statement": "I am fine"}, "not confirmed"),
                                ({"marks": some}, "every page"), ({"marks": {**every, "x": True}}, "invalid marks"),
                                ({"marks": dict.fromkeys(every, "true")}, "invalid marks"),
                                ({"sheet_sha256": "0" * 64}, "another sheet"), ({"kind": "audit"}, "another sheet"),
                                ({"review_id": "0" * 32}, "another review")):
            with self.assertRaisesRegex(ValueError, message):
                v.apply_marks("flags", self.flags, self.save(data, **change))
            self.assertEqual((self.flags / "flags.jsonl").read_bytes(), before)

    def test_a_second_review_of_the_same_sheet_is_separate(self):
        html, first = self.page("flags", self.flags)
        with self.assertRaisesRegex(ValueError, "already has a page"):
            v.write_page("flags", self.base, self.flags)
        again = self.root / "again"
        e.write_flags(self.base, again)
        _, second = self.page("flags", again)
        self.assertEqual(first["sheet_sha256"], second["sheet_sha256"])
        self.assertNotEqual(first["review_id"], second["review_id"])
        self.assertIn('"e1-review-" + data.review_id', html)
        with self.assertRaisesRegex(ValueError, "another review"):
            v.apply_marks("flags", again, self.save(first))
        self.assertEqual(v.apply_marks("flags", again, self.save(second))["review_id"], second["review_id"])

    def test_marked_sheet_is_never_shown_or_overwritten(self):
        _, data = self.page("flags", self.flags)
        marks = self.save(data)
        v.apply_marks("flags", self.flags, marks)
        for again in (lambda: v.write_page("flags", self.base, self.flags),
                      lambda: v.apply_marks("flags", self.flags, marks)):
            with self.assertRaisesRegex(ValueError, "already marked"):
                again()

    def test_page_refuses_sources_the_sheet_was_not_made_from(self):
        v.apply_marks("flags", self.flags, self.save(self.page("flags", self.flags)[1]))
        e.write_audit(self.base, self.audit, self.flags)
        e.write_flags(self.base, self.root / "unmarked")
        changed = []
        for s in self.sources:      # same IDs and URLs, other valid files
            text = "Another page.\n" * 200 + s.text
            changed.append(replace(s, text=text, text_sha256=e.sha256(text.encode()),
                                   document_sha256=e.sha256(text.encode())))
        other = self.store("other", changed)
        for kind, folder in (("audit", self.audit), ("flags", self.root / "unmarked")):
            with self.assertRaisesRegex(ValueError, "other sources|does not match these sources"):
                v.write_page(kind, other, folder)
            self.assertFalse((folder / "review.html").exists())
            v.write_page(kind, self.base, folder)

    def test_only_one_of_two_reviews_can_be_applied(self):
        _, data = self.page("flags", self.flags)
        first, refused, write = self.save(data), [], v.write_private
        second = first.with_name("second.json")
        second.write_text(first.read_text().replace("true", "false").replace('"attested": false', '"attested": true'))

        def interleave(path, content):      # the second reviewer applies while the first is writing
            with self.assertRaisesRegex(ValueError, "Another command"):
                v.apply_marks("flags", self.flags, second)
            refused.append(path.name)
            write(path, content)
        with mock.patch.object(v, "write_private", interleave):
            receipt = v.apply_marks("flags", self.flags, first)
        self.assertEqual(refused, ["review.json", "marked.partial"])
        with self.assertRaisesRegex(ValueError, "already marked"):
            v.apply_marks("flags", self.flags, second)
        self.assertEqual(json.loads((self.flags / "review.json").read_text()), receipt)
        self.assertEqual(e.sha256((self.flags / "flags.jsonl").read_bytes()), receipt["marked_sheet_sha256"])

    @unittest.skipUnless(shutil.which("node"), "needs node")
    def test_page_resumes_only_at_required_rows(self):
        html = PATH.with_suffix(".html").read_text()
        rows = re.search(r"// --- which rows.*?\n(.*?)// --- end ---", html, re.S)[1]
        cases = {"none marked": ([], 0, 200), "part": ([True] * 7, 7, 200),
                 "first 200 done": ([True] * 50 + [False] * 150, 199, 200),
                 "too few relevant": ([True] * 49 + [False] * 151, 200, 416), "all done": ([False] * 416, 415, 416)}
        script = ("const data = {first: 200, enough: 50, items: Array.from({length: 416}, (_, i) => ({id: `S${i}`}))};"
                  "let marks;\n" + rows + "console.log(JSON.stringify(" + json.dumps([m for m, *_ in cases.values()])
                  + ".map(m => { marks = Object.fromEntries(m.map((v, i) => [`S${i}`, v]));"
                    " return [resume(), needed()]; })));")
        done = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=True)
        self.assertEqual(json.loads(done.stdout), [[at, total] for _, at, total in cases.values()])

    def test_audit_needs_the_first_rows_and_more_only_if_few_are_relevant(self):
        v.apply_marks("flags", self.flags, self.save(self.page("flags", self.flags)[1]))
        e.write_audit(self.base, self.audit, self.flags)
        document = e._protocol_document()
        small = {**document, "threshold_audit": {**document["threshold_audit"], "review_rows": 4, "min_relevant": 2}}
        with mock.patch.object(v, "_protocol_document", lambda: small):
            _, data = self.page("audit", self.audit)
            self.assertEqual((data["first"], data["enough"], len(data["items"])), (4, 2, 6))
            ids = [i["id"] for i in data["items"]]
            for marks, message in (({i: True for i in ids[:3]}, "first 4 rows"),
                                   ({i: i == ids[0] for i in ids[:4]}, "whole sheet")):
                with self.assertRaisesRegex(ValueError, message):
                    v.apply_marks("audit", self.audit, self.save(data, marks=marks))
            v.apply_marks("audit", self.audit, self.save(data, marks={i: True for i in ids[:4]}))
        self.assertEqual([r["relevant"] for r in read_rows((self.audit / "sheet.jsonl").read_bytes())],
                         [True] * 4 + [None] * 2)


if __name__ == "__main__":
    unittest.main()
