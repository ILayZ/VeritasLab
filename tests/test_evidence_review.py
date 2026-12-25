"""The human review page for E1 sheets, with invented claims and sources."""
import importlib.util
import json
from pathlib import Path
import re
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
        base = private_directory(self.root / "sources")
        private_directory(base / "documents")
        for s in self.sources:
            write_private(base / "documents" / s.document_sha256, s.text.encode())
        write_private(base / "sources.jsonl", b"".join(
            canonical({**vars(s), "available_on": s.available_on.isoformat()}) for s in self.sources))
        patch = mock.patch.object(e, "load_claims", lambda: claims)
        patch.start()
        self.addCleanup(patch.stop)
        self.base, self.flags, self.audit = base, self.root / "flags", self.root / "audit"
        e.write_flags(base, self.flags)

    def page(self, kind, folder):
        v.write_page(kind, self.base, folder)
        html = (folder / "review.html").read_text()
        return html, json.loads(re.search(r'id="data">(.*?)</script>', html, re.S)[1])

    def save(self, data, mark=lambda n: True, **changes):
        path = self.root / "marks.json"
        path.write_text(json.dumps({"kind": data["kind"], "sheet_sha256": data["sheet_sha256"], "attested": True,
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
                                ({"sheet_sha256": "0" * 64}, "another sheet"), ({"kind": "audit"}, "another sheet")):
            with self.assertRaisesRegex(ValueError, message):
                v.apply_marks("flags", self.flags, self.save(data, **change))
            self.assertEqual((self.flags / "flags.jsonl").read_bytes(), before)

    def test_marked_sheet_is_never_shown_or_overwritten(self):
        _, data = self.page("flags", self.flags)
        marks = self.save(data)
        v.apply_marks("flags", self.flags, marks)
        for again in (lambda: v.write_page("flags", self.base, self.flags),
                      lambda: v.apply_marks("flags", self.flags, marks)):
            with self.assertRaisesRegex(ValueError, "already marked"):
                again()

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
