"""E1 workflow tests: plan, attest, stage, run and score with a fixture model only."""
from dataclasses import replace
from datetime import date
import importlib.util
import json
from pathlib import Path
import shutil
import stat
import tempfile
import unittest
from unittest import mock

from veritaslab import evidence_ranking as e, evidence_run as contract
from veritaslab.runner import Reply, canonical, sha256

DRIVER = Path(__file__).resolve().parents[1] / "experiments/evidence-v1/driver.py"
CASES = 12
PROTOCOL = replace(e.Protocol.load(), min_cases_per_class=3, resamples=20)


def load_driver(path=DRIVER):
    spec = importlib.util.spec_from_file_location("e1_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


d = load_driver()
CLAIMS = [e.Claim(f"SYNTH-{n:02}", f"Invented{n} topic{n} doubled{n}", date(2015, 1, 1), f"G{n}",
                  frozenset({f"example.org/{n}"})) for n in range(CASES)]
LABELS = {c.id: n % 2 for n, c in enumerate(CLAIMS)}


def write_sources(folder):
    (folder / "documents").mkdir(parents=True)
    rows = []
    for n, c in enumerate(CLAIMS):
        text = f"Synthetic record. {c.text}"
        document = b"<html>" + text.encode()
        (folder / "documents" / sha256(document)).write_bytes(document)
        rows.append({"id": f"S{n}", "claim_id": c.id, "cited_url": f"https://example.org/{n}",
                     "kind": "archive_capture", "available_on": "2014-01-01",
                     "retrieved_url": f"https://web.archive.org/web/20140101000000/https://example.org/{n}",
                     "date_evidence": "capture timestamp", "document_sha256": sha256(document), "text": text,
                     "text_sha256": sha256(text.encode()), "http_status": 200, "collector": "A", "reviewer": None})
    (folder / "sources.jsonl").write_bytes(e._dump(rows))


def envelope(text, model=None, finish="stop"):
    return Reply("http_ok", json.dumps({"model": model or d.SETTINGS["name"], "choices": [
        {"finish_reason": finish, "message": {"content": text}}]}), 200)


def answer(body):
    fields = body["response_format"]["schema"]["properties"]
    return json.dumps({"id": fields["id"]["const"], "p_true": 0.3, "reason": "fixture",
                       "cited_passages": fields["cited_passages"]["enum"][-1]})


def mark(folder, relevant):
    path = folder / "sheet.jsonl"
    rows = contract.read_rows(path.read_bytes())
    path.write_bytes(e._dump({**r, "relevant": r["source_id"] in relevant} for r in rows))


def run_audit(sources, folder):
    """Every fixture source is relevant, so the primary threshold is kept."""
    flags = folder.with_name(folder.name + "-flags")
    e.write_flags(sources, flags)
    e.write_audit(sources, folder, flags)
    mark(folder, {f"S{n}" for n in range(len(CLAIMS))})
    return e.decide_threshold(sources, folder)["audit_sha256"]


class Workflow(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.sources, self.plan = self.tmp / "sources", self.tmp / "plan"
        self.stage, self.out = self.tmp / "stage", self.tmp / "out"
        self.label_reads = []
        for name, value in (("load_claims", lambda: CLAIMS),
                            ("_load_labels", lambda: self.label_reads.append(1) or LABELS)):
            patch = mock.patch.object(e, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.use_protocol(PROTOCOL)
        document = e._protocol_document()
        document["parameters"]["min_cases_per_class"] = PROTOCOL.min_cases_per_class
        for patch in (mock.patch.object(e, "_protocol_document", lambda: document),
                      mock.patch.dict(d.PROTOCOL["parameters"], document["parameters"])):
            patch.start()
            self.addCleanup(patch.stop)
        write_sources(self.sources)
        self.audit = self.tmp / "audit"
        self.audit_sha = run_audit(self.sources, self.audit)
        self.flags = self.tmp / "audit-flags"
        self.manifest = e.write_plan(self.sources, self.plan, self.audit, self.audit_sha)
        self.plan_sha = self.manifest["plan_sha256"]
        self.trials = {t.id: t for t in e.build_plan(self.sources, self.audit_sha, b"")[2]}

    def use_protocol(self, protocol):
        patch = mock.patch.object(e.Protocol, "load", return_value=protocol)
        patch.start()
        self.addCleanup(patch.stop)

    def make_stage(self):
        e.attest_support(self.sources, self.plan, self.plan_sha)
        self.label_reads.clear()
        receipt = d.stage(self.plan, self.stage, self.plan_sha)
        self.stage_sha = receipt["stage_sha256"]
        return receipt

    def make_run(self, transport=lambda body: envelope(answer(body))):
        requests = d.verify_stage(self.stage, self.stage_sha)
        return d.collect(requests, self.out, transport, contract.provenance(self.stage_sha, 1234, d.SETTINGS),
                         {i: 200 if len(b["response_format"]["schema"]["properties"]["cited_passages"]["enum"]) == 1
                          else 260 for i, b in requests})

    def score(self, **change):
        return e.score_run(**{**dict(sources_folder=self.sources, plan=self.plan, run=self.out,
                                     plan_sha256=self.plan_sha, stage_sha256=self.stage_sha), **change})

    def rows(self, name):
        return contract.read_rows((self.out / name).read_bytes())

    # Plan and support

    def test_changed_document_bytes_are_refused(self):
        next((self.sources / "documents").iterdir()).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "missing or changed"):
            e.build_plan(self.sources, self.audit_sha, b"")

    def test_stage_requires_enough_cases_and_attested_support(self):
        with self.assertRaises(FileNotFoundError):
            d.stage(self.plan, self.stage, self.plan_sha)
        with mock.patch.dict(LABELS, dict.fromkeys(LABELS, 1)):
            self.assertFalse(e.attest_support(self.sources, self.plan, self.plan_sha)["sufficient"])
        with self.assertRaisesRegex(ValueError, "attested"):
            d.stage(self.plan, self.stage, self.plan_sha)
        self.use_protocol(replace(PROTOCOL, min_cases_per_class=40))
        small = self.tmp / "small"
        audit_sha = run_audit(self.sources, self.tmp / "small-audit")
        files = e.build_plan(self.sources, audit_sha, b"")[3]
        for name, raw in files.items():
            (small / name).parent.mkdir(parents=True, exist_ok=True)
            (small / name).write_bytes(raw)
        result = {**json.loads(files["manifest.json"]), "plan_sha256": sha256(files["manifest.json"])}
        self.assertFalse(result["enough_cases"])
        e.attest_support(self.sources, small, result["plan_sha256"])
        with mock.patch.dict(d.PROTOCOL["parameters"], min_cases_per_class=40), \
                self.assertRaisesRegex(ValueError, "too few"):
            d.stage(small, self.stage, result["plan_sha256"])
        self.assertFalse(self.stage.exists())

    def test_stage_checks_the_plan_against_the_protocol(self):
        e.attest_support(self.sources, self.plan, self.plan_sha)
        support, manifest = self.plan / "private/support.json", self.plan / "manifest.json"
        attested, planned = json.loads(support.read_text()), json.loads(manifest.read_text())
        with self.assertRaisesRegex(ValueError, "registered"):
            d.stage(self.plan, self.stage, "0" * 64)
        for change in ({"minimum_per_class": 1}, {"minimum_per_class": 3.0}, {"sufficient": 1}, {"extra": 1}):
            support.write_bytes(canonical({**attested, **change}))
            with self.assertRaisesRegex(ValueError, "attested"):
                d.stage(self.plan, self.stage, self.plan_sha)
        for change, message in (({"cases": 1, "trials": 3}, "too few"), ({"trials": 1}, "three requests"),
                                ({"cases": True, "trials": 3}, "three requests")):
            raw = canonical({**planned, "enough_cases": True, **change})
            manifest.write_bytes(raw)
            support.write_bytes(canonical({**attested, "plan_sha256": sha256(raw)}))
            with self.assertRaisesRegex(ValueError, message):
                d.stage(self.plan, self.stage, sha256(raw))
        self.assertFalse(self.stage.exists())

    def test_attestation_reveals_no_counts(self):
        self.assertEqual(e.attest_support(self.sources, self.plan, self.plan_sha),
                         {"plan_sha256": self.plan_sha, "minimum_per_class": 3, "sufficient": True})

    # Stage

    def test_stage_has_no_arm_case_or_label_information(self):
        self.assertEqual(self.make_stage()["planned_calls"], 3 * CASES)
        names = {p.relative_to(self.stage).as_posix() for p in self.stage.rglob("*") if p.is_file()}
        self.assertEqual(names, {*d.CODE, *d.INPUTS, d.RECEIPT})
        requests = (self.stage / "requests.jsonl").read_text()
        for secret in ("SYNTH-", "relevant_evidence", "claim_only", "example.org"):
            self.assertNotIn(secret, requests)

    def test_changed_extra_linked_or_resealed_stage_is_refused(self):
        self.make_stage()
        path = self.stage / "requests.jsonl"
        original, receipt = path.read_bytes(), (self.stage / d.RECEIPT).read_bytes()
        changed = original.replace(b"topic1 ", b"topic9 ")
        path.write_bytes(changed)
        with self.assertRaisesRegex(ValueError, "changed"):
            d.verify_stage(self.stage, self.stage_sha)
        # Recomputing every receipt inside the folder must not help.
        plan = contract.strict_json((self.stage / "plan-manifest.json").read_text())
        plan["files_sha256"]["blind/requests.jsonl"] = sha256(changed)
        (self.stage / "plan-manifest.json").write_bytes(canonical(plan))
        (self.stage / d.RECEIPT).write_bytes(canonical(
            {"files_sha256": {n: d.digest(self.stage / n) for n in (*d.CODE, *d.INPUTS)}}))
        with self.assertRaisesRegex(ValueError, "registered"):
            d.verify_stage(self.stage, self.stage_sha)
        shutil.rmtree(self.stage)
        d.stage(self.plan, self.stage, self.plan_sha)
        self.assertEqual((self.stage / d.RECEIPT).read_bytes(), receipt)
        (self.stage / "crosswalk.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "leakage"):
            d.verify_stage(self.stage, self.stage_sha)
        (self.stage / "crosswalk.jsonl").unlink()
        (self.stage / "link").symlink_to(self.tmp)
        with self.assertRaisesRegex(ValueError, "link"):
            d.verify_stage(self.stage, self.stage_sha)

    def test_run_refuses_before_starting_a_server(self):
        self.make_stage()
        weights = self.tmp / "weights.gguf"
        weights.write_bytes(b"wrong")
        count, sha = 3 * CASES, self.stage_sha
        staged = load_driver(self.stage / "driver.py")
        with mock.patch.object(staged.subprocess, "Popen", side_effect=AssertionError("started")), \
                mock.patch.object(staged.signal, "signal"):
            for driver, output, calls, expected, message in (
                    (d, self.out, count, sha, "staged folder"), (staged, self.stage / "out", count, sha, "outside"),
                    (staged, self.out, count, "0" * 64, "registered"),
                    (staged, self.out, count - 1, sha, "max-calls"), (staged, self.out, count, sha, "pinned")):
                with self.assertRaisesRegex(ValueError, message):
                    driver.run(output, weights, weights, calls, expected)
        self.assertFalse(self.out.exists())

    def test_prompt_that_may_not_fit_the_context_stops_the_plan(self):
        with mock.patch.object(e.Cohort, "trials", return_value=[]):
            e.build_plan(self.sources, self.audit_sha, b"")
        settings = {**d.SETTINGS, "context_tokens": 1000}
        row = contract.read_rows((self.plan / "blind/requests.jsonl").read_bytes())[0]
        contract.request_body(row, d.SETTINGS)
        with self.assertRaisesRegex(ValueError, "context"):
            contract.request_body(row, settings)

    def test_real_token_count_over_the_limit_stops_before_the_first_call(self):
        limit = contract.prompt_limit(d.SETTINGS)
        self.assertEqual(limit, 8192 - 256)
        for size in (limit, limit + 1):
            def post(port, path, body):
                return {"prompt": "x"} if path == "/apply-template" else {"tokens": [0] * size}
            if size == limit:
                self.assertEqual(d.count_tokens([("a", {})], 1, post), {"a": limit})
            else:
                with self.assertRaisesRegex(ValueError, "limit is"):
                    d.count_tokens([("a", {})], 1, post)

    def test_memory_check_is_at_least_as_long_as_the_longest_prompt(self):
        limit = contract.prompt_limit(d.SETTINGS)
        for ratio, extra in ((1, 15), (0.5, 15), (1.5, 3)):
            for longest in (200, 1500, limit - 40):
                body, tokens = d.invented_request(
                    longest, lambda b: int(ratio * b["messages"][0]["content"].count("word")) + extra)
                self.assertTrue(longest <= tokens <= limit, (ratio, longest, tokens))
        with self.assertRaisesRegex(ValueError, "required length"):
            d.invented_request(1500, lambda b: 5)

    def test_changed_analysis_code_invalidates_the_plan(self):
        real = Path.read_bytes
        with mock.patch.object(Path, "read_bytes",
                               lambda path: real(path) + (b"#" if path.name == "metrics.py" else b"")):
            with self.assertRaisesRegex(ValueError, "registered"):
                e.check_plan(self.plan, e.build_plan(self.sources, self.audit_sha, b"")[3], self.plan_sha)

    # Run

    def test_unusual_line_separators_in_a_reply_survive(self):
        self.make_stage()

        def transport(body):
            return envelope(json.dumps({**json.loads(answer(body)), "reason": "a\u2028b\u2029c\u0085d"},
                                       ensure_ascii=False))
        self.make_run(transport)
        report = self.score()
        self.assertEqual(report["arms"]["relevant_evidence"]["valid_fraction"], 1)

    def test_failures_are_recorded_as_null_and_never_retried(self):
        self.make_stage()
        bad = [Reply("transport_error", error="TimeoutError"), Reply("http_error", "{}", 400),
               Reply("response_too_large", http_status=200), envelope("{}", finish="length"),
               envelope("{}", model="other"), Reply("http_ok", "[]", 200), envelope("bad \ud800"), envelope(None)]
        queue, sent = list(bad), []

        def transport(body):
            sent.append(body)
            return queue.pop(0) if queue else envelope("not json")
        self.make_run(transport)
        self.assertEqual(len(sent), 3 * CASES)
        self.assertEqual([r["status"] for r in self.rows("journal.jsonl")[:8]],
                         ["transport_error", "http_error", "response_too_large", "incomplete_response",
                          "model_mismatch", "invalid_response", "invalid_response", "invalid_response"])
        self.assertEqual([r["response"] for r in self.rows("replies.jsonl")[:9]], [None] * 8 + ["not json"])
        # A complete run full of failures is still a real run: scored, and invalid.
        self.assertEqual(self.score()["decision"], "invalid_run")

    def test_deadline_stops_calls_but_keeps_every_row(self):
        self.make_stage()
        with mock.patch.dict(d.SETTINGS, run_deadline_seconds=0):
            summary = self.make_run(lambda body: self.fail("called after the deadline"))
        self.assertEqual(summary["statuses"], {"not_attempted_deadline": 3 * CASES})
        self.assertEqual(self.score()["decision"], "invalid_run")

    def test_outputs_are_owner_only_and_never_overwritten(self):
        self.make_stage()
        self.make_run()
        for root in (self.plan, self.stage, self.out):
            for path in (root, *root.rglob("*")):
                self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700 if path.is_dir() else 0o600, path)
        with self.assertRaises(FileExistsError):
            self.make_run(lambda body: self.fail("must not call"))

    def test_private_output_is_refused_in_repositories_and_open_folders(self):
        (self.tmp / "repo/.git").mkdir(parents=True)
        contract.private_directory(self.tmp / "repo/empty-marker-is-fine")
        (self.tmp / "repo/.git/HEAD").write_text("ref")
        (self.tmp / "linked").mkdir()
        (self.tmp / "linked/.git").write_text("gitdir: elsewhere")
        (self.tmp / "open").mkdir()
        (self.tmp / "open").chmod(0o777)
        for parent in ("repo", "repo/new/deep", "linked", "open", "open/new"):
            with self.assertRaises(ValueError):
                contract.private_directory(self.tmp / parent / "out")
        for name in contract.GIT_OVERRIDES:
            with mock.patch.dict(contract.os.environ, {name: "/x"}), self.assertRaisesRegex(ValueError, "Unset"):
                contract.private_directory(self.tmp / "overridden")
        self.assertFalse((self.tmp / "repo/new").exists() or (self.tmp / "open/new").exists())

    # Scoring

    def test_complete_run_scores_after_verification(self):
        self.make_stage()
        relevant = {t.id: LABELS[t.claim_id] for t in self.trials.values() if t.arm is e.Arm.RELEVANT}

        def transport(body):
            row = json.loads(answer(body))
            row["p_true"] = (0.1, 0.9)[relevant[row["id"]]] if row["id"] in relevant else 0.5
            return envelope(json.dumps(row))
        self.make_run(transport)
        report = self.score()
        self.assertEqual(report["decision"], "advance_to_new_confirmatory_set")
        self.assertEqual(report["stage_sha256"], self.stage_sha)
        self.assertEqual(self.label_reads, [1])
        tokens = report["token_matching"]
        self.assertEqual(tokens["mean_prompt_tokens"],
                         {"claim_only": 200, "irrelevant_evidence": 260, "relevant_evidence": 260})
        self.assertEqual((tokens["largest_passage_token_ratio"], tokens["cases_over_word_ratio_limit"]), (1, 0))

    def test_token_imbalance_is_measured_on_the_passages(self):
        _, cohort, trials, _ = e.build_plan(self.sources, self.audit_sha, b"")
        size = {e.Arm.CLAIM_ONLY: 200, e.Arm.RELEVANT: 300, e.Arm.IRRELEVANT: 250}
        report = cohort.token_matching(trials, {t.id: size[t.arm] for t in trials})
        self.assertEqual(report["largest_passage_token_ratio"], 2)
        self.assertEqual(report["mean_passage_tokens_relevant_minus_irrelevant"], 50)
        self.assertEqual(report["cases_over_word_ratio_limit"], CASES)

    # Threshold audit

    def test_audit_counts_rejected_relevant_sources_without_labels(self):
        # One source shares two of a longer claim's eight content words: 25%.
        long = replace(CLAIMS[0], text="Invented0 topic0 alpha beta gamma delta epsilon zeta")
        with mock.patch.object(e, "load_claims", lambda: [long, *CLAIMS[1:]]):
            e.write_audit(self.sources, self.tmp / "audit2", self.flags)
            row = contract.read_rows((self.tmp / "audit2/sheet.jsonl").read_bytes())[0]
            self.assertEqual(set(row), {"source_id", "claim", "closest_passage", "document_sha256", "relevant"})
            mark(self.tmp / "audit2", {"S0"})
            report = e.decide_threshold(self.sources, self.tmp / "audit2")
            with self.assertRaisesRegex(ValueError, "with min_claim_coverage 0.2"):
                e.write_plan(self.sources, self.tmp / "plan2", self.tmp / "audit2", report["audit_sha256"])
            changed = json.loads(e._protocol_bytes())
            changed["parameters"]["min_claim_coverage"] = 0.2
            with mock.patch.object(e, "_protocol_bytes", lambda: canonical(changed)):
                e.check_audit(self.sources, self.tmp / "audit2", report["audit_sha256"])
                changed["parameters"]["max_passages"] = 2
                with self.assertRaisesRegex(ValueError, "audited one"):
                    e.check_audit(self.sources, self.tmp / "audit2", report["audit_sha256"])
        self.assertEqual((report["rows_used"], report["relevant_in_rows_used"], report["rows"]), (CASES, 1, CASES))
        self.assertEqual([t["relevant_sources_rejected"] for t in report["thresholds"]], [0, 1, 1])
        self.assertEqual([t["claims_with_passages"] for t in report["thresholds"]], [CASES, CASES - 1, CASES - 1])
        self.assertEqual(report["threshold_to_freeze"], 0.2)
        self.assertEqual(self.label_reads, [])

    def test_threshold_rule(self):
        audit = e._protocol_document()["threshold_audit"]

        def choose(rejected, relevant, impossible=False):
            options = [{"min_claim_coverage": t, "relevant_sources_rejected": rejected if t == 0.3 else 0,
                        "class_minimum_impossible": impossible and t == 0.3} for t in audit["min_claim_coverage"]]
            return e.choose_threshold(options, relevant, audit)
        self.assertEqual([choose(0, 50), choose(5, 50), choose(6, 50), choose(0, 50, True), choose(0, 0, True),
                          choose(0, 0)], [0.3, 0.3, 0.2, 0.2, 0.2, None])

    def test_review_amount_is_fixed_in_advance(self):
        audit = e._protocol_document()["threshold_audit"]
        self.assertEqual((audit["review_rows"], audit["min_relevant"]), (200, 50))

        def used(*marks):
            return len(e.required_marks(list(enumerate(marks)), audit))
        enough, few = [True] * 50 + [False] * 150, [True] * 49 + [False] * 151
        self.assertEqual(used(*enough, *[None] * 100), 200)
        self.assertEqual(used(*enough, *[True] * 100), 200)     # extra marks do not count
        self.assertEqual(used(*few, *[False] * 100), 300)
        self.assertEqual(used(True, False), 2)
        for marks, message in (([*enough[:-1], None, True], "first 200"), ([*few, None], "whole sheet"),
                               ([True, None], "first 2 ")):
            with self.assertRaisesRegex(ValueError, message):
                used(*marks)

    def test_audit_starts_only_from_the_primary_threshold(self):
        self.use_protocol(replace(PROTOCOL, min_claim_coverage=0.4))
        for step, folders in ((e.write_audit, (self.tmp / "audit2", self.flags)), (e.decide_threshold, (self.audit,))):
            with self.assertRaisesRegex(ValueError, "primary"):
                step(self.sources, *folders)

    def test_plan_needs_the_registered_audit(self):
        def plan(sha=self.audit_sha):
            return e.write_plan(self.sources, self.tmp / "plan2", self.audit, sha)
        self.assertEqual(self.manifest["audit_sha256"], self.audit_sha)
        with self.assertRaisesRegex(ValueError, "registered"):
            plan("0" * 64)
        path = self.audit / "decision.json"
        forged = canonical({**json.loads(path.read_text()), "threshold_to_freeze": 0.2})
        path.write_bytes(forged)
        with self.assertRaisesRegex(ValueError, "does not follow"):
            plan(sha256(forged))
        e.write_audit(self.sources, self.tmp / "audit2", self.flags)
        with self.assertRaises(FileNotFoundError):
            e.write_plan(self.sources, self.tmp / "plan2", self.tmp / "audit2", self.audit_sha)
        mark(self.tmp / "audit2", set())
        nothing = e.decide_threshold(self.sources, self.tmp / "audit2")
        with self.assertRaisesRegex(ValueError, "no relevant source"):
            e.write_plan(self.sources, self.tmp / "plan2", self.tmp / "audit2", nothing["audit_sha256"])
        self.assertFalse((self.tmp / "plan2").exists())

    def test_fallback_threshold_cannot_replace_missing_relevance(self):
        # Sources share 3 of 12 claim words: no case at 30%, every case at 20%.
        extra = " alpha beta gamma delta epsilon zeta eta theta iota"
        claims, audit = [replace(c, text=c.text + extra) for c in CLAIMS], self.tmp / "audit2"
        with mock.patch.object(e, "load_claims", lambda: claims):
            e.write_audit(self.sources, audit, self.flags)
            mark(audit, set())
            report = e.decide_threshold(self.sources, audit)
            self.assertEqual([t["cases"] for t in report["thresholds"]], [CASES, 0, 0])
            self.assertEqual((report["threshold_to_freeze"], report["relevant_in_rows_used"]), (0.2, 0))
            changed = json.loads(e._protocol_bytes())
            changed["parameters"]["min_claim_coverage"] = 0.2
            with mock.patch.object(e, "_protocol_bytes", lambda: canonical(changed)), \
                    self.assertRaisesRegex(ValueError, "no relevant source"):
                e.write_plan(self.sources, self.tmp / "plan2", audit, report["audit_sha256"])
        self.assertFalse((self.tmp / "plan2").exists())

    def test_protocol_change_after_the_sheet_stops_the_audit(self):
        e.write_audit(self.sources, self.tmp / "audit2", self.flags)
        mark(self.tmp / "audit2", {"S0"})
        raw = e._protocol_bytes()
        with mock.patch.object(e, "_protocol_bytes", lambda: raw + b" "), \
                self.assertRaisesRegex(ValueError, "changed since"):
            e.decide_threshold(self.sources, self.tmp / "audit2")

    # Pages flagged only for their text

    def flagged_sources(self):
        """S0 has a menu link, S1 reports a finding, S2 has a fact-check URL, S3 is too late."""
        folder = self.tmp / "flagged"
        shutil.copytree(self.sources, folder)
        rows = contract.read_rows((folder / "sources.jsonl").read_bytes())
        extra = {0: " Menu Fact Checker", 1: " PolitiFact found this false", 2: " fact check", 3: " fact check"}
        for n, row in enumerate(rows):      # padded so that lengths still match
            text = row["text"] + " filler" * 20 + extra.get(n, "")
            row.update(text=text, text_sha256=sha256(text.encode()))
        claims = list(CLAIMS)
        url = "https://example.org/fact-check/2"
        rows[2].update(cited_url=url, retrieved_url=f"https://web.archive.org/web/20140101000000/{url}")
        claims[2] = replace(claims[2], cited=frozenset({e.url_key(url)}))
        claims[3] = replace(claims[3], as_of=date(2014, 1, 1))
        (folder / "sources.jsonl").write_bytes(e._dump(rows))
        patch = mock.patch.object(e, "load_claims", lambda: claims)
        patch.start()
        self.addCleanup(patch.stop)
        return folder

    def test_a_person_can_clear_only_pages_flagged_for_their_text(self):
        sources, flags, audit = self.flagged_sources(), self.tmp / "flags2", self.tmp / "audit2"
        self.assertEqual(e.write_flags(sources, flags)["pages_to_mark"], 2)
        path = flags / "flags.jsonl"
        rows = contract.read_rows(path.read_bytes())
        self.assertEqual(set(rows[0]), {"text_sha256", "documents", "mentions", "keep"})
        self.assertEqual(len(rows[0]["mentions"]), 1)
        for bad, message in ((rows, "every flagged"), ([{**r, "keep": 1} for r in rows], "every flagged"),
                             ([{**rows[0], "keep": True}, rows[1]], "every flagged"),
                             ([{**rows[0], "keep": True}], "does not match"),
                             ([{**r, "keep": True, "text_sha256": "0" * 64} for r in rows], "does not match")):
            path.write_bytes(e._dump(bad))
            with self.assertRaisesRegex(ValueError, message):
                e.write_audit(sources, audit, flags)
        self.assertFalse(audit.exists())
        path.write_bytes(e._dump({**r, "keep": "Menu" in r["mentions"][0]} for r in rows))
        receipt = e.write_audit(sources, audit, flags)
        self.assertEqual((receipt["flagged_pages_kept"], receipt["flagged_pages_dropped"]), (1, 1))
        mark(audit, {"S0"})
        report = e.decide_threshold(sources, audit)
        self.assertEqual(report["source_exclusions"], {
            "text_mentions_fact_check": 1, "fact_check_source": 1, "not_available_before_claim": 1})
        manifest = e.write_plan(sources, self.tmp / "plan2", audit, report["audit_sha256"])
        self.assertEqual(manifest["source_exclusions"], report["source_exclusions"])
        self.assertTrue(e.attest_support(sources, self.tmp / "plan2", manifest["plan_sha256"])["sufficient"])
        prompts = (self.tmp / "plan2/blind/requests.jsonl").read_text()
        self.assertTrue("Menu Fact Checker" in prompts)
        self.assertFalse("PolitiFact found" in prompts)

    def test_page_decisions_cannot_change_after_the_audit(self):
        sources, flags, audit = self.flagged_sources(), self.tmp / "flags2", self.tmp / "audit2"
        e.write_flags(sources, flags)

        def decide(folder, keep):
            path = folder / "flags.jsonl"
            path.write_bytes(e._dump({**r, "keep": keep} for r in contract.read_rows(path.read_bytes())))
        decide(flags, False)
        e.write_audit(sources, audit, flags)
        mark(audit, {"S5"})
        sha = e.decide_threshold(sources, audit)["audit_sha256"]
        decide(audit, True)
        with self.assertRaisesRegex(ValueError, "page decisions"):
            e.write_plan(sources, self.tmp / "plan2", audit, sha)
        decide(audit, False)
        plan_sha = e.write_plan(sources, self.tmp / "plan2", audit, sha)["plan_sha256"]
        decide(self.tmp / "plan2/private", True)
        with self.assertRaisesRegex(ValueError, "registered"):
            e.attest_support(sources, self.tmp / "plan2", plan_sha)

    def test_stale_or_altered_audit_is_refused(self):
        changed = [replace(CLAIMS[0], text=CLAIMS[0].text + " again"), *CLAIMS[1:]]
        with mock.patch.object(e, "load_claims", lambda: changed), self.assertRaisesRegex(ValueError, "other sources"):
            e.audit_report(self.sources, self.audit)
        path = self.audit / "sheet.jsonl"
        good = path.read_bytes()
        rows = contract.read_rows(good)
        for bad in (rows[1:], rows[::-1], [{**rows[0], "closest_passage": "other"}, *rows[1:]],
                    [{**rows[0], "relevant": "yes"}, *rows[1:]]):
            path.write_bytes(e._dump(bad))
            with self.assertRaisesRegex(ValueError, "relevant"):
                e.audit_report(self.sources, self.audit)
        path.write_bytes(good)
        with (self.sources / "sources.jsonl").open("ab") as file:
            file.write(b"\n")
        with self.assertRaisesRegex(ValueError, "other sources"):
            e.audit_report(self.sources, self.audit)

    def test_audit_sheet_is_refused_inside_a_repository(self):
        (self.tmp / "repo/.git").mkdir(parents=True)
        (self.tmp / "repo/.git/HEAD").write_text("ref")
        with self.assertRaisesRegex(ValueError, "Git"):
            e.write_audit(self.sources, self.tmp / "repo/audit", self.flags)

    def reseal(self):
        summary = json.loads((self.out / "summary.json").read_text())
        for name in ("manifest.json", "journal.jsonl", "replies.jsonl"):
            summary[name.split(".")[0] + "_sha256"] = d.digest(self.out / name)
        (self.out / "summary.json").write_bytes(canonical(summary))

    def test_unbacked_or_altered_runs_never_open_the_labels(self):
        self.make_stage()
        self.make_run()
        saved = {p.name: p.read_bytes() for p in self.out.iterdir()}
        journal, replies = self.rows("journal.jsonl"), self.rows("replies.jsonl")
        manifest = json.loads(saved["manifest.json"])
        better = {**replies[0], "response": replies[0]["response"].replace("0.3", "0.9")}
        attacks = {
            "handwritten replies only": {n: None for n in saved if n != "replies.jsonl"},
            "interrupted": {"summary.json": None},
            "extra file": {"notes.txt": b""},
            "edited reply": {"replies.jsonl": e._dump([better, *replies[1:]])},
            "missing row": {"journal.jsonl": e._dump(journal[1:]), "replies.jsonl": e._dump(replies[1:])},
            "reordered": {"journal.jsonl": e._dump(journal[::-1]), "replies.jsonl": e._dump(replies[::-1])},
            "other request": {"journal.jsonl": e._dump([{**journal[0], "request_sha256": "0" * 64}, *journal[1:]])},
            "other status": {"journal.jsonl": e._dump([{**journal[0], "status": "http_error"}, *journal[1:]])},
            "other token count": {"journal.jsonl": e._dump([{**journal[0], "prompt_tokens": 9000}, *journal[1:]])},
            "other weights": {"manifest.json": canonical({**manifest, "weights_sha256": "0" * 64})},
            "other flags": {"manifest.json": canonical({**manifest, "server_flags": []})},
            "other stage": {"manifest.json": canonical({**manifest, "stage_sha256": "0" * 64})}}
        for name, changes in attacks.items():
            with self.subTest(name):
                shutil.rmtree(self.out)
                self.out.mkdir()
                for file, raw in {**saved, **changes}.items():
                    if raw is not None:
                        (self.out / file).write_bytes(raw)
                if (self.out / "summary.json").exists() and (self.out / "manifest.json").exists():
                    self.reseal()       # consistent local hashes must not be enough
                with self.assertRaises(ValueError):
                    self.score()
        for change in ({"plan_sha256": "0" * 64}, {"stage_sha256": "0" * 64}):
            with self.assertRaisesRegex(ValueError, "registered"):
                self.score(**change)
        self.assertEqual(self.label_reads, [])


if __name__ == "__main__":
    unittest.main()
