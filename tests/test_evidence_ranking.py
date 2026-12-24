"""Synthetic tests for E1: leakage guards, matched controls and the decision rule."""
from dataclasses import replace
from datetime import date
import importlib.util
import json
from pathlib import Path
import unittest
from unittest import mock

from veritaslab import evidence_ranking as e
from veritaslab.evidence_run import Forecast, parse_forecast, reply_schema

PROTOCOL = replace(e.Protocol.load(), min_cases_per_class=10, resamples=200)
SETTINGS = e._protocol_document()["model"]
TOPICS = ("harbor bridge toll", "school lunch budget", "wheat export tariff", "river dam repair",
          "hospital nurse ratio", "prison bail reform", "solar panel rebate", "library book fund")


def claim(n, group=None, day=None):
    text = f"The {TOPICS[n % len(TOPICS)]} item{n} grew by {n} percent"
    return e.Claim(f"C{n:02}", text, day or date(2015, 1, 1), group or f"G{n:02}",
                   frozenset(f"example.org/{n}/{x}" for x in "abcde"))


def source(c, suffix="a", day=date(2014, 1, 1), text=None, **changes):
    text = text or f"Official record {int(c.id[1:])}{suffix}: {c.text} according to annual data."
    url = f"https://example.org/{int(c.id[1:])}/{suffix}"
    values = dict(id=f"{c.id}-{suffix}", claim_id=c.id, cited_url=url, kind="archive_capture",
                  retrieved_url=f"https://web.archive.org/web/{day:%Y%m%d}120000/{url}", available_on=day,
                  date_evidence="capture timestamp", document_sha256=e.sha256(b"raw" + text.encode()),
                  text=text, text_sha256=e.sha256(text.encode()), http_status=200, collector="A", reviewer=None)
    return e.Source(**{**values, **changes})


def cohort(size=24):
    claims = [claim(n) for n in range(size)]
    return e.Cohort.build(claims, [source(c) for c in claims], PROTOCOL)


def reply(trial, p, cited=()):
    return json.dumps({"id": trial.id, "p_true": p, "cited_passages": list(cited), "reason": "x"})


class SourceProvenance(unittest.TestCase):
    def test_capture_must_match_the_cited_page_and_date(self):
        c = claim(1)
        for change in ({"retrieved_url": "https://web.archive.org/web/20140101120000/https://other.example/x"},
                       {"retrieved_url": "https://web.archive.org/web/2014/https://example.org/1/a"},
                       {"retrieved_url": "https://example.org/1/a"},
                       {"available_on": date(2013, 1, 1)}, {"text_sha256": "0" * 64}, {"document_sha256": "x"},
                       {"kind": "stated_publication"}, {"date_evidence": " "}):
            with self.assertRaises(ValueError, msg=change):
                source(c, **change)

    def test_live_pages_need_to_be_reviewed_pdfs(self):
        pdf = dict(kind="fixed_document", cited_url="https://example.org/1/a.pdf",
                   retrieved_url="http://www.example.org/1/a.pdf")
        source(claim(1), **pdf, reviewer="B")
        for reviewer in (None, " ", "A"):
            with self.assertRaises(ValueError):
                source(claim(1), **pdf, reviewer=reviewer)
        with self.assertRaises(ValueError):
            source(claim(1), kind="fixed_document", retrieved_url="https://example.org/1/a", reviewer="B")

    def test_uncited_source_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "not cited"):
            e.Cohort.build([claim(1)], [source(claim(1), "z")], PROTOCOL)

    def test_equivalent_urls_share_one_key(self):
        key = "example.org/a"
        for url in ("http://example.org/a/", "https://www.EXAMPLE.org./a", "https://example.org:443/a#x",
                    "https://web.archive.org/web/20140101000000id_/http://example.org/a"):
            self.assertEqual(e.url_key(url), key)
        for url in ("ftp://example.org/a", "https://user:pw@example.org/a", "/a"):
            with self.assertRaises(ValueError):
                e.url_key(url)


class SourceAdmission(unittest.TestCase):
    def reason(self, c, *sources):
        return e.admit_sources(c, sources, PROTOCOL)[1]

    def test_fact_checks_are_recognized_by_host_path_or_text(self):
        for url in ("https://www.politifact.com/a", "https://factcheck.org./record",
                    "https://paper.example/fact-checker/a", "https://radio.example/2012/06/poligraph_partl.shtml",
                    "https://web.archive.org/web/20150101000000/http://www.snopes.com/politics/x.asp",
                    "https://archive.org/x?url=https%3A%2F%2Fwww.fullfact.org%2Fa",
                    "https://web.archive.org/web/20140101000000/https://factcheck.org./record"):
            self.assertTrue(e.is_fact_check_url(url, PROTOCOL), url)
        for url in ("https://mypoynter.org/a", "https://snopes.community/a", "https://census.gov/quickfacts/me"):
            self.assertFalse(e.is_fact_check_url(url, PROTOCOL), url)
        s = source(claim(1), text="PolitiFact rated this item1")
        self.assertEqual(self.reason(claim(1), s), {s.id: e.Exclusion.FACT_CHECK_TEXT})
        cleared = frozenset({s.text_sha256})
        self.assertEqual(e.admit_sources(claim(1), [s], PROTOCOL, cleared)[0], [s])
        url = "https://example.org/fact-check/a"
        blocked = source(claim(1), text=s.text, cited_url=url,
                         retrieved_url=f"https://web.archive.org/web/20140101000000/{url}")
        self.assertEqual(e.admit_sources(claim(1), [blocked], PROTOCOL, cleared)[1],
                         {blocked.id: e.Exclusion.FACT_CHECK})

    def test_evidence_must_strictly_predate_the_claim(self):
        c = claim(1)
        s = source(c, day=c.as_of)
        self.assertEqual(self.reason(c, s), {s.id: e.Exclusion.NOT_BEFORE_CLAIM})
        self.assertEqual(self.reason(c, source(c, day=date(2014, 12, 31))), {})

    def test_repeated_url_or_content_counts_once(self):
        c = claim(1)
        same_text = source(c, "b", text=source(c).text)
        same_url = source(c, id="C01-z", text="Different item1 text")
        self.assertEqual(self.reason(c, source(c), same_text, same_url),
                         {s.id: e.Exclusion.DUPLICATE for s in (same_text, same_url)})

    def test_every_lost_case_has_a_reason(self):
        a, b, c, d = (claim(n) for n in range(4))
        built = e.Cohort.build([a, b, c, d], [source(a), source(b), source(c, text="zzz qqq")], PROTOCOL)
        self.assertEqual({x.claim.id for x in built.cases}, {a.id, b.id})
        self.assertEqual(built.case_exclusions,
                         {c.id: e.Exclusion.NO_MATCHING_PASSAGE, d.id: e.Exclusion.NO_SOURCE})


class PassageSelection(unittest.TestCase):
    def test_finds_the_matching_window_and_limits_passages(self):
        c = claim(1)
        long = "filler " * 500 + c.text + " filler" * 500
        packet = e.select_packet(c, [source(c, s, text=long + s) for s in "abcde"], PROTOCOL)
        self.assertEqual(len(packet.passages), PROTOCOL.max_passages)
        self.assertEqual(len({p.source_id for p in packet.passages}), PROTOCOL.max_passages)
        for p in packet.passages:
            self.assertIn("item1", p.text)
            self.assertLessEqual(len(p.text.split()), PROTOCOL.window_words)

    def test_unsuccessful_retrieval_is_refused(self):
        for status in (404, 301, None, True, "200"):
            with self.assertRaisesRegex(ValueError, "successfully"):
                source(claim(1), http_status=status)

    def test_donor_that_would_count_as_relevant_is_refused(self):
        own = replace(claim(1), text="alpha beta gamma delta epsilon zeta eta theta iota kappa")
        packet = e.select_packet(own, [source(own, text=own.text + " filler" * 50)], PROTOCOL)
        for shared, allowed in ((2, True), (3, False), (4, False)):      # the threshold is 3 of 10 words
            other = replace(claim(2), text=" ".join(own.text.split()[:shared]) + " lambda mu nu")
            donor = e.select_packet(other, [source(other, text=other.text + " filler" * 55)], PROTOCOL)
            self.assertEqual(e.is_match(own, packet, donor, PROTOCOL), allowed, shared)

    def test_same_document_under_another_url_is_not_unrelated(self):
        own, other = claim(1), claim(2)
        words = [*own.text.split(), *["filler"] * 200, *other.text.split()]
        a, b = (source(c, text=" ".join(words)) for c in (own, other))
        packets = {c.id: e.select_packet(c, [s], PROTOCOL) for c, s in ((own, a), (other, b))}
        self.assertNotEqual(packets[own.id].passages[0].text, packets[other.id].passages[0].text)
        self.assertNotEqual(a.key, b.key)
        self.assertFalse(e.is_match(own, packets[own.id], packets[other.id], PROTOCOL))

    def test_sample_error_page_matches_no_development_claim(self):
        page = ("Page not found. Sorry, we can't find the page you're looking for. It's possible that it has moved. "
                "All rights reserved. Don't have an account? Sign up for news and politics.")
        for c in e.load_claims():
            url = "https://" + min(c.cited, default="example.org/x")
            s = e.Source("x", c.id, url, "archive_capture", f"https://web.archive.org/web/20000101000000/{url}",
                         date(2000, 1, 1), "capture", "0" * 64, page, e.sha256(page.encode()), 200, "A", None)
            self.assertEqual(e.select_packet(c, [s], PROTOCOL).passages, (), c.text)

    def test_text_without_spaces_is_capped(self):
        c = claim(1)
        packet = e.select_packet(c, [source(c, text=c.text + " " + "é9" * 25_000)], PROTOCOL)
        self.assertLessEqual(len(packet.passages[0].text.encode()), PROTOCOL.max_passage_bytes)

    def test_last_words_of_a_document_are_reachable(self):
        c = claim(1)
        packet = e.select_packet(c, [source(c, text="filler " * 173 + c.text)], PROTOCOL)
        self.assertIn("1 percent", packet.passages[0].text)


class DonorMatching(unittest.TestCase):
    def test_donors_are_unrelated_and_reuse_is_capped(self):
        built = cohort()
        self.assertEqual(len(built.cases), 24)
        donors = [c.irrelevant.claim_id for c in built.cases]
        self.assertLessEqual(max(map(donors.count, donors)), PROTOCOL.max_donor_uses)
        for c in built.cases:
            self.assertNotEqual(c.donor_group, c.claim.group)

    def test_no_donor_from_the_same_group(self):
        claims = [claim(1, "G"), claim(2, "G")]
        built = e.Cohort.build(claims, [source(c) for c in claims], PROTOCOL)
        self.assertEqual(set(built.case_exclusions.values()), {e.Exclusion.NO_DONOR})

    def test_donor_evidence_must_also_predate_the_recipient(self):
        early, late = claim(1, day=date(2010, 1, 1)), claim(2, day=date(2015, 1, 1))
        built = e.Cohort.build([early, late], [source(early, day=date(2009, 1, 1)), source(late)], PROTOCOL)
        self.assertEqual([c.claim.id for c in built.cases], [late.id])
        self.assertEqual(built.case_exclusions, {early.id: e.Exclusion.NO_DONOR})

    def test_length_count_and_shared_source_mismatches_have_no_donor(self):
        a, b = claim(1), claim(2)
        shared = replace(b, cited=b.cited | {"example.org/1/a"})
        for claims, sources in (
                ((a, b), [source(a), source(b, text=b.text + " filler" * 60)]),
                ((a, b), [source(a), source(b, "a"), source(b, "b")]),
                ((a, shared), [source(a), source(shared)])):
            built = e.Cohort.build(claims, sources, PROTOCOL)
            self.assertIn(e.Exclusion.NO_DONOR, built.case_exclusions.values())
            for case in built.cases:
                self.assertNotEqual(case.claim.id, claims[1].id)

    def test_matching_is_reported(self):
        report = cohort().matching()
        self.assertLessEqual(report["largest_length_ratio"], PROTOCOL.max_length_ratio)
        self.assertLessEqual(report["most_uses_of_one_donor"], PROTOCOL.max_donor_uses)

    def test_a_case_cannot_be_built_with_leaky_evidence(self):
        good = cohort().cases[0]
        for change in ({"donor_group": good.claim.group}, {"irrelevant": good.relevant},
                       {"claim": replace(good.claim, as_of=date(2013, 1, 1))}):
            with self.assertRaises(ValueError):
                replace(good, **change)


class Trials(unittest.TestCase):
    def test_arms_differ_only_in_passages_and_ids_hide_them(self):
        built = cohort()
        trials = built.trials("Judge.", PROTOCOL)
        self.assertEqual(len({t.id for t in trials}), 3 * len(built.cases))
        for case in built.cases:
            bodies = [json.loads(t.prompt.split("\n", 1)[1]) for t in trials if t.claim_id == case.claim.id]
            self.assertEqual(len({(b["claim"], b["as_of"]) for b in bodies}), 1)
            self.assertEqual(sorted(len(b["passages"]) for b in bodies), [0, 1, 1])
        for t in trials:
            for secret in (t.claim_id, t.arm.value, "example.org"):
                self.assertNotIn(secret, t.prompt)

    def test_malformed_replies_are_not_repaired(self):
        trial = next(t for t in cohort().trials("Judge.", PROTOCOL) if t.labels)

        def parse(raw):
            return parse_forecast(raw, trial.id, trial.labels, SETTINGS)
        self.assertEqual(parse(reply(trial, 0.2, ["P1"])), Forecast(0.2, ("P1",)))
        good = json.loads(reply(trial, 0.2))
        for bad in (None, "", "```json\n{}\n```", "[]", reply(trial, 1.2), reply(trial, True), reply(trial, 0.2, ["P9"]),
                    json.dumps({**good, "id": "other"}), json.dumps({**good, "extra": 1}),
                    json.dumps({**good, "cited_passages": [["P1"]]})):
            self.assertIsNone(parse(bad), bad)

    def test_scorer_and_decoder_accept_the_same_replies(self):
        labels = ("P1", "P2")
        fields = reply_schema("x", labels, SETTINGS)["properties"]
        longest = fields["reason"]["maxLength"]

        def parse(**change):
            row = {"id": "x", "p_true": 0.12, "reason": "r", "cited_passages": [], **change}
            return parse_forecast(json.dumps(row), "x", labels, SETTINGS)
        for p in (*fields["p_true"]["enum"], 0.123, -0.01, 1.01, 90, "0.5", None):
            self.assertEqual(parse(p_true=p) is not None, p in fields["p_true"]["enum"], p)
        for cited in (*fields["cited_passages"]["enum"], ["P2", "P1"], ["P1", "P1"], ["P3"], "P1", None):
            self.assertEqual(parse(cited_passages=cited) is not None, cited in fields["cited_passages"]["enum"], cited)
        for reason, allowed in (("", False), ("r" * longest, True), ("r" * (longest + 1), False), (1, False)):
            self.assertEqual(parse(reason=reason) is not None, allowed)


class Evaluation(unittest.TestCase):
    def setUp(self):
        self.cohort = cohort()
        self.trials = self.cohort.trials("Judge.", PROTOCOL)
        self.labels = {c.claim.id: n % 2 for n, c in enumerate(self.cohort.cases)}

    def run_with(self, informative, protocol=PROTOCOL):
        replies = {t.id: reply(t, (0.1, 0.9)[self.labels[t.claim_id]] if t.arm in informative else 0.5)
                   for t in self.trials}
        return e.evaluate(self.cohort, self.trials, replies, self.labels, protocol, SETTINGS)

    def test_relevant_signal_advances(self):
        report = self.run_with({e.Arm.RELEVANT})
        self.assertEqual(report["decision"], "advance_to_new_confirmatory_set")
        self.assertEqual(report["arms"]["relevant_evidence"]["roc_auc"], 1)
        # All claims share one date here, so the date control must carry no signal.
        self.assertEqual(report["arms"]["date_only"]["roc_auc"], 0.5)

    def test_gain_from_any_passage_stops_and_is_reported(self):
        report = self.run_with({e.Arm.RELEVANT, e.Arm.IRRELEVANT})
        self.assertEqual(report["decision"], "stop_no_useful_gain")
        self.assertTrue(report["presentation_effect_observed"])
        self.assertFalse(self.run_with({e.Arm.RELEVANT})["presentation_effect_observed"])

    def test_constant_model_shows_no_gain(self):
        self.assertEqual(self.run_with(set())["decision"], "stop_no_useful_gain")

    def test_wrong_direction_never_advances(self):
        replies = {t.id: reply(t, (0.9, 0.1)[self.labels[t.claim_id]] if t.arm is e.Arm.RELEVANT else 0.5)
                   for t in self.trials}
        report = e.evaluate(self.cohort, self.trials, replies, self.labels, PROTOCOL, SETTINGS)
        self.assertEqual(report["decision"], "stop_no_useful_gain")

    def test_small_or_mostly_unusable_runs_are_invalid(self):
        self.assertEqual(self.run_with({e.Arm.RELEVANT}, replace(PROTOCOL, min_cases_per_class=13))["decision"],
                         "invalid_run")
        report = e.evaluate(self.cohort, self.trials, {t.id: None for t in self.trials}, self.labels, PROTOCOL, SETTINGS)
        self.assertEqual(report["decision"], "invalid_run")
        self.assertEqual(report["arms"]["relevant_evidence"]["roc_auc"], 0.5)

    def test_empty_cohort_is_invalid_not_a_crash(self):
        empty = e.Cohort.build([claim(1)], [], PROTOCOL)
        self.assertEqual(e.evaluate(empty, [], {}, {}, PROTOCOL, SETTINGS)["decision"], "invalid_run")
        self.assertIsNone(empty.matching())

    def test_missing_trial_is_an_error_not_a_silent_drop(self):
        with self.assertRaises(ValueError):
            e.evaluate(self.cohort, self.trials, {}, self.labels, PROTOCOL, SETTINGS)

    def test_decision_boundaries(self):
        valid = {arm.value: 1.0 for arm in e.Arm}
        strong = (0.2, 0.05, 0.3)
        for irrelevant, claim_only, expected in (
                (strong, strong, e.Decision.ADVANCE),
                ((0.1, 0.01, 0.2), strong, e.Decision.ADVANCE),
                # Significant but too small to matter.
                ((0.02, 0.005, 0.03), (0.02, 0.005, 0.04), e.Decision.NO_USEFUL_GAIN),
                ((0.09, 0.01, 0.17), strong, e.Decision.INCONCLUSIVE),
                # Large but uncertain: a presentation effect must not turn this into a stop.
                ((0.08, -0.02, 0.18), (0.12, 0.05, 0.2), e.Decision.INCONCLUSIVE),
                (strong, (0.1, 0.0, 0.2), e.Decision.INCONCLUSIVE),
                (strong, (0.0, -0.09, 0.09), e.Decision.NO_USEFUL_GAIN)):
            gains = {"relevant_minus_irrelevant": irrelevant, "relevant_minus_claim_only": claim_only,
                     "irrelevant_minus_claim_only": (0.07, 0.01, 0.13)}
            self.assertEqual(e.decide(PROTOCOL, (50, 50), valid, gains), expected, (irrelevant, claim_only))

    def test_review_budget_recall(self):
        key = {"a": 0, "b": 0, "c": 1, "d": 1}
        self.assertEqual(e.recall_at_budget(key, {"a": .1, "b": .2, "c": .8, "d": .9}, .5), 1)
        self.assertEqual(e.recall_at_budget(key, dict.fromkeys(key, .5), .5), .5)     # ties: chance
        self.assertEqual(e.recall_at_budget(key, {"a": .9, "b": .9, "c": .1, "d": .1}, .5), 0)


class ProjectInputs(unittest.TestCase):
    def test_planning_opens_only_development_files_without_verdicts(self):
        opened, real = set(), Path.read_bytes
        with mock.patch.object(Path, "read_bytes", lambda path: opened.add(path.name) or real(path)):
            claims, rows = e.load_claims(), e.collection_worklist()
        self.assertEqual(opened, {"protocol.json", "claims.jsonl", "citations.jsonl"})
        self.assertEqual((len(claims), len({c.group for c in claims}), len(rows)), (120, 100, 743))
        self.assertEqual({frozenset(r) for r in rows}, {frozenset({"claim_id", "url", "needed_before"})})
        for r in e.read_rows(e._pinned("claims")):
            self.assertEqual(set(r), {"id", "claim", "as_of", "group_id"})

    def test_curated_inputs_are_reproducible_and_development_only(self):
        spec = importlib.util.spec_from_file_location("e1_curate", e.EXPERIMENT / "curate.py")
        curate = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(curate)
        for name, rows in curate.curate().items():
            self.assertEqual((e.EXPERIMENT / name).read_bytes(), e._dump(rows), name)
        for name in ("claims", "citations", "prompt", "labels"):
            e._pinned(name)
        development = {r["id"] for r in e.read_rows((e.ROOT / "datasets/v3.1/split.jsonl").read_bytes())
                       if r["split"] == "development"}
        self.assertEqual({r["id"] for r in e.read_rows(e._pinned("labels"))}, development)


if __name__ == "__main__":
    unittest.main()
