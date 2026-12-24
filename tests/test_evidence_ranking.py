"""Synthetic tests for E1: leakage guards, matched controls and the decision rule."""
from dataclasses import replace
from datetime import date
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from veritaslab import evidence_ranking as e

PROTOCOL = replace(e.Protocol.load(), min_cases_per_class=10, resamples=200)
TOPICS = ("harbor bridge toll", "school lunch budget", "wheat export tariff", "river dam repair",
          "hospital nurse ratio", "prison bail reform", "solar panel rebate", "library book fund")


def claim(n, group=None, day=None):
    text = f"The {TOPICS[n % len(TOPICS)]} item{n} grew by {n} percent"
    return e.Claim(f"C{n:02}", text, day or date(2015, 1, 1), group or f"G{n:02}")


def source(c, suffix="a", day=date(2014, 1, 1), url="https://example.org/report", text=None):
    return e.Source(f"{c.id}-{suffix}", c.id, url, day, "archive_capture",
                    text or f"Official record: {c.text} according to annual data.")


def cohort(size=24):
    claims = [claim(n) for n in range(size)]
    return e.Cohort.build(claims, [source(c) for c in claims], PROTOCOL)


def reply(trial, p, cited=()):
    return json.dumps({"id": trial.id, "p_true": p, "cited_passages": list(cited), "reason": "x"})


class SourceAdmission(unittest.TestCase):
    def test_fact_checks_are_excluded_by_host_path_or_text(self):
        c = claim(1)
        for s in (source(c, url="https://www.politifact.com/a"),
                  source(c, url="https://paper.example/fact-checker/a"),
                  source(c, text=f"PolitiFact rated this: {c.text}")):
            self.assertEqual(e.source_exclusion(s, c, PROTOCOL), e.Exclusion.FACT_CHECK)
        lookalike = source(c, url="https://notpolitifact.example/a")
        self.assertIsNone(e.source_exclusion(lookalike, c, PROTOCOL))

    def test_evidence_must_strictly_predate_the_claim(self):
        c = claim(1)
        self.assertEqual(e.source_exclusion(source(c, day=c.as_of), c, PROTOCOL), e.Exclusion.NOT_BEFORE_CLAIM)
        self.assertIsNone(e.source_exclusion(source(c, day=date(2014, 12, 31)), c, PROTOCOL))

    def test_undocumented_date_is_rejected(self):
        with self.assertRaises(ValueError):
            replace(source(claim(1)), availability_basis="assumed")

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
        packet = e.select_packet(c, [source(c, s, text=long) for s in "abcde"], PROTOCOL)
        self.assertEqual(len(packet.passages), PROTOCOL.max_passages)
        self.assertEqual(len({p.source_id for p in packet.passages}), PROTOCOL.max_passages)
        for p in packet.passages:
            self.assertIn("item1", p.text)
            self.assertLessEqual(len(p.text.split()), PROTOCOL.window_words)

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
        self.assertEqual(e.parse_forecast(reply(trial, 0.2, ["P1"]), trial), e.Forecast(0.2, ("P1",)))
        good = json.loads(reply(trial, 0.2))
        for bad in (None, "", "```json\n{}\n```", "[]", reply(trial, 1.2), reply(trial, True), reply(trial, 0.2, ["P9"]),
                    json.dumps({**good, "id": "other"}), json.dumps({**good, "extra": 1}),
                    json.dumps({**good, "cited_passages": [["P1"]]})):
            self.assertIsNone(e.parse_forecast(bad, trial), bad)


class Evaluation(unittest.TestCase):
    def setUp(self):
        self.cohort = cohort()
        self.trials = self.cohort.trials("Judge.", PROTOCOL)
        self.labels = {c.claim.id: n % 2 for n, c in enumerate(self.cohort.cases)}

    def run_with(self, informative, protocol=PROTOCOL):
        replies = {t.id: reply(t, (0.1, 0.9)[self.labels[t.claim_id]] if t.arm in informative else 0.5)
                   for t in self.trials}
        return e.evaluate(self.cohort, self.trials, replies, self.labels, protocol)

    def test_relevant_signal_advances(self):
        report = self.run_with({e.Arm.RELEVANT})
        self.assertEqual(report["decision"], "advance_to_new_confirmatory_set")
        self.assertEqual(report["arms"]["relevant_evidence"]["roc_auc"], 1)
        # All claims share one date here, so the date control must carry no signal.
        self.assertEqual(report["arms"]["date_only"]["roc_auc"], 0.5)

    def test_gain_from_any_passage_is_an_artifact(self):
        report = self.run_with({e.Arm.RELEVANT, e.Arm.IRRELEVANT})
        self.assertEqual(report["decision"], "stop_presentation_artifact")

    def test_constant_model_shows_no_gain(self):
        self.assertEqual(self.run_with(set())["decision"], "stop_no_useful_gain")

    def test_wrong_direction_never_advances(self):
        replies = {t.id: reply(t, (0.9, 0.1)[self.labels[t.claim_id]] if t.arm is e.Arm.RELEVANT else 0.5)
                   for t in self.trials}
        report = e.evaluate(self.cohort, self.trials, replies, self.labels, PROTOCOL)
        self.assertEqual(report["decision"], "stop_no_useful_gain")

    def test_small_or_mostly_unusable_runs_are_invalid(self):
        self.assertEqual(self.run_with({e.Arm.RELEVANT}, replace(PROTOCOL, min_cases_per_class=13))["decision"],
                         "invalid_run")
        report = e.evaluate(self.cohort, self.trials, {t.id: None for t in self.trials}, self.labels, PROTOCOL)
        self.assertEqual(report["decision"], "invalid_run")
        self.assertEqual(report["arms"]["relevant_evidence"]["roc_auc"], 0.5)

    def test_missing_trial_is_an_error_not_a_silent_drop(self):
        with self.assertRaises(ValueError):
            e.evaluate(self.cohort, self.trials, {}, self.labels, PROTOCOL)

    def test_wide_interval_is_inconclusive(self):
        intervals = {"relevant_minus_irrelevant": (-0.02, 0.2), "relevant_minus_claim_only": (0.01, 0.2),
                     "irrelevant_minus_claim_only": (-0.1, 0.1)}
        valid = {arm.value: 1.0 for arm in e.Arm}
        self.assertEqual(e.decide(PROTOCOL, (50, 50), valid, intervals), e.Decision.INCONCLUSIVE)

    def test_review_budget_recall(self):
        key = {"a": 0, "b": 0, "c": 1, "d": 1}
        self.assertEqual(e.recall_at_budget(key, {"a": .1, "b": .2, "c": .8, "d": .9}, .5), 1)
        self.assertEqual(e.recall_at_budget(key, dict.fromkeys(key, .5), .5), .5)     # ties: chance
        self.assertEqual(e.recall_at_budget(key, {"a": .9, "b": .9, "c": .1, "d": .1}, .5), 0)


class ProjectInputs(unittest.TestCase):
    def test_pinned_inputs_load_without_the_label_file(self):
        opened, real = [], e._pinned
        with mock.patch.object(e, "_pinned", lambda name: opened.append(name) or real(name)):
            claims = e.load_claims()
            rows = list(e.collection_worklist(e.Protocol.load()))
        self.assertEqual((len(claims), len({c.group for c in claims})), (120, 100))
        self.assertNotIn("labels", opened)
        self.assertEqual({frozenset(r) for r in rows}, {frozenset({"claim_id", "url", "needed_before"})})
        self.assertFalse([r for r in rows if "politifact" in r["url"].lower()])

    def test_every_pinned_hash_matches_and_groups_agree_with_the_key(self):
        for name in ("claims", "split", "groups", "cited_urls", "prompt", "labels"):
            e._pinned(name)
        key = {r["id"]: r["group_id"] for r in e._rows(e._pinned("labels"))}
        for r in e._rows(e._pinned("groups")):
            self.assertEqual(r, {"id": r["id"], "group_id": key[r["id"]]})

    def test_plan_and_score_round_trip_and_tampering(self):
        claims = e.load_claims()
        rows = [{"id": f"S-{c.id}", "claim_id": c.id, "url": "https://example.org/x", "available_on": "2000-01-01",
                 "availability_basis": "archive_capture", "text": "Synthetic record. " + c.text} for c in claims]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            sources, plan, replies = folder / "sources.jsonl", folder / "plan", folder / "replies.jsonl"
            sources.write_bytes(e._dump(rows))
            manifest = e.write_plan(sources, plan)
            self.assertEqual(manifest["trials"], 3 * manifest["cases"])
            self.assertNotIn("relevant_evidence", (plan / "blind/requests.jsonl").read_text())
            with self.assertRaises(FileExistsError):
                e.write_plan(sources, plan)
            planned = e._rows((plan / "blind/requests.jsonl").read_bytes())
            replies.write_bytes(e._dump({"id": r["id"], "response": None} for r in planned))
            quick = replace(e.Protocol.load(), resamples=20)
            with mock.patch.object(e.Protocol, "load", return_value=quick):
                self.assertEqual(e.score_run(sources, plan, replies)["decision"], "invalid_run")
                (plan / "blind/requests.jsonl").write_text("{}\n")
                with self.assertRaises(ValueError):
                    e.score_run(sources, plan, replies)


if __name__ == "__main__":
    unittest.main()
