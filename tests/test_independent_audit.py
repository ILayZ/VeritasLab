"""C-02 (#84): synthetic counterexamples to two evaluation safeguards.

These tests describe CURRENT behaviour and pass while each gap is open. They are
not a specification of desired behaviour: once a safeguard is added, replace the
assertion marked GAP. All records are invented; no real corpus is read.
See docs/research/independent-audit.md (R1, R2).
"""
import random
import unittest

from veritaslab.metrics import paired_positive_intervals
from veritaslab.question_panel import SCHEMA, STRATA, aggregate

DIGEST = "b" * 64
SPEAKERS = 50


def panel(*, longer_is_contradicted, events=SPEAKERS):
    """One fully reviewed opposite-label pair per speaker, sides in ratio 1.25.

    longer_is_contradicted(i) decides which label gets the longer answer.
    """
    strata = {k: sorted(v - {"unknown"})[0] for k, v in STRATA.items()}
    sources, contexts, claims = [], [], []
    for i in range(SPEAKERS):
        sources.append({
            "id": f"s{i}", "speaker_id": f"p{i}", "event_id": f"e{i % events}",
            "source_sha256": f"{i:064x}", "source_hash_scope": "full_recording",
            "source_clock_start_ms": 0, "source_clock_end_ms": 20000, "authorized": True,
        })
        for side, label in enumerate(("supported", "contradicted")):
            longer = longer_is_contradicted(i) == (label == "contradicted")
            context, start = f"c{i}-{side}", side * 5000
            contexts.append({
                "id": context, "source_id": f"s{i}", "clip_sha256": f"{1000 + 2 * i + side:064x}",
                "source_start_ms": start, "source_end_ms": start + 5000, "clip_duration_ms": 5000,
                "question_family": "q", "interviewer_id": "host",
                "question_windows_ms": [[0, 1000]], "answer_windows_ms": [[1000, 5000]],
                "complete_exchange_reviewed": True, "mixed_context": False,
            })
            claims.append({
                "id": f"r{i}-{side}", "linked_proposition_group_id": f"g{i}-{side}",
                "context_id": context, "label": label, "label_scope": "atomic_linked_proposition",
                "target_windows_ms": [[1000, 1000 + (2500 if longer else 2000)]],
                "word_count": 10 if longer else 8, "word_count_reviewed": True, "strata": strata,
                "precise_target_clock_reviewed": True, "visible_target_reviewed": True,
                "exact_claim_only_input_reviewed": True, "unseen_split_frozen": True,
                "split": "unseen_test",
                "dedup": dict.fromkeys(("speaker", "event", "source", "claim"), "cleared"),
                "evidence_reviews": [{"reviewer_id": r, "decision": label} for r in ("r1", "r2")],
                "alignment_reviews": [{"reviewer_id": r, "decision": "approved"} for r in ("a1", "a2")],
            })
    return {"schema": SCHEMA, "endpoint": "factual_support", "model_predictions_seen": False,
            "minimum_unseen_speakers": 50, "sources": sources, "contexts": contexts, "claims": claims}


def longer_answer_accuracy(data):
    """Paired accuracy of the content-free rule 'the longer answer is contradicted'."""
    pairs = zip(data["claims"][::2], data["claims"][1::2])
    return sum(b["word_count"] > a["word_count"] for a, b in pairs) / SPEAKERS


def false_positive_rates(*, cases, speakers_per_case, trials, resamples, seed=84):
    """Share of null datasets whose 95% AUC-minus-neutral interval excludes zero.

    The case fixes the label (as a verdict proxy does), and the forecast follows
    an independent case-level style. True AUC is 0.5: every exclusion is false.
    Returns rates for resampling by speaker and by case on identical data.
    """
    rng = random.Random(seed)
    excluded = {"speaker": 0, "case": 0}
    for _ in range(trials):
        labels = [case % 2 for case in range(cases)]
        rng.shuffle(labels)
        key, forecast, clusters = {}, {}, {"speaker": {}, "case": {}}
        for case, label in enumerate(labels):
            style = rng.uniform(.2, .8)
            for speaker in range(speakers_per_case):
                name = f"{case:03}-{speaker:03}"
                key[name] = label
                forecast[name] = style + rng.uniform(-.05, .05)
                clusters["speaker"][name] = name
                clusters["case"][name] = f"{case:03}"
        for unit, groups in clusters.items():
            report = paired_positive_intervals(
                key, forecast, dict.fromkeys(key, .5), groups, resamples=resamples, seed=52)
            low, high = report["metrics"]["roc_auc"]["interval"]
            excluded[unit] += low > 0 or high < 0
    return {unit: n / trials for unit, n in excluded.items()}


class LengthCaliperCounterexample(unittest.TestCase):
    """R1: a symmetric 1.25 caliper bounds the gap, not its direction."""

    def test_ready_panel_can_be_solved_by_length_alone(self):
        confounded = panel(longer_is_contradicted=lambda i: True)
        balanced = panel(longer_is_contradicted=lambda i: i % 2 == 0)
        self.assertEqual(longer_answer_accuracy(confounded), 1.0)
        self.assertEqual(longer_answer_accuracy(balanced), .5)
        a, b = aggregate(confounded, DIGEST), aggregate(balanced, DIGEST)
        self.assertEqual(a["strict_eligible_unseen_speakers"], SPEAKERS)
        # GAP: fully confounded panel is admitted, with the same admission and attrition
        # statistics as balanced. Both get one placeholder DIGEST, so provenance is not compared.
        self.assertTrue(a["benchmark_ready"])
        self.assertEqual(a, b)


class DependentCasesCounterexample(unittest.TestCase):
    """R2: distinct speakers are not independent units when they share a case."""

    def test_ready_panel_can_come_from_one_event(self):
        report = aggregate(panel(longer_is_contradicted=lambda i: i % 2 == 0, events=1), DIGEST)
        # GAP: 50 speakers from one event satisfy the floor; no event count is reported.
        self.assertTrue(report["benchmark_ready"])
        self.assertFalse([k for k in report if "event" in k])

    def test_speaker_bootstrap_finds_signal_in_case_level_noise(self):
        rates = false_positive_rates(cases=20, speakers_per_case=5, trials=60, resamples=100)
        # GAP: nominal rate is .05. Resampling by case on the same data is the control.
        self.assertGreater(rates["speaker"], .25)
        self.assertLess(rates["case"], .20)
        self.assertGreater(rates["speaker"], rates["case"] + .15)

    def test_speaker_bootstrap_is_near_nominal_without_shared_cases(self):
        rates = false_positive_rates(cases=60, speakers_per_case=1, trials=60, resamples=100)
        self.assertEqual(rates["speaker"], rates["case"])
        self.assertLess(rates["speaker"], .15)


if __name__ == "__main__":
    unittest.main()
