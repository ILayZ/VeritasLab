"""Approximate power of the three E1 gates; simulated scores only, no project data.

Binormal scores; the model arms share a per-case component (correlation 0.5) and
the date control is independent. Cases are treated as independent, so the real
clustered cohort will have slightly less power than reported here.
"""
import json
import random
import statistics
import sys

SIMULATIONS = 1500
SEED = 20261224
NULL_AUC = 0.5      # claim-only and irrelevant evidence
DATE_AUC = 0.632    # exploratory v3.1 development estimate


def auc(false_scores, true_scores):
    ordered = sorted([(s, 1) for s in false_scores] + [(s, 0) for s in true_scores])
    ranks = sum(i for i, (_, false) in enumerate(ordered, 1) if false)
    n, m = len(false_scores), len(true_scores)
    return (ranks - n * (n + 1) / 2) / (n * m)


def shift(target):
    return 2 ** 0.5 * statistics.NormalDist().inv_cdf(target)


def power(relevant_auc, per_class, rng):
    targets = {"relevant": relevant_auc, "claim": NULL_AUC, "irrelevant": NULL_AUC, "date": DATE_AUC}
    deltas = {"claim": [], "irrelevant": [], "date": []}
    for _ in range(SIMULATIONS):
        scores = {arm: ([], []) for arm in targets}
        for label in (0, 1):                      # 0 = false claim, ranked high
            for _ in range(per_class):
                shared = rng.gauss(0, 1)
                for arm, target in targets.items():
                    noise = rng.gauss(0, 1)
                    base = noise if arm == "date" else (shared + noise) / 2 ** 0.5
                    scores[arm][label].append(base + (shift(target) if label == 0 else 0))
        aucs = {arm: auc(*pair) for arm, pair in scores.items()}
        for arm in deltas:
            deltas[arm].append(aucs["relevant"] - aucs[arm])
    errors = {arm: statistics.stdev(values) for arm, values in deltas.items()}
    passed = {arm: [d > 1.96 * errors[arm] for d in values] for arm, values in deltas.items()}
    return {**{f"beats_{arm}": round(statistics.mean(p), 2) for arm, p in passed.items()},
            "all_gates": round(statistics.mean(map(all, zip(*passed.values()))), 2)}


if __name__ == "__main__":
    generator = random.Random(SEED)
    for size in (40, 52):
        for target in (0.65, 0.70, 0.75, 0.80, 0.85):
            json.dump({"per_class": size, "relevant_auc": target, **power(target, size, generator)}, sys.stdout)
            print()
