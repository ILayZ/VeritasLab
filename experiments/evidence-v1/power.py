"""Approximate chance of each E1 decision, using the real rule on simulated scores.

`ideal` has continuous, independent scores. `realistic` keeps the real sizes of the
related-claim groups (shared component 0.3), rounds probabilities to 0.1, makes 20%
of replies neutral and loses 3%. The three arms correlate at 0.5. No labels, model
output or date control are used. Intervals use the simulated standard error.
"""
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from veritaslab.evidence_ranking import Arm, Protocol, decide, load_claims

SIMULATIONS = 1000
SEED = 20261224
NORMAL = statistics.NormalDist()
PROTOCOL = Protocol.load()
GROUPS = [c.group for c in load_claims()]


def auc(p_true, labels):
    """Chance that a false claim gets a lower p_true than a true one; ties count half."""
    counts = defaultdict(lambda: [0, 0])
    for p, y in zip(p_true, labels):
        counts[p][y] += 1
    true_above, total = sum(labels), 0.0
    for p in sorted(counts):
        false, true = counts[p]
        true_above -= true
        total += false * (true_above + true / 2)
    return total / (sum(labels) * (len(labels) - sum(labels)))


def simulate(targets, per_class, realistic, rng):
    groups = rng.sample(GROUPS, 2 * per_class)
    labels = [0] * per_class + [1] * per_class
    rng.shuffle(labels)
    group_effect = defaultdict(lambda: rng.gauss(0, 1))
    scores = {arm: [] for arm in targets}
    for group, label in zip(groups, labels):
        shared = rng.gauss(0, 1)
        if realistic:
            shared = 0.3 ** 0.5 * group_effect[group] + 0.7 ** 0.5 * shared
        for arm, target in targets.items():
            z = (shared + rng.gauss(0, 1)) / 2 ** 0.5 + (label - 0.5) * 2 ** 0.5 * NORMAL.inv_cdf(target)
            if realistic:
                z = 0.5 if rng.random() < 0.23 else round(NORMAL.cdf(z), 1)
            scores[arm].append(z)
    return {arm: auc(p, labels) for arm, p in scores.items()}


def decision_rates(relevant, control, per_class, realistic):
    rng = random.Random(SEED)
    targets = {Arm.RELEVANT: relevant, Arm.IRRELEVANT: control, Arm.CLAIM_ONLY: control}
    runs = [simulate(targets, per_class, realistic, rng) for _ in range(SIMULATIONS)]
    names = {"relevant_minus_irrelevant": (Arm.RELEVANT, Arm.IRRELEVANT),
             "relevant_minus_claim_only": (Arm.RELEVANT, Arm.CLAIM_ONLY)}
    gains = {n: [r[a] - r[b] for r in runs] for n, (a, b) in names.items()}
    margin = {n: 1.96 * statistics.stdev(v) for n, v in gains.items()}
    valid = {arm.value: 1.0 for arm in Arm}
    decisions = [decide(PROTOCOL, (per_class, per_class), valid,
                        {n: (v[i], v[i] - margin[n], v[i] + margin[n]) for n, v in gains.items()}).value
                 for i in range(SIMULATIONS)]
    return {"advance": decisions.count("advance_to_new_confirmatory_set") / SIMULATIONS,
            "stop": decisions.count("stop_no_useful_gain") / SIMULATIONS,
            "observed_relevant_auc": round(statistics.mean(r[Arm.RELEVANT] for r in runs), 2)}


if __name__ == "__main__":
    for per_class, control, realistic in ((52, 0.5, False), (52, 0.5, True), (40, 0.5, True), (52, 0.6, True)):
        for gain in (0, 0.1, 0.15, 0.2, 0.25, 0.3):
            print(json.dumps({"per_class": per_class, "control_auc": control, "true_gain": gain,
                              "scores": "realistic" if realistic else "ideal",
                              **decision_rates(control + gain, control, per_class, realistic)}))
