"""What person-disjoint folds still share on RLT (C-03). Aggregates only, no video and no model.

  python experiments/facialcuenet-audit/case_overlap.py META_CSV

META_CSV is annotations/meta.csv of the public rlt-voice-confounds repository at 0527a61.
The lookup answers with the majority label of the training clips of the same person or case,
and with the training majority when there are none or they are tied.
"""
import csv
import sys

import numpy as np

from counterexample import folds

SEEDS = range(200)


def lookup(key, y, fold):
    """Share of test clips whose key is in training, and accuracy of the lookup."""
    seen = correct = 0
    for i in range(len(y)):
        train = fold != fold[i]
        same = train & (key == key[i])
        seen += same.any()
        votes = y[same] if same.any() and y[same].mean() != .5 else y[train]
        correct += (votes.mean() > .5) == y[i]
    return seen / len(y), correct / len(y)


def main(path):
    with open(path, encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    y = np.array([r["label"] == "lie" for r in rows])
    person, case = (np.unique([r[k] for r in rows], return_inverse=True)[1] for k in ("speaker", "trial"))
    people = {c: len(set(person[case == c])) for c in case}
    print(f"{len(y)} clips, {len(set(person))} people, {len(set(case))} cases, "
          f"{sum(n > 1 for n in people.values())} cases with several people holding "
          f"{sum(people[c] > 1 for c in case)} clips")
    one = sum(len(set(y[person == p])) == 1 for p in set(person))
    print(f"people whose clips all have one label: {one} of {len(set(person))}")
    print("  10 folds by   looked up   known in training, %   accuracy, % (range over seeds)")
    for name, group in (("clip", np.arange(len(y))), ("person", person), ("case", case)):
        for label, key in (("person", person), ("case", case)):
            r = 100 * np.array([lookup(key, y, folds(np.random.default_rng(s), group)) for s in SEEDS])
            print(f"  {name:11}   {label:9} {r[:, 0].mean():17.1f} {r[:, 1].mean():18.1f}"
                  f" ({r[:, 1].min():.1f}-{r[:, 1].max():.1f})")


if __name__ == "__main__":
    main(sys.argv[1])
