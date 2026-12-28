"""Synthetic counterexamples for a visual RLT classifier (C-04). No real clips, people or cases.

leakage  Features carry no sign of deception: only who is in the clip, or which room it is in.
epochs   Features carry nothing at all; the test fold is scored after every epoch.
"""
import numpy as np

SEEDS = range(200)


def world(rng, cases=28, clips=104):
    """People sit inside cases. The case outcome decides the label of most of its people."""
    person_case, person_label = [], []
    for case in range(cases):
        outcome = case % 2
        for _ in range(rng.integers(1, 4)):
            person_case.append(case)
            person_label.append(outcome if rng.random() < .9 else 1 - outcome)
    person_case, person_label = np.array(person_case), np.array(person_label)
    people = len(person_case)
    weight = rng.dirichlet(np.full(people, .7))
    person = np.concatenate([np.arange(people), rng.choice(people, clips - people, p=weight)])
    return person, person_case[person], person_label[person]


def folds(rng, group, count=10):
    """Whole groups go to the currently smallest fold, in random order."""
    out = np.empty(len(group), int)
    size = np.zeros(count, int)
    for g in rng.permutation(np.unique(group)):
        k = rng.choice(np.flatnonzero(size == size.min()))
        out[group == g] = k
        size[k] += (group == g).sum()
    return out


def nearest(x, y, fold):
    d = ((x[:, None] - x[None]) ** 2).sum(-1)
    d[fold[:, None] == fold[None]] = np.inf
    return (y[d.argmin(1)] == y).mean()


def leakage(seed, dim=16):
    rng = np.random.default_rng(seed)
    person, case, y = world(rng)
    noise = rng.normal(size=(len(y), dim)) * .5
    face = rng.normal(size=(person.max() + 1, dim))[person] + noise
    room = rng.normal(size=(case.max() + 1, dim))[case] + noise
    split = {"clip": folds(rng, np.arange(len(y))), "person": folds(rng, person), "case": folds(rng, case)}
    return [[nearest(x, y, split[s]) for s in ("clip", "person", "case")] for x in (face, room)]


def epochs(seed, count=30, clips=104, dim=58, rate=.05):
    """Logistic regression on pure noise. Mean fold accuracy at the last and at the best test epoch."""
    rng = np.random.default_rng(seed)
    x, y = rng.normal(size=(clips, dim)), rng.permutation(np.arange(clips) % 2)
    fold = folds(rng, np.arange(clips))
    last, best, common = [], [], []
    for k in range(10):
        train, test = fold != k, fold == k
        w, curve = rng.normal(size=dim) * .1, []
        for _ in range(count):
            for batch in np.array_split(rng.permutation(np.flatnonzero(train)), 8):
                p = 1 / (1 + np.exp(-x[batch] @ w))
                w -= rate * x[batch].T @ (p - y[batch]) / len(batch) * 4
            curve.append((((x[test] @ w) > 0) == y[test]).mean())
        last.append(curve[-1]); best.append(max(curve)); common.append(curve)
    return np.mean(last), np.mean(best), np.mean(common, 0).max()


def main():
    r = np.array([leakage(s) for s in SEEDS]) * 100
    print("no deception signal, mean accuracy over", len(r), "synthetic worlds, %")
    print("  feature   split by clip   by person   by case")
    for name, row in zip(("face", "room"), r.mean(0)):
        print(f"  {name:8}  {row[0]:10.1f} {row[1]:12.1f} {row[2]:9.1f}")
    e = np.array([epochs(s) for s in SEEDS]) * 100
    print("pure noise, last epoch {:.1f}, best epoch per test fold {:.1f}, best common epoch {:.1f}".format(*e.mean(0)))


if __name__ == "__main__":
    main()
