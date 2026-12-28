"""Calibrate the A-09 decision rule on invented data (#81). No real records are read.

The layout imitates published RLT totals (121 clips, 56 speakers, 32 trials) and tries
to link trials through up to three speakers. Two worlds:
  noise        features carry nothing, so any drop comes from fold composition or chance.
               The drop can be real here, so this is not the rule's type I error rate;
  fingerprint  features identify the trial only, so random folds leak its label.
LARGEST=33 instead gives one trial 33 clips and no links, the shape found in D-09.
Needs the `experiments` extra.
Usage: python experiments/rlt-replication/noise_check.py {noise,fingerprint} DRAWS [SEEDS [LARGEST]]
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

CLIPS, SPEAKERS, TRIALS, FEATURES, LINKS = 121, 56, 32, 47, 3
GRID = (.01, .1, 1, 10)


def label_clips(rng, trial):
    return rng.permutation(np.arange(TRIALS) % 2)[trial] ^ (rng.random(CLIPS) < .1)


def uneven_layout(rng, largest):
    """One dominant trial; every speaker stays in one trial, so trials are components."""
    home = np.r_[np.arange(TRIALS), rng.integers(1, TRIALS, SPEAKERS - TRIALS)]
    home[TRIALS:TRIALS + 2] = 0
    inside, outside = np.flatnonzero(home == 0), np.flatnonzero(home != 0)
    extra = largest - len(inside)
    speaker = np.r_[np.arange(SPEAKERS), rng.choice(inside, extra),
                    rng.choice(outside, CLIPS - SPEAKERS - extra)]
    trial = home[speaker]
    return trial, trial, label_clips(rng, trial)


def layout(rng):
    """Return trial, connected component and proxy label for each clip."""
    home = np.r_[np.arange(TRIALS), rng.integers(0, TRIALS, SPEAKERS - TRIALS)]
    speaker = np.r_[np.arange(SPEAKERS), rng.integers(0, SPEAKERS, CLIPS - SPEAKERS)]
    trial = home[speaker]
    component = np.arange(TRIALS)
    for who in rng.choice(speaker[SPEAKERS:], LINKS, replace=False):
        clip = SPEAKERS + np.flatnonzero(speaker[SPEAKERS:] == who)[0]
        trial[clip] = rng.integers(0, TRIALS)
        a, b = component[home[who]], component[trial[clip]]
        component[component == a] = b
    return trial, component[trial], label_clips(rng, trial)


def fit_predict(x, y, train, test, grid):
    """Preprocessing sees training rows only; one fit per C shares it."""
    scaler = StandardScaler().fit(x[train])
    best = SelectKBest(f_classif, k=20).fit(scaler.transform(x[train]), y[train])
    a, b = (best.transform(scaler.transform(x[i])) for i in (train, test))
    return [LogisticRegression(C=c, max_iter=3000).fit(a, y[train]).predict(b) for c in grid]


def correctness(x, y, groups, folds, seed):
    if groups is None:
        outer = StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, y)
    else:
        outer = StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(x, y, groups)
    model, majority = np.zeros(len(y)), np.zeros(len(y))
    for train, test in outer:
        inner = (StratifiedKFold(5, shuffle=True, random_state=seed).split(x[train], y[train])
                 if groups is None else GroupKFold(5).split(x[train], y[train], groups[train]))
        score = np.mean([[(p == y[train][v]).mean() for p in
                          fit_predict(x, y, train[t], train[v], GRID)] for t, v in inner], axis=0)
        chosen = GRID[int(np.argmax(score))]
        model[test] = fit_predict(x, y, train, test, [chosen])[0] == y[test]
        majority[test] = y[test] == (y[train].mean() > .5)
    return model, majority


def interval(values, groups, rng, resamples=2000):
    """Percentile interval of the clip mean, resampling whole groups."""
    _, index = np.unique(groups, return_inverse=True)
    total, size = np.bincount(index, values), np.bincount(index)
    pick = rng.integers(0, len(size), (resamples, len(size)))
    return np.percentile(total[pick].sum(1) / size[pick].sum(1), [2.5, 97.5])


def draw(world, seeds, largest, number):
    rng = np.random.default_rng(number)
    trial, component, y = uneven_layout(rng, largest) if largest else layout(rng)
    x = rng.normal(size=(CLIPS, FEATURES))
    if world == "fingerprint":
        x += rng.normal(0, 1.5, (TRIALS, FEATURES))[trial]
    random = np.mean([correctness(x, y, None, 10, s) for s in range(seeds)], axis=0)
    grouped = np.mean([correctness(x, y, trial, 8, s) for s in range(seeds)], axis=0)
    drop = random - grouped
    low, high = interval(drop[0], component, rng)
    return (random[0].mean(), grouped[0].mean(), drop[0].mean(), drop[1].mean(),
            low, high, len(set(component)))


if __name__ == "__main__":
    world, draws = sys.argv[1], int(sys.argv[2])
    seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    largest = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    if world not in ("noise", "fingerprint"):
        sys.exit("world must be noise or fingerprint")
    with ProcessPoolExecutor() as pool:
        r = np.array(list(pool.map(partial(draw, world, seeds, largest), range(draws))))
    spread = np.percentile(100 * r[:, 2], [2.5, 97.5])
    print(f"{world}: {draws} draws, {seeds} seeds, largest={largest or "even"}, median {np.median(r[:, 6]):.0f} components")
    print(f"  random {100*r[:,0].mean():.1f}%, trial {100*r[:,1].mean():.1f}%, drop "
          f"{100*r[:,2].mean():+.1f} pp, central 95% [{spread[0]:+.1f}, {spread[1]:+.1f}]; "
          f"majority drop {100*r[:,3].mean():+.1f} pp")
    print(f"  interval above zero: {100*(r[:,4] > 0).mean():.1f}%, below zero: "
          f"{100*(r[:,5] < 0).mean():.1f}%, median width {100*np.median(r[:,5]-r[:,4]):.1f} pp")
    print(f"  drop >= 10 pp and interval above zero: "
          f"{100*((r[:,2] >= .1) & (r[:,4] > 0)).mean():.1f}%")
    excess = 100 * (r[:, 2] - r[:, 3])
    print("  drop at least 14.0 / 19.3 pp: "
          + " / ".join(f"{(100*r[:,2] >= t).sum()} of {draws}" for t in (13.96, 19.34))
          + f"; drop beyond majority {excess.mean():+.1f} pp, central 95% "
          f"[{np.percentile(excess, 2.5):+.1f}, {np.percentile(excess, 97.5):+.1f}]")
