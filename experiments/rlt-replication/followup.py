"""Exploratory follow-ups to D-09 on the author's published tables (#82). Aggregates only.

  version  LogReg accuracy per seed under the installed scikit-learn, against the author's;
           also checks the inner search against the GridSearchCV pipeline used in D-09
  noise    accuracy drop when the 47 features are N(0, 1) and labels, trials and folds are real
INPUTS is a checkout of rlt-voice-confounds at 0527a61. Needs the `experiments` extra.
Usage: python experiments/rlt-replication/followup.py {version,noise} INPUTS [DRAWS]
"""
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
from pathlib import Path
import sys

import noise_check  # sets OMP_NUM_THREADS before numpy loads
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HASHES = {
    "annotations/meta.csv": "92f6c0f5954f0de1717f523207a7ad3680c82195e071fc596926e76c703e7ac8",
    "results/features.csv": "98ff7db808104339cca1b2f5d8b5821bd4a506b8d05e97a2d165b396d1ecebb5",
    "results/cv_results.csv": "a0ca8ff2f5ac4cdf9da4999b22f2e6ad0a41bf34132d1c9be8c6359bce9e88fd",
}
OBSERVED = {"trial": 19.34, "component": 14.55}  # D-09, ten seeds


def versions():
    if (np.__version__, scipy.__version__) != ("2.3.5", "1.17.0"):
        sys.exit("D-09 used NumPy 2.3.5 and SciPy 1.17.0")
    return f"scikit-learn {sklearn.__version__}, NumPy {np.__version__}, SciPy {scipy.__version__}"


def load(root):
    for name, expected in HASHES.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            sys.exit(f"unexpected input: {name}")
    table = pd.read_csv(root / "annotations/meta.csv").merge(
        pd.read_csv(root / "results/features.csv"), on="id", validate="one_to_one")
    names = [c for c in table.columns[table.columns.get_loc("f0_mean"):] if not c.startswith("ch_")]
    if table.shape[0] != 121 or len(names) != 47 or (table.groupby("speaker").trial.nunique() > 1).any():
        sys.exit("unexpected layout")
    trial = table.trial.to_numpy()
    # Every speaker has one trial, so components are trials named by first row, as in D-09.
    first = {t: i for i, t in reversed(list(enumerate(trial)))}
    groups = {"random": (None, 10), "speaker": (table.speaker.to_numpy(), 10),
              "trial": (trial, 8), "component": (np.array([first[t] for t in trial]), 8)}
    return table[names].to_numpy(float), (table.label == "lie").astype(int).to_numpy(), groups


def score(x, y, groups, job):
    protocol, seed = job
    model, majority = noise_check.correctness(x, y, *groups[protocol], seed)
    return 100 * model.mean(), 100 * majority.mean()


def same_as_grid_search(x, y, groups, job):
    """Per-clip agreement with the pipeline and search object of the author and D-09."""
    protocol, seed = job
    group, folds = groups[protocol]
    if group is None:
        outer = StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, y)
    else:
        outer = StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(x, y, group)
    correct = np.zeros(len(y))
    for train, test in outer:
        inner = (StratifiedKFold(5, shuffle=True, random_state=seed) if group is None
                 else list(GroupKFold(5).split(x[train], y[train], group[train])))
        search = GridSearchCV(
            Pipeline([("sc", StandardScaler()), ("kb", SelectKBest(f_classif, k=20)),
                      ("m", LogisticRegression(max_iter=3000))]),
            {"m__C": [.01, .1, 1, 10]}, cv=inner, scoring="accuracy", error_score="raise")
        correct[test] = search.fit(x[train], y[train]).predict(x[test]) == y[test]
    return np.array_equal(correct, noise_check.correctness(x, y, group, folds, seed)[0])


def null_draw(y, groups, number):
    x = np.random.default_rng(number).normal(size=(len(y), 47))
    return [np.mean([score(x, y, groups, (p, s)) for s in range(3)], axis=0)
            for p in ("random", "trial", "component")]


def version(root):
    installed = versions()  # refuse wrong dependencies before any fit
    x, y, groups = load(root)
    jobs = [(p, s) for p in groups for s in range(10)]
    with ProcessPoolExecutor() as pool:
        ours = dict(zip(jobs, pool.map(partial(score, x, y, groups), jobs)))
        same = sum(pool.map(partial(same_as_grid_search, x, y, groups), jobs))
    author = pd.read_csv(root / "results/cv_results.csv")
    author = author[(author.fs == "speech") & (author.model == "LogReg")]
    print(installed)
    print(f"  per-clip correctness equal to GridSearchCV in {same}/{len(jobs)} runs")
    for p in groups:
        mine = np.array([ours[p, s][0] for s in range(10)])
        line = f"  {p:9} {mine.mean():.2f}% (majority {np.mean([ours[p, s][1] for s in range(10)]):.2f}%)"
        if p != "component":
            theirs = 100 * author[author.protocol == p].sort_values("seed").acc.to_numpy()
            line += (f", author {theirs.mean():.2f}%, equal seeds {np.isclose(mine, theirs).sum()}/10, "
                     f"largest seed gap {abs(mine - theirs).max():.2f} pp")
        print(line)
        print("            seeds 0-9:", " ".join(f"{v:.2f}" for v in mine))


def noise(root, draws):
    installed = versions()
    x, y, groups = load(root)
    with ProcessPoolExecutor() as pool:
        r = np.array(list(pool.map(partial(null_draw, y, groups), range(draws))))
        jobs = [(p, s) for p in ("random", "trial", "component") for s in range(3)]
        real = np.array([v[0] for v in pool.map(partial(score, x, y, groups), jobs)]).reshape(3, 3).mean(1)
    print(f"{installed}; {draws} noise draws, seeds 0-2")
    print("  accuracy random / trial / component:", " / ".join(f"{v:.1f}%" for v in r[:, :, 0].mean(0)))
    for k, p in ((1, "trial"), (2, "component")):
        drop, majority = r[:, 0, 0] - r[:, k, 0], r[:, 0, 1] - r[:, k, 1]
        low, high = np.percentile(drop, [2.5, 97.5])
        print(f"  {p:9} drop {drop.mean():+.1f} pp, central 95% [{low:+.1f}, {high:+.1f}], max {drop.max():+.1f}; "
              f"majority drop {majority.mean():+.1f} pp")
        matched = real[0] - real[k]
        print(f"            real features, same seeds 0-2: {matched:+.2f} pp, reached by "
              f"{(drop >= matched).sum()}/{draws}; ten-seed D-09 {OBSERVED[p]:+.2f} pp, descriptive: "
              f"{(drop >= OBSERVED[p]).sum()}/{draws}")


if __name__ == "__main__":
    mode, root = sys.argv[1], Path(sys.argv[2])
    if mode == "version":
        version(root)
    elif mode == "noise":
        noise(root, int(sys.argv[3]) if len(sys.argv) > 3 else 200)
    else:
        sys.exit("mode must be version or noise")
