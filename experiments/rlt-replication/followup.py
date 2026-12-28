"""Exploratory follow-ups to D-09 on the author's published tables (#82). Aggregates only.

  version  LogReg accuracy per seed under the installed scikit-learn, against the author's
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
import sklearn

HASHES = {
    "annotations/meta.csv": "92f6c0f5954f0de1717f523207a7ad3680c82195e071fc596926e76c703e7ac8",
    "results/features.csv": "98ff7db808104339cca1b2f5d8b5821bd4a506b8d05e97a2d165b396d1ecebb5",
    "results/cv_results.csv": "a0ca8ff2f5ac4cdf9da4999b22f2e6ad0a41bf34132d1c9be8c6359bce9e88fd",
}
OBSERVED = {"trial": 19.34, "component": 14.55}  # D-09, ten seeds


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


def null_draw(y, groups, number):
    x = np.random.default_rng(number).normal(size=(len(y), 47))
    return [np.mean([score(x, y, groups, (p, s)) for s in range(3)], axis=0)
            for p in ("random", "trial", "component")]


def version(root):
    x, y, groups = load(root)
    jobs = [(p, s) for p in groups for s in range(10)]
    with ProcessPoolExecutor() as pool:
        ours = dict(zip(jobs, pool.map(partial(score, x, y, groups), jobs)))
    author = pd.read_csv(root / "results/cv_results.csv")
    author = author[(author.fs == "speech") & (author.model == "LogReg")]
    print("scikit-learn", sklearn.__version__, "numpy", np.__version__)
    for p in groups:
        mine = np.array([ours[p, s][0] for s in range(10)])
        line = f"  {p:9} {mine.mean():.2f}% (majority {np.mean([ours[p, s][1] for s in range(10)]):.2f}%)"
        if p != "component":
            theirs = 100 * author[author.protocol == p].sort_values("seed").acc.to_numpy()
            line += (f", author {theirs.mean():.2f}%, equal seeds {np.isclose(mine, theirs).sum()}/10, "
                     f"largest seed gap {abs(mine - theirs).max():.2f} pp")
        print(line)


def noise(root, draws):
    x, y, groups = load(root)
    with ProcessPoolExecutor() as pool:
        r = np.array(list(pool.map(partial(null_draw, y, groups), range(draws))))
    print(f"scikit-learn {sklearn.__version__}, {draws} noise draws, seeds 0-2")
    print("  accuracy random / trial / component:", " / ".join(f"{v:.1f}%" for v in r[:, :, 0].mean(0)))
    for k, p in ((1, "trial"), (2, "component")):
        drop, majority = r[:, 0, 0] - r[:, k, 0], r[:, 0, 1] - r[:, k, 1]
        low, high = np.percentile(drop, [2.5, 97.5])
        print(f"  {p:9} drop {drop.mean():+.1f} pp, central 95% [{low:+.1f}, {high:+.1f}], max {drop.max():+.1f}; "
              f"at least {OBSERVED[p]}: {(drop >= OBSERVED[p]).sum()}/{draws}; majority drop {majority.mean():+.1f} pp")


if __name__ == "__main__":
    mode, root = sys.argv[1], Path(sys.argv[2])
    if mode == "version":
        version(root)
    elif mode == "noise":
        noise(root, int(sys.argv[3]) if len(sys.argv) > 3 else 200)
    else:
        sys.exit("mode must be version or noise")
