"""Do grouped folds depend on the scikit-learn version or on group names? Invented data only.

Prints a digest of the test-fold partition (fold numbers ignored) for seeds 0-9.
Run it under different scikit-learn versions and compare the lines.
Usage: python experiments/rlt-replication/fold_check.py
"""
import hashlib

import numpy as np
import sklearn
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

CLIPS, TRIALS = 121, 32


def digest(splits):
    parts = sorted(tuple(int(i) for i in test) for _, test in splits)
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:8]


rng = np.random.RandomState(20261228)
trial = np.r_[np.arange(TRIALS), rng.randint(0, TRIALS, CLIPS - TRIALS)]
y = (trial % 2) ^ (rng.rand(CLIPS) < .1)
renamed = rng.permutation(TRIALS)[trial]
x = np.zeros((CLIPS, 1))
arms = {
    "random": lambda s: StratifiedKFold(10, shuffle=True, random_state=s).split(x, y),
    "trial": lambda s: StratifiedGroupKFold(8, shuffle=True, random_state=s).split(x, y, trial),
    "trial renamed": lambda s: StratifiedGroupKFold(8, shuffle=True, random_state=s).split(x, y, renamed),
}
print("scikit-learn", sklearn.__version__, "numpy", np.__version__)
for name, split in arms.items():
    print(f"  {name:14}", " ".join(digest(split(s)) for s in range(10)))
