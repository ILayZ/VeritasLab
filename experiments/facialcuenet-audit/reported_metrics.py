"""What the published FacialCueNet numbers for RLT allow (C-03). Arithmetic only, no data.

Reported for 10-fold CV on 104 clips (54 lie, 50 truth), as quoted by Muse from section 5.1:
accuracy 88.45%, sensitivity 0.9062, specificity 0.9064.
"""
from fractions import Fraction as F

LIE, TRUTH = 54, 50
ACC, SENS, SPEC = 0.8845, 0.9062, 0.9064
HALF = 0.00005  # rounding of the last printed digit


def pooled():
    """Pooled accuracy is a weighted mean of sensitivity and specificity, so it lies between them."""
    nearest = min(range(105), key=lambda k: abs(k / 104 - ACC))
    return nearest, nearest / 104, SENS - HALF <= ACC + HALF


def stratified_gap():
    """Largest possible (mean sens + mean spec)/2 - mean acc when each class is spread evenly.

    Truth: 5 clips in each fold. Lie: 6 in four folds, 5 in six. A 5/5 fold has no gap;
    a 6/5 fold has gap (spec - sens)/22, at most 1/22.
    """
    return F(4, 22) / 10


def fold_means(folds):
    acc = sum(F(l - a + t - b, l + t) for l, t, a, b in folds) / len(folds)
    sens = sum(F(l - a, l) for l, t, a, b in folds) / len(folds)
    spec = sum(F(t - b, t) for l, t, a, b in folds) / len(folds)
    return float(acc), float(sens), float(spec)


# One layout (lie, truth, wrong lie, wrong truth) of 10- and 11-clip folds, found by random search.
# It shows only that the three numbers can hold together, not that these were the folds.
WITNESS = ((7, 3, 2, 0), (5, 5, 0, 1), (9, 1, 1, 0), (6, 4, 0, 0), (2, 8, 0, 1),
           (6, 4, 1, 1), (2, 9, 0, 1), (2, 9, 0, 0), (8, 3, 3, 0), (7, 4, 0, 1))


if __name__ == "__main__":
    k, value, possible = pooled()
    print(f"pooled: nearest count {k}/104 = {100 * value:.2f}%; accuracy between sens and spec: {possible}")
    need = (SENS + SPEC) / 2 - ACC
    print(f"class-stratified folds: gap needed {need:.4f}, largest possible {float(stratified_gap()):.4f}")
    print("one unbalanced layout that fits:", [round(v, 4) for v in fold_means(WITNESS)],
          "with", 104 - sum(a + b for *_, a, b in WITNESS), "of 104 correct")
