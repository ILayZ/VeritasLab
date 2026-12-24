"""Offline claim-factuality metrics; no assessment of intent or people."""

import math
import random
import warnings
from numbers import Real
from collections import defaultdict

_METRICS = ("brier", "coverage", "valid_coverage", "roc_auc", "precision", "recall",
            "false_positive_rate", "accuracy_decided")


def _ratio(n, d):
    return n / d if d else None


def _validate_labels(key):
    if not key or any(type(y) is not int or y not in (0, 1) for y in key.values()):
        raise ValueError("Evidence must contain binary integer labels")


def _probability(row):
    if not isinstance(row, dict):
        return None
    p = row.get("p_true")
    # Reject bools, strings, NaN and infinity. A returned error status is not a forecast.
    if (("status" in row and row["status"] != "valid") or
            not isinstance(p, Real) or isinstance(p, bool) or not 0 <= p <= 1):
        return None
    # Normalize accepted real scalars to a native float so NumPy-like scalars do
    # not propagate non-JSON-serializable comparison results into the reports.
    return float(p)


def _rows(key, predictions, allow_incomplete=True):
    _validate_labels(key)
    if predictions.keys() - key.keys() or (not allow_incomplete and key.keys() != predictions.keys()):
        raise ValueError(f"ID mismatch {sorted(key.keys() ^ predictions.keys())}")
    rows = []
    for name in sorted(key):
        if name not in predictions:
            rows.append((key[name], None, "missing"))
            continue
        p = _probability(predictions[name])
        if p is None and not allow_incomplete:
            raise ValueError(f"Invalid probability for {name}")
        rows.append((key[name], p, "valid" if p is not None else "invalid"))
    return rows


def _auc(rows, positive_label=0):
    # Legacy: higher -p_true flags false claims; positive-label mode ranks the
    # native p_positive directly, never rounding away tiny distinctions via 1-p.
    # Average ranks (Mann-Whitney U), including ties.
    ordered = sorted((p if positive_label else -p, int(y == positive_label)) for y, p, status in rows if status == "valid")
    positives = sum(y for _, y in ordered)
    negatives = len(ordered) - positives
    if not positives or not negatives:
        return None
    rank_sum = 0.0
    i = 0
    while i < len(ordered):
        j = i + 1
        while j < len(ordered) and ordered[i][0] == ordered[j][0]:
            j += 1
        rank_sum += (i + 1 + j) / 2 * sum(y for _, y in ordered[i:j])
        i = j
    return (rank_sum - positives * (positives + 1) / 2) / (positives * negatives)


def _summarize(rows, positive_label=0):
    n = len(rows)
    valid = [r for r in rows if r[2] == "valid"]
    missing = sum(s == "missing" for _, _, s in rows)
    invalid = sum(s == "invalid" for _, _, s in rows)
    abstain = sum(p == 0.5 for _, p, _ in valid)
    decided = len(valid) - abstain
    flag = (lambda p: p > 0.5) if positive_label else (lambda p: p < 0.5)
    clear = (lambda p: p < 0.5) if positive_label else (lambda p: p > 0.5)
    tp = sum(y == positive_label and flag(p) for y, p, _ in valid)
    fp = sum(y != positive_label and flag(p) for y, p, _ in valid)
    tn = sum(y != positive_label and clear(p) for y, p, _ in valid)
    fn = sum(y == positive_label and clear(p) for y, p, _ in valid)
    positives = sum(y == positive_label for y, _, _ in rows)
    negatives = n - positives
    err = math.fsum((p - y) ** 2 for y, p, _ in valid)
    return {
        "n": n, "valid": len(valid), "decided": decided, "missing": missing, "invalid": invalid,
        "abstain": abstain, "correct": tp + tn,
        "coverage": _ratio(decided, n), "valid_coverage": _ratio(len(valid), n),
        "brier": _ratio(err, len(valid)),
        "brier_bounds_all_cases": [_ratio(err, n), _ratio(err + missing + invalid, n)],
        "accuracy_decided": _ratio(tp + tn, decided),
        "roc_auc": _auc(rows, positive_label), "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, positives), "false_positive_rate": _ratio(fp, negatives),
        "positive_label": "positive" if positive_label else "false_claim",
        ("threshold_p_positive" if positive_label else "threshold_p_true"): 0.5,
        "confusion_decided": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "support": {("positive" if positive_label else "false_claim"): positives, ("negative" if positive_label else "true_claim"): negatives},
    }


def score(key, predictions, *, allow_incomplete=False):
    """Strict by default for legacy callers; allow incomplete for coverage-aware evaluation."""
    return _summarize(_rows(key, predictions, allow_incomplete))


def _groups(key, speakers, sequences):
    if speakers.keys() != key.keys() or any(not isinstance(s, str) or not s.strip() for s in speakers.values()):
        raise ValueError("Exactly one nonempty speaker ID per evidence ID is required")
    by_speaker = defaultdict(list)
    for i, name in enumerate(sorted(key)):
        by_speaker[speakers[name]].append(tuple(seq[i] for seq in sequences))
    return [by_speaker[s] for s in sorted(by_speaker)]


def _percentile(samples, q):
    ordered = sorted(samples)
    i = (len(ordered) - 1) * q
    lower = math.floor(i)
    return ordered[lower] + (ordered[math.ceil(i)] - ordered[lower]) * (i - lower)


def _bootstrap(groups, statistic, *, resamples, seed, confidence, probability_clusters):
    if type(resamples) is not int or not 2 <= resamples <= 100_000:
        raise ValueError("resamples must be an integer in [2, 100000]")
    if type(seed) is not int or not 0 < confidence < 1:
        raise ValueError("Invalid seed or confidence level")
    if len(groups) < 2:
        warnings.warn("Fewer than two speaker clusters: bootstrap intervals are undefined.",
                      RuntimeWarning, stacklevel=3)
    elif probability_clusters < 2:
        warnings.warn("Fewer than two speaker clusters with eligible forecasts: "
                      "probability-metric bootstrap intervals are undefined.",
                      RuntimeWarning, stacklevel=3)
    rng = random.Random(seed)
    values = {m: [] for m in _METRICS}
    if len(groups) >= 2:
        for _ in range(resamples):
            # Keep complete speaker blocks, using the same draws for each paired arm.
            sample = [row for _ in groups for row in groups[rng.randrange(len(groups))]]
            for m, v in statistic(sample).items():
                if v is not None:
                    values[m].append(v)
    alpha = (1 - confidence) / 2
    return {"clusters": len(groups), "probability_clusters": probability_clusters,
            "resamples": resamples, "seed": seed,
            "confidence": confidence, "method": "speaker_cluster_percentile", "metrics": {
                m: {"interval": [_percentile(v, alpha), _percentile(v, 1 - alpha)] if len(v) >= 2 and (m not in ("brier", "roc_auc") or probability_clusters >= 2) else None,
                    "defined_resamples": len(v)} for m, v in values.items()}}


def clustered_intervals(key, predictions, speakers, *, resamples=2000, seed=0, confidence=0.95):
    """Resample speaker clusters with replacement for a single frozen prediction set."""
    groups = _groups(key, speakers, [_rows(key, predictions)])

    def statistic(sample):
        result = _summarize([row[0] for row in sample])
        return {m: result[m] for m in _METRICS}

    probability_clusters = sum(any(row[0][2] == "valid" for row in group) for group in groups)
    return _bootstrap(groups, statistic, resamples=resamples, seed=seed, confidence=confidence,
                      probability_clusters=probability_clusters)


def _paired_statistic(sample, positive_label=0):
    model = _summarize([row[0] for row in sample], positive_label)
    baseline = _summarize([row[1] for row in sample], positive_label)
    # Ranking and probability losses require both forecasts. Other metrics include
    # the full evidence universe, allowing missing/invalid forecasts to reduce coverage.
    common = [row for row in sample if all(r[2] == "valid" for r in row)]
    paired_model = _summarize([row[0] for row in common], positive_label)
    paired_baseline = _summarize([row[1] for row in common], positive_label)
    deltas = {}
    for m in _METRICS:
        a, b = ((paired_model[m], paired_baseline[m]) if m in ("brier", "roc_auc")
                else (model[m], baseline[m]))
        deltas[m] = a - b if a is not None and b is not None else None
    return deltas


def paired_intervals(key, predictions, baseline, speakers, *, resamples=2000, seed=0, confidence=0.95):
    """Model minus baseline, with identical sampled clusters and common probability support."""
    return _paired_rows_intervals(key, _rows(key, predictions), _rows(key, baseline), speakers,
                                  resamples=resamples, seed=seed, confidence=confidence, positive_label=0)


def _paired_rows_intervals(key, predictions, baseline, speakers, *, resamples, seed, confidence, positive_label):
    groups = _groups(key, speakers, [predictions, baseline])
    sample = [row for group in groups for row in group]
    probability_clusters = sum(any(all(r[2] == "valid" for r in row) for row in group) for group in groups)
    statistic = lambda sample: _paired_statistic(sample, positive_label)
    result = _bootstrap(groups, statistic, resamples=resamples, seed=seed, confidence=confidence,
                        probability_clusters=probability_clusters)
    n_common_valid = sum(all(r[2] == "valid" for r in row) for row in sample)
    if not n_common_valid:
        warnings.warn("No common valid forecasts between model and baseline: "
                      "paired Brier and ROC-AUC deltas are undefined.",
                      RuntimeWarning, stacklevel=2)
    result.update(delta="model_minus_baseline", n=len(sample),
                  n_common_valid=n_common_valid,
                  point_estimates=statistic(sample))
    return result


def _positive_rows(key, predictions):
    """Numeric native p_positive forecasts; None/absent denotes missing."""
    _validate_labels(key)
    if predictions.keys() - key.keys():
        raise ValueError("Unknown positive forecast ID")
    rows = []
    for i in sorted(key):
        p = predictions.get(i)
        if p is None:
            rows.append((key[i], None, "missing"))
        elif type(p) not in (int, float) or not 0 <= p <= 1:
            raise ValueError("Invalid p_positive probability")
        else:
            rows.append((key[i], float(p), "valid"))
    return rows


def score_positive(key, predictions):
    """Generic binary endpoint: label 1 is positive, forecasts are p_positive."""
    return _summarize(_positive_rows(key, predictions), positive_label=1)


def paired_positive_intervals(key, predictions, baseline, speakers, *, resamples=2000, seed=0, confidence=0.95):
    """Speaker-cluster paired intervals without complementing native positive probabilities."""
    return _paired_rows_intervals(key, _positive_rows(key, predictions), _positive_rows(key, baseline), speakers,
                                  resamples=resamples, seed=seed, confidence=confidence, positive_label=1)
