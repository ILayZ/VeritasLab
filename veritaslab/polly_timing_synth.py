"""D-17 shared core and synthetic A-18 v1.2 timing comparison. No path or network I/O."""
from __future__ import annotations

import csv
import hashlib
import io
import re
import warnings
from collections import Counter, defaultdict
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from urllib.parse import parse_qs, urlsplit

ARMS = {"start": (0,), "duration": (1,), "both": (0, 1)}
HEADER = ("row", "person", "source", "label", "start", "end")
REASONS = ("missing_person", "not_one_f_one_t", "source_mismatch", "invalid_time")
BOOTSTRAPS = 10_000
SWAPS = 1_000


class Blocked(ValueError):
    """Fixed diagnostic codes only; never includes input values."""


@dataclass(frozen=True)
class Row:
    row: str
    person: str
    source: str
    label: str
    start: str
    end: str


@dataclass(frozen=True)
class Pair:
    person: str
    component: tuple
    delta: tuple[Fraction, Fraction]
    first_f: bool
    nonoverlap: bool


def video_key(url):
    """Exact known HTTPS/HTTP hosts; ambiguous ID falls back to full URL."""
    try:
        p = urlsplit(url)
        if p.scheme not in ("http", "https") or "@" in p.netloc or ":" in p.netloc:
            return None
        host = (p.hostname or "").removeprefix("www.")
        q = parse_qs(p.query, keep_blank_values=True)
    except ValueError:
        return None
    parts = p.path.split("/")
    v = None
    if host == "youtu.be" and len(parts) == 2 and "v" not in q:
        v = parts[1]
    elif host in {"youtube.com", "music.youtube.com", "m.youtube.com"}:
        if p.path == "/watch" and len(q.get("v", ())) == 1:
            v = q["v"][0]
        elif len(parts) == 3 and parts[1] in {"shorts", "embed", "live"} and "v" not in q:
            v = parts[2]
    elif host == "youtube-nocookie.com":
        if len(parts) == 3 and parts[1] == "embed" and "v" not in q:
            v = parts[2]
    return ("video", "youtube", v) if v and re.fullmatch(r"[a-zA-Z0-9_-]{11}", v) else None


def components(rows, aliases):
    parent = {}

    def root(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def link(a, b):
        a, b = root(a), root(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    for r in rows:
        keys = []
        if r.person.strip():
            keys.append(("person", r.person.strip()))
        if r.source.strip():
            source = r.source.strip()
            keys.append(("url", source))
            if aliases and (key := video_key(source)):
                keys.append(key)
        for k in keys:
            root(k)
            link(keys[0], k)
    return {k: root(k) for k in parent}


def exact_time(s):
    # Decimal parsing, then exact rational arithmetic avoids Decimal context rounding.
    try:
        d = Decimal(s)
        if not d.is_finite():
            raise Blocked("invalid_time")
        return Fraction(d)
    except (InvalidOperation, ValueError, OverflowError):
        raise Blocked("invalid_time") from None


def select(rows):
    groups = defaultdict(list)
    exclusions = Counter({k: 0 for k in REASONS})
    excluded_rows = Counter({k: 0 for k in REASONS})
    full = components(rows, True)
    bare = components(rows, False)
    pairs = []
    before = set()
    for r in rows:
        if not r.person.strip():
            exclusions["missing_person"] += 1
            excluded_rows["missing_person"] += 1
        else:
            groups[r.person.strip()].append(r)
    for person, group in sorted(groups.items()):
        reason = None
        if len(group) != 2 or Counter(r.label for r in group) != Counter({"F": 1, "T": 1}):
            reason = "not_one_f_one_t"
        elif not group[0].source.strip() or group[0].source.strip() != group[1].source.strip():
            reason = "source_mismatch"
        else:
            try:
                times = [(exact_time(r.start), exact_time(r.end), r) for r in group]
                if any(not 0 <= s < e for s, e, _ in times):
                    raise Blocked("invalid_time")
            except Blocked:
                reason = "invalid_time"
        if reason:
            exclusions[reason] += 1
            excluded_rows[reason] += len(group)
            continue
        # Row key, not F/T, fixes side order even at exact ties.
        (s1, e1, r1), (s2, e2, r2) = sorted(times, key=lambda a: a[2].row)
        key = ("person", person)
        before.add(bare[key])
        pairs.append(Pair(person, full[key], (s1-s2, (e1-s1)-(e2-s2)),
                          r1.label == "F", e1 <= s2 or e2 <= s1))
    after = len({p.component for p in pairs})
    return pairs, {"rows": len(rows), "pairs": len(pairs),
                   "exclusion_units": dict(exclusions), "excluded_rows": dict(excluded_rows),
                   "components_before_alias": len(before), "components_after_alias": after,
                   "components_merged": len(before)-after}


def _sign(x):
    return int(x > 0) - int(x < 0)


def _score(decision, first_f):
    return 0.5 if decision == 0 else float((decision > 0) == bool(first_f))


def _fold_prediction(x, y, train, test, cols):
    import numpy as np
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    # Both orientations in TRAIN only, no intercept, no centering.
    xx = x[train][:, cols]
    yy = y[train]
    tx = np.vstack((xx, -xx))
    ty = np.concatenate((yy, 1-yy))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        rms = np.sqrt(np.mean(tx*tx, axis=0))
        tx = tx/rms
        test_x = x[test][:, cols]/rms
    if np.any(rms <= 0) or not np.isfinite(rms).all() or not np.isfinite(tx).all() or not np.isfinite(test_x).all():
        raise Blocked("invalid_train_rms_or_features")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model = LogisticRegression(C=1., fit_intercept=False, solver="lbfgs",
                                       tol=1e-7, max_iter=2000)
            model.fit(tx, ty)
        scores = model.decision_function(test_x)
    except ConvergenceWarning:
        raise Blocked("nonconvergence") from None
    except (ValueError, FloatingPointError, OverflowError):
        raise Blocked("fit_failed") from None
    if not np.isfinite(scores).all() or not np.isfinite(model.coef_).all():
        raise Blocked("nonfinite_score")
    return np.sign(scores).astype(int), _sign(float(model.coef_[0, 0]))


def _evaluate(pairs, flip=None):
    import numpy as np
    groups = sorted({p.component for p in pairs})
    if len(groups) < 2:
        raise Blocked("insufficient_components")
    g = np.array([groups.index(p.component) for p in pairs])
    try:
        x = np.array([[float(z) for z in p.delta] for p in pairs], dtype=np.float64)
    except OverflowError:
        raise Blocked("nonfinite_features") from None
    if not np.isfinite(x).all():
        raise Blocked("nonfinite_features")
    y = np.array([int(p.first_f) for p in pairs])
    if flip is not None:
        y = y ^ np.asarray(flip, dtype=int)[g]
    decisions = {a: np.zeros(len(pairs), dtype=int) for a in ARMS}
    coef = Counter({-1:0, 0:0, 1:0})
    for i in range(len(groups)):
        train, test = g != i, g == i
        for arm, cols in ARMS.items():
            decisions[arm][test], sign = _fold_prediction(x, y, train, test, cols)
            if arm == "start":
                coef[sign] += 1
    decisions["later"] = np.array([_sign(p.delta[0]) for p in pairs])
    decisions["longer"] = np.array([_sign(p.delta[1]) for p in pairs])
    scores = {a: np.array([_score(d, target) for d, target in zip(ds,y)])
              for a,ds in decisions.items()}
    return groups, g, decisions, scores, coef


def _summarize(result):
    import numpy as np
    groups, _, decisions, scores, coef = result
    delta = scores["both"]-scores["start"]
    disagree = decisions["both"] != decisions["start"]
    return {"pairs": len(delta), "components": len(groups),
            "arms": {a: {"correct": int((s==1).sum()), "ties": int((s==.5).sum()),
                         "wrong": int((s==0).sum()), "accuracy": float(s.mean())}
                     for a,s in scores.items()},
            "both_minus_start_pp": float(100*delta.mean()),
            "decision_disagreements": int(disagree.sum()),
            "both_wins": int((delta[disagree]>0).sum()),
            "start_wins": int((delta[disagree]<0).sum()),
            "equal_scores_on_disagreement": int((delta[disagree]==0).sum()),
            "later_vs_start_disagreements": int((decisions["later"]!=decisions["start"]).sum()),
            "start_coefficient_sign_folds": {"negative": coef[-1], "zero":coef[0], "positive":coef[1]}}


def _bootstrap(result):
    import numpy as np
    groups, g, _, s, _ = result
    delta = s["both"]-s["start"]
    counts = np.bincount(g, minlength=len(groups))
    sums = np.bincount(g, weights=delta, minlength=len(groups))
    rng = np.random.Generator(np.random.PCG64(181001))
    # One draw of G group indices per replicate, in sorted component order.
    draw = rng.integers(len(groups), size=(BOOTSTRAPS, len(groups)))
    estimates = 100*sums[draw].sum(axis=1)/counts[draw].sum(axis=1)
    return {"status":"ok", "replicates":BOOTSTRAPS,
            "conditional_fixed_forecast_95_pp":np.quantile(estimates,[.025,.975],method="linear").tolist()}


def _swaps(pairs, groups):
    import numpy as np
    rng = np.random.Generator(np.random.PCG64(181002))
    estimates = []
    failures = Counter()
    # One vector of independent fair bits per replicate; no label-dependent draws.
    for _ in range(SWAPS):
        flip = rng.integers(0, 2, size=len(groups))
        try:
            estimates.append(_summarize(_evaluate(pairs, flip))["both_minus_start_pp"])
        except Blocked as exc:
            failures[str(exc)] += 1
    if failures:
        return {"status":"unavailable", "replicates":SWAPS, "failed":sum(failures.values()),
                "reasons":dict(failures)}
    return {"status":"ok","replicates":SWAPS,"failed":0,
            "median_pp":float(np.median(estimates)),
            "central_95_pp":np.quantile(estimates,[.025,.975],method="linear").tolist()}


def _sensitivity(pairs):
    groups = sorted({p.component for p in pairs})
    deleted = []
    failures = Counter()
    for g in groups:
        try:
            deleted.append(_summarize(_evaluate([p for p in pairs if p.component != g]))["both_minus_start_pp"])
        except Blocked as exc:
            failures[str(exc)] += 1
    try:
        nonoverlap = {"status":"ok", **_summarize(_evaluate([p for p in pairs if p.nonoverlap]))}
    except Blocked as exc:
        nonoverlap = {"status":"unavailable","reason":str(exc)}
    deletion = {"status":"unavailable" if failures else "ok", "attempts":len(groups),
                "failed":sum(failures.values()), "reasons":dict(failures)}
    if not failures:
        deletion["delta_range_pp"] = [min(deleted), max(deleted)]
    return {"nonoverlap_refit":nonoverlap,"delete_component_refit":deletion}


def parse_synthetic_csv(raw, expected_sha256):
    """Only supplied in-memory synthetic receipts; hash before decoding or parsing."""
    if type(raw) is not bytes or hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise Blocked("synthetic_digest_mismatch")
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8"), newline=""), strict=True)
        if tuple(next(reader)) != HEADER:
            raise Blocked("synthetic_schema_mismatch")
        rows = [Row(*entry) for entry in reader]
    except (UnicodeError, StopIteration, csv.Error, TypeError):
        raise Blocked("synthetic_schema_mismatch") from None
    _require_synthetic(rows)
    return rows


def _require_synthetic(rows):
    if any(type(r) is not Row or any(type(getattr(r,k)) is not str for k in HEADER)
           or not r.row.startswith("SYNTH-")
           or (r.person.strip() and not r.person.strip().startswith("SYNTH-")) for r in rows):
        raise Blocked("synthetic_rows_required")
    if len({r.row for r in rows}) != len(rows):
        raise Blocked("duplicate_synthetic_row")


def run_synthetic(rows):
    rows = tuple(rows)
    _require_synthetic(rows)
    return _calculate(rows, "synthetic_only")


def _calculate(rows, scope):
    pairs, inventory = select(rows)
    report = {"scope":scope, "protocol":"A-18 v1.2",
              "interpretation":"F/T selection labels only; descriptive, not factual accuracy",
              "inventory":inventory}
    try:
        result = _evaluate(pairs)
    except Blocked as exc:
        return {**report,"status":"blocked","reason":str(exc)}
    report.update(status="ok", main=_summarize(result))
    try:
        report["bootstrap"] = _bootstrap(result)
    except (ValueError, FloatingPointError, OverflowError):
        report["bootstrap"] = {"status":"unavailable", "reason":"bootstrap_failed"}
    report["label_swap_diagnostic"] = _swaps(pairs, result[0])
    report["sensitivity"] = _sensitivity(pairs)
    return report


def fixture():
    # Built-in imaginary data, 6 pairs, 5 components; two same-video aliases.
    rows = []
    for i, (start_delta, dur_delta) in enumerate([(3,2), (2,-1), (-2,3), (0,1), (1,0), (-1,-2)]):
        person = f"SYNTH-person-{i}"
        src = ["https://www.youtube.com/watch?v=AbCdEf12345",
               "https://youtu.be/AbCdEf12345"][i] if i<2 else f"https://example.invalid/synth-{i}"
        s1, s2 = 10+start_delta, 10
        d1, d2 = 4+dur_delta, 4
        rows.extend([Row(f"SYNTH-{i}-a",person,src,"F" if i%2==0 else "T",str(s1),str(s1+d1)),
                     Row(f"SYNTH-{i}-b",person,src,"T" if i%2==0 else "F",str(s2),str(s2+d2))])
    return rows


if __name__ == "__main__":
    import json
    print(json.dumps(run_synthetic(fixture()), sort_keys=True, indent=2))
