"""D-08: reproducible SYNTHETIC-only audit of a nested RLT-style protocol.

The CLI cannot accept a dataset, paths or real labels. All input is invented.
The optional experiments dependencies are required only for the synthetic fit.
No output contains row-level labels, scores, speaker IDs or group IDs.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import platform
import random
import re
from collections import defaultdict

PROTOCOLS = ("random", "speaker", "trial", "component")
SEED = 0


@dataclass(frozen=True)
class Clip:
    id: str
    speaker: str
    case: str
    case_alt: str
    source: str
    digest: str
    label: int                 # invented case-level proxy; NOT factual truth
    role: str
    length: float
    speech: tuple[float, ...]


def validate_records(rows):
    if not rows:
        raise ValueError("empty data")
    ids, digests = set(), set()
    width = len(rows[0].speech)
    for row in rows:
        if any(not isinstance(x, str) or not x.strip()
               for x in (row.id, row.speaker, row.case, row.case_alt, row.source)):
            raise ValueError("unknown grouping identity")
        if not isinstance(row.digest, str) or not re.fullmatch(r"[a-f0-9]{64}", row.digest):
            raise ValueError("invalid digest")
        if row.id in ids or row.digest in digests:
            raise ValueError("duplicate clip: resolve identity and preserve links before any split")
        ids.add(row.id)
        digests.add(row.digest)
        if type(row.label) is not int or row.label not in (0, 1):
            raise ValueError("invalid proxy label")
        if row.role not in ("witness", "other") or not math.isfinite(row.length) or row.length <= 0:
            raise ValueError("invalid control field")
        if not width or len(row.speech) != width or not all(math.isfinite(x) for x in row.speech):
            raise ValueError("invalid feature vector")


def connected_groups(rows):
    """Union every shared speaker, both named trial mappings, source and digest.

    The case namespaces are deliberately distinct even when strings coincide.
    Duplicate hashes also link components; evaluate() refuses them rather than
    silently dropping a bridge between groups.
    """
    parent = list(range(len(rows)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, row in enumerate(rows):
        for kind in ("speaker", "case", "case_alt", "source", "digest"):
            key = kind, getattr(row, kind)
            if key in first:
                a, b = root(i), root(first[key])
                parent[max(a, b)] = min(a, b)
            else:
                first[key] = i
    return tuple(root(i) for i in range(len(rows)))


def _memberships(rows):
    return {**{field: tuple(getattr(row, field) for row in rows)
               for field in ("speaker", "case", "case_alt", "source", "digest")},
            "component": connected_groups(rows)}


def audit_partition(rows, train, test, protocol, *, universe=None, memberships=None):
    """Check exact partition and all overlap counts; enforce requested protocol."""
    tr, te = list(train), list(test)
    expected = set(range(len(rows)) if universe is None else universe)
    if (not tr or not te or len(set(tr)) != len(tr) or len(set(te)) != len(te)
            or set(tr) & set(te) or set(tr) | set(te) != expected
            or not expected <= set(range(len(rows)))):
        raise ValueError("invalid partition")
    groups = memberships if memberships is not None else _memberships(rows)
    overlap = {kind: len({values[i] for i in tr} & {values[i] for i in te})
               for kind, values in groups.items()}
    enforce = {"random": ("digest",), "speaker": ("speaker", "digest"),
               "trial": ("case", "digest"), "component": tuple(groups)}
    if any(overlap[k] for k in enforce[protocol]):
        raise ValueError(f"{protocol} group overlap")
    if len({rows[i].label for i in tr}) < 2:
        raise ValueError("training fold lacks both classes")
    return overlap


def plan_nested(rows, protocol, folds):
    """Audit the outer OOF and every inner validation partition before fits."""
    validate_records(rows)
    memberships = _memberships(rows)
    seen = []
    for train, test, inner in folds:
        audit_partition(rows, train, test, protocol, memberships=memberships)
        seen.extend(test)
        inner_seen = []
        for inner_train, inner_val in inner:
            audit_partition(rows, inner_train, inner_val, protocol, universe=train,
                            memberships=memberships)
            inner_seen.extend(inner_val)
        if sorted(inner_seen) != sorted(train):
            raise ValueError("inner OOF support is not exact")
    if sorted(seen) != list(range(len(rows))):
        raise ValueError("outer OOF support is not exact")
    return folds


def make_plan(rows, protocol, seed):
    """Recreate source split counts; add strict connected-component arm."""
    import numpy as np
    from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, StratifiedKFold

    validate_records(rows)
    if protocol not in PROTOCOLS:
        raise ValueError("unknown protocol")
    y = np.array([row.label for row in rows])
    x = np.zeros((len(rows), 1))
    groups = _memberships(rows)
    if protocol == "random":
        outer = StratifiedKFold(10, shuffle=True, random_state=seed).split(x, y)
        group = None
    else:
        group = np.array(groups[{"speaker": "speaker", "trial": "case", "component": "component"}[protocol]])
        outer = StratifiedGroupKFold(10 if protocol == "speaker" else 8,
                                    shuffle=True, random_state=seed).split(x, y, group)
    folds = []
    for tr, te in outer:
        if group is None:
            inner = StratifiedKFold(5, shuffle=True, random_state=seed).split(x[tr], y[tr])
        else:
            inner = GroupKFold(5).split(x[tr], y[tr], group[tr])
        # Return global row indices, not inner-local indices, for provenance.
        folds.append((tr.tolist(), te.tolist(), [(tr[a].tolist(), tr[b].tolist()) for a, b in inner]))
    return plan_nested(rows, protocol, folds)


def synthetic_records(seed=SEED):
    """Invent case/style fingerprints with no invariant relationship to proxy.

    Some speakers and alternative case keys connect nominal cases, demonstrating
    why speaker-only and trial-only isolation are different from joint isolation.
    """
    rng = random.Random(seed)
    rows = []
    labels = [i % 2 for i in range(24)]
    rng.shuffle(labels)
    for case, label in enumerate(labels):
        style = [rng.gauss(0, 1.5) for _ in range(47)]
        for person in range(2):
            speaker = f"s{case}-{person}"
            if case in (1, 7) and person == 0:
                speaker = f"s{case-1}-0"
            drift = [rng.gauss(0, .35) for _ in range(47)]
            role = ("witness" if label == 0 else "other")
            if (case * 2 + person) % 4 == 0:
                role = "other" if role == "witness" else "witness"
            alt = case - 1 if case in (11, 17) else case
            for clip in range(3):
                key = f"synthetic-{case}-{person}-{clip}"
                rows.append(Clip(key, speaker, f"case{case}", f"alt{alt}", f"source{case}",
                                 hashlib.sha256(key.encode()).hexdigest(), label, role,
                                 10 + 2 * label + rng.uniform(-3, 3),
                                 tuple(a + b + rng.gauss(0, .12) for a,b in zip(style, drift))))
    return rows


def clustered_interval(values, groups, *, seed=SEED, resamples=2000):
    """Percentile interval on fixed OOF correctness or paired differences.

    Resample entire connected clusters, keep all clips per selected cluster.
    This conditions on the fitted OOF predictions; it is not refitting CV.
    """
    if len(values) != len(groups) or not values or resamples < 20:
        raise ValueError("invalid bootstrap input")
    members = defaultdict(list)
    for value, group in zip(values, groups):
        members[group].append(float(value))
    clusters = list(members.values())
    if len(clusters) < 2:
        raise ValueError("need at least two clusters")
    rng = random.Random(seed)
    totals = [(sum(v), len(v)) for v in clusters]
    draws = []
    for _ in range(resamples):
        samples = rng.choices(totals, k=len(totals))
        draws.append(sum(x[0] for x in samples) / sum(x[1] for x in samples))
    draws.sort()
    return [draws[int(.025 * (len(draws)-1))], draws[int(.975 * (len(draws)-1))]]


def run_experiment(rows, *, seed=SEED, intervals=2000, protocols=PROTOCOLS):
    """Local synthetic demonstration; no model objects or per-clip outputs."""
    import numpy as np
    import sklearn
    import scipy
    from sklearn.feature_selection import SelectKBest, f_classif
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    validate_records(rows)
    memberships = _memberships(rows)
    x = np.asarray([row.speech for row in rows])
    length = np.asarray([[row.length] for row in rows])
    y = np.asarray([row.label for row in rows])
    if x.shape[1] != 47:
        raise ValueError("synthetic 47-feature fixture required")
    result = {"synthetic_only": True, "endpoint": "invented_case_proxy_not_truth",
              "seed": seed, "bootstrap_resamples": intervals,
              "versions": {"python": platform.python_version(), "numpy": np.__version__,
                           "scikit_learn": sklearn.__version__, "scipy": scipy.__version__},
              "n": len(rows), "speaker_count": len(set(memberships["speaker"])),
              "case_count": len(set(memberships["case"])),
              "component_count": len(set(memberships["component"])), "protocols": {}}
    for protocol in protocols:
        folds = make_plan(rows, protocol, seed)
        predictions = {name: np.full(len(rows), -1, dtype=int)
                       for name in ("speech_logreg", "role_rule", "length_logreg", "majority", "random")}
        outer_overlap = dict.fromkeys(memberships, 0)
        inner_overlap = dict.fromkeys(memberships, 0)
        audit_count = 0
        inner_fit_count = 0
        for tr, te, inner in folds:
            for k, count in audit_partition(rows, tr, te, protocol, memberships=memberships).items():
                outer_overlap[k] = max(outer_overlap[k], count)
            offset = {v: i for i,v in enumerate(tr)}
            local_inner = []
            for a,b in inner:
                for k, count in audit_partition(rows, a,b,protocol,universe=tr,memberships=memberships).items():
                    inner_overlap[k] = max(inner_overlap[k], count)
                local_inner.append(([offset[i] for i in a], [offset[i] for i in b]))
            # Assert actual calls to scaler.fit match exactly an inner-train
            # partition or the outer-train refit, not just expected row counts.
            def fingerprint(array):
                return tuple(sorted(tuple(v) for v in np.asarray(array, dtype=float)))
            allowed = {fingerprint(x[tr])} | {fingerprint(x[a]) for a, _ in inner}
            seen_fits = []

            class AuditedScaler(StandardScaler):
                def fit(self, X, y=None, sample_weight=None):
                    identity = fingerprint(X)
                    if identity not in allowed:
                        raise RuntimeError("preprocessing used non-training rows")
                    seen_fits.append(identity)
                    return super().fit(X, y, sample_weight=sample_weight)

            # Published LogReg arm, including selection inside every CV fit.
            pipe = Pipeline([("sc", AuditedScaler()), ("kb", SelectKBest(f_classif, k=20)),
                             ("m", LogisticRegression(max_iter=3000))])
            search = GridSearchCV(pipe, {"m__C": [.01, .1, 1, 10]}, cv=local_inner,
                                  scoring="accuracy", n_jobs=1, error_score="raise").fit(x[tr], y[tr])
            fitted = search.best_estimator_.named_steps["sc"]
            if int(fitted.n_samples_seen_) != len(tr) or not np.allclose(fitted.mean_, x[tr].mean(axis=0)):
                raise RuntimeError("outer preprocessing used non-training rows")
            if len(seen_fits) != 4 * len(inner) + 1 or set(seen_fits) != allowed:
                raise RuntimeError("unexpected nested preprocessing calls")
            inner_fit_count += len(seen_fits) - 1
            audit_count += 1
            predictions["speech_logreg"][te] = search.predict(x[te])
            # Fixed C; avoid optimizing baseline to held folds.
            length_pipe = Pipeline([("sc", StandardScaler()), ("m", LogisticRegression(C=1, max_iter=3000))])
            length_pipe.fit(length[tr], y[tr])
            predictions["length_logreg"][te] = length_pipe.predict(length[te])
            predictions["role_rule"][te] = [int(rows[i].role != "witness") for i in te]
            predictions["majority"][te] = int(y[tr].mean() > .5)
            # Same row and seed gets same random draw in every protocol.
            predictions["random"][te] = [random.Random(f"{seed}:{rows[i].id}").randrange(2) for i in te]
        if any((v < 0).any() for v in predictions.values()):
            raise RuntimeError("missing OOF prediction")
        correct = {k: (v == y).astype(int).tolist() for k,v in predictions.items()}
        ref = correct["speech_logreg"]
        result["protocols"][protocol] = {
            "n": len(rows), "outer_folds": len(folds), "inner_folds": 5,
            "outer_overlap": outer_overlap, "inner_overlap": inner_overlap,
            "train_only_scaler_fits_checked": audit_count,
            "train_only_inner_scaler_fits_checked": inner_fit_count,
            "component_count": result["component_count"],
            "accuracy": {k: sum(v)/len(v) for k,v in correct.items()},
            "accuracy_component_ci": {k: clustered_interval(v, memberships["component"],seed=seed,resamples=intervals)
                                      for k,v in correct.items()},
            "speech_minus_control_component_ci": {
                k: clustered_interval([a-b for a,b in zip(ref,v)], memberships["component"],
                                      seed=seed,resamples=intervals) for k,v in correct.items()
                if k != "speech_logreg"},
            "speech_accuracy_case_ci": clustered_interval(ref,memberships["case"],seed=seed,resamples=intervals),
            "speech_accuracy_speaker_ci": clustered_interval(ref,memberships["speaker"],seed=seed,resamples=intervals),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    if not 20 <= args.bootstrap <= 20_000:
        parser.error("--bootstrap must be in [20, 20000]")
    print(json.dumps(run_experiment(synthetic_records(args.seed), seed=args.seed, intervals=args.bootstrap),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
