"""CTX-01: outcome-blind synthetic context interactions, not an I3D experiment.

Actual I3D prompts have not been independently recovered. This module cannot
open a real cohort, an outcome key, or a model. It only constructs predictor
arrays for fabricated pairs to exercise the planned transformation boundary.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Mapping

QUESTIONS = (1, 2, 3, 4)
ARMS = ("unconditioned", "conditioned", "shuffled_context")
ANSWER_TYPES = ("description", "count", "attribute")
DESCRIPTOR_NAMES = tuple("answer_" + a for a in ANSWER_TYPES) + (
    "recall_demand", "expected_specificity",
)
# One globally fixed, outcome-independent derangement; never selected by score.
SHUFFLED = (2, 3, 4, 1)
NAME = re.compile(r"[a-z][a-z0-9_]{0,79}", re.ASCII)
SHA = re.compile(r"[0-9a-f]{64}", re.ASCII)
SYNTHETIC_ID = re.compile(r"SYNTHETIC_[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*", re.ASCII)
BANNED = frozenset(("id", "label", "target", "truth", "lie", "speaker", "person",
                   "question", "prompt", "split", "filename", "side", "order",
                   "outcome", "class", "participant", "ethnicity", "site",
                   "disc", "session", "stimulus"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _number(value):
    # Reject bool and strings. 1e100 is a computational bound, not a physical
    # constraint; it avoids overflow when multiplied by descriptors in [0,1].
    return (type(value) in (float, int) and -1e100 <= value <= 1e100 and
            math.isfinite(value))


@dataclass(frozen=True)
class SyntheticContext:
    descriptor_vectors: tuple[tuple[float, ...], ...]
    feature_names: tuple[str, ...]
    pair_manifest_sha256: str
    freeze_sha256: str

    @property
    def output_names(self):
        return tuple("difference__" + x for x in self.feature_names) + tuple(
            "interaction__" + x + "__" + d
            for x in self.feature_names for d in DESCRIPTOR_NAMES
        )


def freeze_synthetic_context(*, descriptors, feature_names, pair_manifest_sha256,
                             source):
    """Freeze a fixture-only context before constructing any predictor rows.

    The caller must pass the synthetic marker. No real prompt certification is
    provided. There is intentionally no fit function, label input or real-data
    switch. The frozen manifest hash links to the external fixture plan; the
    caller remains responsible for hashing and checking its actual contents.
    """
    require(source == "SYNTHETIC_FIXTURE_ONLY",
            "real I3D context blocked: verified question wording missing")
    require(type(pair_manifest_sha256) is str and SHA.fullmatch(pair_manifest_sha256),
            "expected fixture manifest SHA256")
    require(type(feature_names) in (tuple, list) and bool(feature_names),
            "missing answer-difference feature names")
    names = tuple(feature_names)
    require(all(type(x) is str and NAME.fullmatch(x) and
                not BANNED.intersection(x.split("_")) for x in names),
            "invalid or metadata-bearing feature name")
    require(len(set(names)) == len(names), "duplicate feature names")
    require(type(descriptors) is dict and
            all(type(k) is int for k in descriptors) and
            set(descriptors) == set(QUESTIONS), "exactly four synthetic descriptors required")
    vectors = []
    for q in QUESTIONS:
        d = descriptors[q]
        require(type(d) is dict and set(d) == {
            "answer_type", "recall_demand", "expected_specificity"
        }, "invalid outcome-blind descriptor schema")
        require(d["answer_type"] in ANSWER_TYPES and
                all(type(d[n]) is int and 0 <= d[n] <= 2
                    for n in ("recall_demand", "expected_specificity")),
                "invalid descriptor value")
        vec = tuple(float(d["answer_type"] == a) for a in ANSWER_TYPES) + (
            d["recall_demand"] / 2.0, d["expected_specificity"] / 2.0
        )
        vectors.append(vec)
    frozen = tuple(vectors)
    # A permutation of question IDs is not necessarily a permutation of
    # their descriptor values. Reject any ineffective edge before freezing;
    # never choose a new shuffle or alter descriptors based on outcomes.
    require(all(frozen[q - 1] != frozen[SHUFFLED[q - 1] - 1] for q in QUESTIONS),
            "shuffled descriptor must differ from conditioned descriptor for every question")
    payload = {"schema": 1, "source": source, "questions": QUESTIONS,
               "descriptor_names": DESCRIPTOR_NAMES, "vectors": frozen,
               "feature_names": names, "pair_manifest_sha256": pair_manifest_sha256,
               "shuffled": SHUFFLED, "arms": ARMS}
    return SyntheticContext(frozen, names, pair_manifest_sha256, _digest(payload))


def features_for_arms(context: SyntheticContext, row: Mapping):
    """Construct equal-width arms from one fabricated, outcome-free pair.

    Row envelope follows the #55 field names for ID/partition-independent
    payloads, with explicit synthetic-prefixed IDs. No outcomes are accepted.
    Null features mean unsupported: all arms abstain with no imputation.
    Fold support is carried metadata only: without the split/reference
    inventory and target fold this transform cannot authorize a row for
    fit/calibration/evaluation. A real runner must verify and apply that
    support before using any transformed row. Empty lists and lists without
    the row's own question are legitimate metadata.
    """
    require(type(context) is SyntheticContext, "expected frozen synthetic context")
    require(type(row) is dict and set(row) == {
        "id", "speaker", "question", "features", "shared_held_questions"
    }, "expected outcome-free synthetic pair row")
    require(all(type(row[k]) is str and SYNTHETIC_ID.fullmatch(row[k]) for k in ("id", "speaker")),
            "real pair IDs are not allowed")
    q = row["question"]
    require(type(q) is int and q in QUESTIONS, "unknown question")
    folds = row["shared_held_questions"]
    require(type(folds) is list and all(type(h) is int and h in QUESTIONS for h in folds)
            and len(set(folds)) == len(folds), "invalid fold support metadata")
    features = row["features"]
    if features is None:
        return {arm: None for arm in ARMS}
    require(type(features) is dict and set(features) == set(context.feature_names),
            "answer feature schema mismatch")
    require(all(_number(x) for x in features.values()), "invalid answer difference")
    delta = tuple(float(features[n]) for n in context.feature_names)
    real_descriptor = context.descriptor_vectors[q - 1]
    shuffled_descriptor = context.descriptor_vectors[SHUFFLED[q - 1] - 1]
    zeros = (0.0,) * len(DESCRIPTOR_NAMES)
    # No standalone descriptor or question ID is included. This preserves
    # f(-answer_diff,d) = -f(answer_diff,d), including the shuffle control.
    # The zero-padded baseline has the same predictor width for all arms.
    def transform(descriptor):
        return delta + tuple(x * d for x in delta for d in descriptor)
    return {
        "unconditioned": transform(zeros),
        "conditioned": transform(real_descriptor),
        "shuffled_context": transform(shuffled_descriptor),
    }


def demo():
    # Entirely invented (not recovered, inferred or approximated I3D prompts).
    desc = {
        1: {"answer_type": "description", "recall_demand": 1, "expected_specificity": 0},
        2: {"answer_type": "count", "recall_demand": 2, "expected_specificity": 2},
        3: {"answer_type": "attribute", "recall_demand": 0, "expected_specificity": 1},
        4: {"answer_type": "description", "recall_demand": 2, "expected_specificity": 1},
    }
    row = {"id": "SYNTHETIC_pair1", "speaker": "SYNTHETIC_person1", "question": 1,
           "features": {"measurement_a": 1.5, "measurement_b": -2.0},
           "shared_held_questions": [1, 2, 3, 4]}
    manifest_hash = _digest([row])
    ctx = freeze_synthetic_context(descriptors=desc, feature_names=["measurement_a", "measurement_b"],
                                   pair_manifest_sha256=manifest_hash, source="SYNTHETIC_FIXTURE_ONLY")
    arms = features_for_arms(ctx, row)
    swapped = {**row, "features": {k: -v for k, v in row["features"].items()}}
    rev = features_for_arms(ctx, swapped)
    return {"schema": 1, "status": "BLOCKED_REAL_I3D_QUESTION_WORDING",
            "synthetic_only": True, "real_pairs_scored": 0, "model_fits": 0,
            "fixture_manifest_sha256": manifest_hash, "context_freeze_sha256": ctx.freeze_sha256,
            "output_width_by_arm": {k: len(v) for k, v in arms.items()},
            "swap_equivariance": {k: all(a == -b for a, b in zip(v, rev[k], strict=True))
                                  for k, v in arms.items()},
            "context_changes_predictors": arms["conditioned"] != arms["unconditioned"],
            "shuffle_changes_predictors": arms["shuffled_context"] != arms["conditioned"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--synthetic", action="store_true", required=True,
                        help="run the fabricated outcome-free transform demonstration only")
    parser.parse_args(argv)
    print(json.dumps(demo(), sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main()
