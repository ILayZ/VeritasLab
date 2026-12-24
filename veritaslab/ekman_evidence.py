"""Validate the curated scientific evidence screen, not an inference model.

The matrix separates motion measurement, emotion interpretation and deception
prediction. No published association is a production truth-scoring feature.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from urllib.parse import urlparse

from veritaslab.ekman_catalog import DEFAULT_CATALOG, validate_catalog

DEFAULT_MATRIX = DEFAULT_CATALOG.with_name("evidence.json")
AXES = ("movement", "emotion", "deception")
RATINGS = {"direct_support", "adjacent_support", "context_limited", "mixed_weak",
           "counterevidence", "gap", "not_applicable"}
DISPOSITIONS = {"testable_measurement", "exploratory", "excluded"}
STUDY_TYPES = {"experiment", "meta_analysis", "review", "meta_research",
               "dataset_benchmark", "observational"}
DIRECTIONS = {"increase", "decrease", "inconclusive", "mixed", "null", "not_applicable"}
TOP_FIELDS = {"schema_version", "matrix_version", "catalog_version",
              "catalog_sha256", "rubric", "references", "assessments"}
REF_FIELDS = {"ref_id", "citation", "doi", "url", "study_type", "access",
              "population", "task", "comparator", "sample", "limitation"}
ROW_FIELDS = {"technique_id", *AXES, "disposition", "features", "hypothesis",
              "controls", "limits"}
FINDING_FIELDS = {"ref_id", "locator", "relation", "effect_direction", "effect",
                  "uncertainty", "sample_override", "summary"}
RUBRIC_FIELDS = {"version", "selection", "include", "exclude", "ratings",
                 "dispositions", "scoring_policy", "scope", "query_log",
                 "context_findings"}
NUMERIC_EFFECTS = {"cohen_d", "pearson_r", "proportion_expressions_micro",
                   "selected_five_category_classification_accuracy",
                   "interrater_ICC", "unaided_judgment_accuracy"}
INTERVAL_EFFECTS = {"95_percent_CI_cohen_d": "cohen_d",
                    "95_percent_CI_r": "pearson_r"}


def text(value):
    return isinstance(value, str) and bool(value.strip()) and value.strip() == value


def require(cond, why):
    if not cond:
        raise ValueError(why)


def shape(obj, fields, context):
    require(isinstance(obj, dict) and set(obj) == fields, f"{context}: malformed fields")


def enum(value, choices, context):
    require(text(value) and value in choices, f"{context}: invalid enum")


def texts(values, context, *, empty=False):
    require(isinstance(values, list) and (empty or bool(values))
            and all(text(v) for v in values), f"{context}: expected text list")
    require(len(set(values)) == len(values), f"{context}: duplicate entries")


def probability_range(metric, value):
    if metric in {"proportion_expressions_micro", "selected_five_category_classification_accuracy",
                  "unaided_judgment_accuracy", "p_value", "p_value_upper_bound_exclusive"}:
        require(0 <= value <= 1, f"{metric}: outside [0,1]")
    if metric in {"pearson_r", "interrater_ICC", "95_percent_CI_r"}:
        require(-1 <= value <= 1, f"{metric}: outside [-1,1]")


def number(n):
    return type(n) in (float, int) and -1e12 <= n <= 1e12 and math.isfinite(n)


def finding(item, refs, used):
    shape(item, FINDING_FIELDS, "finding")
    require(text(item["ref_id"]) and item["ref_id"] in refs, "unknown reference")
    used.add(item["ref_id"])
    enum(item["relation"], {"direct", "adjacent"}, "finding relation")
    enum(item["effect_direction"], DIRECTIONS, "effect direction")
    require(text(item["locator"]) and text(item["summary"]), "finding without locator/summary")
    require(item["sample_override"] is None or text(item["sample_override"]), "invalid sample override")
    effect = item["effect"]
    uncertainty = item["uncertainty"]
    if effect is not None:
        shape(effect, {"measure", "value"}, "effect")
        enum(effect["measure"], NUMERIC_EFFECTS, "effect measure")
        require(number(effect["value"]), "nonfinite or invalid effect")
        probability_range(effect["measure"], effect["value"])
    if uncertainty is not None:
        require(effect is not None and isinstance(uncertainty, dict), "uncertainty without effect")
        metric = uncertainty.get("measure")
        if text(metric) and metric in INTERVAL_EFFECTS:
            shape(uncertainty, {"measure", "lower", "upper"}, "interval")
            lo, hi = uncertainty["lower"], uncertainty["upper"]
            require(number(lo) and number(hi) and lo <= effect["value"] <= hi,
                    "effect outside interval")
            require(effect["measure"] == INTERVAL_EFFECTS[metric], "incompatible interval measure")
            probability_range(metric, lo)
            probability_range(metric, hi)
            direction = "increase" if lo > 0 else "decrease" if hi < 0 else "inconclusive"
            require(item["effect_direction"] == direction, "direction contradicts interval")
        else:
            shape(uncertainty, {"measure", "value"}, "uncertainty")
            enum(metric, {"p_value", "p_value_upper_bound_exclusive"}, "uncertainty measure")
            require(number(uncertainty["value"]), "nonfinite or invalid p value")
            probability_range(metric, uncertainty["value"])


def strict_loads(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"duplicate JSON key {key}")
            result[key] = value
        return result

    def reject(s):
        raise ValueError(f"non-JSON constant {s}")
    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)


def validate_matrix(matrix, catalog_raw):
    catalog = validate_catalog(strict_loads(catalog_raw))
    shape(matrix, TOP_FIELDS, "matrix")
    require(type(matrix["schema_version"]) is int and matrix["schema_version"] == 1,
            "unsupported matrix schema")
    require(text(matrix["matrix_version"]) and re.fullmatch(r"1\.\d+\.\d+", matrix["matrix_version"]),
            "unsupported matrix version")
    require(matrix["catalog_version"] == catalog["catalog_version"], "catalog version mismatch")
    require(matrix["catalog_sha256"] == hashlib.sha256(catalog_raw).hexdigest(),
            "catalog bytes mismatch")
    rubric = matrix["rubric"]
    shape(rubric, RUBRIC_FIELDS, "rubric")
    require(rubric["version"] == "1.0.0", "unsupported rubric version")
    for key in ("selection", "include", "exclude", "scoring_policy", "scope"):
        require(text(rubric[key]), f"rubric missing {key}")
    for part, values in (("ratings", RATINGS), ("dispositions", DISPOSITIONS)):
        shape(rubric[part], values, part)
        require(all(text(v) for v in rubric[part].values()), f"missing {part} definitions")
    texts(rubric["query_log"], "query log")
    refs = {}
    dois = set()
    require(isinstance(matrix["references"], list) and matrix["references"], "no references")
    for ref in matrix["references"]:
        shape(ref, REF_FIELDS, "reference")
        require(all(text(v) for v in ref.values()), "reference missing study metadata")
        rid = ref["ref_id"]
        require(re.fullmatch(r"[A-Z]+[0-9]{4}", rid) and rid not in refs,
                "duplicate or invalid reference ID")
        doi = ref["doi"].casefold()
        require(re.fullmatch(r"10\.\d{4,9}/\S+", doi) and doi not in dois,
                "duplicate or malformed DOI")
        dois.add(doi)
        url = urlparse(ref["url"])
        require(url.scheme == "https" and url.netloc and not url.username
                and not url.password, "reference must have public HTTPS URL")
        enum(ref["study_type"], STUDY_TYPES, "study type")
        enum(ref["access"], {"abstract", "full_text"}, "reviewed access")
        refs[rid] = ref
    used = set()
    require(isinstance(rubric["context_findings"], list) and rubric["context_findings"],
            "missing contextual findings")
    for context in rubric["context_findings"]:
        finding(context, refs, used)
    require(isinstance(matrix["assessments"], list) and matrix["assessments"], "no assessments")
    catalog_rows = {r["technique_id"]:r for r in catalog["techniques"]}
    seen = []
    for row in matrix["assessments"]:
        shape(row, ROW_FIELDS, "assessment")
        tid = row["technique_id"]
        require(text(tid) and tid in catalog_rows and tid not in seen,
                "unknown or duplicate technique")
        seen.append(tid)
        enum(row["disposition"], DISPOSITIONS, f"{tid} disposition")
        if catalog_rows[tid]["disposition"] == "excluded":
            require(row["disposition"] == "excluded", "cannot promote excluded catalog cue")
        texts(row["features"], f"{tid} features", empty=row["disposition"] == "excluded")
        require(all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", x) for x in row["features"]),
                "invalid observable feature identifier")
        texts(row["controls"], f"{tid} controls")
        require(len(row["controls"]) >= 2, "fewer than two controls")
        require(text(row["hypothesis"]) and text(row["limits"]), "undocumented hypothesis/limits")
        for axis in AXES:
            a = row[axis]
            shape(a, {"rating", "findings", "gap"}, axis)
            enum(a["rating"], RATINGS, axis)
            require(text(a["gap"]) and isinstance(a["findings"], list), "missing endpoint gap")
            if a["rating"] not in {"gap", "not_applicable"}:
                require(bool(a["findings"]), "rating without citations")
            if a["rating"] == "not_applicable":
                require(not a["findings"], "nonapplicable endpoint with studies")
            if axis in {"emotion", "deception"}:
                require(a["rating"] != "direct_support",
                        "v1 rubric does not establish an inner-state or deception classifier")
            found = set()
            for item in a["findings"]:
                finding(item, refs, used)
                key = (item["ref_id"], item["locator"])
                require(key not in found, "duplicate finding within endpoint")
                found.add(key)
            if a["rating"] == "direct_support":
                require(any(f["relation"] == "direct" for f in a["findings"]),
                        "direct support lacking direct evidence")
    require(seen == sorted(catalog_rows), "matrix must cover every catalog ID once in sorted order")
    require(used == set(refs), "unreferenced bibliography entries")
    return matrix


def load_matrix(path=DEFAULT_MATRIX, catalog_path=DEFAULT_CATALOG):
    return validate_matrix(strict_loads(Path(path).read_bytes()), Path(catalog_path).read_bytes())


def coverage(matrix):
    rows = matrix["assessments"]
    return {
        "matrix_version": matrix["matrix_version"], "catalog_version": matrix["catalog_version"],
        "catalog_sha256": matrix["catalog_sha256"], "techniques": len(rows),
        "references": len(matrix["references"]),
        "reference_types": dict(sorted(Counter(r["study_type"] for r in matrix["references"]).items())),
        "dispositions": dict(sorted(Counter(r["disposition"] for r in rows).items())),
        "axis_ratings": {axis:dict(sorted(Counter(r[axis]["rating"] for r in rows).items()))
                         for axis in AXES},
        "measurement_candidates": [r["technique_id"] for r in rows
                                   if r["disposition"] == "testable_measurement"],
        "excluded": [r["technique_id"] for r in rows if r["disposition"] == "excluded"],
        "real_data_evaluated": 0, "validated_deception_rules": 0,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("validate")
    sub.add_parser("coverage")
    search = sub.add_parser("technique")
    search.add_argument("id")
    args = parser.parse_args(argv)
    try:
        matrix = load_matrix(args.matrix, args.catalog)
        if args.command == "coverage":
            result = coverage(matrix)
        elif args.command == "validate":
            result = {"valid":True, "techniques":len(matrix["assessments"])}
        else:
            result = [r for r in matrix["assessments"] if r["technique_id"] == args.id]
            require(bool(result), "unknown technique")
    except (ValueError, UnicodeError, OSError) as exc:
        print(f"evidence error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
