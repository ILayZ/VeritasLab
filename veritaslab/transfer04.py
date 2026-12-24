"""Synthetic-only transfer plumbing for a compatible observable endpoint.

No real-speaker deception, factuality, emotion or intent inference is supported.
All domain differences and shortcut associations in the fixture are invented.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
import re
from pathlib import Path

from veritaslab.eval03 import endpoint_score, endpoint_paired_intervals, predict_model
from veritaslab.face_features import canonical, digest, read_jsonl, sha
from veritaslab.modality_fusion import ITERATIONS, LR, RIDGE, linear, logistic_fit, stable_sigmoid, transform

DOMAINS = ("simulated_scripted", "simulated_spontaneous")
SPLITS = ("fit", "calibration", "test")
ENDPOINT = "observable_disagreement"
TECHNIQUE = "EK-HEAD-SPEECH"
SIGNALS = ("signed_polarity_discrepancy", "gesture_stability", "temporal_coincidence")
NUISANCES = ("editing_context", "nearby_camera_cut", "subtitle_present", "background_audio_present", "character_proxy")
ALL_FEATURES = SIGNALS + NUISANCES
STAGE_STEPS = ITERATIONS // 2
if ITERATIONS != 2 * STAGE_STEPS:
    raise ValueError("EVAL-03 budget must split into two equal transfer stages")
ARM_DOMAINS = {
    "simulated_real_only": (DOMAINS[1], DOMAINS[1]),
    "scripted_only": (DOMAINS[0], DOMAINS[0]),
    "scripted_pretrain_simulated_real_fit": DOMAINS,
}
# Nuisance diagnostics intentionally learn the contextual metadata; the primary
# arms prohibit using it. These flags describe no actual music/media retrieval.
SENSITIVITY_ARM = "transfer_unique_example_matched"
ARM_FEATURES = {name: SIGNALS for name in ARM_DOMAINS}
ARM_FEATURES[SENSITIVITY_ARM] = SIGNALS
ARM_FEATURES.update({"shortcut_only": NUISANCES, "scripted_with_shortcuts": ALL_FEATURES,
                     "transfer_with_shortcuts": ALL_FEATURES})
TRAIN_DOMAINS = {**ARM_DOMAINS, SENSITIVITY_ARM: DOMAINS, "shortcut_only": ARM_DOMAINS["scripted_only"],
                 "scripted_with_shortcuts": ARM_DOMAINS["scripted_only"],
                 "transfer_with_shortcuts": DOMAINS}
CASE_FIELDS = {"id", "fixture", "domain", "endpoint", "technique_id", "speaker", "actor_id", "episode_id",
               "character_id", "event_id", "source_sha256", "split", "features", "quality_state"}
GROUP_FIELDS = ("speaker", "actor_id", "episode_id", "character_id", "event_id", "source_sha256")
QUALITY_STATES = ("valid", "missing_channel", "unreviewed", "cut_spanning", "alignment_uncertain")
FIXTURE_ID = re.compile(r"SYNTHETIC_[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*", re.ASCII)
DEPENDENCY_REFERENCE = {
    "catalog_version": "1.0.0", "technique_id": TECHNIQUE,
    "catalog_sha256": "3d99f4f5bd8b6b478a78cad8105487731cb05626dda35a908c0b9769c418a160",
    "scripted_scene_schema_version": 1,
    "scripted_fixture_sha256": "d1f0a0e77e051e8792059a5bb5b2912b818a158c861456ad72cca451c0d2daaa",
    "scripted_observable_export_sha256": "fb3311c2ce2e3aa2457bc538990c017f2448e4962a8f582be11d8015fee750dc",
    "scripted_fixture_reviewed_labels": 4, "actual_eligible_cases": 0,
    "scope": "dependency schema and hash reference only; the tiny scripted fixture is not a training or held-out cohort",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fixture_id(value):
    return isinstance(value, str) and FIXTURE_ID.fullmatch(value) is not None


def validate_cases(rows, labels, catalog_ids):
    """Strictly synthetic rows, exactly one endpoint; labels kept in a sidecar."""
    require(isinstance(rows, list) and bool(rows) and isinstance(labels, dict), "missing cases/label sidecar")
    require(TECHNIQUE in catalog_ids, "catalog technique missing")
    seen = set()
    seen_normalized = set()
    groups = {k: {} for k in GROUP_FIELDS}
    spellings = {}
    persons = {}  # One shared namespace for actor and speaker, to catch cross-role aliases.
    strata = defaultdict(list)
    for r in rows:
        require(isinstance(r, dict) and set(r) == CASE_FIELDS and r["fixture"] == "synthetic"
                and r["domain"] in DOMAINS and r["endpoint"] == ENDPOINT and r["technique_id"] == TECHNIQUE,
                "only synthetic compatible observable endpoint allowed")
        require(all(fixture_id(r[k]) for k in ("id", *GROUP_FIELDS[:-1])) and sha(r["source_sha256"]),
                "invalid synthetic identifiers or source SHA256")
        require(r["id"].casefold() not in seen_normalized and r["split"] in SPLITS, "duplicate ID or invalid split")
        seen_normalized.add(r["id"].casefold())
        seen.add(r["id"])
        membership = (r["domain"], r["split"])
        for k, mapping in groups.items():
            require(mapping.setdefault(r[k].casefold(), membership) == membership, f"cross-partition/domain {k} leakage")
        for key in GROUP_FIELDS:
            normalized = r[key].casefold()
            require(spellings.setdefault((key,normalized),r[key]) == r[key], f"noncanonical lexical {key} alias")
        for name in (r["speaker"], r["actor_id"]):
            require(spellings.setdefault(("person",name.casefold()),name) == name, "noncanonical actor/speaker alias")
            require(persons.setdefault(name.casefold(), membership) == membership, "cross-role actor/speaker leakage")
        quality = r["quality_state"]
        require(quality in QUALITY_STATES, "unknown quality state")
        f = r["features"]
        require(isinstance(f, dict) and set(f) <= set(ALL_FEATURES), "unknown input feature / label leakage")
        require(all(type(f.get(name)) is int and f[name] in (0, 1) for name in NUISANCES), "invalid nuisance metadata")
        require(all(type(f[n]) in (int, float) and 0 <= f[n] <= 1 and math.isfinite(f[n])
                    for n in SIGNALS if n in f), "invalid synthetic measurement")
        if quality == "valid":
            require(set(f) == set(ALL_FEATURES), "valid row missing a signal")
        else:
            require(r["split"] == "test" and not any(n in f for n in SIGNALS),
                    "unsupported rows must withhold all signal features and be test-only")
        strata[membership].append(r)
    require(set(labels) == seen and all(type(y) is int and y in (0, 1) for y in labels.values()),
            "label sidecar mismatch")
    require(set(strata) == {(d, s) for d in DOMAINS for s in SPLITS}, "missing domain partition")
    for rows_ in strata.values():
        require({labels[r["id"]] for r in rows_} == {0, 1}, "every stratum requires both observable classes")
    # Equal example budgets (including calibration) across simulated domains.
    for split in ("fit", "calibration"):
        require(len(strata[DOMAINS[0], split]) == len(strata[DOMAINS[1], split]), "unequal example budgets")
        counts = [Counter(labels[r["id"]] for r in strata[d, split]) for d in DOMAINS]
        require(counts[0] == counts[1], "unequal class budgets")
    return {k: sorted(v, key=lambda x: x["id"]) for k,v in strata.items()}


def load_reference(path):
    """Frozen #28/#32 reference without pulling their separate PR into #36."""
    def strict_pairs(pairs):
        d={}
        for k,v in pairs:
            require(k not in d,"duplicate reference key")
            d[k]=v
        return d
    value=json.loads(Path(path).read_text(encoding="utf-8"),object_pairs_hook=strict_pairs)
    require(canonical(value)==canonical(DEPENDENCY_REFERENCE),"dependency reference mismatch")
    return value


def verify_dependency_files(reference, *, catalog=None, scripted_fixture=None, scripted_export=None):
    """Optional exact local #28/#32 artifact validation. No real data is imported."""
    require(canonical(reference)==canonical(DEPENDENCY_REFERENCE),"dependency reference mismatch")
    for path, key in ((catalog,"catalog_sha256"),(scripted_fixture,"scripted_fixture_sha256"),
                      (scripted_export,"scripted_observable_export_sha256")):
        if path is not None:
            require(digest(Path(path))==reference[key], f"dependency artifact mismatch: {key}")


def protocol():
    return {"version": 1, "dataset_kind": "synthetic_only", "endpoint": ENDPOINT,
            "positive_label": "observable_mismatch", "technique": TECHNIQUE,
            "spontaneous_status": "simulated; no actual spontaneous recordings",
            "train_domains_by_arm": {k: list(v) for k,v in TRAIN_DOMAINS.items()},
            "features_by_arm": {k: list(v) for k,v in ARM_FEATURES.items()},
            "fit_budget": {"stages": 2, "steps_per_stage": STAGE_STEPS,
                           "calibration_steps": ITERATIONS, "learning_rate": LR, "ridge": RIDGE},
            "feature_scale": "fixed [0,1] -> [-1,1], shared across domains/stages; no held-out fit",
            "interval_reference": "EVAL-03 paired endpoint speaker-cluster bootstrap",
            "calibration_policy": "disjoint final fitting domain only, equal sample budget; scripted-only has no simulated spontaneous calibration",
            "primary_contrast": "scripted_pretrain_simulated_real_fit minus simulated_real_only on identical simulated spontaneous test cases",
            "secondary_contrasts": ["scripted_pretrain_simulated_real_fit minus scripted_only",
                                    f"{SENSITIVITY_ARM} minus simulated_real_only",
                                    f"{SENSITIVITY_ARM} minus scripted_only"],
            "unique_example_sensitivity": "fixed lexicographic first half of fit speakers in each domain, "
                "both classes balanced; each selected case repeated twice per stage to retain the row and gradient budget. "
                "Same total unique case count as single-domain arms; no test selection.",
            "eligible_policy": "all planned test rows; unavailable quality -> abstain; matched metric subset additionally requires valid signals",
            "counterfactuals": "flip one synthetic nuisance bit (and jointly all five) on same held-out rows, with fixed labels and models",
            "nuisance_controls": "contextual metadata only; no footage/audio or character identities are retrieved, generated or used as features",
            "group_keys": list(GROUP_FIELDS), "dependency_reference":DEPENDENCY_REFERENCE, "factuality_gate": "LOCKED; no factuality/deception scoring across domains"}


def stage_fit(xs, labels, incoming, steps=STAGE_STEPS):
    """Same fixed optimizer as EVAL-03; continue from supplied frozen weights."""
    require(bool(xs) and len(xs) == len(labels) and set(labels) == {0,1}
            and all(type(y) is int for y in labels) and type(steps) is int and steps > 0 and all(len(x)+1 == len(incoming) for x in xs),
            "invalid transfer fit stage")
    require(all(math.isfinite(v) for x in xs for v in x) and all(math.isfinite(w) for w in incoming),
            "nonfinite training values")
    weights = list(incoming)
    for _ in range(steps):
        grad = [0.0] * len(weights)
        for row, y in zip(xs, labels, strict=True):
            error = stable_sigmoid(linear(weights, row))-y
            grad[0] += error
            for j, v in enumerate(row, 1):
                grad[j] += error*v
        for j,g in enumerate(grad):
            weights[j] -= LR * (g/len(xs) + (RIDGE*weights[j] if j else 0))
    return weights


def _hash(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def _fit_arm(strata, labels, arm):
    names = ARM_FEATURES[arm]
    loc, scale = [.5]*len(names), [.5]*len(names)
    weights = [0.0]*(len(names)+1)
    stages = []
    unique_ids = set()
    for domain in TRAIN_DOMAINS[arm]:
        rows = strata[domain, "fit"]
        if arm == SENSITIVITY_ARM:
            speakers = sorted({r["speaker"] for r in rows})
            require(len(speakers) % 2 == 0, "sensitivity needs an even fit speaker count")
            selected = set(speakers[:len(speakers)//2])
            half = [r for r in rows if r["speaker"] in selected]
            require(len(half)*2 == len(rows) and Counter(labels[r["id"]] for r in half)
                    == {y: n//2 for y,n in Counter(labels[r["id"]] for r in rows).items()},
                    "sensitivity needs balanced half-speaker fit groups")
            rows = half + half
        unique_ids.update(r["id"] for r in rows)
        y = [labels[r["id"]] for r in rows]
        x = [transform([r["features"][n] for n in names],loc,scale) for r in rows]
        initial = weights[:]
        weights = stage_fit(x,y,initial)
        stages.append({"domain":domain,"iterations":STAGE_STEPS,"n":len(rows),
                       "fit_ids_sha256":_hash([r["id"] for r in rows]),
                       "unique_fit_count":len({r["id"] for r in rows}),
                       "initial_weights":initial,"end_weights":weights[:]})
    cal_domain = TRAIN_DOMAINS[arm][-1]
    cal = strata[cal_domain,"calibration"]
    logits = [[linear(weights,transform([r["features"][n] for n in names],loc,scale))] for r in cal]
    calibration = logistic_fit(logits,[labels[r["id"]] for r in cal])
    return {"features":list(names),"neutral":False,"loc":loc,"scale":scale,
            "weights":weights,"calibration":calibration}, {"stages":stages,
            "unique_fit_count":len(unique_ids),"unique_fit_ids":sorted(unique_ids),"unique_fit_ids_sha256":_hash(sorted(unique_ids)),
            "calibration_domain":cal_domain,"calibration_count":len(cal),"calibration_ids_sha256":_hash([r["id"] for r in cal])}


def _predictions(model, rows, flipped=(), *, calibrated=True):
    result = {}
    for r in rows:
        if r["quality_state"] != "valid":
            result[r["id"]] = None  # enforced support for all arms, including nuisance diagnostics
        else:
            f = {**r["features"], **{name:1-r["features"][name] for name in flipped}}
            result[r["id"]] = predict_model(model,{"id":r["id"],"features":f},calibrated=calibrated)
    return result


def _counterfactuals(model, rows, labels, baseline):
    result = {}
    for names in tuple((name,) for name in NUISANCES) + (NUISANCES,):
        preds = _predictions(model, rows, names)
        eligible = [i for i in baseline if baseline[i] is not None and preds[i] is not None]
        raw_score = endpoint_score(labels,preds,ENDPOINT)
        ref_score = endpoint_score(labels,baseline,ENDPOINT)
        # Compare probability and decision changes, not labels. Counterfactuals
        # are numeric perturbations only; a real edit can change the cue itself.
        decision = lambda p: (p>.5)-(p<.5)
        result["+".join(names)] = {"n":len(eligible),
            "mean_abs_probability_delta": math.fsum(abs(preds[i]-baseline[i]) for i in eligible)/len(eligible) if eligible else None,
            "decision_changes":sum(decision(preds[i]) != decision(baseline[i]) for i in eligible),
            "delta_brier":raw_score["brier"]-ref_score["brier"] if eligible else None,
            "coverage":raw_score["coverage"],"predictions_sha256":_hash(preds)}
    return result


def evaluate(rows, labels, catalog_ids):
    strata = validate_cases(rows,labels,catalog_ids)
    result = {"protocol":protocol(),"real_studies":{
        "scripted": "blocked: no authorized independently reviewed footage",
        "spontaneous": "blocked: zero independently verified aligned cases",
        "mu3d": "blocked: agreement/authorized intake required; instructed target separate",
        "box_of_lies": "blocked: no verified aligned descriptions; game target separate",
        "political_claims": "no compatible aligned cue labels; factuality separate",
        "real_life_trial": "zero verified claim-level evidence; verdict-only ineligible",
        "trial_provenance_screen":screen_trial_provenance([]),
        "qevasion": "clarity/evasion endpoint only; never truth"},"arms":{},"domains":{}}
    models = {}
    for arm in ARM_FEATURES:
        model, receipts = _fit_arm(strata,labels,arm)
        models[arm] = model
        result["arms"][arm] = {"model":model,"fit_receipts":receipts,"model_sha256":_hash(model)}
    for domain in DOMAINS:
        test = strata[domain,"test"]
        y = {r["id"]:labels[r["id"]] for r in test}
        people = {r["id"]:r["speaker"] for r in test}
        matched = {r["id"]:y[r["id"]] for r in test if r["quality_state"]=="valid"}
        require(bool(matched), "no matched test support")
        row = {"planned":len(y),"matched":len(matched),"eligible_speakers":len(set(people.values())),
               "planned_ids_sha256":_hash(sorted(y)),"matched_ids_sha256":_hash(sorted(matched)),
               "exclusion_reasons":dict(Counter(r["quality_state"] for r in test if r["quality_state"]!="valid")),
               "arms":{},"paired_contrasts":{}}
        predictions = {}
        for arm, model in models.items():
            preds = _predictions(model,test)
            raw = _predictions(model,test,calibrated=False)
            predictions[arm] = preds
            require({i for i,p in preds.items() if p is not None} == set(matched), "arm support mismatch")
            row["arms"][arm] = {"all_test_metrics":endpoint_score(y,preds,ENDPOINT),
                "matched_metrics":endpoint_score(matched,{i:preds[i] for i in matched},ENDPOINT),
                "raw_all_test_metrics":endpoint_score(y,raw,ENDPOINT),
                "predictions":preds,"predictions_sha256":_hash(preds),"raw_predictions":raw,"raw_predictions_sha256":_hash(raw),
                "nuisance_counterfactuals":_counterfactuals(model,test,y,preds)}
        for comparison in ("scripted_pretrain_simulated_real_fit", SENSITIVITY_ARM):
            for baseline in ("simulated_real_only","scripted_only"):
                row["paired_contrasts"][f"{comparison}_minus_{baseline}"] = endpoint_paired_intervals(
                    y,predictions[comparison],predictions[baseline],people)
        neutral = {i:.5 if i in matched else None for i in y}
        row["neutral_control"] = endpoint_score(y,neutral,ENDPOINT)
        result["domains"][domain] = row
    return result



def screen_trial_provenance(rows):
    """Inventory declared per-clip evidence, never score claim factuality.

    This is metadata validation, not proof that underlying evidence is correct.
    A future independent statement-level audit and rights check are still needed.
    """
    fields = {"id", "source_sha256", "speaker", "event_id", "start_ms", "end_ms",
              "label_scope", "evidence_refs", "reviewer_ids", "rights_reviewed",
              "speaker_alignment_reviewed", "statement_complete_reviewed"}
    scopes = ("statement_specific", "case_outcome_proxy", "unverified")
    require(isinstance(rows,list), "trial audit rows must be an array")
    identifiers = set()
    result = []
    for r in rows:
        require(isinstance(r,dict) and set(r)==fields, "invalid trial provenance record")
        def opaque(value):
            return isinstance(value,str) and re.fullmatch(r"(?:TRIAL|SYNTHETIC)_[A-Za-z0-9]+(?:[_-][A-Za-z0-9]+)*",value,re.ASCII) is not None
        require(all(opaque(r[k]) for k in ("id","speaker","event_id")) and r["id"].casefold() not in identifiers
                and sha(r["source_sha256"]) and type(r["start_ms"]) is int and type(r["end_ms"]) is int
                and 0 <= r["start_ms"] < r["end_ms"] and r["label_scope"] in scopes, "invalid trial clip ID/scope/timebase")
        identifiers.add(r["id"].casefold())
        for k in ("evidence_refs","reviewer_ids"):
            require(isinstance(r[k],list) and all(opaque(v) for v in r[k]) and len({v.casefold() for v in r[k]})==len(r[k]), "invalid trial evidence/reviewer references")
        checks = ("rights_reviewed","speaker_alignment_reviewed","statement_complete_reviewed")
        require(all(type(r[k]) is bool for k in checks), "invalid trial provenance declarations")
        if r["label_scope"] == "case_outcome_proxy":
            disposition = "excluded_case_outcome_proxy"
        elif r["label_scope"] != "statement_specific":
            disposition = "excluded_unverified_scope"
        elif not all(r[k] for k in checks) or not r["evidence_refs"] or len(r["reviewer_ids"])<2:
            disposition = "blocked_missing_statement_evidence_or_review"
        else:
            disposition = "statement_review_declared_requires_independent_verification"
        result.append({"id":r["id"],"label_scope":r["label_scope"],"disposition":disposition,
                       "claim_level_scored":False})
    return {"audited_declarations":len(result),"dispositions":dict(Counter(r["disposition"] for r in result)),
            "claim_level_scored":0,"records":sorted(result,key=lambda r:r["id"])}


def _load_labels(path):
    labels = {}
    for row in read_jsonl(path):
        require(set(row) == {"id","label"} and fixture_id(row["id"]) and row["id"] not in labels,
                "invalid label sidecar row")
        labels[row["id"]] = row["label"]
    return labels


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic", required=True, action="store_true", help="explicit synthetic-only gate")
    p.add_argument("--catalog-reference", required=True, type=Path)
    p.add_argument("--catalog", type=Path, help="optional exact local #28 catalog verification")
    p.add_argument("--scripted-fixture", type=Path, help="optional exact #32 synthetic annotations verification")
    p.add_argument("--scripted-export", type=Path, help="optional exact #32 synthetic observable export verification")
    p.add_argument("--cases", required=True, type=Path)
    p.add_argument("--labels", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    try:
        reference = load_reference(args.catalog_reference)
        verify_dependency_files(reference,catalog=args.catalog,scripted_fixture=args.scripted_fixture,scripted_export=args.scripted_export)
        result = evaluate(read_jsonl(args.cases),_load_labels(args.labels),{reference["technique_id"]})
        result["inputs_sha256"] = {n:digest(getattr(args,n)) for n in ("catalog_reference","cases","labels")}
        result["implementation_sha256"] = {name:digest(Path(__file__).with_name(name)) for name in
                                            ("transfer04.py","eval03.py","metrics.py","modality_fusion.py","face_features.py")}
        with args.output.open("x",encoding="utf-8") as f:
            f.write(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    except (ValueError,TypeError,OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
