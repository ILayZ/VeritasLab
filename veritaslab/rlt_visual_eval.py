"""A-11 synthetic preflight for frozen folds, alternate groups and noise.

No real data loader or real execution entry point. Caller must freeze the
reviewed input/decoder manifest and permissions separately before D-11.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import json
from statistics import fmean

from . import rlt_visual as v

SEEDS = tuple(range(10))
FOLDS = 8
NOISE_COUNT = 200
BOOTSTRAP = 10000


def canonical_digest(value):
    """Stable digest of a private receipt; do not publish its raw indices."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",",":"),
                                     allow_nan=False).encode()).hexdigest()


def alternate_components(p):
    groups = dict(p.groups)
    groups["component"] = tuple(hashlib.sha256(("alt:"+g).encode()).hexdigest()
                                 for g in groups["component"])
    return replace(p, groups=groups)


ROLE_CATEGORIES = ("witness", "defendant", "unknown")


def canonicalize_roles(p, role_map, *, expected_role_map_sha):
    """Apply a separately approved, label-blind exact-string mapping.

    Every eligible raw category must be explicitly classified, including
    genuinely unknown roles. No implicit substring rules or silent fallback.
    """
    if (not isinstance(role_map, dict) or not role_map
            or any(not isinstance(k, str) or not k.strip() or v not in ROLE_CATEGORIES
                   for k,v in role_map.items())
            or canonical_digest(role_map) != expected_role_map_sha):
        raise ValueError("role map receipt mismatch or invalid categories")
    if any(r.role not in role_map for r in p.rows):
        raise ValueError("unmapped raw role")
    return replace(p, rows=tuple(replace(r,role=role_map[r.role]) for r in p.rows))


def attrition_after_reveal(p, all_labels):
    """Separate aggregate-only audit, never used to choose eligibility."""
    universe = set(range(len(p.digests)))
    eligible = {r.index for r in p.rows}
    if (set(all_labels) != universe or any(type(i) is not int or type(y) is not int or y not in (0,1)
                                           for i,y in all_labels.items())
            or len(eligible) != len(p.rows) or (eligible & set(p.exclusions))
            or (eligible | set(p.exclusions)) != universe):
        raise ValueError("full label/eligibility accounting required")
    result = {"eligible": {str(y):sum(all_labels[i]==y for i in eligible) for y in (0,1)},
              "excluded_by_reason": {}}
    for i,reason in p.exclusions.items():
        counts = result["excluded_by_reason"].setdefault(reason,{"0":0,"1":0})
        counts[str(all_labels[i])] += 1
    return result


def freeze_folds(p, labels, *, seeds=SEEDS, folds=FOLDS, require_support=True,
                 role_map=None, expected_role_map_sha=None):
    """Create the exact private plan before any model fits.

    The receipt binds eligible feature rows, labels, digest order, groups and
    all train/test indices. It complements (does not replace) the label-blind
    raw manifest and review receipts.
    """
    support = sorted((r.index for r in p.rows),key=lambda i:p.digests[i])
    if set(labels)!=set(support) or any(type(labels[i]) is not int or labels[i] not in (0,1)
                                       for i in support):
        raise ValueError("label key must exactly cover eligible support")
    if len(set(p.digests[i] for i in support))!=len(support):
        raise ValueError("exact duplicate on eligible support")
    if require_support and not v.d11_support([labels[i] for i in support],
                                            [p.groups["component"][i] for i in support]):
        raise ValueError("D-11 support gate not passed")
    if require_support or role_map is not None or expected_role_map_sha is not None:
        # Validate without replacing raw roles: the receipt binds both raw strings
        # and the approved mapping digest. Canonicalization for fitting is later.
        canonicalize_roles(p,role_map,expected_role_map_sha=expected_role_map_sha)
    rows = {r.index:r for r in p.rows}
    inputs = [{"i":i,"digest":p.digests[i],"label":labels[i],
               "groups":{k:x[i] for k,x in p.groups.items()},
               "features":{"face":rows[i].face,"background":rows[i].background,
                           "box":rows[i].box,"length":rows[i].length,"role":rows[i].role}}
              for i in support]
    # The receipt is sensitive (groups, row indices, labels and features);
    # only its SHA may be public. Include every original group/digest/exclusion.
    bound = {"rows":inputs,"groups":p.groups,"digests":p.digests,
             "exclusions":p.exclusions,"transitions":p.transitions,
             "background_unavailable":p.background_unavailable}
    alt = alternate_components(p)
    plan = {"input_sha256":canonical_digest(bound),"seeds":list(seeds),"folds":folds,
            "support":support,"partitions":{}}
    if role_map is not None:
        plan["role_map_sha256"] = expected_role_map_sha
    for protocol in ("random","speaker","component","alternate"):
        prepared = alt if protocol=="alternate" else p
        split = "component" if protocol=="alternate" else protocol
        plan["partitions"][protocol] = [
            [[list(tr),list(te)] for tr,te in v.make_folds(prepared,labels,split,folds,seed)]
            for seed in seeds]
    return plan


def _metrics(correct, labels, support, groups, bootstrap):
    return {"accuracy":fmean(correct),
            "balanced_accuracy":fmean(fmean(vv for vv,i in zip(correct,support) if labels[i]==y)
                                      for y in (0,1)),
            "accuracy_component_ci":v.interval(correct,groups,resamples=bootstrap)}


def _fit_arm(p, labels, plan, protocol, arm, coins):
    support = plan["support"]
    by_index = {r.index:r for r in p.rows}
    split = "component" if protocol=="alternate" else protocol
    prepared = alternate_components(p) if protocol=="alternate" else p
    values = defaultdict(list)
    for k, partition in enumerate(plan["partitions"][protocol]):
        predictions = {}
        for train,test in partition:
            v.audit_partition(prepared,train,test,split)
            if set(predictions)&set(test):
                raise ValueError("duplicate OOF prediction")
            if arm in ("face","box","background","length"):
                predictions.update(zip(test,v.fit_numeric(prepared,train,test,split,arm,labels)))
            else:
                majority=int(fmean(labels[i] for i in train)>.5)
                if arm=="random":
                    predictions.update({i:coins[k][i] for i in test})
                elif arm=="majority":
                    predictions.update(dict.fromkeys(test,majority))
                else:
                    def key(i):
                        return (by_index[i].role if arm=="role" else
                                p.groups["speaker" if arm=="speaker_lookup" else "case"][i])
                    lookup=defaultdict(list)
                    for i in train:
                        k_i = key(i)
                        if arm!="role" or k_i in ("witness","defendant"):
                            lookup[k_i].append(labels[i])
                    predictions.update({i:int(fmean(lookup[key(i)])>.5) if key(i) in lookup else majority
                                        for i in test})
        if set(predictions)!=set(support):
            raise ValueError("OOF support mismatch")
        for i in support:
            values[i].append(int(predictions[i]==labels[i]))
    return [fmean(values[i]) for i in support]


def _diagnostic(p, labels, plan, *, expected_plan_sha, bootstrap=BOOTSTRAP, noise_count=NOISE_COUNT,
                require_support=True, role_map=None, expected_role_map_sha=None):
    """Internal synthetic harness. No training until support/receipt verification."""
    import numpy as np
    if require_support and (tuple(plan["seeds"])!=SEEDS or plan["folds"]!=FOLDS
                            or bootstrap!=BOOTSTRAP or noise_count!=NOISE_COUNT):
        raise ValueError("fixed D-11 analysis parameters required")
    # Rebuild from bound inputs and verify exact folds, not just a caller's
    # supplied hash. No tuning to either layout or observed scores.
    fresh = freeze_folds(p,labels,seeds=tuple(plan["seeds"]),folds=plan["folds"],
                         require_support=require_support,role_map=role_map,
                         expected_role_map_sha=expected_role_map_sha)
    if canonical_digest(plan)!=expected_plan_sha or canonical_digest(fresh)!=expected_plan_sha:
        raise ValueError("frozen fold receipt mismatch")
    if role_map is not None:
        p = canonicalize_roles(p,role_map,expected_role_map_sha=expected_role_map_sha)
    support = plan["support"]
    groups = [p.groups["component"][i] for i in support]
    sizes = Counter(groups)
    # Match D-10: for size ties, first encountered in digest-sorted support.
    largest = max(sizes,key=sizes.get)
    coins_rng = np.random.default_rng(20261229)
    coins = [dict(zip(support,coins_rng.integers(0,2,size=len(support)).tolist()))
             for _ in plan["seeds"]]
    available = tuple(a for a in v.ARMS if a!="background" or not p.background_unavailable)
    summary = {"fold_receipt_sha256":expected_plan_sha,"eligible":len(support),
               "components":len(sizes),"largest_component_fraction":max(sizes.values())/len(support),
               "background_unavailable":dict(Counter(p.background_unavailable.values())),
               "exclusions":dict(Counter(p.exclusions.values())),
               # Unmapped raw roles are possible only in the non-strict, no-map
               # diagnostic; they are treated as unknown by the majority fallback.
               "roles": {**{k:sum(r.role==k for r in p.rows) for k in ROLE_CATEGORIES[:2]},
                         "unknown":sum(r.role not in ROLE_CATEGORIES[:2] for r in p.rows)},
               "protocols":{}}
    correctness = {}
    for protocol in plan["partitions"]:
        arms = available if protocol!="alternate" else ("face",)
        correct = {a:_fit_arm(p,labels,plan,protocol,a,coins) for a in arms}
        correctness[protocol] = correct
        split = "component" if protocol=="alternate" else protocol
        prepared = alternate_components(p) if protocol=="alternate" else p
        overlaps = dict.fromkeys(p.groups,0)
        sizes_by_fold = []
        for seed,partition in zip(plan["seeds"],plan["partitions"][protocol]):
            for train,test in partition:
                for k,vv in v.audit_partition(prepared,train,test,split).items():
                    overlaps[k]=max(overlaps[k],vv)
                sizes_by_fold.append({"seed":seed,"train":len(train),"test":len(test),
                                      "train_positive":sum(labels[i] for i in train),
                                      "test_positive":sum(labels[i] for i in test)})
        summary["protocols"][protocol] = {"arms":{a:_metrics(vals,labels,support,groups,bootstrap)
                                                        for a,vals in correct.items()},
                                           "max_group_overlap":overlaps,"fold_sizes":sizes_by_fold}
    main, strict = correctness["random"]["face"], correctness["component"]["face"]
    vs_majority = [a-b for a,b in zip(main,correctness["random"]["majority"])]
    delta = [a-b for a,b in zip(main,strict)]
    alt_delta = [a-b for a,b in zip(main,correctness["alternate"]["face"])]
    ci = v.interval(delta,groups,resamples=bootstrap)
    majority_ci = v.interval(vs_majority,groups,resamples=bootstrap)
    summary.update({"primary_drop":fmean(delta),"primary_drop_component_ci":ci,
                    "random_minus_train_majority_ci":majority_ci,
                    "status":v.contrast_status(summary["protocols"]["random"]["arms"]["face"]["accuracy_component_ci"],
                                               majority_ci,fmean(delta),ci),
                    "alternate_drop":fmean(alt_delta),
                    "alternate_drop_component_ci":v.interval(alt_delta,groups,resamples=bootstrap),
                    "drop_without_largest_component":fmean(a for a,g in zip(delta,groups) if g!=largest)})
    noise_drops = []
    for i in range(noise_count):
        # One matrix, stable digest order, used by all seeds and both layouts.
        matrix = np.random.default_rng(20261230+i).standard_normal((len(support),32))
        features = dict(zip(support,map(tuple,matrix.tolist())))
        noise = replace(p,rows=tuple(replace(r,face=features[r.index]) for r in p.rows))
        a = _fit_arm(noise,labels,plan,"random","face",coins)
        b = _fit_arm(noise,labels,plan,"component","face",coins)
        noise_drops.append(fmean(x-y for x,y in zip(a,b)))
    if noise_drops:
        summary["noise"]={"count":len(noise_drops),"mean_drop":fmean(noise_drops),
                          "percentiles":np.percentile(noise_drops,[2.5,97.5],method="linear").tolist(),
                          "fraction_at_least_observed":sum(x>=fmean(delta) for x in noise_drops)/len(noise_drops)}
    return summary


def synthetic_preflight():
    """Invented D-10 pixels only; below support gate by design."""
    clips,labels = v.synthetic_clips()
    p = v.prepare(clips)
    # Explicit fixture vocabulary: a new role must be reviewed, not silently
    # classified. Preserve the historical toy receipt over canonical rows.
    role_map = {"toy_witness":"witness", "toy_other":"defendant"}
    p = canonicalize_roles(p,role_map,expected_role_map_sha=canonical_digest(role_map))
    labels = {r.index:labels[r.index] for r in p.rows}
    plan = freeze_folds(p,labels,require_support=False)
    report = _diagnostic(p,labels,plan,expected_plan_sha=canonical_digest(plan),require_support=False)
    report["synthetic_only"] = True
    report["d11_support_gate_passed"] = v.d11_support(
        [labels[i] for i in plan["support"]],[p.groups["component"][i] for i in plan["support"]])
    return report


if __name__=="__main__":
    print(json.dumps(synthetic_preflight(),indent=2,sort_keys=True,allow_nan=False))
