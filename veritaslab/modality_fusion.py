"""Fixed seven-arm offline modality plumbing and calibration diagnostic.

The only executable mode is an explicitly synthetic demonstration. Real
validation/test remains locked pending independent labels and media alignment.
No claim truth, intent, emotion or honesty is inferred from real facial/voice data.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from veritaslab.face_features import (
    KEY, canonical, digest, feature_names, finite_number, read_jsonl, text, valid_key,
)
from veritaslab.metrics import score

MODALITIES = ("text", "voice", "face")
ARMS = tuple(itertools.chain.from_iterable(itertools.combinations(MODALITIES, n)
                                        for n in range(1, len(MODALITIES)+1)))
ROLES = ("fit", "calibration", "evaluation")
FIXTURE_PREFIX = "SYNTHETIC_"
CASE_FIELDS = {*KEY, "group_id", "speaker", "split", "fixture", "true"}
ITERATIONS = 300
LR = 0.1
RIDGE = 0.01
Z_CLIP = 20.0
MIN_SCALE = 1e-12
# Feature name allowlist per declared schema, not arbitrary fields from the key.
FEATURES = {
    "text": ("p_true",),
    "voice": ("f0_median_hz", "f0_p90_p10_hz", "internal_pause_total_ms", "speaking_rate_wpm"),
    "face": feature_names("blendshape_v1"),
}


def arm_name(arm: tuple[str, ...]) -> str:
    return "+".join(arm)


def stable_sigmoid(x: float) -> float:
    return 1/(1+math.exp(-x)) if x >= 0 else math.exp(x)/(1+math.exp(x))


def logistic_fit(xs: list[list[float]], labels: list[int]) -> list[float]:
    if len(xs) != len(labels) or not xs or len(set(labels)) != 2:
        raise ValueError("Fit/calibration needs both synthetic classes")
    ncols = len(xs[0])
    if not ncols or any(len(row) != ncols for row in xs):
        raise ValueError("Invalid feature vector")
    weights = [0.0] * (ncols+1)
    for _ in range(ITERATIONS):
        grad = [0.0] * len(weights)
        for x, y in zip(xs, labels):
            p = stable_sigmoid(weights[0] + math.fsum(w*v for w,v in zip(weights[1:], x)))
            error = p-y
            grad[0] += error
            for j, v in enumerate(x, 1):
                grad[j] += error*v
        for j, g in enumerate(grad):
            weights[j] -= LR * (g/len(xs) + (RIDGE*weights[j] if j else 0))
    return weights


def scaler(xs: list[list[float]]) -> tuple[list[float], list[float]]:
    cols = list(zip(*xs, strict=True))
    loc = [statistics.fmean(col) for col in cols]
    scale = [max(statistics.pstdev(col), MIN_SCALE) for col in cols]
    return loc, scale


def transform(x: list[float], loc: list[float], scale: list[float]) -> list[float]:
    return [max(-Z_CLIP,min(Z_CLIP,(v-a)/b)) for v,a,b in zip(x,loc,scale,strict=True)]


def linear(weights: list[float], x: list[float]) -> float:
    return weights[0] + math.fsum(w*v for w,v in zip(weights[1:], x, strict=True))


def fixed_cases(rows: list[dict]) -> dict[str, dict]:
    """Synthetic benchmark only; fail closed on real case IDs or datasets."""
    cases = {}
    groups = {}
    speakers = {}
    sources = {}
    for r in rows:
        if (set(r) != CASE_FIELDS or not valid_key(r) or
                not r["id"].startswith(FIXTURE_PREFIX) or r["fixture"] != "synthetic" or
                not text(r["group_id"]) or not r["group_id"].startswith(FIXTURE_PREFIX) or
                not text(r["speaker"]) or not r["speaker"].startswith(FIXTURE_PREFIX) or
                not isinstance(r["split"], str) or r["split"] not in ROLES or
                type(r["true"]) is not int or r["true"] not in (0, 1)):
            raise ValueError("Only declared synthetic fixtures may enter this evaluator")
        if r["id"] in cases:
            raise ValueError("Duplicate case")
        for value, mapping in ((r["group_id"], groups), (r["speaker"], speakers),
                               (r["media_sha256"], sources)):
            if mapping.setdefault(value, r["split"]) != r["split"]:
                raise ValueError("Cross-split group, speaker or source leakage")
        cases[r["id"]] = r
    if set(r["split"] for r in rows) != set(ROLES):
        raise ValueError("All three synthetic partitions required")
    return cases


def index_modality(rows: list[dict], cases: dict[str, dict], modality: str) -> dict[str, dict | None]:
    fields = (*KEY, "status", "features")
    indexed = {}
    for r in rows:
        if not isinstance(r, dict) or any(k not in r for k in fields) or not valid_key(r):
            raise ValueError("Malformed modality row")
        key = r["id"]
        if key not in cases or key in indexed:
            raise ValueError("Unknown or duplicate modality id")
        if any(r[k] != cases[key][k] for k in KEY):
            raise ValueError("Cross-modal alignment mismatch")
        if not text(r["status"]):
            raise ValueError("Missing or invalid modality status")
        if r["status"] != "valid":
            # Never model availability/quality/flags, never impute.
            indexed[key] = None
            continue
        vector = r["features"]
        if (not isinstance(vector, dict) or set(vector) != set(FEATURES[modality])
                or any(not finite_number(v) for v in vector.values())):
            raise ValueError(f"{modality}: invalid fixed numeric feature schema")
        if modality == "face" and r.get("schema") != "blendshape_v1":
            raise ValueError("Face detector schema mismatch")
        if modality == "text" and not 0 <= vector["p_true"] <= 1:
            raise ValueError("Text probability is outside [0,1]")
        if modality == "voice" and (any(v < 0 for v in vector.values()) or
                vector["internal_pause_total_ms"] > r["end_ms"]-r["start_ms"]):
            raise ValueError("Voice feature outside supported range")
        indexed[key] = {k:float(v) for k,v in vector.items()}
    return {i:indexed.get(i) for i in cases}


def reliability(key: dict[str,int], probs: dict[str,dict]) -> dict:
    bins = []
    for i in range(5):
        group = [k for k in key if k in probs and min(4,int(probs[k]["p_true"]*5)) == i]
        bins.append({"lo": i/5, "hi": (i+1)/5, "count": len(group),
                     "mean_probability": statistics.fmean(probs[k]["p_true"] for k in group) if group else None,
                     "observed_fraction": statistics.fmean(key[k] for k in group) if group else None})
    n = sum(b["count"] for b in bins)
    ece = math.fsum(b["count"] * abs(b["mean_probability"]-b["observed_fraction"])
                    for b in bins if b["count"])/n if n else None
    return {"n": n, "ece_5_bins": ece, "bins": bins}


def evaluate(case_rows: list[dict], modality_rows: dict[str,list[dict]]) -> dict:
    cases = fixed_cases(case_rows)
    if set(modality_rows) != set(MODALITIES):
        raise ValueError("Exactly three declared modality inputs required")
    x = {m:index_modality(modality_rows[m],cases,m) for m in MODALITIES}
    valid = lambda key, arm: all(x[m][key] is not None for m in arm)
    def vector(key, arm):
        return [x[m][key][f] for m in arm for f in FEATURES[m]]
    ids = {role:sorted(key for key,r in cases.items() if r["split"]==role) for role in ROLES}
    complete = {role:[key for key in ids[role] if valid(key, MODALITIES)] for role in ROLES}
    # All arms get the same complete-case fit and calibration IDs, never scores
    # or quality information from evaluation. All seven share matched support.
    for role in ("fit", "calibration"):
        selected = complete[role]
        if len({cases[key]["group_id"] for key in selected}) < 2 or len(
                {cases[key]["true"] for key in selected}) < 2:
            raise ValueError(f"Insufficient matched synthetic {role} support")
    if not complete["evaluation"]:
        raise ValueError("No complete synthetic evaluation cases")
    key_eval = {key:cases[key]["true"] for key in ids["evaluation"]}
    key_matched = {key:cases[key]["true"] for key in complete["evaluation"]}
    result = {
        "dataset_kind":"synthetic_only",
        "real_evaluation_status":"BLOCKED_NO_INDEPENDENT_ALIGNED_MULTIMODAL_CASES",
        "scope":"Pipeline plumbing only; not a claim about real modality value or deception.",
        "feature_schema":{m:list(FEATURES[m]) for m in MODALITIES},
        "fixed_hyperparameters":{"iterations":ITERATIONS,"learning_rate":LR,"ridge":RIDGE,
                                 "scaling":"population_sd_fit_only","z_clip":Z_CLIP,"min_scale":MIN_SCALE,
                                 "calibration":"logistic_on_disjoint_calibration_logits"},
        "partitions":{role:{"total":len(ids[role]),"matched":len(complete[role]),
                            "matched_ids":complete[role]} for role in ROLES},
        "arms":{},
    }
    for arm in ARMS:
        if len(set(arm)) != len(arm):
            raise ValueError("Repeated modality")
        fit = [vector(key,arm) for key in complete["fit"]]
        loc, scale = scaler(fit)
        scaled_fit = [transform(row,loc,scale) for row in fit]
        weights = logistic_fit(scaled_fit,[cases[key]["true"] for key in complete["fit"]])
        raw = lambda key: linear(weights,transform(vector(key,arm),loc,scale))
        cal = logistic_fit([[raw(key)] for key in complete["calibration"]],
                           [cases[key]["true"] for key in complete["calibration"]])
        raw_p = {}; calibrated = {}
        for key in ids["evaluation"]:
            if valid(key,arm):
                z = raw(key)
                raw_p[key] = {"p_true":stable_sigmoid(z)}
                calibrated[key] = {"p_true":stable_sigmoid(linear(cal,[z]))}
        common = {key:calibrated[key] for key in key_matched}
        common_raw = {key:raw_p[key] for key in key_matched}
        unavailable = [key for key in ids["evaluation"] if key not in calibrated]
        result["arms"][arm_name(arm)] = {
            "raw_matched_metrics":score(key_matched,common_raw,allow_incomplete=True),
            "calibrated_matched_metrics":score(key_matched,common,allow_incomplete=True),
            "matched_reliability":reliability(key_matched,common),
            "all_evaluation_metrics":score(key_eval,calibrated,allow_incomplete=True),
            "unavailable_ids":unavailable,
            "missing_policy":"abstain via missing row, no imputation or fallback",
            "fit_state":{"mean":loc,"population_sd":scale,"weights":weights,
                         "calibration_weights":cal},
            "predictions":{key:calibrated.get(key,{"status":"blocked_missing_channel","p_true":None})
                           for key in ids["evaluation"]},
        }

    # Incremental comparisons always use exactly the all-channel intersection.
    differences = []
    for arm in ARMS:
        if len(arm) < 2:
            continue
        expanded = result["arms"][arm_name(arm)]["calibrated_matched_metrics"]
        for m in arm:
            subset = tuple(v for v in arm if v != m)
            base = result["arms"][arm_name(subset)]["calibrated_matched_metrics"]
            differences.append({"from":arm_name(subset),"to":arm_name(arm),"added":m,
                                "n":len(key_matched),
                                "delta_brier":expanded["brier"]-base["brier"],
                                "delta_roc_auc":(expanded["roc_auc"]-base["roc_auc"]
                                                 if expanded["roc_auc"] is not None
                                                 and base["roc_auc"] is not None else None)})
    result["paired_incremental_deltas"] = differences
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--synthetic", action="store_true", required=True,
                   help="Required explicit declaration. Real case evaluation is locked.")
    p.add_argument("--cases", type=Path, required=True)
    for m in MODALITIES:
        p.add_argument("--"+m, type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    paths = {m:getattr(args,m) for m in MODALITIES}
    result = evaluate(read_jsonl(args.cases),{m:read_jsonl(path) for m,path in paths.items()})
    result["input_sha256"] = {"cases":digest(args.cases),**{m:digest(path) for m,path in paths.items()}}
    args.output.mkdir(parents=True,exist_ok=False)
    (args.output/"report.json").write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
