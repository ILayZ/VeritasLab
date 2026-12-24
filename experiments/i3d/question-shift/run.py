"""Reproduce the exposed-test question-shift diagnostic; private data only."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import platform
import sys
from types import ModuleType

from policy import QUESTIONS, RESTRICTED, RESTRICTED_TEXT, RESTRICTED_VOICE, SEED, select, normalized

ROOT = Path(__file__).resolve().parent
PROTOCOL = json.loads((ROOT / "protocol.json").read_text())

def load(path):
    return json.loads(path.read_text())

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def dump(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")

def verify(condition, message):
    if not condition:
        raise ValueError(message)

# Keep protocol.json byte-identical to the originally evaluated plan. The
# following pin binds the actual historical dependency, not just its Git ref.
FROZEN_PARENT_RUN_SHA256 = "76c2dd64ba7c3313e2c5cf6d6ea03400f86996feea57870b2b1d175ce120b957"

def verified_parent_source(folder):
    archive = folder / "run_frozen.py"
    path = archive if archive.exists() else folder / "run.py"
    data = path.read_bytes()
    verify(hashlib.sha256(data).hexdigest() == FROZEN_PARENT_RUN_SHA256,
           "Frozen #53 runner digest mismatch")
    return path, data

def prior():
    path, data = verified_parent_source(ROOT.parent / "pilot-v1")
    module = ModuleType("prior_i3d")
    module.__file__ = str(path)
    # Execute precisely the verified bytes, avoiding stale bytecode or a
    # second read of a mutable path.
    exec(compile(data, str(path), "exec"), module.__dict__)
    return module

def sources(folder):
    rows = {}
    for split, expected in PROTOCOL["input_sha256"].items():
        path = folder / (split + ".json")
        verify(sha(path) == expected, "Frozen input digest mismatch: " + split)
        rows[split] = load(path)
    prior().check_splits(rows)
    return rows

def model_inputs(name, eligible, people, cols):
    import numpy as np
    if name == "centered_fusion":
        return np.array([normalized(r, people, cols) for r in eligible])
    return np.array([[r["features"][c] for c in cols] for r in eligible])

def signed_fit_stability(fit, cols):
    import numpy as np
    groups = defaultdict(dict)
    for r in fit:
        key = r["question"], r["speaker"]
        verify(r["label"] not in groups[key], "Duplicate paired condition")
        groups[key][r["label"]] = r["features"]
    report = {}
    for q in sorted({r["question"] for r in fit}):
        matched = [item for (question, _), item in groups.items() if question == q and len(item)==2]
        x = np.asarray([[item[1][c]-item[0][c] for c in cols] for item in matched])
        pooled = np.asarray([[r["features"][c] for c in cols] for r in fit])
        std = pooled.std(axis=0)
        med = np.median(x, axis=0)
        report[str(q)] = {"paired_speakers":len(matched),
                          "standardized_median_difference":{c:float(m/s) if s else None for c,m,s in zip(cols,med,std)}}
    return report

def calibration_logit(raw_probability):
    """Clip probabilities before converting to log-odds (historical operation)."""
    import numpy as np
    p = np.clip(raw_probability,1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)

def infer(folder, dest):
    import numpy as np
    import sklearn
    import catboost
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler

    rows = sources(folder)
    prev = prior()
    full = prev.TEXT + prev.VOICE
    verify(set(RESTRICTED) <= set(full), "Restricted field not in verified full feature set")
    arms = {"full_fusion":full, "restricted_text":RESTRICTED_TEXT,
            "restricted_voice":RESTRICTED_VOICE, "restricted_fusion":RESTRICTED,
            "centered_fusion":RESTRICTED}
    models = {"logistic":LogisticRegression, "catboost":catboost.CatBoostClassifier,
              "forest":RandomForestClassifier}
    result = {"protocol_sha256":sha(ROOT/"protocol.json"),"versions":{"python":platform.python_version(),
              "numpy":np.__version__,"sklearn":sklearn.__version__,"catboost":catboost.__version__},
              "feature_counts":{name:len(cols) for name,cols in arms.items()},
              "folds":{}}
    for held in QUESTIONS:
        planned, eligible, refs = {}, {}, {}
        for split in rows:
            planned[split],eligible[split],refs[split] = select(rows[split],held,split=="test")
        counts = {split:{"planned":len(planned[split]),"prior_eligible":sum(r["features"] is not None for r in planned[split]),
                         "shared_eligible":len(eligible[split]),"shared_speakers":len({r["speaker"] for r in eligible[split]})}
                  for split in rows}
        verify(counts["test"]["shared_speakers"] >= 50, "Insufficient shared participant support")
        yfit = [r["label"] for r in eligible["fit"]]
        ycal = [r["label"] for r in eligible["cal"]]
        preds = {"neutral":{"p":{r["id"]:0.5 if r in eligible["test"] else None for r in planned["test"]}}}
        for name,cols in arms.items():
            xf,xc,xt = (model_inputs(name,eligible[s],refs[s],cols) for s in ("fit","cal","test"))
            scaler = StandardScaler().fit(xf)
            xf,xc,xt = map(scaler.transform,(xf,xc,xt))
            for classifier, build in models.items():
                model = build(**PROTOCOL["models"][classifier]).fit(xf, yfit)
                cal = LogisticRegression(**PROTOCOL["models"]["logistic"]).fit(calibration_logit(model.predict_proba(xc)[:,1]),ycal)
                logits = calibration_logit(model.predict_proba(xt)[:,1])
                slope = float(cal.coef_[0,0])
                p = cal.predict_proba(logits)[:,1] if slope >= 0 else np.full(len(xt),np.mean(ycal))
                raw = model.predict_proba(xt)[:,1]
                arm = classifier + "/" + name
                preds[arm] = {"p":{r["id"]:None for r in planned["test"]},
                              "raw_p":{r["id"]:None for r in planned["test"]},
                              "calibration_slope":slope,
                              "negative_slope_constant":bool(slope<0)}
                for r,pp,rp in zip(eligible["test"],p,raw):
                    preds[arm]["p"][r["id"]]=float(pp)
                    preds[arm]["raw_p"][r["id"]]=float(rp)
        result["folds"][str(held)]={"counts":counts,"predictions":preds,
                                    "fit_stability":signed_fit_stability(eligible["fit"],full)}
        print("Inferred held question",held,counts,flush=True)
    dump(dest,result)
    print("Frozen forecast SHA-256",sha(dest),flush=True)

def bootstrap_metrics(labels, probabilities, speakers, cluster_draws, all_people):
    import numpy as np
    # Positive x negative pairs use shared speaker weights. Equal probabilities count one half.
    valid = [i for i in labels if probabilities[i] is not None]
    ys = np.array([labels[i] for i in valid])
    p = np.array([probabilities[i] for i in valid])
    weights = cluster_draws[:, [all_people[speakers[i]] for i in valid]]
    pos, neg = ys==1, ys==0
    wp, wn = weights[:,pos],weights[:,neg]
    wins = (p[pos,None]>p[None,neg]).astype(float) + 0.5*(p[pos,None]==p[None,neg])
    denom = wp.sum(1)*wn.sum(1)
    a = np.divide(((wp @ wins)*wn).sum(1),denom,out=np.full(len(denom),np.nan),where=denom>0)
    den = weights.sum(1)
    b = np.divide(weights@((p-ys)**2),den,out=np.full(len(den),np.nan),where=den>0)
    return a,b

def score(folder,key_path,preds_path,dest):
    import numpy as np
    from veritaslab.metrics import score_positive
    rows = sources(folder)
    verify(sha(key_path)==PROTOCOL["evidence_key_sha256"],"Evidence digest mismatch")
    evidence = {r["id"]:r for r in load(key_path)}
    verify(set(evidence)=={r["id"] for r in rows["test"]},"Evidence IDs differ")
    for r in rows["test"]:
        verify(all(r[k]==evidence[r["id"]][k] for k in ("speaker","side","question")),"Evidence metadata mismatch")
    predictions = load(preds_path)
    verify(predictions["protocol_sha256"]==sha(ROOT/"protocol.json"),"Protocol changed")
    verify(set(predictions["folds"])==set(map(str,QUESTIONS)), "Missing fold")
    people = {s:i for i,s in enumerate(sorted({r["speaker"] for r in evidence.values()}))}
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(len(people),np.ones(len(people))/len(people),size=1000)
    boot = defaultdict(list)
    report = {"scope":PROTOCOL["scope"],"protocol_sha256":predictions["protocol_sha256"],
              "private_prediction_sha256":sha(preds_path),"versions":predictions["versions"],
              "feature_counts":predictions["feature_counts"],"folds":{},"macro":{},
              "strict_raw_media_eligible":0}
    for q in QUESTIONS:
        f=predictions["folds"][str(q)]
        selected={i:r for i,r in evidence.items() if r["question"]==q}
        labels={i:r["label"] for i,r in selected.items()}
        speakers={i:r["speaker"] for i,r in selected.items()}
        masks=[]
        summary={"counts":f["counts"],"metrics":{},"fit_stability":f["fit_stability"]}
        for name, prediction in f["predictions"].items():
            p=prediction["p"]
            verify(set(p)==set(labels),"Prediction IDs mismatch")
            masks.append({i for i in p if p[i] is not None})
            m=score_positive(labels,p)
            if name!="neutral":
                m["raw_roc_auc"]=score_positive(labels,prediction["raw_p"])["roc_auc"]
                m["calibration_slope"]=prediction["calibration_slope"]
                m["negative_slope_constant"]=prediction["negative_slope_constant"]
            summary["metrics"][name]=m
            boot[name].append(bootstrap_metrics(labels,p,speakers,draws,people))
        verify(all(mask==masks[0] for mask in masks),"Unequal arm support")
        report["folds"][str(q)]=summary
    def interval(x):
        return [float(v) for v in np.nanpercentile(x,[2.5,97.5])]
    def sample_macro(name,metric):
        return np.mean(np.stack([v[metric] for v in boot[name]]),axis=0)
    metrics=("roc_auc","brier","precision","recall","false_positive_rate","coverage","valid_coverage","raw_roc_auc")
    for name in boot:
        arms=[f["metrics"][name] for f in report["folds"].values()]
        m={}
        for metric in metrics:
            values=[a.get(metric) for a in arms]
            m[metric]=float(np.mean(values)) if all(v is not None for v in values) else None
        m["auc_ci95"]=interval(sample_macro(name,0))
        m["brier_ci95"]=interval(sample_macro(name,1))
        if "/" in name:
            baseline=name.split("/")[0]+"/full_fusion"
            m["paired_auc_delta_vs_full"]=m["roc_auc"]-float(np.mean(
                [f["metrics"][baseline]["roc_auc"] for f in report["folds"].values()]))
            m["paired_auc_delta_ci95"]=interval(sample_macro(name,0)-sample_macro(baseline,0))
        report["macro"][name]=m
    dump(dest,report)
    for name,m in report["macro"].items():
        print(name, "AUC",round(m["roc_auc"],4),"Brier",round(m["brier"],4),"CI",m["auc_ci95"])
    # Do not publish private predictions or case/speaker IDs; this file is aggregates only.

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for cmd, args in (("infer",("folder","dest")),("score",("folder","key_path","preds_path","dest"))):
        p=sub.add_parser(cmd)
        for arg in args:
            p.add_argument(arg,type=Path)
    ns=parser.parse_args()
    globals()[ns.command](**{k:v for k,v in vars(ns).items() if k!="command"})

if __name__=="__main__":
    main()
