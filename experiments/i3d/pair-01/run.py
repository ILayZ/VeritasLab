"""Private paired logistic inference and separate scoring for the exposed I3D pilot."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import platform

from policy import SEED, QUESTIONS, COLS, ARMS, coin, credit, pair_score
from prepare import PROTO, ROOT, check, sha, load, dump

def sources(folder):
    expected=load(folder/"audit.json")
    check(expected["protocol_sha256"]==sha(ROOT/"protocol.json"),"Protocol digest mismatch")
    check(expected["manifest_sha256"]==sha(folder/"manifest.json"),"Pair manifest digest mismatch")
    manifest={r["id"]:r for r in load(folder/"manifest.json")}
    check(len(manifest)==784,"Pair manifest count")
    rows={}; all_ids=set(); speakers=set()
    for s,target_count in (("fit",100),("cal",30),("test",66)):
        p=folder/(s+".json")
        check(sha(p)==expected["pair_sha256"][s],"Frozen pair digest mismatch")
        rows[s]=load(p); seen=set()
        for r in rows[s]:
            check(set(r)=={"id","speaker","question","features","shared_held_questions"}|({"label"} if s!="test" else set()),"Pair row schema")
            check(r["id"] not in all_ids,"Pair ID overlap")
            all_ids.add(r["id"]); seen.add(r["speaker"])
            m=manifest[r["id"]]
            check(m["split"]==s and all(m[k]==r[k] for k in ("speaker","question","shared_held_questions")),"Pair metadata mismatch")
            check(m["eligible"]==(r["features"] is not None),"Pair support mismatch")
            if r["features"] is not None:
                check(set(r["features"])==set(COLS),"Feature allowlist mismatch")
            if s!="test": check(r["label"] in (0,1),"Bad fit/cal label")
        check(len(rows[s])==4*target_count and len(seen)==target_count and not seen&speakers,"Frozen split mismatch")
        speakers|=seen
    check(all_ids==set(manifest),"Pair coverage mismatch")
    return rows,manifest,expected

def select(rows, held, test=False):
    planned=[r for r in rows if (r["question"]==held)==test]
    actual=[r for r in planned if r["features"] is not None and held in r["shared_held_questions"]]
    return planned,actual

Q54_NAMES = {"neutral"} | {model+"/"+arm for model in ("logistic","catboost","forest")
    for arm in ("full_fusion","restricted_text","restricted_voice","restricted_fusion","centered_fusion")}
PREDICTION_NAMES = set(ARMS) | {"random_coin","neutral"} | {"q54/"+name for name in Q54_NAMES}

def verify_forecast_fold(fold, rows, held):
    check(set(fold)=={"counts","predictions","diagnostics"},"Unexpected forecast fold fields")
    check(set(fold["predictions"])==PREDICTION_NAMES,"Missing/extra prediction arms")
    check(set(fold["diagnostics"])==set(ARMS),"Missing/extra model diagnostics")
    for s in rows:
        planned,actual=select(rows[s],held,s=="test")
        expected={"planned":len(planned),"complete":sum(r["features"] is not None for r in planned),
                  "shared_complete":len(actual),"speakers":len({r["speaker"] for r in actual})}
        check(fold["counts"][s]==expected,"Frozen pair counts inconsistent")
        if s=="test":
            ids={r["id"] for r in planned}; valid={r["id"] for r in actual}
            for p in fold["predictions"].values():
                check(set(p)==ids,"Prediction pair IDs mismatch")
                check({i for i,x in p.items() if x is not None}==valid,"Frozen supported pairs missing or extra")

def shuffle_labels(rows, labels, seed):
    import numpy as np
    y=np.array(labels,dtype=int,copy=True)
    rng=np.random.default_rng(seed)
    for q in QUESTIONS:
        idx=[i for i,r in enumerate(rows) if r["question"]==q]
        y[idx]=rng.permutation(y[idx])
    return y

def fit_arm(xf,yf,xc,yc,xt):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from scipy.special import expit
    def mirrored(x,y):
        return np.concatenate([x,-x]),np.concatenate([y,1-y])
    def learner():
        return LogisticRegression(C=1,solver="lbfgs",max_iter=5000,fit_intercept=False,random_state=SEED)
    x,y=mirrored(xf,yf)
    scale=StandardScaler(with_mean=False).fit(x)
    model=learner().fit(scale.transform(x),y)
    z=model.decision_function(scale.transform(xc)).reshape(-1,1)
    zyc,yc2=mirrored(z,yc)
    cal=learner().fit(zyc,yc2)
    raw_slope=float(cal.coef_[0,0]); slope=max(0.,raw_slope)
    test_logit=model.decision_function(scale.transform(xt))
    p=expit(slope*test_logit)
    p_swap=expit(slope*model.decision_function(scale.transform(-xt)))
    raw=expit(test_logit)
    check(float(np.max(np.abs(p+p_swap-1)))<=1e-12,"Swap antisymmetry broken")
    return p,raw,raw_slope,float(np.max(np.abs(p+p_swap-1)))

def infer(folder,q54_path,dest):
    import numpy as np
    import sklearn
    import scipy
    rows,manifest,audit=sources(folder)
    check(sha(q54_path)==PROTO["q54_predictions_sha256"],"Frozen #54 forecast mismatch")
    q54=load(q54_path)
    result={"protocol_sha256":sha(ROOT/"protocol.json"),"manifest_sha256":audit["manifest_sha256"],
            "q54_predictions_sha256":sha(q54_path),"versions":{"python":platform.python_version(),"numpy":np.__version__,
             "scipy":scipy.__version__,"sklearn":sklearn.__version__},"folds":{}}
    for held in QUESTIONS:
        planned={};actual={}
        for s in rows:planned[s],actual[s]=select(rows[s],held,s=="test")
        counts={s:{"planned":len(planned[s]),"complete":sum(r["features"] is not None for r in planned[s]),
                   "shared_complete":len(actual[s]),"speakers":len({r["speaker"] for r in actual[s]})} for s in rows}
        check(counts["test"]["planned"]==66,"Not one planned pair per speaker")
        testids={r["id"] for r in actual["test"]}; preds={}; diagnostics={}
        yf=np.asarray([r["label"] for r in actual["fit"]]);yc=np.asarray([r["label"] for r in actual["cal"]])
        for name,cols in ARMS.items():
            arrays=[np.array([[r["features"][c] for c in cols] for r in actual[s]]) for s in ("fit","cal","test")]
            shuf=name=="shuffled_fusion"
            y1=shuffle_labels(actual["fit"],yf,SEED+100*held+1) if shuf else yf
            y2=shuffle_labels(actual["cal"],yc,SEED+100*held+2) if shuf else yc
            p,raw,slope,error=fit_arm(arrays[0],y1,arrays[1],y2,arrays[2])
            preds[name]={r["id"]:None for r in planned["test"]}
            preds[name].update({r["id"]:float(v) for r,v in zip(actual["test"],p)})
            diagnostics[name]={"calibration_slope":slope,"negative_slope_neutral":slope<0,"max_swap_error":error,
                               "fit_label_permuted":int(np.sum(yf!=y1)) if shuf else None,
                               "cal_label_permuted":int(np.sum(yc!=y2)) if shuf else None}
        preds["random_coin"]={r["id"]:float(coin("pair-01-random",r["id"])) if r["id"] in testids else None for r in planned["test"]}
        preds["neutral"]={r["id"]:.5 if r["id"] in testids else None for r in planned["test"]}
        check(set(q54["folds"][str(held)]["predictions"])==Q54_NAMES,"Frozen #54 arms mismatch")
        for name,values in q54["folds"][str(held)]["predictions"].items():
            output={}
            for r in planned["test"]:
                pid=r["id"]; m=manifest[pid]
                a=values["p"][m["a_case"]];b=values["p"][m["b_case"]]
                if pid in testids:
                    check(a is not None and b is not None,"#54 pair support mismatch")
                    output[pid]=pair_score(a,b)
                else:output[pid]=None
            preds["q54/"+name]=output
        check(all({k for k,v in arm.items() if v is not None}==testids for arm in preds.values()),"Unequal pair support")
        result["folds"][str(held)]={"counts":counts,"predictions":preds,"diagnostics":diagnostics}
        print("Inferred held question",held,counts,flush=True)
    dump(dest,result);print("Frozen pair forecasts",sha(dest))

def score(folder,key_path,preds_path,dest):
    import numpy as np
    rows,manifest,audit=sources(folder)
    check(sha(key_path)==audit["test_pair_key_sha256"],"Pair key digest mismatch")
    key={r["id"]:r for r in load(key_path)}
    check(len(key)==264 and set(key)=={r["id"] for r in rows["test"]},"Key coverage mismatch")
    for r in rows["test"]:
        check(all(r[k]==key[r["id"]][k] for k in ("speaker","question")),"Key metadata mismatch")
    forecast=load(preds_path)
    check(forecast["protocol_sha256"]==sha(ROOT/"protocol.json") and forecast["manifest_sha256"]==audit["manifest_sha256"],"Changed frozen forecast contract")
    check(set(forecast["folds"])==set(map(str,QUESTIONS)), "Missing question fold")
    people={s:i for i,s in enumerate(sorted({r["speaker"] for r in key.values()}))}
    draws=np.random.default_rng(SEED).multinomial(len(people),np.ones(len(people))/len(people),size=1000)
    report={"scope":PROTO["scope"],"protocol_sha256":sha(ROOT/"protocol.json"),"manifest_sha256":audit["manifest_sha256"],
            "predictions_sha256":sha(preds_path),"versions":forecast["versions"],"strict_raw_media_eligible":0,
            "inventory":audit["counts"],"folds":{},"macro":{}}
    boot=defaultdict(list)
    def interval(v):return [float(x) for x in np.nanpercentile(v,[2.5,97.5])]
    for q in QUESTIONS:
        fold=forecast["folds"][str(q)]
        verify_forecast_fold(fold,rows,q)
        selected={i:r for i,r in key.items() if r["question"]==q}
        summary={"counts":fold["counts"],"metrics":{},"diagnostics":fold["diagnostics"]}
        masks=[]
        for name,ps in fold["predictions"].items():
            check(set(ps)==set(selected),"Prediction pair IDs mismatch")
            ids=[i for i,p in ps.items() if p is not None]
            masks.append(set(ids))
            y=np.array([selected[i]["label"] for i in ids]);p=np.array([ps[i] for i in ids]);c=np.array([credit(int(a),float(b)) for a,b in zip(y,p)])
            w=draws[:,[people[selected[i]["speaker"]] for i in ids]]
            denom=w.sum(axis=1)
            acc=np.divide(w@c,denom,out=np.full(len(denom),np.nan),where=denom>0)
            err=(p-y)**2
            bs=np.divide(w@err,denom,out=np.full(len(denom),np.nan),where=denom>0)
            m={"planned":len(selected),"eligible":len(ids),"coverage":len(ids)/len(selected),
               "wins":int(np.sum(c==1)),"losses":int(np.sum(c==0)),"ties":int(np.sum(c==.5)),
               "accuracy":float(np.mean(c)),"accuracy_ci95":interval(acc),
               "brier":float(np.mean(err)),"brier_ci95":interval(bs),
               "delta_accuracy_vs_neutral":float(np.mean(c))-.5,"delta_accuracy_vs_neutral_ci95":interval(acc-.5)}
            summary["metrics"][name]=m
            boot[name].append((acc,bs))
        check(all(m==masks[0] for m in masks),"Unequal scoring support")
        report["folds"][str(q)]=summary
    def macro_draw(name,i):return np.mean(np.stack([v[i] for v in boot[name]]),axis=0)
    for name in boot:
        arms=[f["metrics"][name] for f in report["folds"].values()]
        m={k:float(np.mean([x[k] for x in arms])) for k in ("accuracy","brier","coverage")}
        m.update({k:sum(x[k] for x in arms) for k in ("planned","eligible","wins","losses","ties")})
        m["accuracy_ci95"]=interval(macro_draw(name,0));m["brier_ci95"]=interval(macro_draw(name,1))
        m["delta_accuracy_vs_neutral"]=m["accuracy"]-.5
        m["delta_accuracy_vs_neutral_ci95"]=interval(macro_draw(name,0)-.5)
        reference="q54/logistic/"+name
        if reference in boot:
            base=macro_draw(reference,0)
            m["delta_vs_q54_logistic"]=m["accuracy"]-float(np.mean([f["metrics"][reference]["accuracy"] for f in report["folds"].values()]))
            m["delta_vs_q54_logistic_ci95"]=interval(macro_draw(name,0)-base)
        report["macro"][name]=m
    dump(dest,report)
    for name,m in report["macro"].items():
        print(name,"accuracy",round(m["accuracy"],4),"CI",m["accuracy_ci95"],"Brier",round(m["brier"],4),"ties",m["ties"])

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    for cmd,fields in (("infer",("folder","q54_path","dest")),("score",("folder","key_path","preds_path","dest"))):
        a=sub.add_parser(cmd)
        for f in fields:a.add_argument(f,type=Path)
    ns=p.parse_args();globals()[ns.cmd](**{k:v for k,v in vars(ns).items() if k!="cmd"})
