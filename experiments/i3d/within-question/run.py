"""Frozen within-question I3D experiment. Inference and private-key scoring separate."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import stat

ROOT = Path(__file__).resolve().parent
PROTO = json.loads((ROOT / "protocol.json").read_text())
QUESTIONS = (1, 2, 3, 4)
SEED = 52
TEXT = tuple("char_count_id word_count_id lexical_diversity_id char_count_en word_count_en sentiment_en subjectivity_en complexity_en lexical_diversity_en has_numbers number_count has_vague_quantifiers has_exact_quantifiers number_word_ratio has_large_numbers has_decimal_numbers".split())
ACOUSTIC = tuple(f"{p}mfcc{i}_{s}" for p in ("", "delta_", "delta2_") for i in range(1,14) for s in ("mean","std")) + tuple(f"{p}_{s}" for p in ("bark_energy","delta_energy","delta2_energy","spectral_centroid","spectral_bandwidth","spectral_rolloff","zcr","chroma") for s in ("mean","std"))
PAUSE = tuple("pause_" + v for v in "num_pauses total_pause_duration avg_pause_duration longest_pause_duration pause_frequency speech_duration speech_rate pause_ratio early_pauses middle_pauses late_pauses pause_std pause_variability hesitation_score has_long_pauses has_frequent_pauses has_high_pause_ratio".split())
VOICE = ACOUSTIC + PAUSE
RTEXT = tuple("lexical_diversity_id lexical_diversity_en sentiment_en subjectivity_en number_word_ratio".split())
RVOICE = tuple(f"{p}_{s}" for p in (*[f"mfcc{i}" for i in range(1,14)],"spectral_centroid","spectral_bandwidth","spectral_rolloff","zcr","chroma") for s in ("mean","std")) + ("pause_pause_ratio",)
LENGTH = tuple("char_count_id word_count_id char_count_en word_count_en audio_duration pause_speech_duration pause_total_pause_duration".split())
NUISANCE = tuple("side_B q1 q2 q3 q4 audio_duration audio_quality_score audio_snr".split())
COMMON = {"restricted_text": RTEXT, "restricted_voice": RVOICE, "restricted_fusion": RTEXT+RVOICE,
          "length_duration_only": LENGTH, "nuisance_only": NUISANCE, "shuffled_fusion": RTEXT+RVOICE}
ARMS = {"pair": COMMON, "single": {"full_text": TEXT, "full_voice": VOICE,
                                   "full_fusion": TEXT+VOICE, **COMMON}}
CONTROLS = {"neutral","random_coin"}
SINGLE_HELD = {n:"logistic/"+n for n in ("full_fusion","restricted_text","restricted_voice","restricted_fusion")}
SINGLE_HELD["neutral"] = "neutral"
PAIR_HELD = {n:n for n in PROTO["pair_arms"] if n!="nuisance_only"}
HELD = {"single":SINGLE_HELD,"pair":PAIR_HELD}
MODEL = {"C":1,"solver":"lbfgs","max_iter":5000,"random_state":SEED}
PARTITIONS = {"fit":100,"cal":30,"test":66}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path, expected):
    check(sha(path)==expected,"Frozen digest mismatch: "+path.name)
    return json.loads(path.read_text())


def git_worktree_marker(directory):
    """Reject Git metadata, except an empty regular execution-sandbox marker."""
    marker=directory/".git"
    try:
        mode=marker.lstat().st_mode
    except FileNotFoundError:
        return False
    if stat.S_ISDIR(mode):
        return next(marker.iterdir(),None) is not None
    if stat.S_ISREG(mode):
        return marker.stat().st_size != 0
    return True  # including linked, broken or ambiguous metadata


def private_destination(path):
    """Resolve and preflight a new owner-only output before any scientific work."""
    check(os.name=="posix" and hasattr(os,"fchmod"),"Private output requires POSIX owner-only permissions")
    overrides=("GIT_DIR","GIT_WORK_TREE","GIT_COMMON_DIR","GIT_CONFIG",
               "GIT_CONFIG_GLOBAL","GIT_CONFIG_SYSTEM","GIT_CONFIG_COUNT","GIT_CONFIG_PARAMETERS")
    check(not any(os.environ.get(k) for k in overrides),"Private output refuses Git environment overrides")
    path=Path(path)
    if path.is_symlink():raise ValueError("Private output must not be a symlink")
    dest=path.resolve()
    repo=ROOT.parents[2].resolve()
    check(not dest.is_relative_to(repo) and not any(git_worktree_marker(p) for p in (dest.parent,*dest.parent.parents)),
          "Private output must be outside any Git working tree")
    if dest.exists():raise FileExistsError(dest)
    if not dest.parent.is_dir():raise ValueError("Private output parent directory must already exist")
    return dest


def dump(path, obj):
    # Repeat the guard at the write boundary; exclusive creation cannot replace
    # an earlier run or a link created after the preflight.
    dest=private_destination(path)
    flags=os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,"O_NOFOLLOW",0)
    fd=os.open(dest,flags,0o600)
    try:
        with os.fdopen(fd,"w",encoding="utf-8",newline="\n") as f:
            fd=None
            os.fchmod(f.fileno(),0o600)
            json.dump(obj,f,sort_keys=True,allow_nan=False,indent=2)
            f.write("\n")
    finally:
        if fd is not None:os.close(fd)


def versions():
    import numpy as np
    import scipy, sklearn
    result = {"python":platform.python_version(),"numpy":np.__version__,
              "scipy":scipy.__version__,"sklearn":sklearn.__version__}
    check(result==PROTO["versions"],"Run with the frozen numerical versions")
    return result


def coin(namespace, opaque_id):
    return float(int(hashlib.sha256(f"{namespace}|{SEED}|{opaque_id}".encode()).hexdigest(),16)&1)


def eligible_single(rows, q):
    other = defaultdict(int)
    for r in rows:
        if r["question"]!=q and r["features"] is not None:
            other[r["speaker"]]+=1
    planned = [r for r in rows if r["question"]==q]
    return planned,[r for r in planned if r["features"] is not None and other[r["speaker"]]>=2]


def eligible_pair(rows, q):
    planned = [r for r in rows if r["question"]==q]
    return planned,[r for r in planned if r["features"] is not None and q in r["shared_held_questions"]]


def load_inputs(blind, pairs):
    singles,pairrows = {},{}
    manifest_rows=read(pairs/"manifest.json",PROTO["pair_manifest_sha256"])
    manifest={r["id"]:r for r in manifest_rows}
    check(len(manifest)==len(manifest_rows)==784,"Manifest must have 784 unique planned pairs")
    seen_people,seen_cases,seen_pairs=set(),set(),set()
    for split,n in PARTITIONS.items():
        singles[split]=sr=read(blind/(split+".json"),PROTO["blind_sha256"][split])
        original={r["id"]:r for r in sr}
        pairrows[split]=pr=read(pairs/(split+".json"),PROTO["pair_sha256"][split])
        people={r["speaker"] for r in sr}
        check(len(people)==n and len(original)==len(sr)==n*8 and len(pr)==n*4
              and not seen_people&people and not seen_cases&set(original),"Partition integrity mismatch")
        seen_people.update(people);seen_cases.update(original)
        check(all(("label" in r)==(split!="test") for r in sr+pr),"Test outcome present in inference input")
        for r in sr:
            if r["features"] is not None:
                check(set(r["features"])==set(TEXT+VOICE+NUISANCE),"Unexpected original feature set")
        pair_cases=set()
        for r in pr:
            check(r["id"] not in seen_pairs and r["id"] in manifest,"Pair ID overlap or missing manifest")
            seen_pairs.add(r["id"]);m=manifest[r["id"]]
            check(m["split"]==split and all(m[k]==r[k] for k in ("speaker","question","shared_held_questions")),
                  "Pair/manifest metadata mismatch")
            a,b=(original[m[k]] for k in ("a_case","b_case"))
            check(a["id"]!=b["id"] and not pair_cases.intersection((a["id"],b["id"]))
                  and a["speaker"]==b["speaker"]==r["speaker"]
                  and a["question"]==b["question"]==r["question"],"Pair case alignment mismatch")
            pair_cases.update((a["id"],b["id"]))
            complete=a["features"] is not None and b["features"] is not None
            check(complete==m["eligible"]==(r["features"] is not None),"Pair support mismatch")
            if split!="test":check(a["label"]+b["label"]==1 and r["label"]==a["label"],"Pair assigned condition mismatch")
            if complete:
                old=r["features"]
                expected=RTEXT+RVOICE+LENGTH
                check(set(old)==set(expected),"Frozen paired columns differ")
                check(all(old[c]==a["features"][c]-b["features"][c] for c in expected),"Frozen pair differences differ")
                nuisance={c:a["features"][c]-b["features"][c] for c in NUISANCE}
                check(all(nuisance[c]==0 for c in NUISANCE[:5]),"Side/question fail to cancel")
                # Do not mutate frozen files; this in-memory projection adds only numeric nuisance differences.
                r["features"]={**old,**nuisance}
        check(pair_cases==set(original),"Incomplete pair coverage")
        for q in QUESTIONS:
            a,b=eligible_single(sr,q);c,d=eligible_pair(pr,q)
            check(len(a)==2*n and len(c)==n and len({r["speaker"] for r in c})==n,
                  "Question planned support mismatch")
            single_ids={r["id"] for r in b}
            pair_ids={r["id"] for r in d}
            check(all(pid in pair_ids for pid in (m["id"] for m in manifest_rows
                      if m["split"]==split and m["question"]==q and m["a_case"] in single_ids and m["b_case"] in single_ids)),
                  "Single complete support not aligned with pair gate")
    check(seen_pairs==set(manifest),"Incomplete pair manifest")
    return {"single":singles,"pair":pairrows}, manifest


def fit_predict(xf,yf,xc,yc,xt,paired):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from scipy.special import expit
    check(set(yf)=={0,1} and set(yc)=={0,1},"Fit/calibration must contain both A orientations/conditions")
    def mirror(x,y):return np.concatenate((x,-x)),np.concatenate((y,1-y))
    if paired:
        x,y=mirror(xf,yf)
        scale=StandardScaler(with_mean=False).fit(x)
        model=LogisticRegression(**MODEL,fit_intercept=False).fit(scale.transform(x),y)
        z,y=mirror(model.decision_function(scale.transform(xc)).reshape(-1,1),yc)
        calibrator=LogisticRegression(**MODEL,fit_intercept=False).fit(z,y)
        slope=float(calibrator.coef_[0,0])
        p=expit(max(0.,slope)*model.decision_function(scale.transform(xt)))
        p2=expit(max(0.,slope)*model.decision_function(scale.transform(-xt)))
        check(float(np.max(np.abs(p+p2-1)))<=1e-12,"Pair swap antisymmetry broken")
        return [float(v) for v in p],slope
    scale=StandardScaler().fit(xf)
    model=LogisticRegression(**MODEL).fit(scale.transform(xf),yf)
    def logits(x):
        p=np.clip(model.predict_proba(scale.transform(x))[:,1],1e-6,1-1e-6)
        return np.log(p/(1-p)).reshape(-1,1)
    calibrator=LogisticRegression(**MODEL).fit(logits(xc),yc)
    slope=float(calibrator.coef_[0,0])
    p=calibrator.predict_proba(logits(xt))[:,1] if slope>=0 else np.full(len(xt),np.mean(yc))
    return [float(v) for v in p],slope


def fold_inputs(rows, q, endpoint):
    selector=eligible_pair if endpoint=="pair" else eligible_single
    plan,valid={},{}
    for split in PARTITIONS:
        plan[split],valid[split]=selector(rows[split],q)
    counts={s:{"planned":len(plan[s]),"eligible":len(valid[s]),
               "eligible_speakers":len({r["speaker"] for r in valid[s]})} for s in PARTITIONS}
    return plan,valid,counts


def infer(blind,pairs,dest):
    dest=private_destination(dest)
    import numpy as np
    version=versions()
    data,_=load_inputs(blind,pairs)
    output={"protocol_sha256":sha(ROOT/"protocol.json"),"versions":version,"endpoints":{}}
    for endpoint,rows in data.items():
        folds={}
        check(set(PROTO[endpoint+"_arms"])==set(ARMS[endpoint])|CONTROLS,"Frozen arm list differs")
        for q in QUESTIONS:
            planned,valid,counts=fold_inputs(rows,q,endpoint)
            yf,yc=(np.array([r["label"] for r in valid[s]]) for s in ("fit","cal"))
            pred,diag={},{}
            for name,cols in ARMS[endpoint].items():
                xf,xc,xt=(np.array([[r["features"][c] for c in cols] for r in valid[s]]) for s in PARTITIONS)
                shuffle=name=="shuffled_fusion"
                a=np.random.default_rng(SEED+100*q+1).permutation(yf) if shuffle else yf
                b=np.random.default_rng(SEED+100*q+2).permutation(yc) if shuffle else yc
                values,slope=fit_predict(xf,a,xc,b,xt,endpoint=="pair")
                pred[name]={r["id"]:None for r in planned["test"]}
                pred[name].update({r["id"]:p for r,p in zip(valid["test"],values,strict=True)})
                diag[name]={"calibration_slope":slope,"negative_slope_constant":bool(slope<0)}
            valid_ids={r["id"] for r in valid["test"]}
            namespace="pair-01-random" if endpoint=="pair" else "within-question-single-random"
            for name in sorted(CONTROLS):
                pred[name]={r["id"]:(.5 if name=="neutral" else coin(namespace,r["id"])) if r["id"] in valid_ids else None
                            for r in planned["test"]}
            folds[str(q)]={"counts":counts,"predictions":pred,"diagnostics":diag}
            print(endpoint,q,counts,flush=True)
        output["endpoints"][endpoint]=folds
    dump(dest,output)
    print("Frozen within-question forecasts",sha(dest))


def keys(data,manifest,case_key,pair_key):
    original=read(case_key,PROTO["case_key_sha256"])
    pairs=read(pair_key,PROTO["pair_key_sha256"])
    result={"single":{r["id"]:r for r in original},"pair":{r["id"]:r for r in pairs}}
    check(len(result["single"])==len(original)==528 and len(result["pair"])==len(pairs)==264,"Invalid key coverage")
    for endpoint,rows in data.items():
        lookup=result[endpoint]
        check(set(lookup)=={r["id"] for r in rows["test"]},"Key IDs mismatch")
        for r in rows["test"]:
            k=lookup[r["id"]]
            check(k["label"] in (0,1) and all(k[f]==r[f] for f in ("speaker","question")),"Key metadata mismatch")
            if endpoint=="single":
                check(k["side"]==r["side"],"Case key side mismatch")
            else:
                m=manifest[r["id"]];a,b=(result["single"][m[x]] for x in ("a_case","b_case"))
                check(a["label"]==k["label"] and a["label"]+b["label"]==1,"Pair key not derived from original case condition")
    return result


def score_cells(labels, probabilities, speakers, draws, people):
    import numpy as np
    check(set(labels)==set(probabilities)==set(speakers),"Forecast IDs differ")
    ids=sorted(i for i,p in probabilities.items() if p is not None)
    y=np.array([labels[i] for i in ids]);p=np.array([probabilities[i] for i in ids])
    check(len(ids)>0 and set(y)=={0,1} and np.all(np.isfinite(p)) and np.all((0<=p)&(p<=1)),"Invalid scoring support")
    credit=np.where(np.abs(p-.5)<=1e-12,.5,(p>.5)==(y==1))
    w=draws[:,[people[speakers[i]] for i in ids]]
    denom=w.sum(1)
    pos,neg=y==1,y==0
    wp,wn=w[:,pos],w[:,neg]
    wins=(p[pos,None]>p[None,neg]).astype(float)+.5*(p[pos,None]==p[None,neg])
    denom_auc=wp.sum(1)*wn.sum(1)
    err=(p-y)**2
    divide=lambda a,b:np.divide(a,b,out=np.full(len(b),np.nan),where=b>0)
    bootstrap={"accuracy":divide(w@credit,denom),"auc":divide(((wp@wins)*wn).sum(1),denom_auc),
               "brier":divide(w@err,denom)}
    point={"accuracy":float(credit.mean()),"auc":float(wins.mean()),"brier":float(err.mean()),
           "planned":len(labels),"eligible":len(ids),"coverage":len(ids)/len(labels),
           "eligible_speakers":len({speakers[i] for i in ids}),
           "wins":int(sum(credit==1)),"losses":int(sum(credit==0)),"ties":int(sum(credit==.5))}
    return point,bootstrap


def interval(draws):
    import numpy as np
    check(np.any(np.isfinite(draws)),"No finite bootstrap draws")
    return [float(x) for x in np.nanpercentile(draws,[2.5,97.5])]


def compare(points,boots,name,base):
    return {metric:{"delta":points[name][metric]-points[base][metric],
                    "ci95":interval(boots[name][metric]-boots[base][metric])}
            for metric in ("accuracy","auc","brier")}


def score(blind,pairs,case_key,pair_key,new_forecast,held_single,held_pair,dest):
    dest=private_destination(dest)
    import numpy as np
    version=versions()
    data,manifest=load_inputs(blind,pairs)
    evidence=keys(data,manifest,case_key,pair_key)
    forecast=json.loads(new_forecast.read_text())
    check(forecast["protocol_sha256"]==sha(ROOT/"protocol.json") and forecast["versions"]==version,
          "Forecast protocol/version mismatch")
    old={"single":read(held_single,PROTO["held_single_predictions_sha256"]),
         "pair":read(held_pair,PROTO["held_pair_predictions_sha256"])}
    people={s:i for i,s in enumerate(sorted({r["speaker"] for r in evidence["single"].values()}))}
    check(len(people)==66 and set(people)=={r["speaker"] for r in evidence["pair"].values()},"Speaker block mismatch")
    draws=np.random.default_rng(SEED).multinomial(len(people),np.ones(len(people))/len(people),size=1000)
    report={"scope":PROTO["scope"],"protocol_sha256":sha(ROOT/"protocol.json"),"versions":version,
            "private_forecast_sha256":sha(new_forecast),"strict_raw_media_eligible":0,
            "bootstrap_draw_count":len(draws),"planned_test_speaker_blocks":len(people),"endpoints":{}}
    for endpoint,rows in data.items():
        folds,boot_by_q={},{}
        check(set(forecast["endpoints"][endpoint])==set(map(str,QUESTIONS)),"Missing forecast question")
        for q in QUESTIONS:
            planned,valid,counts=fold_inputs(rows,q,endpoint)
            f=forecast["endpoints"][endpoint][str(q)]
            check(f["counts"]==counts and set(f["predictions"])==set(PROTO[endpoint+"_arms"]),"Forecast gate/count mismatch")
            pred=dict(f["predictions"])
            for name,h in HELD[endpoint].items():
                archived=old[endpoint]["folds"][str(q)]["predictions"][h]
                pred["held/"+name]=archived["p"] if endpoint=="single" else archived
            support={r["id"] for r in valid["test"]}
            selected={r["id"]:evidence[endpoint][r["id"]] for r in planned["test"]}
            labels={i:r["label"] for i,r in selected.items()}
            speakers={i:r["speaker"] for i,r in selected.items()}
            points,boots={},{}
            for name,p in pred.items():
                check(set(p)==set(labels) and {i for i,v in p.items() if v is not None}==support,
                      "New/held support mismatch")
                points[name],boots[name]=score_cells(labels,p,speakers,draws,people)
                for metric,d in boots[name].items():points[name][metric+"_ci95"]=interval(d)
            comparisons={n:{"neutral":compare(points,boots,n,"neutral")} for n in PROTO[endpoint+"_arms"] if n!="neutral"}
            for n in HELD[endpoint]:
                comparisons.setdefault(n,{})["held"]=compare(points,boots,n,"held/"+n)
            folds[str(q)]={"counts":counts,"metrics":points,"diagnostics":f["diagnostics"],"deltas":comparisons}
            boot_by_q[q]=boots
        macro,boot_macro={},{}
        for arm in folds["1"]["metrics"]:
            cells=[folds[str(q)]["metrics"][arm] for q in QUESTIONS]
            macro[arm]={metric:float(np.mean([m[metric] for m in cells])) for metric in ("accuracy","auc","brier","coverage")}
            macro[arm].update({metric:sum(m[metric] for m in cells) for metric in ("planned","eligible","wins","losses","ties")})
            boot_macro[arm]={metric:np.mean([boot_by_q[q][arm][metric] for q in QUESTIONS],axis=0)
                             for metric in ("accuracy","auc","brier")}
            for metric,d in boot_macro[arm].items():macro[arm][metric+"_ci95"]=interval(d)
        comparisons={n:{"neutral":compare(macro,boot_macro,n,"neutral")} for n in PROTO[endpoint+"_arms"] if n!="neutral"}
        for n in HELD[endpoint]:comparisons.setdefault(n,{})["held"]=compare(macro,boot_macro,n,"held/"+n)
        selector=eligible_pair if endpoint=="pair" else eligible_single
        test_speakers={r["speaker"] for q in QUESTIONS for r in selector(rows["test"],q)[1]}
        report["endpoints"][endpoint]={"folds":folds,"macro":macro,"macro_deltas":comparisons,
                                             "test_speakers_represented":len(test_speakers)}
    dump(dest,report)
    for endpoint,section in report["endpoints"].items():
        print(endpoint)
        for arm,m in section["macro"].items():
            print(arm, "accuracy",round(m["accuracy"],4), "AUC",round(m["auc"],4),
                  "Brier",round(m["brier"],4), "accuracy CI",m["accuracy_ci95"])
    print("Aggregate SHA-256",sha(dest))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    for command,args in (("infer",("blind","pairs","dest")),
                         ("score",("blind","pairs","case_key","pair_key","new_forecast","held_single","held_pair","dest"))):
        p=sub.add_parser(command)
        for arg in args:p.add_argument(arg,type=Path)
    ns=parser.parse_args()
    globals()[ns.command](**{k:v for k,v in vars(ns).items() if k!="command"})

if __name__=="__main__":
    main()
