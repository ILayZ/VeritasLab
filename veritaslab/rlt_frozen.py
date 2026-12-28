"""Frozen A-09 RLT feature-level replication. Local inputs only; no network.

All row-level predictions go to an explicitly private output directory.
Use aggregate after run; verify the prediction SHA before author comparison.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import platform
import tempfile
import os

import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SOURCE = "0527a61769fdaa56b416f59a0b1ccd8bf3041e53"
PLAN = "ae79441f64ceafabcdc6fd2ed1c130fbf89dd808"
HASHES = {
    "plan.md": "e9f54de995c353b130216591f7fdabbdafee3278c8f8fda58d77b22797e4d5b9",
    "meta.csv": "92f6c0f5954f0de1717f523207a7ad3680c82195e071fc596926e76c703e7ac8",
    "features.csv": "98ff7db808104339cca1b2f5d8b5821bd4a506b8d05e97a2d165b396d1ecebb5",
    "experiments.py": "3f70b76fe7416512669e27a28687671f9623d2d79b2668ac8882f35e2fcab3cf",
    "README.md": "2fbd97173f03735221e325d7c1ea52c77fab42dd27885393bed4f7b5b74d4e87",
    "requirements.txt": "8b3ee562a8d21d5db7507156e27b0880be1ca49395051be069d022d85ddca03e",
}
SEEDS = tuple(range(10))
BOOT_SEED = 20261228
BOOT_N = 10_000
PROTOCOLS = ("random", "speaker", "trial", "random8", "component")
GENDER_PROTOCOLS = ("random", "speaker", "trial")
ARMS = tuple((p, False) for p in PROTOCOLS) + tuple((p, True) for p in GENDER_PROTOCOLS)
CONTROLS = ("role", "length", "majority", "random")
C_GRID = [0.01, 0.1, 1, 10]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def components(speaker, trial):
    parent = list(range(len(speaker)))
    seen = {}
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, pair in enumerate(zip(speaker, trial)):
        for ns, v in enumerate(pair):
            key = ns, v
            if key in seen:
                a, b = root(i), root(seen[key])
                parent[max(a,b)] = min(a,b)
            else:
                seen[key] = i
    return np.array([root(i) for i in range(len(speaker))])


def validate_tables(meta, features, expected=(121, 56, 32, 47)):
    """Audit data before fitting. Defaults are the frozen real input counts."""
    n, n_speakers, n_trials, n_cols = expected
    required = {"file","id","label","role","trial","speaker","gender"}
    if set(meta.columns) != required or "id" not in features or "f0_mean" not in features:
        raise ValueError("unexpected schema")
    for table in (meta, features):
        if len(table) != n or table.id.isna().any() or table.id.duplicated().any():
            raise ValueError("wrong or duplicate clip IDs")
    if set(meta.id) != set(features.id):
        raise ValueError("nonidentical clip ID support")
    if meta.isna().any().any() or meta.file.duplicated().any():
        raise ValueError("missing metadata or duplicate filename")
    if any((meta[k].astype(str).str.strip() == "").any() for k in required):
        raise ValueError("empty metadata")
    if meta.speaker.nunique() != n_speakers or meta.trial.nunique() != n_trials:
        raise ValueError("unexpected grouping counts")
    if set(meta.label) != {"lie","truth"} or set(meta.gender) != {"F","M"}:
        raise ValueError("unexpected labels/gender annotations")
    # Same left-table ordering as the author's code; do not sort clip IDs.
    m = meta.merge(features, on="id", validate="one_to_one", sort=False)
    if list(m.id) != list(meta.id):
        raise ValueError("unexpected join order")
    ch = [c for c in m.columns if c.startswith("ch_")]
    sp = [c for c in m.columns[m.columns.get_loc("f0_mean"):] if c not in ch]
    if len(sp) != n_cols or set(sp) & required or "dur" not in sp:
        raise ValueError("wrong acoustic columns")
    acoustic = m[sp].to_numpy(dtype=float)
    all_features = features.drop(columns="id")
    if m[sp].duplicated().any() or all_features.duplicated().any():
        raise ValueError("duplicate exact acoustic features")
    # Preflight confirmed no missing/nonfinite values. Fail closed if changed.
    if not np.isfinite(acoustic).all():
        raise ValueError("nonfinite acoustic input: frozen input mismatch")
    if (m.dur <= 0).any():
        raise ValueError("invalid duration")
    return m, sp


def read_inputs(directory):
    directory = Path(directory)
    for name, expect in HASHES.items():
        if digest(directory / name) != expect:
            raise ValueError(f"input digest mismatch: {name}")
    if (np.__version__, sklearn.__version__, scipy.__version__) != ("2.3.5","1.8.0","1.17.0"):
        raise ValueError("version mismatch")
    if "Code: MIT. Annotations and results: CC BY 4.0." not in (directory/"README.md").read_text():
        raise ValueError("license receipt mismatch")
    m, sp = validate_tables(pd.read_csv(directory/"meta.csv"), pd.read_csv(directory/"features.csv"))
    speaker, trial = m.speaker.to_numpy(), m.trial.to_numpy()
    comp = components(speaker, trial)
    counts = Counter(comp.tolist())
    y = (m.label == "lie").astype(int).to_numpy()
    data = {"x":m[sp].to_numpy(dtype=float), "y":y, "duration":m[["dur"]].to_numpy(),
            "role": (~m.role.isin(["witness","victim","prosecutor witness"])).astype(int).to_numpy(),
            "gender":(m.gender == "F").astype(int).to_numpy(),
            "groups":{"speaker":speaker,"trial":trial,"component":comp}}
    info = {"n":len(m),"speakers":len(set(speaker)),"trials":len(set(trial)),
            "components":len(counts),"largest_component":max(counts.values()),
            "multi_trial_speakers":int((m.groupby("speaker").trial.nunique()>1).sum()),
            "class_counts":{"truth":int((y==0).sum()),"lie":int((y==1).sum())},
            "speech_columns":sp, "missing":0, "duplicates":0,
            "versions":{"python":platform.python_version(),"numpy":np.__version__,
                        "scikit_learn":sklearn.__version__,"scipy":scipy.__version__,
                        "pandas":pd.__version__}}
    return data, info


def check_partition(tr, te, universe, data, protocol, normalized=False):
    tr, te = np.asarray(tr), np.asarray(te)
    if (not len(tr) or not len(te) or len(set(tr))!=len(tr) or len(set(te))!=len(te)
            or set(tr)&set(te) or set(tr)|set(te)!=set(universe)):
        raise ValueError("bad partition")
    if len(set(data["y"][tr])) != 2:
        raise ValueError("training split missing a class")
    if normalized and len(set(data["gender"][tr])) != 2:
        raise ValueError("gender norm training split lacks a group")
    overlap = {k:len(set(v[tr])&set(v[te])) for k,v in data["groups"].items()}
    if protocol in overlap and overlap[protocol] != 0:
        raise ValueError("group leak")
    if protocol=="component" and any(overlap.values()):
        raise ValueError("strict component leak")
    return overlap


def make_folds(data, protocol, seed, normalized=False):
    y=data["y"]; x=np.zeros((len(y),1)); idx=np.arange(len(y))
    if protocol in ("random","random8"):
        group=None
        outer=StratifiedKFold(10 if protocol=="random" else 8,shuffle=True,random_state=seed).split(x,y)
    else:
        group=data["groups"][protocol]
        outer=StratifiedGroupKFold(10 if protocol=="speaker" else 8,shuffle=True,random_state=seed).split(x,y,group)
    folds=[]; max_outer=dict.fromkeys(data["groups"],0); max_inner=dict.fromkeys(data["groups"],0)
    for tr,te in outer:
        for k,v in check_partition(tr,te,idx,data,protocol,normalized).items():
            max_outer[k]=max(max_outer[k],v)
        if group is None:
            inner=list(StratifiedKFold(5,shuffle=True,random_state=seed).split(x[tr],y[tr]))
        else:
            inner=list(GroupKFold(5).split(x[tr],y[tr],group[tr]))
        for a,b in inner:
            for k,v in check_partition(tr[a],tr[b],tr,data,protocol,normalized).items():
                max_inner[k]=max(max_inner[k],v)
        if sorted(np.concatenate([tr[b] for a,b in inner])) != sorted(tr):
            raise ValueError("inner OOF incomplete")
        folds.append((tr,te,inner))
    if sorted(np.concatenate([te for tr,te,inner in folds])) != list(idx):
        raise ValueError("outer OOF incomplete")
    return folds,max_outer,max_inner


class GenderNorm(BaseEstimator, TransformerMixin):
    """Same train-only per-group mean and std+epsilon as pinned author code."""
    def fit(self,X,y=None):
        g=X[:,-1]; z=X[:,:-1]
        if set(g)!={0,1}:
            raise ValueError("gender norm lacks training group")
        self.stats_={k:(z[g==k].mean(0),z[g==k].std(0)+1e-9) for k in (0,1)}
        return self
    def transform(self,X):
        g=X[:,-1]; z=X[:,:-1].copy()
        for k,(mu,sd) in self.stats_.items():
            z[g==k]=(z[g==k]-mu)/sd
        return z


def fingerprint(x):
    return tuple(sorted(tuple(v) for v in np.asarray(x)))


def fit_one(job):
    data, protocol, normalized, seed, fold_bundle = job
    folds, out_overlap, in_overlap=fold_bundle
    x=np.c_[data["x"],data["gender"]] if normalized else data["x"]
    y=data["y"]; duration=data["duration"]
    pred={k:np.full(len(y),-1,dtype=int) for k in ("speech",)+(() if normalized else CONTROLS)}
    if not normalized:
        pred["role"][:]=data["role"]
        pred["random"][:]=np.random.default_rng(BOOT_SEED).integers(0,2,size=len(y))
    selected=[]; fold_ids=np.full(len(y),-1,dtype=int); fit_checks=0
    for i,(tr,te,inner) in enumerate(folds):
        allowed={fingerprint(x[tr])}|{fingerprint(x[tr[a]]) for a,b in inner}
        seen=Counter()
        # Audit actual preprocessor calls. GenderNorm is the first transform
        # on normalized data; scaler is first on the unnormalized arm.
        class Guard(BaseEstimator, TransformerMixin):
            def fit(self,X,y=None):
                key=fingerprint(X)
                if key not in allowed: raise RuntimeError("preprocessor fit leakage")
                seen[key]+=1
                return self
            def transform(self,X): return X
        steps=[("fit_guard",Guard())]+([("gn",GenderNorm())] if normalized else [])+[
            ("sc",StandardScaler()),("kb",SelectKBest(f_classif,k=20)),("m",LogisticRegression(max_iter=3000))]
        gs=GridSearchCV(Pipeline(steps),{"m__C":C_GRID},cv=inner,scoring="accuracy",n_jobs=1,
                        error_score="raise").fit(x[tr],y[tr])
        expected=Counter(fingerprint(x[tr[a]]) for a,b in inner)
        expected=Counter({k:v*len(C_GRID) for k,v in expected.items()})
        expected[fingerprint(x[tr])]+=1
        if seen!=expected: raise RuntimeError("unexpected preprocessing fitting calls")
        fit_checks+=sum(seen.values())
        pred["speech"][te]=gs.predict(x[te])
        if not normalized:
            lp=Pipeline([("sc",StandardScaler()),("m",LogisticRegression(C=1,max_iter=3000))])
            lp.fit(duration[tr],y[tr])
            pred["length"][te]=lp.predict(duration[te])
            pred["majority"][te]=int(y[tr].mean()>.5) # ties -> truth
        selected.append(gs.best_params_["m__C"])
        fold_ids[te]=i
    if any((v<0).any() for v in pred.values()) or (fold_ids<0).any():
        raise ValueError("incomplete OOF")
    return {"protocol":protocol,"gendernorm":normalized,"seed":seed,"outer_folds":len(folds),
            "outer_overlap":out_overlap,"inner_overlap":in_overlap,"fit_checks":fit_checks,
            "predictions":{k:v.tolist() for k,v in pred.items()},"fold_by_row":fold_ids.tolist(),"chosen_C":selected}


def private_write(path, data):
    path=Path(path)
    if path.exists(): raise ValueError("refusing to overwrite receipt")
    payload=(json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode()
    fd=os.open(path, os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
    with os.fdopen(fd,"wb") as stream:
        stream.write(payload)
        stream.flush(); os.fsync(stream.fileno())
    return sha256(payload).hexdigest()


def run(inputs,out,workers):
    data,info=read_inputs(inputs)
    jobs=[]
    # Construct and validate ALL fold plans before first fit.
    for p,g in ARMS:
        for seed in SEEDS:
            jobs.append((data,p,g,seed,make_folds(data,p,seed,g)))
    print(json.dumps({"preflight":info,"validated_model_jobs":len(jobs)},sort_keys=True),flush=True)
    records=[]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,row in enumerate(pool.map(fit_one,jobs),1):
            records.append(row)
            # Progress only; no predictions or outcomes printed.
            if i%10==0: print(f"completed {i}/{len(jobs)} nested fits",flush=True)
    out=Path(out)
    receipt={"plan_commit":PLAN,"source_commit":SOURCE,"input_hashes":HASHES,"preflight":info,
             "row_order":"author meta.csv left merge order; no identifiers or labels in receipt",
             "records":records,"coin_seed":BOOT_SEED,"bootstrap_seed":BOOT_SEED,"bootstrap_n":BOOT_N}
    print(json.dumps({"prediction_sha256":private_write(out,receipt),"jobs":len(records)},sort_keys=True),flush=True)


def paired_interval(values,comp,seed=BOOT_SEED,draws=BOOT_N):
    groups=np.unique(comp)
    counts=np.array([(comp==g).sum() for g in groups])
    sums=np.array([values[comp==g].sum() for g in groups])
    rng=np.random.default_rng(seed)
    indices=rng.integers(0,len(groups),size=(draws,len(groups)))
    vals=sums[indices].sum(axis=1)/counts[indices].sum(axis=1)
    return [float(v) for v in np.percentile(vals,[2.5,97.5])]


def contrast(a,b,comp):
    v=np.asarray(a)-np.asarray(b)
    return {"delta":float(v.mean()),"ci":paired_interval(v,comp)}


def summarize(inputs,receipt,receipt_sha):
    data,info=read_inputs(inputs)
    if digest(receipt)!=receipt_sha: raise ValueError("prediction receipt mismatch")
    obj=json.loads(Path(receipt).read_text()); records=obj["records"]; y=data["y"]; comp=data["groups"]["component"]
    if obj["input_hashes"]!=HASHES or obj["plan_commit"]!=PLAN: raise ValueError("receipt source mismatch")
    expected={(p,g,s) for p,g in ARMS for s in SEEDS}
    actual=[(r["protocol"],r["gendernorm"],r["seed"]) for r in records]
    if len(actual)!=len(expected) or set(actual)!=expected: raise ValueError("receipt support mismatch")
    means={}; report={"preflight":info,"prediction_sha256":receipt_sha,"arms":{}}
    for p,g in ARMS:
        key=p+("_gendernorm" if g else "")
        rs=[r for r in records if r["protocol"]==p and r["gendernorm"]==g]
        prednames=("speech",) if g else ("speech",)+CONTROLS
        arr={}
        for name in prednames:
            preds=np.array([r["predictions"][name] for r in rs])
            if preds.shape!=(len(SEEDS),len(y)) or not np.isin(preds,[0,1]).all(): raise ValueError("bad predictions")
            arr[name]=(preds==y).mean(axis=0)
        means[key]=arr
        report["arms"][key]={"accuracy":{k:float(v.mean()) for k,v in arr.items()},
                             "component_ci":{k:paired_interval(v,comp) for k,v in arr.items()},
                             "speech_minus_controls":{k:contrast(arr["speech"],v,comp) for k,v in arr.items() if k!="speech"},
                             "outer_overlap":{k:max(r["outer_overlap"][k] for r in rs) for k in data["groups"]},
                             "inner_overlap":{k:max(r["inner_overlap"][k] for r in rs) for k in data["groups"]},
                             "fit_checks":sum(r["fit_checks"] for r in rs),"outer_folds_per_seed":rs[0]["outer_folds"]}
    report["contrasts"]={f"{a}_minus_{b}":contrast(means[a]["speech"],means[b]["speech"],comp)
                         for a,b in [("random","trial"),("random","speaker"),("random8","trial"),("random","component"),
                                     ("random_gendernorm","trial_gendernorm"),("random_gendernorm","speaker_gendernorm")]}
    c=report["contrasts"]["random_minus_trial"]
    low,high=c["ci"]
    if info["components"]<10 or info["largest_component"]>len(y)/2: direction="undetermined"
    elif low>0: direction="drop_confirmed" if c["delta"]>=.10 else "weak_drop"
    elif high<0: direction="opposite"
    else: direction="undetermined"
    report["direction"]={"finding":direction,"large_drop_not_supported":high<.10}
    report["alternative_case_map"]="unavailable_pending_authoritative_mapping"
    return report


def compare_author(report,author_csv):
    # Separate step after the publicly committed prediction receipt.
    table=pd.read_csv(author_csv)
    values={}; differences=[]
    for protocol in ("random","speaker","trial"):
        sub=table[(table.fs=="speech")&(table.model=="LogReg")&(table.protocol==protocol)]
        if len(sub)!=10 or set(sub.seed)!=set(SEEDS):
            return {"numeric_reproduction":"not_checkable","reason":"missing or duplicate matched author rows"}
        scores=pd.to_numeric(sub.acc,errors="coerce")
        if scores.isna().any() or not scores.between(0,1).all():
            return {"numeric_reproduction":"not_checkable","reason":"invalid author accuracy"}
        actual=float(scores.mean()); own=report["arms"][protocol]["accuracy"]["speech"]
        values[protocol]={"own":own,"author":actual,"absolute_difference":abs(own-actual)}
        differences.append(abs(own-actual))
    d=max(differences)
    return {"numeric_reproduction":"reproduced" if d<=.010000000001 else "partially_reproduced" if d<=.030000000001 else "not_reproduced",
            "max_absolute_difference":d,"matched":values,"author_file_sha256":digest(author_csv)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("preflight","run","summarize","compare"))
    parser.add_argument("--inputs",required=True,type=Path)
    parser.add_argument("--receipt",type=Path)
    parser.add_argument("--receipt-sha")
    parser.add_argument("--author-csv",type=Path)
    parser.add_argument("--workers",type=int,default=4)
    args=parser.parse_args()
    if args.mode=="preflight":
        _,info=read_inputs(args.inputs); print(json.dumps(info,sort_keys=True))
    elif args.mode=="run":
        if args.receipt is None or not 1<=args.workers<=4: parser.error("private receipt and workers 1-4 required")
        run(args.inputs,args.receipt,args.workers)
    else:
        if args.receipt is None or not args.receipt_sha: parser.error("receipt and committed SHA required")
        result=summarize(args.inputs,args.receipt,args.receipt_sha)
        if args.mode=="compare":
            if args.author_csv is None: parser.error("author CSV required after receipt commitment")
            result["author_comparison"]=compare_author(result,args.author_csv)
        print(json.dumps(result,sort_keys=True,indent=2))


if __name__=="__main__":
    main()
