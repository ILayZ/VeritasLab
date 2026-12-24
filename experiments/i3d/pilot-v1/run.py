"""One-off controlled-task derived-feature evaluation, not a factuality/intent detector."""
from __future__ import annotations
import argparse, csv, hashlib, hmac, json, math, os, secrets, sys, unicodedata
from collections import Counter
from pathlib import Path
from veritaslab.metrics import score_positive, paired_positive_intervals
from veritaslab.i3d_pilot_receipt import load_verified_blind, metadata

ROOT=Path(__file__).resolve().parent
EXPECTED_MD5={
"AudioDataset_Features.csv":"147f7902976730e092eebdd7e932a6ec",
"MultimodalDataset_Full.csv":"26bfba8b51de7746d0be504082c12738",
"NumberFeatures.csv":"08fa7f09e47bd3be9c77b45b330206bb",
"PauseFeatures.csv":"9d11ae68bb38e403b727b329ef3846ba",
"PublicationDataset.csv":"9cfb88278991093bdcfb5a25d43a81fd",
"TextDataset_English.csv":"989ccaec4b410e83e79582a4bdddde33",
"TextDataset_Indonesian.csv":"711c1cd24bafcadaef92acf85fd031b7",
}
TEXT=["char_count_id","word_count_id","lexical_diversity_id","char_count_en","word_count_en","sentiment_en","subjectivity_en","complexity_en","lexical_diversity_en",
      "has_numbers","number_count","has_vague_quantifiers","has_exact_quantifiers","number_word_ratio","has_large_numbers","has_decimal_numbers"]
ACOUSTIC=[f"{p}mfcc{i}_{s}" for p in ("","delta_","delta2_") for i in range(1,14) for s in ("mean","std")]
ACOUSTIC +=[f"{p}_{s}" for p in ("bark_energy","delta_energy","delta2_energy","spectral_centroid","spectral_bandwidth","spectral_rolloff","zcr","chroma") for s in ("mean","std")]
PAUSE=["pause_"+v for v in ("num_pauses","total_pause_duration","avg_pause_duration","longest_pause_duration","pause_frequency","speech_duration","speech_rate","pause_ratio","early_pauses","middle_pauses","late_pauses","pause_std","pause_variability","hesitation_score","has_long_pauses","has_frequent_pauses","has_high_pause_ratio")]
VOICE=ACOUSTIC+PAUSE
NUISANCE=["side_B","q1","q2","q3","q4","audio_duration","audio_quality_score","audio_snr"]
ARMS={"text":TEXT,"voice":VOICE,"text_voice":TEXT+VOICE,"nuisance_only":NUISANCE}
ALL=TEXT+VOICE+NUISANCE
SPLITS={"A":(77,23,51),"B":(23,7,15)}

def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,value):
    with p.open("x",encoding="utf-8") as f: json.dump(value,f,sort_keys=True,allow_nan=False,indent=2); f.write("\n")
def load(p): return json.loads(p.read_text())
def norm(s): return " ".join(unicodedata.normalize("NFKC",s).casefold().split())
def canonical_features(x): return {k:float(x[k]) for k in ALL}
def opaque(secret,kind,value): return hmac.new(secret,(kind+"|"+value).encode(),"sha256").hexdigest()
def speaker_split(ids_by_side):
    results={}
    for side,counts in SPLITS.items():
        ids=sorted(ids_by_side[side],key=lambda s:hashlib.sha256(("veritaslab-i3d-v1-20261224|"+s).encode()).hexdigest())
        need(len(ids)==sum(counts),"unexpected side count")
        for split,n in zip(("fit","cal","test"),counts):
            for x in ids[:n]:
                need(x not in results,"speaker alias crossing sides")
                results[x]=split
            ids=ids[n:]
    return results

def write_private_key(path: Path, secret: bytes):
    """Create exclusively with owner-only access from the first write (POSIX)."""
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
        stream.write(secret)

def prepare(data:Path, out:Path, keydir:Path):
    import numpy as np
    import pandas as pd
    out.mkdir(mode=0o700,parents=True,exist_ok=False);keydir.mkdir(mode=0o700,parents=True,exist_ok=False)
    hashes={};frames={}
    for name,expected in EXPECTED_MD5.items():
        p=data/name; raw=p.read_bytes()
        need(hashlib.md5(raw).hexdigest()==expected,"publisher checksum failed: "+name)
        hashes[name]=sha(p);frames[name]=pd.read_csv(p,dtype={"filename":str,"participant_id":str})
    d=frames["MultimodalDataset_Full.csv"].set_index("filename")
    need(len(d)==1568 and d.index.is_unique and d.participant_id.nunique()==196,"unexpected case/speaker count")
    ids=set(d.participant_id);need(len({norm(x) for x in ids})==len(ids),"ambiguous participant aliases")
    need(d.label.isin([0,1]).all() and d.question_number.isin([1,2,3,4]).all() and d.side.isin(["A","B"]).all(),"invalid design")
    need(d.groupby(["participant_id","label","question_number"]).size().eq(1).all() and d.groupby("participant_id").size().eq(8).all(),"incomplete 4+4 pairing")
    need(d.groupby("participant_id").side.nunique().eq(1).all(),"contradictory side")
    need(all((i.startswith("LIE_") and y==1) or (i.startswith("TRUTH_") and y==0) for i,y in zip(d.index,d.label)),"source filename/label disagreement")
    for name,frame in frames.items():
        z=frame.set_index("filename")
        need(z.index.is_unique and set(z.index)==set(d.index),"case mismatch "+name)
        for k in ("participant_id","label","side","question_number"):
            need(d.loc[z.index,k].equals(z[k]),"join mismatch "+name+" "+k)
        for k in (set(TEXT+VOICE)&set(z.columns)):
            a=pd.to_numeric(d.loc[z.index,k]);b=pd.to_numeric(z[k])
            need(np.isclose(a,b,rtol=1e-10,atol=1e-12,equal_nan=True).all(),"feature join mismatch "+name+" "+k)
    need(len(ACOUSTIC)==94 and len(PAUSE)==17,"feature definition mismatch")
    side_ids={side:set(d.loc[d.side==side,"participant_id"]) for side in SPLITS}
    groups=speaker_split(side_ids)
    t=d.text_indonesian_normalized.fillna("").map(norm)
    dupe=t.map(pd.DataFrame({"t":t,"person":d.participant_id}).groupby("t").person.nunique()).gt(1)
    # Check repeated exact feature vectors as well, regardless of condition/split.
    v=d[TEXT+VOICE].apply(pd.to_numeric)
    signatures=pd.util.hash_pandas_object(v,index=False)
    feature_dup=signatures.duplicated(keep=False)
    secret=secrets.token_bytes(32)
    write_private_key(keydir/"pseudonym-key.bin", secret)
    partitions={s:[] for s in ("fit","cal","test")}
    key=[];inventory=Counter()
    for ix,r in d.iterrows():
        split=groups[r.participant_id]; c=opaque(secret,"case",ix);speaker=opaque(secret,"speaker",r.participant_id)
        f={k:float(r[k]) for k in TEXT+VOICE}
        f.update(side_B=float(r.side=="B"),**{f"q{i}":float(r.question_number==i) for i in range(1,5)},
                 **{k:float(r[k]) for k in NUISANCE[-3:]})
        reasons=[]
        if not t.loc[ix]: reasons.append("empty_transcript")
        if dupe.loc[ix]: reasons.append("cross_speaker_exact_transcript")
        if feature_dup.loc[ix]: reasons.append("identical_feature_vector")
        if not all(math.isfinite(x) for x in f.values()): reasons.append("nonfinite_feature")
        if not (f["audio_snr"]>=20 and f["audio_duration"]>0): reasons.append("audio_quality")
        row={"id":c,"speaker":speaker,"side":r.side,"question":int(r.question_number),
             "features":f if not reasons else None,"exclusions":reasons}
        if split!="test": row["label"]=int(r.label)
        else: key.append({"id":c,"speaker":speaker,"label":int(r.label),"side":r.side,"question":int(r.question_number)})
        partitions[split].append(row)
        for reason in reasons: inventory[reason]+=1
    for s,rows in partitions.items(): dump(out/(s+".json"),sorted(rows,key=lambda r:r["id"]))
    dump(keydir/"test-key.json",sorted(key,key=lambda r:r["id"]))
    audit={"source_sha256":hashes,"counts":{s:{"planned":len(rows),"speakers":len({r["speaker"] for r in rows}),
           "eligible":sum(r["features"] is not None for r in rows),"eligible_speakers":len({r["speaker"] for r in rows if r["features"] is not None})} for s,rows in partitions.items()},
           "raw_recordings":0,"independent_raw_media_eligible":0,"source_identity_aliases":0,"cross_speaker_transcript_duplicates":int(dupe.sum()),
           "exclusions":dict(inventory),"test_key_sha256":sha(keydir/"test-key.json"),
           "blind_sha256":{s:sha(out/(s+".json")) for s in partitions},"protocol_sha256":sha(ROOT/"protocol.json")}
    dump(out/"audit.json",audit);print(json.dumps(audit,indent=2))

def check_splits(rows):
    used=set(); people=set()
    for split,records in rows.items():
        expected={"id","speaker","side","question","features","exclusions"}|({"label"} if split!="test" else set())
        need(all(set(r)==expected for r in records),"schema/label leak")
        sets={r["id"] for r in records};speakers={r["speaker"] for r in records}
        need(len(sets)==len(records) and not sets&used and not people&speakers,"split leakage")
        used|=sets;people|=speakers
        for r in records:
            f=r["features"]
            if f is not None:
                need(set(f)==set(ALL) and all(type(v) in (float,int) and math.isfinite(v) for v in f.values()),"unexpected features")
            else: need(bool(r["exclusions"]),"missing reason")
    need(len({r['speaker'] for r in rows["test"]})>=50,"insufficient unseen speaker IDs")

def guarded_calibration(slope, eligible_count, predict):
    """Do not allow a negative Platt slope to reverse the learned ranking."""
    need(math.isfinite(slope), "nonfinite calibration slope")
    if slope < 0:
        return [.5] * eligible_count
    return predict()

def infer(out:Path,dest:Path):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rows={s:load(out/(s+".json")) for s in ("fit","cal","test")}; check_splits(rows)
    audit=load(out/"audit.json")
    for s in rows: need(sha(out/(s+".json"))==audit["blind_sha256"][s],"modified frozen input")
    diagnostics_path=dest.with_name(dest.name+".calibration.json")
    need(not dest.exists() and not diagnostics_path.exists(),"forecast or calibration receipt already exists")
    forecasts={}; diagnostics={}
    for mode in ("all_questions","heldout_q4"):
        fit=[r for r in rows["fit"] if r["features"] is not None and (mode=="all_questions" or r["question"]!=4)]
        cal=[r for r in rows["cal"] if r["features"] is not None and (mode=="all_questions" or r["question"]!=4)]
        planned=[r for r in rows["test"] if mode=="all_questions" or r["question"]==4]
        eligible=[r for r in planned if r["features"] is not None]
        need(len({r["speaker"] for r in eligible})>=50,"insufficient eligible test speakers")
        result={"neutral":{r["id"]:(.5 if r["features"] is not None else None) for r in planned}}
        diagnostics[mode]={}
        for name,cols in ARMS.items():
            arrays=lambda rs:np.asarray([[r["features"][c] for c in cols] for r in rs],dtype=np.float64)
            xf,xc,xt=map(arrays,(fit,cal,eligible)); scaler=StandardScaler().fit(xf)
            learn=lambda: LogisticRegression(C=1,solver="lbfgs",max_iter=5000,random_state=52)
            model=learn().fit(scaler.transform(xf),[r["label"] for r in fit])
            calibrator=learn().fit(model.decision_function(scaler.transform(xc)).reshape(-1,1),[r["label"] for r in cal])
            slope=float(calibrator.coef_[0,0])
            p=guarded_calibration(slope,len(eligible),lambda:calibrator.predict_proba(model.decision_function(scaler.transform(xt)).reshape(-1,1))[:,1])
            diagnostics[mode][name]={"slope":slope,"negative_slope_abstained":slope < 0}
            result[name]={r["id"]:None for r in planned}
            result[name].update({r["id"]:float(x) for r,x in zip(eligible,p)})
        forecasts[mode]=result
    dump(dest,forecasts)
    digest=sha(dest)
    dump(diagnostics_path,{"schema_version":1,"predictions_sha256":digest,"blind_sha256":audit["blind_sha256"],"modes":diagnostics})
    print("Frozen predictions",digest)
    print("Calibration diagnostics",json.dumps(diagnostics,sort_keys=True,allow_nan=False))

def score(out:Path,keydir:Path,preds:Path,dest:Path):
    audit=load(out/"audit.json");need(sha(keydir/"test-key.json")==audit["test_key_sha256"],"key changed")
    rows=load_verified_blind(out,audit)
    check_splits(rows)
    key=load(keydir/"test-key.json");f=load(preds); result={"audit":audit,"predictions_sha256":sha(preds),"modes":{},**metadata(rows)}
    for mode,arms in f.items():
        selected=[r for r in key if mode=="all_questions" or r["question"]==4]
        labels={r["id"]:r["label"] for r in selected};people={r["id"]:r["speaker"] for r in selected}
        need(all(set(v)==set(labels) for v in arms.values()),"forecast ID mismatch")
        results={}
        for name,p in arms.items():
            m=score_positive(labels,p)
            # Paired interval against neutral produces intervals for AUC delta; neutral AUC=.5 (unless degenerate).
            b=paired_positive_intervals(labels,p,arms["neutral"],people,resamples=1000,seed=52)
            m["paired_vs_neutral"]=b
            m["by_side"]={side:score_positive({r["id"]:r["label"] for r in selected if r["side"]==side},
                    {r["id"]:p[r["id"]] for r in selected if r["side"]==side}) for side in ("A","B")}
            # Explicit calibration diagnostic on valid predictions.
            pairs=[(p[i],labels[i]) for i in labels if p[i] is not None]
            bins=[]
            for j in range(5):
                v=[(a,b) for a,b in pairs if j/5<=a<(j+1)/5 or (j==4 and a==1)]
                if v: bins.append({"bin":j,"n":len(v),"mean_probability":sum(a for a,b in v)/len(v),"observed_rate":sum(b for a,b in v)/len(v)})
            m["ece_5_bins"]=sum(x["n"]*abs(x["mean_probability"]-x["observed_rate"]) for x in bins)/len(pairs)
            m["calibration_bins"]=bins
            results[name]=m
        contrasts={name:paired_positive_intervals(labels,arms["text_voice"],arms[name],people,resamples=1000,seed=52)
                  for name in ("text","voice","nuisance_only")}
        result["modes"][mode]={"n":len(labels),"speakers":len(set(people.values())),"metrics":results,"fusion_minus":contrasts}
    dump(dest,result)
    for mode,v in result["modes"].items():
        print(mode,v["n"],v["speakers"])
        for arm,m in v["metrics"].items(): print(arm,"n",m["n"],"valid",m["valid"],"AUC",m["roc_auc"],"Brier",m["brier"],"precision",m["precision"],"recall",m["recall"],"FPR",m["false_positive_rate"],"acc",m["accuracy_decided"])

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="cmd",required=True)
    for name,parameters in (("prepare",("data","out","keydir")),("infer",("out","dest")),("score",("out","keydir","preds","dest"))):
        s=sub.add_parser(name)
        for x in parameters:s.add_argument(x,type=Path)
    a=p.parse_args()
    globals()[a.cmd](**{k:v for k,v in vars(a).items() if k!="cmd"})
if __name__=="__main__":main()
