"""Descriptive post-pilot fit-only paired direction audit; no selection or test key."""
import argparse
from collections import defaultdict
from pathlib import Path
from scipy.stats import binomtest
from run import prior, sha, load, dump, verify, PROTOCOL

def audit(fit_path):
    verify(sha(fit_path)==PROTOCOL["input_sha256"]["fit"],"Fit digest mismatch")
    rows=[r for r in load(fit_path) if r["features"] is not None]
    old=prior()
    columns=old.TEXT+old.VOICE
    groups=defaultdict(dict)
    for r in rows:
        k=(r["question"],r["speaker"])
        verify(r["label"] not in groups[k],"Duplicate condition")
        groups[k][r["label"]]=r["features"]
    pairs={q:[p for (n,_),p in groups.items() if n==q and len(p)==2] for q in range(1,5)}
    results={}
    alpha=.05/(4*len(columns))
    for name in columns:
        effects=[]; pvalues=[]
        for q,paired in pairs.items():
            differences=[p[1][name]-p[0][name] for p in paired]
            positive=sum(d>0 for d in differences); negative=sum(d<0 for d in differences)
            effects.append((positive+.5*(len(differences)-positive-negative))/len(differences))
            pvalues.append(float(binomtest(positive,positive+negative,.5).pvalue) if positive+negative else 1.)
        stable=all(e>.5 for e in effects) or all(e<.5 for e in effects)
        significant=all(p<alpha for p in pvalues)
        results[name]={"paired_direction_effect":effects,"two_sided_sign_p":pvalues,
                       "stable_direction":stable,"all_questions_significant":significant}
    return {"fit_rows":len(rows),"fit_speakers":len({r["speaker"] for r in rows}),
            "paired_speaker_counts":{q:len(p) for q,p in pairs.items()},"bonferroni_alpha":alpha,
            "stable_direction_count":sum(r["stable_direction"] for r in results.values()),
            "stable_and_significant_count":sum(r["stable_direction"] and r["all_questions_significant"] for r in results.values()),
            "significant_direction_flip":[k for k,r in results.items() if not r["stable_direction"] and r["all_questions_significant"]],
            "features":results}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("fit_path",type=Path);p.add_argument("output_path",type=Path)
    a=p.parse_args()
    dump(a.output_path,audit(a.fit_path))
