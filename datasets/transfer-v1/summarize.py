"""Compact reproducible projection of a local EVAL-04 synthetic report."""
import hashlib
import json
from pathlib import Path
import sys


def summarize(path):
    p=Path(path); source=p.read_bytes();r=json.loads(source)
    if r["protocol"]["dataset_kind"] != "synthetic_only":
        raise ValueError("only declared synthetic reports supported")
    result={"full_report_sha256":hashlib.sha256(source).hexdigest(),"inputs_sha256":r["inputs_sha256"],
            "implementation_sha256":r["implementation_sha256"],"protocol":r["protocol"],"real_studies":r["real_studies"],"domains":{}}
    for domain,v in r["domains"].items():
        q={k:v[k] for k in ("planned","matched","eligible_speakers","exclusion_reasons",
                            "planned_ids_sha256","matched_ids_sha256","paired_contrasts")}
        q["arms"]={}
        for arm,a in v["arms"].items():
            m=a["all_test_metrics"];raw=a["raw_all_test_metrics"];fit=r["arms"][arm]
            metrics={k:m[k] for k in ("brier","roc_auc","precision","recall","false_positive_rate",
                                      "accuracy_decided","coverage","valid_coverage")}
            metrics.update(ece_5_bins=m["calibration"]["ece_5_bins"],raw_brier=raw["brier"],
                           predictions_sha256=a["predictions_sha256"],raw_predictions_sha256=a["raw_predictions_sha256"],
                           model_sha256=fit["model_sha256"],
                           unique_fit_count=fit["fit_receipts"]["unique_fit_count"],
                           unique_fit_ids_sha256=fit["fit_receipts"]["unique_fit_ids_sha256"],
                           stage_unique_fit_counts=[s["unique_fit_count"] for s in fit["fit_receipts"]["stages"]],
                           nuisance_counterfactuals={
                               k:{i:z[i] for i in ("mean_abs_probability_delta","decision_changes","delta_brier")}
                               for k,z in a["nuisance_counterfactuals"].items()})
            q["arms"][arm]=metrics
        result["domains"][domain]=q
    return result


if __name__ == "__main__":
    if len(sys.argv)!=2:
        raise SystemExit("usage: summarize.py SYNTHETIC_REPORT_JSON")
    print(json.dumps(summarize(sys.argv[1]),sort_keys=True,separators=(",",":"),allow_nan=False))
