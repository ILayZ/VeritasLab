"""Publish only aggregate counts and macro metrics from the pinned private report."""
import argparse
import hashlib
import json
from pathlib import Path

PRIVATE_REPORT_SHA256 = "35d4bdc83a7933210b73c2217f4642a5c12ca1221c5be637474ac3ba78896048"
MODELS = ("catboost", "forest", "logistic")
ARMS = ("centered_fusion", "full_fusion", "restricted_fusion", "restricted_text", "restricted_voice")
SCALARS = ("roc_auc", "brier", "precision", "recall", "false_positive_rate",
           "coverage", "valid_coverage", "raw_roc_auc")
INTERVALS = ("auc_ci95", "brier_ci95")
COUNT_FIELDS = ("planned", "prior_eligible", "shared_eligible", "shared_speakers")


def project(data):
    digest = hashlib.sha256(data).hexdigest()
    if digest != PRIVATE_REPORT_SHA256:
        raise ValueError("Frozen private report digest mismatch")
    report = json.loads(data)
    names = [f"{m}/{a}" for m in MODELS for a in ARMS] + ["neutral"]
    # Explicit field allowlist, including only aggregate measures, not private rows.
    macro = {}
    for name in names:
        fields = SCALARS + INTERVALS
        if name != "neutral":
            fields += ("paired_auc_delta_vs_full", "paired_auc_delta_ci95")
        macro[name] = {field: report["macro"][name][field] for field in fields}
    counts = {
        str(q): {split: {field: report["folds"][str(q)]["counts"][split][field]
                         for field in COUNT_FIELDS}
                 for split in ("fit", "cal", "test")}
        for q in range(1, 5)
    }
    return {
        "scope": "Aggregate projection of the original exposed-test diagnostic; no new model fits.",
        "source_report_sha256": digest,
        "protocol_sha256": report["protocol_sha256"],
        "private_prediction_sha256": report["private_prediction_sha256"],
        "counts": counts,
        "macro": macro,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_report", type=Path)
    p = parser.parse_args()
    print(json.dumps(project(p.private_report.read_bytes()), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
