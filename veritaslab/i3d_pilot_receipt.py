"""Aggregate-only metadata for the I3D pilot; requires no model dependencies."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

METRIC_DEFINITIONS = {
    "positive": "author-assigned deceptive narrative condition (label 1)",
    "threshold": "p_positive > 0.5 flags positive; p_positive < 0.5 clears; 0.5 abstains",
    "precision": "TP / (TP + FP), conditional on flagged predictions",
    "recall": "TP / all planned positives, including abstentions and missing or invalid forecasts",
    "false_positive_rate": "FP / all planned negatives, including abstentions and missing or invalid forecasts",
    "confusion_decided": "TP, FP, TN, FN only for decided cases; abstentions and missing or invalid forecasts excluded",
    "accuracy_decided": "(TP + TN) / all decided cases",
    "brier": "mean squared probability error over valid forecasts, including probability 0.5",
    "roc_auc": "pairwise ranking over valid forecasts, including ties at probability 0.5",
}


def load_verified_blind(blind_dir: Path, audit: dict) -> dict:
    """Load exact frozen partitions; reject any mismatch before reporting."""
    rows = {}
    for split in ("fit", "cal", "test"):
        data = (blind_dir / f"{split}.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != audit["blind_sha256"][split]:
            raise ValueError(f"modified frozen input: {split}")
        rows[split] = json.loads(data)
    return rows


def metadata(rows: dict) -> dict:
    """Report support of the same filters used for fitting/calibration."""
    support = {}
    for mode in ("all_questions", "heldout_q4"):
        support[mode] = {}
        for split in ("fit", "cal"):
            planned = [r for r in rows[split] if mode == "all_questions" or r["question"] != 4]
            eligible = [r for r in planned if r["features"] is not None]
            support[mode][split] = {
                "planned_rows": len(planned),
                "eligible_rows": len(eligible),
                "planned_speakers": len({r["speaker"] for r in planned}),
                "eligible_speakers": len({r["speaker"] for r in eligible}),
            }
    return {
        "metric_definitions": dict(METRIC_DEFINITIONS),
        "fit_calibration_support": support,
    }


def archive_metadata(archive: Path, blind_dir: Path) -> dict:
    """Bind the supplemental receipt to the historical report's exact bytes."""
    report_bytes = archive.read_bytes()
    report = json.loads(report_bytes)
    audit = json.loads((blind_dir / "audit.json").read_text())
    if report["audit"] != audit:
        raise ValueError("archive audit does not match prepared blind audit")
    rows = load_verified_blind(blind_dir, audit)
    return {
        "schema_version": 1,
        "archive_report_sha256": hashlib.sha256(report_bytes).hexdigest(),
        "blind_sha256": audit["blind_sha256"],
        **metadata(rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_report", type=Path)
    parser.add_argument("blind_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(archive_metadata(args.archive_report, args.blind_dir),
                     sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
