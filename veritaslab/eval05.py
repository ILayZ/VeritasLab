"""Reproduce the public, deliberately blocked cross-corpus compatibility audit.

This is inventory tooling, not an inference program. It accepts no private rows,
features, predictions or label keys. A future real transfer requires a new
reviewed, versioned protocol and separate authorized private implementation.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "experiments/eval05/v1/compatibility.json"
# Version-specific snapshot lock; later dates need their own reviewed protocol.
SNAPSHOT_V1 = "2026-12-24"
EVIDENCE_SOURCE_COMMIT_V1 = "d05e8536efe81ccef972afdc891b2a1d183a3ae1"
CORPORA = (
    "i3d_v2", "mu3d", "polly", "decepticon", "box_of_lies",
    "real_life_trial", "independent_panel",
)
FAMILIES = {
    "i3d_v2": "instructed_condition", "mu3d": "instructed_condition",
    "polly": "factual_support_candidate", "decepticon": "factual_support_candidate",
    "box_of_lies": "game_description", "real_life_trial": "trial_outcome_proxy",
    "independent_panel": "factual_support_candidate",
}
UNITS = (
    "planned_response", "archive_metadata_row", "reported_statement", "annotation_round",
    "archive_clip", "reviewed_claim_group",
)
MODALITIES = ("text", "voice", "face")
CHANNEL_STATES = (
    "feature_table", "annotation_only", "private_candidate_unreviewed",
    "reported_not_obtained", "unavailable",
)
BLOCKERS = (
    "authorization", "no_recordings", "no_manifest", "label_mapping",
    "pair_mapping", "language_harmonization", "question_context",
    "feature_contract", "face_unavailable", "alignment_review",
    "independent_evidence", "cross_corpus_disjointness", "unseen_target",
    "source_fit_freeze", "target_cohort_freeze",
)
LOCAL_FILES = (
    "experiments/eval03/external-screen/polly-screen.json",
    "experiments/box-of-lies/official-v1-inventory.json",
    "datasets/mu3d-v1/README.md",
    "experiments/eval03/v1/README.md",
    "datasets/transfer-v1/README.md",
)
SHA_RE = re.compile(r"[0-9a-f]{64}")
REF_RE = re.compile(r"https://(?:github\.com/ILayZ/VeritasLab/(?:issues|pull)/[0-9]+(?:#[a-z0-9-]+)?|"
                    r"doi\.org/[A-Za-z0-9./_-]+|www\.mbolonkin\.info/research/polly/|"
                    r"sc\.lib\.miamioh\.edu/items/[0-9a-f-]+|"
                    r"lit\.eecs\.umich\.edu/deceptiondetection/|"
                    r"aclanthology\.org/N19-1175/)")
ALLOWED_HASH_NAMES = {
    "i3d_csv_bundle", "i3d_protocol", "i3d_pilot_report", "i3d_pair_protocol", "i3d_pair_manifest",
    "i3d_pair_report", "i3d_pair_public_report", "i3d_question_report", "i3d_face_report",
    "polly_csv", "polly_transcripts", "polly_video_central_directory",
    "box_annotation_zip", "mu3d_agreement", "panel_manifest", "panel_public_report",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def strict_pairs(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, "duplicate JSON key")
        out[key] = value
    return out


def reject_constant(_):
    raise ValueError("nonfinite JSON constant")


def keys(value, expected, message):
    require(type(value) is dict and set(value) == set(expected), message)


def count(value):
    return type(value) is int and value >= 0


def note(value):
    return isinstance(value, str) and 0 < len(value) <= 500 and value == value.strip() and not any(
        c in value for c in ("\n", "\r", "\t")
    )


def is_sha(value):
    return isinstance(value, str) and SHA_RE.fullmatch(value) is not None


def read_matrix(path):
    data = Path(path).read_bytes()
    obj = json.loads(data, object_pairs_hook=strict_pairs, parse_constant=reject_constant)
    return obj, hashlib.sha256(data).hexdigest()


def validate_matrix(obj):
    """Validate locked public aggregate schema; never interpret an input as ready.

    The lock is intentional: this snapshot contains no authorized independent
    target cohort. A future protocol must be separately reviewed rather than
    turning this inventory into an execution authorization by editing a flag.
    """
    keys(obj, ("schema_version", "snapshot", "scope", "local_evidence_sha256", "input_sha256", "corpora"),
         "unknown or missing matrix fields")
    require(type(obj["schema_version"]) is int and obj["schema_version"] == 1, "unsupported version")
    require(obj["snapshot"] == SNAPSHOT_V1, "unexpected snapshot date")
    require(obj["scope"] == "blocked_public_inventory_no_inference", "scope must remain blocked")
    local = obj["local_evidence_sha256"]
    keys(local, LOCAL_FILES, "local evidence set must be pinned")
    require(all(is_sha(v) for v in local.values()), "invalid local evidence digest")
    hashes = obj["input_sha256"]
    require(type(hashes) is dict and set(hashes) <= ALLOWED_HASH_NAMES and hashes
            and all(is_sha(v) for v in hashes.values()), "invalid input digest inventory")
    for required in ("i3d_pair_manifest", "i3d_pair_protocol", "polly_csv", "polly_transcripts",
                     "polly_video_central_directory", "box_annotation_zip", "mu3d_agreement", "panel_manifest",
                     "i3d_pair_public_report", "i3d_question_report", "i3d_face_report", "panel_public_report"):
        require(required in hashes, "required input digest missing")

    rows = obj["corpora"]
    require(type(rows) is list and len(rows) == len(CORPORA), "exact corpus inventory required")
    require(all(type(row) is dict for row in rows), "invalid corpus record")
    require([row.get("id") for row in rows] == list(CORPORA), "unexpected corpus order or identity")
    for row in rows:
        keys(row, ("id", "endpoint_family", "label_basis", "pair_definition", "question_context",
                   "languages", "modalities", "inventory", "blockers", "references"),
             "unexpected corpus record fields")
        corpus = row["id"]
        require(row["endpoint_family"] == FAMILIES[corpus], "endpoint family mismatch")
        for field in ("label_basis", "pair_definition", "question_context"):
            require(note(row[field]), "invalid compatibility description")
        langs = row["languages"]
        keys(langs, ("codes", "limits"), "language status required")
        require(type(langs["codes"]) is list and all(re.fullmatch(r"[a-z]{2,3}", s) is not None
                for s in langs["codes"] if isinstance(s, str))
                and all(isinstance(s, str) for s in langs["codes"])
                and len(set(langs["codes"])) == len(langs["codes"]) and note(langs["limits"]),
                "invalid language record")
        mod = row["modalities"]
        keys(mod, MODALITIES, "all channels must declare availability")
        for channel in mod.values():
            keys(channel, ("availability", "feature_contract"), "invalid modality record")
            require(channel["availability"] in CHANNEL_STATES and note(channel["feature_contract"]),
                    "invalid modality availability")
        inv = row["inventory"]
        keys(inv, ("units", "unit_type", "speakers", "basis", "authorized_recordings",
                   "strict_eligible_speakers", "strict_eligible_pairs", "pair_counts"),
             "invalid aggregate inventory fields")
        require(inv["unit_type"] in UNITS and count(inv["units"]) and count(inv["speakers"])
                and inv["basis"] in ("observed", "reported", "observed_candidate")
                and count(inv["authorized_recordings"]), "invalid aggregate count")
        require(type(inv["strict_eligible_speakers"]) is int and inv["strict_eligible_speakers"] == 0
                and type(inv["strict_eligible_pairs"]) is int and inv["strict_eligible_pairs"] == 0,
                "snapshot locked: strict eligibility must remain zero")
        pairs = inv["pair_counts"]
        if corpus == "i3d_v2":
            keys(pairs, ("fit", "calibration", "exposed_test"), "I3D pair counts required")
            plan = {"fit": 400, "calibration": 120, "exposed_test": 264}
            for split, expected in plan.items():
                entry = pairs[split]
                keys(entry, ("planned", "complete_by_question", "planned_speakers", "complete_speakers"), "invalid pair count entry")
                require(type(entry["planned"]) is int and entry["planned"] == expected
                        and isinstance(entry["complete_by_question"], list)
                        and len(entry["complete_by_question"]) == 4
                        and all(count(v) and v <= expected // 4 for v in entry["complete_by_question"])
                        and type(entry["planned_speakers"]) is int
                        and entry["planned_speakers"] == expected // 4,
                        "invalid pair coverage")
                complete_speakers = entry["complete_speakers"]
                require(complete_speakers is None or
                        (count(complete_speakers) and max(entry["complete_by_question"]) <= complete_speakers <=
                         min(entry["planned_speakers"], sum(entry["complete_by_question"]))),
                        "invalid complete-pair speaker coverage")
                if split == "exposed_test":
                    require(complete_speakers == 65, "frozen exposed-test pair speaker count missing or changed")
        else:
            require(pairs is None, "no verified same-question pair coverage for this corpus")
        require(type(row["blockers"]) is list and len(row["blockers"]) > 0
                and all(isinstance(s, str) and s in BLOCKERS for s in row["blockers"])
                and len(set(row["blockers"])) == len(row["blockers"]), "invalid blocker inventory")
        require({"cross_corpus_disjointness", "source_fit_freeze", "target_cohort_freeze"} <= set(row["blockers"]),
                "no real source/target freeze or cross-corpus disjointness in this snapshot")
        refs = row["references"]
        require(type(refs) is list and refs and all(isinstance(s, str) and REF_RE.fullmatch(s) is not None for s in refs),
                "only public project and dataset reference URLs allowed")
    return obj


def verify_local_evidence(obj, root=ROOT):
    for rel in LOCAL_FILES:
        observed = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        require(observed == obj["local_evidence_sha256"][rel], "pinned aggregate evidence changed: " + rel)


def summarize(obj, matrix_sha256):
    """Generate exhaustive directed audit, not a transfer plan or result."""
    validate_matrix(obj)
    require(is_sha(matrix_sha256), "invalid matrix digest")
    rows = {r["id"]: r for r in obj["corpora"]}
    directions = []
    for source, target in itertools.permutations(CORPORA, 2):
        s, t = rows[source], rows[target]
        same_family = s["endpoint_family"] == t["endpoint_family"]
        # Family agreement is only a possible research direction: endpoint sense,
        # pairing, task, language, modality and provenance still require review.
        blockers = sorted(set(s["blockers"]) | set(t["blockers"]))
        if not same_family:
            blockers = ["incompatible_endpoint_family"] + blockers
        directions.append({
            "source": source, "target": target,
            "potential_same_family_future": same_family,
            "shared_declared_language_codes": sorted(set(s["languages"]["codes"]) & set(t["languages"]["codes"])),
            "shared_verified_feature_contracts": [],
            "strict_external_target_speakers": 0,
            "status": "BLOCKED", "blockers": blockers,
        })

    result_inventory = {}
    for corpus, row in rows.items():
        inv = row["inventory"]
        pair_counts = inv["pair_counts"]
        result_inventory[corpus] = {
            "units": inv["units"], "unit_type": inv["unit_type"], "speakers": inv["speakers"],
            "basis": inv["basis"], "authorized_recordings": inv["authorized_recordings"],
            "strict_eligible_speakers": 0, "strict_eligible_pairs": 0,
            "i3d_complete_pair_coverage": None if pair_counts is None else {
                split: {"planned": data["planned"], "complete": sum(data["complete_by_question"]),
                        "missing": data["planned"] - sum(data["complete_by_question"]),
                        "complete_by_question": data["complete_by_question"],
                        "planned_speakers": data["planned_speakers"],
                        "complete_speakers": data["complete_speakers"]}
                for split, data in pair_counts.items()
            },
        }
    return {
        "schema_version": 1, "snapshot": obj["snapshot"], "matrix_sha256": matrix_sha256,
        "local_evidence_sha256": obj["local_evidence_sha256"],
        "input_sha256": obj["input_sha256"],
        "status": "BLOCKED_NO_ELIGIBLE_TRANSFER",
        "freeze_state": "NOT_FROZEN_NO_COMPATIBLE_DIRECTION",
        "target_label_keys_opened_by_this_audit": 0,
        "training_runs": 0, "inference_runs": 0,
        "directions_total": len(directions),
        "potential_same_family_future": sum(d["potential_same_family_future"] for d in directions),
        "eligible_transfer_directions": 0, "evaluated_transfer_directions": 0,
        "external_metrics": None,
        "corpus_inventory": result_inventory, "directions": directions,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, default=DEFAULT)
    parser.add_argument("--evidence-root", type=Path, default=ROOT,
                        help="Directory holding the five pinned v1 public evidence files; every digest still checked")
    args = parser.parse_args()
    try:
        matrix, sha = read_matrix(args.matrix)
        validate_matrix(matrix)
        verify_local_evidence(matrix, root=args.evidence_root)
        result = summarize(matrix, sha)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"inventory rejected: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
