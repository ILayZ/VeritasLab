"""Validate explicitly scripted annotations; no footage or factuality inference.

Only local metadata is read. An authorized_local record declares its provenance;
this module cannot establish legal authorization or independently verify reviews.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from veritaslab.ekman_catalog import validate_catalog
from veritaslab.face_features import canonical, digest, read_jsonl, sha

SCHEMA_VERSION = 1
CATALOG_VERSION = "1.0.0"
SPLITS = ("fit", "calibration", "evaluation")
KINDS = ("synthetic", "authorized_local")
CUE_STATES = ("present", "absent", "unknown")
NARRATIVE_STATES = ("true", "false", "unknown")
REVIEWS = ("reviewed", "disputed", "unreviewed")
ROW_FIELDS = {"schema_version", "id", "domain", "source_kind", "episode_id", "scene_id",
              "event_id", "actor_id", "character_id", "split", "timebase", "start_ms", "end_ms",
              "question_context", "observations", "narrative"}
TIMEBASE_FIELDS = {"unit", "origin", "media_sha256", "duration_ms"}
QUESTION_FIELDS = {"status", "start_ms", "end_ms", "evidence_ref"}
CUE_FIELDS = {"technique_id", "cue_id", "start_ms", "end_ms", "action_units", "status",
              "review_status", "reviewer_ids", "votes", "evidence_ref"}
NARRATIVE_FIELDS = {"intended_veracity", "review_status", "reviewer_ids", "votes", "evidence_ref"}
VOTE_FIELDS = {"reviewer_id", "label"}
CUE_VOTE_FIELDS = VOTE_FIELDS | {"action_units", "start_ms", "end_ms"}
AU = re.compile(r"AU(?:0[1-9]|[1-9][0-9])[LR]?")
ID = re.compile(r"(?:SYNTHETIC|SCRIPTED)_[A-Z0-9][A-Z0-9_-]{0,95}")
MAX_TIMESTAMP_MS = 7 * 24 * 60 * 60 * 1000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(row, fields, label):
    require(isinstance(row, dict) and set(row) == fields, f"{label}: unexpected fields")


def opaque_id(value, kind):
    return (isinstance(value, str) and ID.fullmatch(value) is not None
            and value.startswith("SYNTHETIC_" if kind == "synthetic" else "SCRIPTED_"))


def interval(start, end, lower, upper):
    return (type(start) is int and type(end) is int and lower <= start < end <= upper)


def supported_aus(value):
    return (isinstance(value, list) and all(isinstance(x, str) and AU.fullmatch(x) for x in value)
            and len(value) == len(set(value)) and value == sorted(value))


def _load_catalog_with_digest(path: Path) -> tuple[set[str], str]:
    # Validate exactly the bytes whose digest is reported; avoid a second read.
    # Reuse the upstream schema rather than trusting a version string and IDs.
    def strict_pairs(pairs):
        result = {}
        for k, v in pairs:
            require(k not in result, "catalog: duplicate JSON key")
            result[k] = v
        return result
    def nonfinite(_):
        raise ValueError("catalog: nonfinite JSON value")
    raw = path.read_bytes()
    value = json.loads(raw.decode("utf-8"), object_pairs_hook=strict_pairs,
                       parse_constant=nonfinite)
    require(isinstance(value, dict) and value.get("catalog_version") == CATALOG_VERSION,
            "unsupported catalog version")
    validate_catalog(value)
    return {entry["technique_id"] for entry in value["techniques"]}, hashlib.sha256(raw).hexdigest()


def load_catalog(path: Path) -> set[str]:
    """Return IDs from the complete validated frozen-version catalog."""
    ids, _ = _load_catalog_with_digest(path)
    return ids


def _review(record, label_key, states, kind, *, cue, scene_bounds=None):
    label = record[label_key]
    review = record["review_status"]
    require(label in states and review in REVIEWS, "invalid label or review state")
    ids = record["reviewer_ids"]
    votes = record["votes"]
    require(isinstance(ids, list) and all(opaque_id(v, kind) for v in ids)
            and len(ids) == len(set(ids)) and ids == sorted(ids), "invalid reviewer IDs")
    require(isinstance(votes, list) and len(votes) == len(ids), "review votes/IDs mismatch")
    opinions = []
    for vote, reviewer in zip(votes, ids, strict=True):
        exact(vote, CUE_VOTE_FIELDS if cue else VOTE_FIELDS, "review vote")
        require(vote["reviewer_id"] == reviewer and vote["label"] in states, "invalid vote")
        aus = vote["action_units"] if cue else []
        require(supported_aus(aus) and (vote["label"] == "present" or not aus), "invalid vote AUs")
        if cue:
            require(interval(vote["start_ms"], vote["end_ms"], *scene_bounds), "review vote span outside scene")
            opinions.append((vote["label"], tuple(aus), vote["start_ms"], vote["end_ms"]))
        else:
            opinions.append((vote["label"], tuple(aus)))
    aus = record["action_units"] if cue else []
    require(supported_aus(aus) and (label == "present" or not aus), "invalid labeled action units")
    ref = record["evidence_ref"]
    require(ref is None or opaque_id(ref, kind), "invalid evidence reference")
    expected = (label, tuple(aus), record["start_ms"], record["end_ms"]) if cue else (label, tuple(aus))
    if review == "reviewed":
        require(len(ids) >= 2 and len(set(opinions)) == 1 and opinions[0] == expected
                and ref is not None, "reviewed label requires two agreeing reviewer votes and evidence")
    elif review == "disputed":
        require(len(ids) >= 2 and len(set(opinions)) > 1 and label == "unknown" and not aus,
                "disagreement must remain unknown until adjudicated")
    else:
        require(label == "unknown" and not aus and len(ids) < 2,
                "unreviewed labels cannot be scored")


def validate_annotations(rows: list[dict], catalog_ids: set[str]) -> dict:
    require(isinstance(rows, list) and bool(rows), "empty annotations")
    require(isinstance(catalog_ids, set) and bool(catalog_ids), "empty catalog")
    identifiers = set()
    cue_identifiers = set()
    groups = {name: {} for name in ("episode_id", "scene_id", "event_id", "actor_id", "character_id",
                                     "media_sha256")}
    intervals = defaultdict(list)
    source_metadata = {}
    counts = Counter()
    coverage = Counter()
    kinds = set()
    for row in rows:
        exact(row, ROW_FIELDS, "scripted scene")
        require(type(row["schema_version"]) is int and row["schema_version"] == SCHEMA_VERSION
                and row["domain"] == "scripted" and row["source_kind"] in KINDS,
                "only declared scripted scenes are supported")
        kind = row["source_kind"]
        kinds.add(kind)
        require(len(kinds) == 1, "do not mix synthetic and authorized recordings in one intake")
        for name in ("id", "episode_id", "scene_id", "event_id", "actor_id", "character_id"):
            require(opaque_id(row[name], kind), f"invalid pseudonymous {name}")
        require(row["id"] not in identifiers, "duplicate scene-case ID")
        identifiers.add(row["id"])
        require(row["split"] in SPLITS, "invalid scripted partition")
        tb = row["timebase"]
        exact(tb, TIMEBASE_FIELDS, "timebase")
        require(tb["unit"] == "ms" and tb["origin"] == "episode_start"
                and sha(tb["media_sha256"]) and type(tb["duration_ms"]) is int
                and 0 < tb["duration_ms"] <= MAX_TIMESTAMP_MS, "invalid episode timebase")
        require(interval(row["start_ms"], row["end_ms"], 0, tb["duration_ms"]), "invalid scene interval")
        mhash = tb["media_sha256"]
        meta = (row["episode_id"], tb["duration_ms"])
        require(source_metadata.setdefault(mhash, meta) == meta, "inconsistent source episode/timebase")
        for name, mapping in groups.items():
            value = mhash if name == "media_sha256" else row[name]
            require(mapping.setdefault(value, row["split"]) == row["split"], f"cross-split {name} leakage")
        intervals[(mhash, row["actor_id"])].append((row["start_ms"], row["end_ms"]))
        question = row["question_context"]
        exact(question, QUESTION_FIELDS, "question context")
        require(question["status"] in ("reviewed", "unknown", "not_applicable"), "unsupported question status")
        if question["status"] == "reviewed":
            require(interval(question["start_ms"], question["end_ms"], 0, row["start_ms"])
                    and opaque_id(question["evidence_ref"], kind), "invalid preceding question range/evidence")
        else:
            require(all(question[k] is None for k in ("start_ms", "end_ms", "evidence_ref")),
                    "unknown/nonapplicable question must not assert timings/evidence")
        require(isinstance(row["observations"], list), "observations must be an array")
        local_cues = defaultdict(list)
        for cue in row["observations"]:
            exact(cue, CUE_FIELDS, "observation")
            require(isinstance(cue["technique_id"], str) and cue["technique_id"] in catalog_ids,
                    "unknown catalog technique")
            require(opaque_id(cue["cue_id"], kind) and cue["cue_id"] not in cue_identifiers,
                    "invalid/duplicate cue ID")
            cue_identifiers.add(cue["cue_id"])
            require(interval(cue["start_ms"], cue["end_ms"], row["start_ms"], row["end_ms"]),
                    "cue range outside scene")
            local_cues[cue["technique_id"]].append((cue["start_ms"], cue["end_ms"]))
            _review(cue, "status", CUE_STATES, kind, cue=True,
                    scene_bounds=(row["start_ms"], row["end_ms"]))
            coverage[(cue["review_status"], cue["status"])] += 1
        _reject_overlap(local_cues, "overlapping windows for same technique")
        narrative = row["narrative"]
        exact(narrative, NARRATIVE_FIELDS, "narrative label")
        _review(narrative, "intended_veracity", NARRATIVE_STATES, kind, cue=False)
        counts[row["split"]] += 1
    _reject_overlap(intervals, "overlapping same-source same-actor scene windows")
    eligible = coverage[("reviewed", "present")] + coverage[("reviewed", "absent")]
    return {"schema_version": SCHEMA_VERSION, "domain": "scripted", "source_kind": next(iter(kinds)),
            "cases": len(rows), "partitions": {s: counts[s] for s in SPLITS},
            "actors": len(groups["actor_id"]), "episodes": len(groups["episode_id"]),
            "observations": len(cue_identifiers), "reviewed_decisive_observations": eligible,
            "observation_counts": {f"{r}:{l}": coverage[r, l] for r in REVIEWS for l in CUE_STATES},
            "real_factuality_eligible": 0,
            "limitations": "Declared scripted context only; validation does not certify reviewers or source rights."}


def _reject_overlap(groups, message):
    for windows in groups.values():
        end = -1
        for start, stop in sorted(windows):
            require(start >= end, message)
            end = stop


def observable_export(rows, catalog_ids):
    """Only consensus-reviewed observable cue labels; never export narrative labels."""
    validate_annotations(rows, catalog_ids)
    result = []
    for row in rows:
        for cue in row["observations"]:
            if cue["review_status"] == "reviewed" and cue["status"] != "unknown":
                result.append({"id": cue["cue_id"], "case_id": row["id"],
                               "domain": "scripted", "source_kind": row["source_kind"],
                               "endpoint": "scripted_observation", "real_factuality_eligible": False,
                               "split": row["split"], "actor_id": row["actor_id"],
                               "character_id": row["character_id"], "episode_id": row["episode_id"],
                               "event_id": row["event_id"], "media_sha256": row["timebase"]["media_sha256"],
                               "start_ms": cue["start_ms"], "end_ms": cue["end_ms"],
                               "technique_id": cue["technique_id"], "status": cue["status"],
                               "action_units": cue["action_units"]})
    return sorted(result, key=lambda x: x["id"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog", type=Path, required=True)
    p.add_argument("--annotations", type=Path, required=True)
    p.add_argument("--observable-export", type=Path,
                   help="New private output file and .manifest.json sidecar; excludes narrative labels")
    p.add_argument("--authorized-local-copy", action="store_true",
                   help="Declare that non-synthetic metadata is from footage already authorized for local use")
    args = p.parse_args()
    try:
        rows = read_jsonl(args.annotations)
        ids, catalog_digest = _load_catalog_with_digest(args.catalog)
        report = validate_annotations(rows, ids)
        require(report["source_kind"] == "synthetic" or args.authorized_local_copy,
                "authorized_local input requires explicit --authorized-local-copy declaration")
        report["input_sha256"] = {"catalog": catalog_digest, "annotations": digest(args.annotations)}
        if args.observable_export:
            data = "".join(canonical(r)+"\n" for r in observable_export(rows, ids))
            report["observable_export_sha256"] = hashlib.sha256(data.encode("utf-8")).hexdigest()
            manifest = args.observable_export.with_name(args.observable_export.name + ".manifest.json")
            # Open both exclusively; if a sidecar collision or failed write occurs,
            # remove only files created by this invocation, not existing artifacts.
            created = []
            try:
                with args.observable_export.open("x", encoding="utf-8", newline="") as f:
                    created.append(args.observable_export)
                    with manifest.open("x", encoding="utf-8", newline="") as m:
                        created.append(manifest)
                        f.write(data)
                        m.write(json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n")
            except (OSError, ValueError):
                for path in reversed(created):
                    path.unlink(missing_ok=True)
                raise
    except (ValueError, OSError, TypeError) as exc:
        p.error(str(exc))
    print(json.dumps(report, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
