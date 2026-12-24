"""Private offline intake of reviewed, normalized Box of Lies annotations."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import hmac
import json
import os
import re
from pathlib import Path
import tempfile
import unicodedata
import xml.etree.ElementTree as ET
import zipfile

SCHEMA = "veritaslab.box-of-lies.v1"
ENDPOINT = "game_object_description"
ROLES = {"host", "guest"}
KINDS = {"question", "description", "answer", "other", "guess", "reveal"}
LABELS = {"truthful", "deceptive", "ambiguous", "unknown"}
REVIEW = {"reviewed", "unreviewed", "ambiguous"}
ROUND_REVIEW = {"verified", "unverified", "ambiguous"}


def fields(row, expected, what):
    if not isinstance(row, dict) or set(row) != set(expected.split()):
        raise ValueError(f"{what}: unexpected/missing fields")


def token(value, what):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{what}: empty or invalid text")
    return value


def optional_text(value, what):
    return None if value is None else token(value, what)


def integer(value, what, minimum=None):
    if type(value) is not int or (minimum is not None and value < minimum):
        raise ValueError(f"{what}: invalid integer")
    return value


def enum(value, choices, what):
    if not isinstance(value, str) or value not in choices:
        raise ValueError(f"{what}: invalid choice")
    return value


def series(value, what):
    if not isinstance(value, list):
        raise ValueError(f"{what}: expected list")
    return value


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pseudonym(key, scope, *parts):
    message = json.dumps([scope, *parts], ensure_ascii=True, separators=(",", ":")).encode()
    return f"bol-{scope}-" + hmac.new(key, message, hashlib.sha256).hexdigest()


def private_path(path):
    """Refuse any path within a Git working tree (also follows symlinks)."""
    path = path.resolve()
    if any((p / ".git").is_file() or (p / ".git/HEAD").exists() for p in (path, *path.parents)):
        raise ValueError("Keep all Box of Lies intake and outputs outside Git working trees")
    return path


def parse_json(path):
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError("Duplicate JSON field")
            result[k] = v
        return result

    def reject_constant(_):
        raise ValueError("Non-finite JSON value")

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=pairs,
                      parse_constant=reject_constant)


def components(episodes):
    # All participants, including the listener, are part of a recording.
    # A recurrent host links episodes even when only guest targets are scored.
    parents = {e["episode_id"]: e["episode_id"] for e in episodes}

    def root(x):
        while parents[x] != x:
            parents[x] = parents[parents[x]]
            x = parents[x]
        return x

    seen = {}
    for e in sorted(episodes, key=lambda x: x["episode_id"]):
        eid = e["episode_id"]
        for s in e["participants"]:
            if s in seen:
                a, b = root(eid), root(seen[s])
                if a != b:
                    parents[max(a, b)] = min(a, b)
            else:
                seen[s] = eid
    return {eid: root(eid) for eid in parents}


def split_groups(groups, seed):
    """Unlabelled deterministic split assignment; refuse fewer than three groups."""
    groups = sorted(set(groups), key=lambda x: (
        hashlib.sha256(f"{seed}:{x}".encode()).digest(), x))
    if len(groups) < 3:
        return {g: "unassigned" for g in groups}
    n_test = max(1, len(groups) // 5)
    n_val = max(1, len(groups) // 5)
    return {g: ("test" if i < n_test else "validation" if i < n_test + n_val
                else "development") for i, g in enumerate(groups)}


def normalize(manifest, media_root, key, *, seed=42):
    """Return private blind rows, case metadata, label key, and aggregate report.

    No remote access. The input must be a reviewed local projection, not a
    guessed mapping of uninspected annotation tiers.
    """
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError("Pseudonymization key must contain at least 32 bytes")
    integer(seed, "seed")
    media_root = private_path(Path(media_root))
    fields(manifest, "schema corpus access_review episodes", "manifest")
    if manifest["schema"] != SCHEMA:
        raise ValueError("Unsupported Box of Lies schema")
    enum(manifest["corpus"], {"synthetic", "authorized"}, "corpus")
    # This is an operator assertion, not a license grant.
    token(manifest["access_review"], "local access review reference")
    eps = series(manifest["episodes"], "episodes")
    if not eps:
        raise ValueError("No episodes")
    episode_ids, source_ids, media_hashes = set(), set(), set()
    roles_by_speaker, participant_counts = {}, Counter()
    speaker_spellings = {}
    episode_info, pending = [], []
    counters, exclusions, label_counts = Counter(), Counter(), Counter()
    for ep in eps:
        fields(ep, "episode_id source_id media_file duration_ms clock_offset_ms participants rounds", "episode")
        eid = token(ep["episode_id"], "episode_id")
        sid = token(ep["source_id"], "source_id")
        if eid in episode_ids or sid in source_ids:
            raise ValueError("Duplicate episode or duplicate source ID")
        episode_ids.add(eid)
        source_ids.add(sid)
        duration = integer(ep["duration_ms"], "duration_ms", 1)
        offset = integer(ep["clock_offset_ms"], "clock_offset_ms")
        rel = optional_text(ep["media_file"], "media_file")
        digest = None
        if rel is not None:
            media = Path(rel)
            if media.is_absolute() or ".." in media.parts:
                raise ValueError("Media file must be relative to media root")
            path = private_path(media_root / media)
            if not path.is_relative_to(media_root):
                raise ValueError("Media path escapes media root")
            if path.exists():
                if not path.is_file():
                    raise ValueError("Media path is not a regular file")
                digest = sha256(path)
                if digest in media_hashes:
                    raise ValueError("Duplicate media bytes under different episode")
                media_hashes.add(digest)
        counters["media_available" if digest else "media_missing"] += 1
        people = {}
        for participant in series(ep["participants"], "participants"):
            fields(participant, "speaker_id role", "participant")
            s = token(participant["speaker_id"], "speaker_id")
            # Keep reviewed IDs unchanged; equivalent spellings may represent
            # an unresolved identity alias and must not earn separate splits.
            alias_key = unicodedata.normalize("NFKC", unicodedata.normalize("NFKC", s).casefold())
            if speaker_spellings.setdefault(alias_key, s) != s:
                raise ValueError("Conflicting speaker ID spellings; identity review required")
            role = enum(participant["role"], ROLES, "role")
            if s in people or (s in roles_by_speaker and roles_by_speaker[s] != role):
                raise ValueError("Duplicate speaker or inconsistent role")
            roles_by_speaker[s] = role
            people[s] = role
            participant_counts[s] += 1
        if sorted(people.values()) != ["guest", "host"]:
            raise ValueError("Expected exactly one host and guest")
        episode_info.append({"episode_id": eid, "participants": people})
        round_ids, turn_ids = set(), set()
        previous_round_end = -1
        for rnd in series(ep["rounds"], "rounds"):
            fields(rnd, "round_id start_ms end_ms cutoff_ms describer_id round_label actual_object opponent_guess game_outcome review_status evidence_ref turns", "round")
            rid = token(rnd["round_id"], "round_id")
            if rid in round_ids:
                raise ValueError("Repeated round in episode")
            round_ids.add(rid)
            start = integer(rnd["start_ms"], "round start", 0)
            end = integer(rnd["end_ms"], "round end", 1)
            cutoff = integer(rnd["cutoff_ms"], "first outcome-bearing instant", 0)
            if not previous_round_end <= start < cutoff <= end or start + offset < 0 or end + offset > duration:
                raise ValueError("Overlapping, invalid or out-of-media round")
            previous_round_end = end
            round_label = enum(rnd["round_label"], LABELS, "round_label")
            review = enum(rnd["review_status"], ROUND_REVIEW, "round review")
            describer = optional_text(rnd["describer_id"], "round describer")
            if describer is not None and describer not in people:
                raise ValueError("Unknown round describer")
            if review == "verified" and describer is None:
                raise ValueError("Verified round requires the reviewed describer")
            for name in ("actual_object", "opponent_guess", "game_outcome", "evidence_ref"):
                optional_text(rnd[name], name)
            if review == "verified" and (not rnd["actual_object"] or not rnd["evidence_ref"]):
                raise ValueError("Verified round requires object and evidence reference")
            counters["rounds"] += 1
            rounds_turns = []
            prior_start = -1
            prior_by_speaker = {}
            for turn in series(rnd["turns"], "turns"):
                fields(turn, "turn_id speaker_id kind start_ms end_ms text question_turn_id annotation_label object_label review_status evidence_ref alignment_status", "turn")
                tid = token(turn["turn_id"], "turn_id")
                if tid in turn_ids:
                    raise ValueError("Duplicate turn within episode")
                turn_ids.add(tid)
                speaker = token(turn["speaker_id"], "speaker_id")
                if speaker not in people:
                    raise ValueError("Unknown turn speaker")
                kind = enum(turn["kind"], KINDS, "turn kind")
                a = integer(turn["start_ms"], "turn start", 0)
                b = integer(turn["end_ms"], "turn end", 1)
                if not start <= a < b <= end or a < prior_start or a < prior_by_speaker.get(speaker, -1):
                    raise ValueError("Unsorted/overlapping same-speaker or out-of-round turn")
                prior_start = a
                prior_by_speaker[speaker] = b
                if kind in {"guess", "reveal"} and a < cutoff:
                    raise ValueError("Outcome-bearing turn precedes declared cutoff")
                optional_text(turn["text"], "turn text")
                optional_text(turn["question_turn_id"], "question_turn_id")
                enum(turn["annotation_label"], LABELS, "original annotation_label")
                enum(turn["object_label"], LABELS, "reviewed object_label")
                enum(turn["review_status"], REVIEW, "turn review")
                optional_text(turn["evidence_ref"], "turn evidence")
                enum(turn["alignment_status"], {"reviewed", "unverified", "ambiguous"}, "alignment")
                if turn["object_label"] in {"truthful", "deceptive"} and kind not in {"description", "answer"}:
                    raise ValueError("Object label on non-description/answer")
                if turn["review_status"] == "reviewed" and not turn["evidence_ref"]:
                    raise ValueError("Reviewed turn requires evidence reference")
                rounds_turns.append(turn)
                counters["turns"] += 1
            lookup = {t["turn_id"]: t for t in rounds_turns}
            for turn in rounds_turns:
                if turn["kind"] not in {"description", "answer"}:
                    continue
                counters["targets"] += 1
                speaker, tid, a, b = (turn[k] for k in ("speaker_id", "turn_id", "start_ms", "end_ms"))
                if describer is not None and speaker != describer:
                    exclusions["non_describer_turn"] += 1
                    continue
                if b > cutoff:
                    exclusions["at_or_after_cutoff"] += 1
                    continue
                if not turn["text"]:
                    exclusions["missing_target_text"] += 1
                    continue
                qref = turn["question_turn_id"]
                question = lookup.get(qref)
                # No inferred question from another round, overlapping or
                # following turn, same speaker, or outcome-bearing context.
                if qref is not None and (
                    question is None or question["kind"] != "question"
                    or question["speaker_id"] == speaker or question["end_ms"] > a
                    or not question["text"] or question["alignment_status"] != "reviewed"
                ):
                    exclusions["missing_or_invalid_question"] += 1
                    question = None
                if qref is None:
                    counters["targets_without_question"] += 1
                context_valid = qref is None and turn["kind"] == "description" or question is not None
                if not context_valid:
                    exclusions["context_incomplete"] += 1
                true = None
                if review != "verified" or turn["review_status"] != "reviewed":
                    exclusions["object_evidence_unreviewed"] += 1
                elif turn["object_label"] in {"unknown", "ambiguous"}:
                    exclusions["object_label_unknown_or_ambiguous"] += 1
                elif not context_valid:
                    pass
                elif turn["alignment_status"] != "reviewed":
                    exclusions["target_alignment_unverified"] += 1
                elif not digest:
                    exclusions["target_media_missing"] += 1
                else:
                    true = int(turn["object_label"] == "truthful")
                if turn["alignment_status"] == "reviewed":
                    counters["target_alignment_reviewed"] += 1
                else:
                    counters["target_alignment_unverified"] += 1
                label_counts[str(true) if true is not None else "unknown"] += 1
                uid = pseudonym(key, "turn", eid, rid, tid)
                blind = {"id": uid, "question": question["text"] if question else None, "answer": turn["text"]}
                meta = {
                    "id": uid, "endpoint": ENDPOINT, "episode_id": pseudonym(key, "episode", eid),
                    "speaker_id": pseudonym(key, "speaker", speaker),
                    "round_id": pseudonym(key, "round", eid, rid),
                    "participant_ids": sorted(pseudonym(key, "speaker", s) for s in people),
                    "role": people[speaker], "media_sha256": digest,
                    "start_ms": a + offset, "end_ms": b + offset,
                    "annotation_start_ms": a, "annotation_end_ms": b,
                    "clock_offset_ms": offset, "context_valid": context_valid,
                    "alignment_status": turn["alignment_status"],
                    "question_span_ms": [question["start_ms"] + offset, question["end_ms"] + offset] if question else None,
                }
                labels = {
                    "id": uid, "endpoint": ENDPOINT, "true": true,
                    "annotation_label": turn["annotation_label"],
                    "object_label": turn["object_label"], "round_label": round_label,
                    "actual_object": rnd["actual_object"], "opponent_guess": rnd["opponent_guess"],
                    "game_outcome": rnd["game_outcome"], "round_review_status": review,
                    "turn_review_status": turn["review_status"], "round_evidence_ref": rnd["evidence_ref"],
                    "turn_evidence_ref": turn["evidence_ref"],
                }
                pending.append((eid, blind, meta, labels))
    groups = components(episode_info)
    grouped = {eid: pseudonym(key, "group", group) for eid, group in groups.items()}
    strict = split_groups(grouped.values(), seed)
    # Guest-only proxy uses guest IDs and entire episodes; not independent of
    # the host, interlocutor behavior, production conditions or source reuse.
    guest_groups = {e["episode_id"]: pseudonym(key, "speaker", next(
        s for s, role in e["participants"].items() if role == "guest")) for e in episode_info}
    guest_splits = split_groups(guest_groups.values(), seed)
    output = {"blind": [], "cases": [], "key": []}
    for eid, blind, meta, labels in sorted(pending, key=lambda p: p[1]["id"]):
        meta["group_id"] = grouped[eid]
        meta["split"] = strict[grouped[eid]]
        meta["guest_diagnostic_split"] = guest_splits[guest_groups[eid]] if meta["role"] == "guest" else "excluded_host_target"
        output["blind"].append(blind)
        output["cases"].append(meta)
        output["key"].append(labels)
    report = {
        "schema": SCHEMA, "corpus": manifest["corpus"], "endpoint": ENDPOINT,
        "episodes": len(eps), "speakers": len(roles_by_speaker),
        "recurring_speakers": sum(n > 1 for n in participant_counts.values()),
        "strict_components": len(strict), "strict_three_way_feasible": len(strict) >= 3,
        "strict_split_counts": dict(Counter(c["split"] for c in output["cases"])),
        "guest_diagnostic_split_counts": dict(Counter(c["guest_diagnostic_split"] for c in output["cases"])),
        "guest_diagnostic_is_strict": False, "split_seed": seed,
        "counts": dict(counters), "exclusions_nonexclusive": dict(exclusions),
        "label_counts": dict(label_counts), "blind_targets": len(output["blind"]),
        "scoreable_targets": label_counts["0"] + label_counts["1"],
        "alignment_is_independent_review_assertion": True,
    }
    output["report"] = report
    return output


def _eaf(data):
    if b"<!doctype" in data.replace(b"\0", b"").lower() or b"<!entity" in data.replace(b"\0", b"").lower():
        raise ValueError("EAF declarations not permitted")
    root = ET.fromstring(data)
    if root.tag != "ANNOTATION_DOCUMENT":
        raise ValueError("Not an ELAN annotation document")
    return root


def read_eaf(data):
    """Parse published BoL v1 alignable tiers; never run third-party code."""
    root = _eaf(data)
    slots = {}
    for row in root.findall("./TIME_ORDER/TIME_SLOT"):
        name = token(row.get("TIME_SLOT_ID"), "time slot ID")
        value = row.get("TIME_VALUE")
        if name in slots or value is None or not value.isascii() or not value.isdecimal():
            raise ValueError("Invalid/duplicate/unresolved EAF time slot")
        slots[name] = int(value)
    tiers, all_ids = {}, set()
    for tier in root.findall("./TIER"):
        name = token(tier.get("TIER_ID"), "tier ID")
        if name in tiers:
            raise ValueError("Duplicate tier")
        rows = []
        for annotation in tier.findall("./ANNOTATION"):
            items = list(annotation)
            if len(items) != 1 or items[0].tag != "ALIGNABLE_ANNOTATION":
                raise ValueError("Unexpected BoL v1 annotation type")
            a = items[0]
            aid = token(a.get("ANNOTATION_ID"), "annotation ID")
            start, end = slots.get(a.get("TIME_SLOT_REF1")), slots.get(a.get("TIME_SLOT_REF2"))
            if aid in all_ids or start is None or end is None or not start < end:
                raise ValueError("Invalid/duplicate annotation span")
            all_ids.add(aid)
            rows.append((start, end, aid, (a.findtext("ANNOTATION_VALUE") or "").strip()))
        tiers[name] = sorted(rows)
    required = {"Host_verbal", "Guest_verbal", "Describer_Object", "Veracity_description"}
    if not required <= tiers.keys() or not slots:
        raise ValueError("Missing BoL v1 tiers")
    return tiers, max(slots.values())


def stage_archive(path, key):
    """Audit the author annotation-only ZIP and create a private review draft.

    The draft is deliberately incomplete, with null clock offsets and cutoffs.
    It cannot be run as a validated manifest without reviewing source media.
    """
    if not isinstance(key, bytes) or len(key) < 32:
        raise ValueError("Pseudonymization key must contain at least 32 bytes")
    path = private_path(path)
    episodes, round_notes, orphan_turns, gesture_rows = [], [], [], []
    counts, alignment, tier_counts = Counter(), Counter(), Counter()
    seen_hashes = set()
    with zipfile.ZipFile(path) as archive:
        files = [i for i in archive.infolist() if not i.is_dir() and Path(i.filename).name != ".DS_Store"]
        if any(Path(i.filename).suffix.lower() not in {".txt", ".eaf"} or i.file_size > 16_000_000 for i in files):
            raise ValueError("Expected bounded annotation-only ZIP")
        if len({i.filename for i in files}) != len(files) or sum(i.file_size for i in files) > 100_000_000:
            raise ValueError("Duplicate or oversized archive")
        readmes = [i for i in files if Path(i.filename).suffix.lower() == ".txt"]
        if len(readmes) != 1:
            raise ValueError("Missing or duplicate README")
        readme = archive.read(readmes[0]).decode("utf-8-sig", errors="strict")
        captions = {}
        for line in readme.splitlines():
            match = re.match(r"^\|\s*(\d+)\.BoL\.An\.Tr\s*\|\s*([^|]+?)\s*\|", line)
            if match:
                number, caption = match.groups()
                guest = re.sub(r"\s*(?:--\s*)?Part\s*\d+$", "", caption.strip(), flags=re.I)
                if number in captions or not guest:
                    raise ValueError("Duplicate or invalid caption")
                captions[number] = guest.casefold()
        for member in sorted(files, key=lambda x: x.filename):
            if Path(member.filename).suffix.lower() != ".eaf":
                continue
            match = re.fullmatch(r"(\d+)\.BoL\.An\.Tr\.eaf", Path(member.filename).name)
            if not match or match[1] not in captions:
                raise ValueError("EAF without README caption")
            number = match[1]
            data = archive.read(member)
            digest = hashlib.sha256(data).hexdigest()
            if digest in seen_hashes:
                raise ValueError("Duplicate EAF bytes")
            seen_hashes.add(digest)
            tiers, duration = read_eaf(data)
            counts["episodes"] += 1
            counts["annotations"] += sum(map(len, tiers.values()))
            counts["tiers"] += len(tiers)
            tier_counts.update({name: len(rows) for name, rows in tiers.items()})
            guest = pseudonym(key, "speaker", captions[number])
            host = pseudonym(key, "speaker", "official-common-host")
            eid = pseudonym(key, "episode", number)
            episode = {"episode_id": eid, "source_id": digest, "media_file": None,
                       "duration_ms": duration, "clock_offset_ms": None,
                       "participants": [{"speaker_id": host, "role": "host"}, {"speaker_id": guest, "role": "guest"}],
                       "rounds": []}
            for start, end, aid, raw in tiers["Describer_Object"]:
                rid = pseudonym(key, "round", number, aid)
                episode["rounds"].append({"round_id": rid, "start_ms": start, "end_ms": end,
                    "cutoff_ms": None, "describer_id": None, "round_label": "unknown", "actual_object": None,
                    "opponent_guess": None, "game_outcome": None, "review_status": "unverified",
                    "evidence_ref": None, "turns": []})
                round_notes.append({"episode_id": eid, "round_id": rid, "source_annotation_id": aid,
                                    "unreviewed_descriptor": raw})
                counts["round_spans"] += 1
            label_ranges = tiers["Veracity_description"]
            if any(label not in {"lie", "truthful"} for _, _, _, label in label_ranges):
                raise ValueError("Unknown source label vocabulary")
            counts["source_veracity_spans"] += len(label_ranges)
            counts["source_lie_spans"] += sum(label == "lie" for _, _, _, label in label_ranges)
            counts["source_truthful_spans"] += sum(label == "truthful" for _, _, _, label in label_ranges)
            for role, speaker in (("Host", host), ("Guest", guest)):
                for category in ("General face", "Eyebrows", "Eyes", "Gaze", "Mouth_Openess", "Mouth_Lips", "Head"):
                    for a, b, aid, observed in tiers.get(role + "_" + category, []):
                        if observed:
                            gesture_rows.append({"episode_id": eid, "speaker_id": speaker,
                                "annotation_id": pseudonym(key, "gesture", number, aid),
                                "category": category, "observable_annotation": observed,
                                "annotation_start_ms": a, "annotation_end_ms": b,
                                "alignment_status": "unverified"})
                for a, b, aid, transcript in tiers[role + "_verbal"]:
                    counts["verbal_spans"] += 1
                    if not transcript:
                        counts["empty_verbal_spans"] += 1
                        continue
                    counts["nonempty_" + role.lower() + "_turns"] += 1
                    # Retain original label provenance only, using the paper's
                    # majority overlap rule; never promote to factual truth.
                    overlaps = Counter()
                    overlapping_label_ranges = []
                    for c, d, _, label in label_ranges:
                        overlap = max(0, min(b, d) - max(a, c))
                        if overlap:
                            overlaps[label] += overlap
                            overlapping_label_ranges.append((max(a, c), min(b, d)))
                    ordered = sorted(overlapping_label_ranges)
                    disjoint = all(x[1] <= y[0] for x, y in zip(ordered, ordered[1:]))
                    dominant = [label for label, amount in overlaps.items() if 2 * amount > b - a]
                    label = ("deceptive" if dominant == ["lie"] else "truthful") if disjoint and len(dominant) == 1 else "unknown"
                    alignment["dominant_source_label" if label != "unknown" else "ambiguous_or_unmatched_label"] += 1
                    turn = {"turn_id": pseudonym(key, "turn", number, aid), "speaker_id": speaker,
                            "kind": "other", "start_ms": a, "end_ms": b, "text": transcript,
                            "question_turn_id": None, "annotation_label": label, "object_label": "unknown",
                            "review_status": "unreviewed", "evidence_ref": None, "alignment_status": "unverified"}
                    containing = [r for r in episode["rounds"] if r["start_ms"] <= a < b <= r["end_ms"]]
                    if len(containing) == 1:
                        containing[0]["turns"].append(turn)
                        alignment["inside_one_round"] += 1
                    else:
                        orphan_turns.append({"episode_id": eid, "turn": turn})
                        alignment["outside_or_multiple_rounds"] += 1
            for rnd in episode["rounds"]:
                rnd["turns"].sort(key=lambda t: (t["start_ms"], t["end_ms"], t["turn_id"]))
            episodes.append(episode)
    if len(episodes) != len(captions) or not episodes or len(seen_hashes) != len(episodes) or len({e["episode_id"] for e in episodes}) != len(episodes):
        raise ValueError("Caption and EAF inventories differ")
    guests = {e["participants"][1]["speaker_id"] for e in episodes}
    report = {"schema": SCHEMA, "source_archive_sha256": sha256(path),
              "source_counts": dict(counts), "tier_counts": dict(tier_counts),
              "annotation_clock_alignment": dict(alignment), "caption_distinct_guests": len(guests),
              "caption_distinct_participants_including_host": len(guests) + 1,
              "media_files_accessed": 0, "source_media_alignment_verified": 0,
              "strict_all_participant_components": 1, "strict_split_feasible": False,
              "verified_object_labels": 0, "scoreable_targets": 0,
              "nonempty_observable_gesture_annotations": len(gesture_rows),
              "status": "review_required_not_model_input"}
    manifest = {"schema": SCHEMA, "corpus": "authorized", "access_review": None, "episodes": episodes}
    return {"review_manifest": manifest, "review_rounds": round_notes,
            "review_orphans": orphan_turns, "review_gestures": gesture_rows, "report": report}


def inventory_eaf(path):
    """Inspect local annotation structure without extracting annotation contents.

    This is deliberately not a version-specific ELAN semantic mapper.
    """
    data = private_path(Path(path)).read_bytes()
    root = _eaf(data)
    return {"annotation_sha256": hashlib.sha256(data).hexdigest(),
            "time_slots": len(root.findall("./TIME_ORDER/TIME_SLOT")),
            "tiers": len(root.findall("./TIER")),
            "alignable_annotations": len(root.findall(".//ALIGNABLE_ANNOTATION")),
            "reference_annotations": len(root.findall(".//REF_ANNOTATION"))}


def write_private(output, target):
    target = private_path(target)
    if target.exists():
        raise ValueError("Output directory already exists")
    # Stage all files under a private sibling directory; no partial public output.
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".bol-") as temp:
        staging = Path(temp) / "output"
        staging.mkdir(mode=0o700)
        for name, value in output.items():
            filename = name + (".json" if name in {"report", "review_manifest"} else ".jsonl")
            data = (json.dumps(value, sort_keys=True, ensure_ascii=True, indent=2) + "\n" if name in {"report", "review_manifest"}
                    else "".join(json.dumps(x, sort_keys=True, ensure_ascii=True) + "\n" for x in value))
            fd = os.open(staging / filename, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(data)
        staging.rename(target)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("inventory-eaf")
    inv.add_argument("file", type=Path)
    stage = sub.add_parser("stage-archive")
    stage.add_argument("--archive", type=Path, required=True)
    stage.add_argument("--pseudonym-key", type=Path, required=True)
    stage.add_argument("--output", type=Path, required=True)
    intake = sub.add_parser("import")
    intake.add_argument("--manifest", type=Path, required=True)
    intake.add_argument("--media-root", type=Path, required=True)
    intake.add_argument("--pseudonym-key", type=Path, required=True)
    intake.add_argument("--output", type=Path, required=True)
    intake.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        if args.command == "inventory-eaf":
            print(json.dumps(inventory_eaf(args.file), sort_keys=True))
        elif args.command == "stage-archive":
            out = private_path(args.output)
            result = stage_archive(args.archive, private_path(args.pseudonym_key).read_bytes())
            write_private(result, out)
            print(json.dumps(result["report"], sort_keys=True))
        else:
            # Assert private destination before reading restricted source data.
            out = private_path(args.output)
            result = normalize(parse_json(private_path(args.manifest)), args.media_root,
                               private_path(args.pseudonym_key).read_bytes(), seed=args.seed)
            write_private(result, out)
            print(json.dumps(result["report"], sort_keys=True))
    except (ValueError, OSError, ET.ParseError, zipfile.BadZipFile, RuntimeError):
        # Source filenames, transcripts, and IDs are not logged.
        parser.exit(2, "Box of Lies intake failed: invalid manifest, unsafe paths, or unavailable input/output. Review locally.\n")


if __name__ == "__main__":
    main()
