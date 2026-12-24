"""Generate fictitious annotations: no claim, person, recording, or show is real."""
import hashlib
import json


PREFIX = "SYNTHETIC_"


def ident(name):
    return PREFIX + name


def cue(index, technique, start, end, status, review="reviewed", aus=()):
    reviewers = [ident("R1"), ident("R2")] if review != "unreviewed" else []
    if review == "disputed":
        votes = [{"reviewer_id": r, "label": s, "action_units": [], "start_ms": start, "end_ms": end}
                 for r, s in zip(reviewers, ("present", "absent"), strict=True)]
    else:
        votes = [{"reviewer_id": r, "label": status, "action_units": list(aus), "start_ms": start, "end_ms": end} for r in reviewers]
    return {"technique_id": technique, "cue_id": ident(index), "start_ms": start, "end_ms": end,
            "action_units": list(aus), "status": status, "review_status": review,
            "reviewer_ids": reviewers, "votes": votes,
            "evidence_ref": ident("EV_"+index) if review != "unreviewed" else None}


def case(index, split, label, cues, question=True):
    reviewers = [ident("N1"), ident("N2")]
    return {"schema_version": 1, "id": ident("CASE"+index), "domain": "scripted",
            "source_kind": "synthetic", "episode_id": ident("EP"+index),
            "scene_id": ident("SC"+index), "event_id": ident("EVENT"+index),
            "actor_id": ident("ACTOR"+index), "character_id": ident("CHAR"+index),
            "split": split, "timebase": {"unit": "ms", "origin": "episode_start", "duration_ms": 60000,
                "media_sha256": hashlib.sha256(("fixture-token-not-a-file:"+index).encode()).hexdigest()},
            "start_ms": 1000, "end_ms": 2500,
            "question_context": {"status": "reviewed" if question else "unknown",
                                 "start_ms": 100 if question else None, "end_ms": 900 if question else None,
                                 "evidence_ref": ident("QEV"+index) if question else None},
            "observations": cues,
            "narrative": {"intended_veracity": label, "review_status": "reviewed" if label != "unknown" else "unreviewed",
                          "reviewer_ids": reviewers if label != "unknown" else [],
                          "votes": [{"reviewer_id": r, "label": label} for r in reviewers] if label != "unknown" else [],
                          "evidence_ref": ident("NARR"+index) if label != "unknown" else None}}


def fixture():
    return [case("1", "fit", "false", [cue("C1", "EK-MICRO", 1020, 1100, "present", aus=("AU01",)),
                                               cue("C2", "EK-HEAD-SPEECH", 1020, 1300, "absent")]),
            case("2", "calibration", "true", [cue("C3", "EK-LIP-PRESS", 1300, 1700, "unknown", "disputed"),
                                                     cue("C4", "EK-SHRUG", 1700, 2000, "absent")]),
            case("3", "evaluation", "unknown", [cue("C5", "EK-MICRO", 1000, 1250, "unknown", "unreviewed"),
                                                       cue("C6", "EK-GAZE", 1400, 2200, "present")], False)]


if __name__ == "__main__":
    print("\n".join(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in fixture()))
