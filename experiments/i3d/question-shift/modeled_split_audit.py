"""Model MSTGNet video-level split overlap on pinned I3D v2 metadata (not actual v1 paper folds)."""
import argparse
import csv
import hashlib
import io
import json
from pathlib import Path

SOURCE_SHA256 = "8fd26c9b478b8a56e1b0478d26331b3a29e51cd9480492c778a1ca3f5deca529"
UPSTREAM_COMMIT = "e2d2b2272f0ed5b4fe0bb5ce67ed3e329901866f"


def audit_rows(rows):
    # The upstream function uses five stratified folds, one repeat, seed 42;
    # then stratified 28% validation with seed = 42 + one-indexed fold.
    # This independent implementation reports aggregate overlap only.
    from sklearn.model_selection import StratifiedKFold, train_test_split
    names, people, labels = zip(*rows)
    if len(set(names)) != len(rows) or set(labels) != {0, 1} or any(not p for p in people):
        raise ValueError("Invalid metadata for modeled split")
    output = []
    for fold, (trainval, test) in enumerate(
            StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(names, labels), 1):
        fit, val = train_test_split(trainval, test_size=0.28, random_state=42 + fold,
                                    stratify=[labels[i] for i in trainval])
        fit_people = {people[i] for i in fit}
        test_people = {people[i] for i in test}
        output.append({
            "fold": fold, "fit_clips": len(fit), "validation_clips": len(val),
            "test_clips": len(test), "test_speakers": len(test_people),
            "test_speakers_in_fit": len(test_people & fit_people),
            "test_clips_with_speaker_in_fit": sum(people[i] in fit_people for i in test),
        })
    return output


def audit(data):
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("Pinned v2 Full CSV digest mismatch")
    rows = [(r["filename"], r["participant_id"], int(r["label"]))
            for r in csv.DictReader(io.StringIO(data.decode("utf-8-sig")))]
    if len(rows) != 1568 or len({r[1] for r in rows}) != 196:
        raise ValueError("Unexpected I3D v2 counts")
    import sklearn
    return {
        "scope": "Modeled v2 overlap only; not a reconstruction of actual paper landmark folds.",
        "source_sha256": SOURCE_SHA256, "upstream_commit": UPSTREAM_COMMIT,
        "sklearn_version": sklearn.__version__,
        "configuration": {"n_splits": 5, "n_repeats": 1, "seed": 42, "val_ratio": 0.28},
        "source_order": audit_rows(rows),
        "filename_sorted": audit_rows(sorted(rows)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("full_csv", type=Path)
    p = parser.parse_args()
    print(json.dumps(audit(p.full_csv.read_bytes()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
