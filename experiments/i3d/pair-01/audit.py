"""Audit the frozen PAIR-01 archive without training or revealing individual records.

Without arguments, verify both serializations of the public aggregate (stdlib only).
With all three private inputs, independently join the original #53 evidence key and
the pair manifest, recompute point metrics and participant-block intervals from the
frozen forecasts, and print aggregate verification counts only.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
DIGESTS = {
    "public": "a9c644983be2a40c39a174750b7aabc45851b619f80d3eaec9f00897852b109c",
    "canonical": "5574aace1b4fabd25e56e62cb22e5b1651abfb33437728a5bdb3fc25cc931bb9",
    "manifest": "da5bba24fe3f847da09737f56aa0deae0d5db87ab3aa4b58e7005f8a3b76b651",
    "predictions": "5e218a12a9960d9a4d64ab9a058f2a8a1bd849fc58967fb032a9e3c498f0cfd3",
    "protocol": "7cf6c52203a83d53f06260c3a0803db6f9345740f3b43d9127f2a7db2b8f89b0",
    "original_key": "ed06df8dd267e3762995ae25ce93adc45c3989af25a73913b7cd07b140aed960",
}
QUESTIONS = (1, 2, 3, 4)
ABS_TOL = 1e-12


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def read_pinned(path, name):
    payload = path.read_bytes()
    check(sha(payload) == DIGESTS[name], f"Changed frozen {name} bytes")
    return json.loads(payload)


def canonical_bytes(report):
    return (json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def verify_public():
    public = HERE / "report.aggregate.json"
    report = read_pinned(public, "public")
    canonical = canonical_bytes(report)
    check(len(public.read_bytes()) == 51977 and len(canonical) == 86092,
          "Frozen serialization sizes mismatch")
    check(sha(canonical) == DIGESTS["canonical"], "Canonical report digest mismatch")
    protocol = read_pinned(HERE / "protocol.json", "protocol")
    check(protocol["test_key_sha256"] == DIGESTS["original_key"], "Original key receipt mismatch")
    check(report["manifest_sha256"] == DIGESTS["manifest"]
          and report["predictions_sha256"] == DIGESTS["predictions"]
          and report["protocol_sha256"] == DIGESTS["protocol"], "Report receipt mismatch")
    return report


def verify_reference_support(manifest):
    """Independently recover fold eligibility from grouped response exclusions."""
    groups = {}
    speaker_split = {}
    for row in manifest:
        speaker, split, question = row["speaker"], row["split"], row["question"]
        check(split in ("fit", "cal", "test") and question in QUESTIONS,
              "Invalid manifest reference metadata")
        check(speaker_split.setdefault(speaker, split) == split, "Speaker crosses partitions")
        group = groups.setdefault(speaker, {})
        check(question not in group, "Repeated speaker/question pair")
        check(all(isinstance(row[k], list) for k in ("a_exclusions", "b_exclusions")),
              "Missing exclusion inventories")
        group[question] = row
    checked = 0
    for group in groups.values():
        check(set(group) == set(QUESTIONS), "Incomplete participant question inventory")
        # Each manifest pair corresponds to two planned response rows. Complete
        # and reference eligibility depend only on recorded exclusions, not labels.
        counts = {q: int(not row["a_exclusions"]) + int(not row["b_exclusions"])
                  for q, row in group.items()}
        for own, row in group.items():
            complete = counts[own] == 2
            check(row["eligible"] == complete, "Pair exclusion mismatch")
            expected = []
            for held in QUESTIONS:
                # The reference pool is this participant only. Neither the
                # pair's own question nor the outer held question may contribute.
                references = [q for q in QUESTIONS if q != own and q != held]
                if complete and sum(counts[q] for q in references) >= 2:
                    expected.append(held)
                checked += 1
            check(row["shared_held_questions"] == expected, "Held-question reference support mismatch")
    return checked


def join_test(manifest, original):
    """Derive A condition directly from the original case key, not the pair key."""
    records = {r["id"]: r for r in original}
    check(len(records) == len(original), "Duplicate original test case")
    pairs, used = {}, set()
    for row in manifest:
        if row["split"] != "test":
            continue
        pid, a_id, b_id = row["id"], row["a_case"], row["b_case"]
        check(pid not in pairs and a_id != b_id and not used.intersection((a_id, b_id))
              and a_id in records and b_id in records, "Nonunique/missing case in test pair")
        a, b = records[a_id], records[b_id]
        check(a["speaker"] == b["speaker"] == row["speaker"]
              and a["question"] == b["question"] == row["question"]
              and a["side"] == b["side"] and a["question"] in QUESTIONS,
              "Pair metadata disagrees with original case key")
        check(sorted((a["label"], b["label"])) == [0, 1], "Invalid paired assigned conditions")
        # Repeat seeded ordering independently, including exclusions.
        expected_id = sha(f"pair-01-v1|{row['speaker']}|{row['question']}".encode())
        expected_order = sorted((a_id, b_id))
        if int(sha(f"pair-01-order|52|{pid}".encode()), 16) & 1:
            expected_order.reverse()
        check(pid == expected_id and expected_order == [a_id, b_id], "Pair ID/order mismatch")
        pairs[pid] = (row["speaker"], row["question"], a["label"],
                      row["eligible"] and row["question"] in row["shared_held_questions"])
        used.update((a_id, b_id))
    check(used == set(records), "Incomplete original test-key coverage")
    return pairs


def credit(label, p):
    check(label in (0, 1) and isinstance(p, (int, float)) and not isinstance(p, bool)
          and math.isfinite(p) and 0 <= p <= 1, "Invalid label or forecast")
    return 0.5 if abs(p - 0.5) <= ABS_TOL else float((p > 0.5) == (label == 1))


def near(actual, expected):
    check(math.isclose(float(actual), float(expected), rel_tol=0., abs_tol=ABS_TOL),
          "Frozen metric differs from independently computed value")


def compare_ci(draws, reported):
    import numpy as np
    # The percentile convention and RNG are fixed by the original protocol.
    for a, e in zip(np.nanpercentile(draws, [2.5, 97.5]), reported, strict=True):
        near(a, e)


def recompute(pairs, forecasts, report):
    import numpy as np
    people = sorted({s for s, _, _, _ in pairs.values()})
    check(len(pairs) == 264 and len(people) == 66, "Unexpected test inventory")
    # Independent speaker indexing and per-person accumulation, not the
    # production scorer's per-row design matrix.
    replicate_counts = np.random.default_rng(52).multinomial(
        len(people), [1 / len(people)] * len(people), size=1000)
    indexes = {s: i for i, s in enumerate(people)}
    point, accuracy_draws, brier_draws = {}, {}, {}
    supported_people = set()
    for q in QUESTIONS:
        expected = {pid: (speaker, label, valid)
                    for pid, (speaker, held, label, valid) in pairs.items() if held == q}
        supported = {pid for pid, (_, _, valid) in expected.items() if valid}
        supported_people.update(expected[i][0] for i in supported)
        check(len(expected) == 66 and len(supported) == {1: 42, 2: 44, 3: 64, 4: 42}[q],
              "Held-question support mismatch")
        denominator = np.zeros(len(people))
        for pid in supported:
            denominator[indexes[expected[pid][0]]] += 1
        weights = replicate_counts @ denominator
        arms = forecasts["folds"][str(q)]["predictions"]
        reported = report["folds"][str(q)]["metrics"]
        check(set(arms) == set(reported) == set(report["macro"]) and len(arms) == 23,
              "Missing/extra prediction arms")
        for arm, probabilities in arms.items():
            check(set(probabilities) == set(expected)
                  and {i for i, p in probabilities.items() if p is not None} == supported,
                  "Forecast support mismatch")
            truths, losses = [], []
            acc_sum, err_sum = np.zeros(len(people)), np.zeros(len(people))
            for pid in sorted(supported):
                speaker, label, _ = expected[pid]
                p = probabilities[pid]
                c, loss = credit(label, p), (p - label) ** 2
                truths.append(c)
                losses.append(loss)
                acc_sum[indexes[speaker]] += c
                err_sum[indexes[speaker]] += loss
            acc = np.divide(replicate_counts @ acc_sum, weights,
                            out=np.full(1000, np.nan), where=weights > 0)
            brier = np.divide(replicate_counts @ err_sum, weights,
                              out=np.full(1000, np.nan), where=weights > 0)
            point[q, arm] = (math.fsum(truths) / len(truths), math.fsum(losses) / len(losses))
            accuracy_draws[q, arm], brier_draws[q, arm] = acc, brier
            m = reported[arm]
            near(m["accuracy"], point[q, arm][0])
            near(m["brier"], point[q, arm][1])
            near(m["delta_accuracy_vs_neutral"], point[q, arm][0] - 0.5)
            near(m["coverage"], len(supported) / len(expected))
            check((m["planned"], m["eligible"], m["wins"], m["losses"], m["ties"])
                  == (len(expected), len(supported), truths.count(1), truths.count(0),
                      truths.count(0.5)), "Point-count mismatch")
            compare_ci(acc, m["accuracy_ci95"])
            compare_ci(brier, m["brier_ci95"])
            compare_ci(acc - 0.5, m["delta_accuracy_vs_neutral_ci95"])
    for arm, m in report["macro"].items():
        acc = np.mean([accuracy_draws[q, arm] for q in QUESTIONS], axis=0)
        brier = np.mean([brier_draws[q, arm] for q in QUESTIONS], axis=0)
        mean_acc = math.fsum(point[q, arm][0] for q in QUESTIONS) / 4
        near(m["accuracy"], mean_acc)
        near(m["brier"], math.fsum(point[q, arm][1] for q in QUESTIONS) / 4)
        near(m["delta_accuracy_vs_neutral"], mean_acc - 0.5)
        compare_ci(acc, m["accuracy_ci95"])
        compare_ci(brier, m["brier_ci95"])
        compare_ci(acc - 0.5, m["delta_accuracy_vs_neutral_ci95"])
        reference = "q54/logistic/" + arm
        if reference in report["macro"]:
            ref_acc = math.fsum(point[q, reference][0] for q in QUESTIONS) / 4
            near(m["delta_vs_q54_logistic"], mean_acc - ref_acc)
            ref_draw = np.mean([accuracy_draws[q, reference] for q in QUESTIONS], axis=0)
            compare_ci(acc - ref_draw, m["delta_vs_q54_logistic_ci95"])
    check(len(supported_people) == 65, "Unexpected supported participant count")
    return {"fold_arm_cells_verified": len(point), "macro_arms_verified": len(report["macro"]),
            "planned_test_speakers": len(people), "supported_test_speakers": len(supported_people),
            "complete_test_pairs": sum(valid for _, _, _, valid in pairs.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--original-key", type=Path)
    parser.add_argument("--predictions", type=Path)
    args = parser.parse_args()
    provided = [args.manifest, args.original_key, args.predictions]
    if any(provided) and not all(provided):
        parser.error("Provide all three private inputs, or none")
    report = verify_public()
    result = {"public_sha256": DIGESTS["public"], "canonical_sha256": DIGESTS["canonical"],
              "private_scoring_verified": False}
    if all(provided):
        manifest = read_pinned(args.manifest, "manifest")
        original = read_pinned(args.original_key, "original_key")
        forecasts = read_pinned(args.predictions, "predictions")
        result["reference_fold_checks"] = verify_reference_support(manifest)
        result.update(recompute(join_test(manifest, original), forecasts, report))
        result["private_scoring_verified"] = True
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
