"""Post-hoc I3D paired feature and attrition audit. Aggregate output only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import platform
import unicodedata

ROOT = Path(__file__).resolve().parent
PILOT = ROOT.parent / "pilot-v1"
PAIR = ROOT.parent / "pair-01"
QUESTIONS = (1, 2, 3, 4)
SPLITS = {"A": (77, 23, 51), "B": (23, 7, 15)}
PARTITIONS = ("fit", "cal", "test")
TEXT = ("char_count_id", "word_count_id", "lexical_diversity_id", "char_count_en", "word_count_en",
        "sentiment_en", "subjectivity_en", "complexity_en", "lexical_diversity_en",
        "has_numbers", "number_count", "has_vague_quantifiers", "has_exact_quantifiers",
        "number_word_ratio", "has_large_numbers", "has_decimal_numbers")
ACOUSTIC = tuple(f"{p}mfcc{i}_{s}" for p in ("", "delta_", "delta2_") for i in range(1, 14) for s in ("mean", "std")) + tuple(
    f"{p}_{s}" for p in ("bark_energy", "delta_energy", "delta2_energy", "spectral_centroid", "spectral_bandwidth", "spectral_rolloff", "zcr", "chroma") for s in ("mean", "std"))
PAUSE = tuple("pause_" + v for v in ("num_pauses", "total_pause_duration", "avg_pause_duration", "longest_pause_duration", "pause_frequency",
    "speech_duration", "speech_rate", "pause_ratio", "early_pauses", "middle_pauses", "late_pauses", "pause_std", "pause_variability",
    "hesitation_score", "has_long_pauses", "has_frequent_pauses", "has_high_pause_ratio"))
FEATURES = TEXT + ACOUSTIC + PAUSE
MEASUREMENTS = FEATURES + ("audio_duration",)
LENGTH = ("char_count_id", "word_count_id", "char_count_en", "word_count_en", "audio_duration", "pause_speech_duration", "pause_total_pause_duration")
SOURCE_MD5 = {
    "AudioDataset_Features.csv": "147f7902976730e092eebdd7e932a6ec",
    "MultimodalDataset_Full.csv": "26bfba8b51de7746d0be504082c12738",
    "NumberFeatures.csv": "08fa7f09e47bd3be9c77b45b330206bb",
    "PauseFeatures.csv": "9d11ae68bb38e403b727b329ef3846ba",
    "PublicationDataset.csv": "9cfb88278991093bdcfb5a25d43a81fd",
    "TextDataset_English.csv": "989ccaec4b410e83e79582a4bdddde33",
    "TextDataset_Indonesian.csv": "711c1cd24bafcadaef92acf85fd031b7",
}
PINS = {
    "pilot_report": "3c4d7572ddc2acc3ca85a4a5febac2f766c61a8cc531c391aa266612f195ec65",
    "pilot_protocol": "87e84a86f29803edc8754e62f87fceab233c46685891858096af01d7c1bc5140",
    "pilot_runner": "76c2dd64ba7c3313e2c5cf6d6ea03400f86996feea57870b2b1d175ce120b957",
    "question_shift_direction_csv": "437107283cb003d194eef9a48f96977aaab64e11dd5162007d722f442c135a80",
    "calibration_audit": "73c6b0b5535eca943522117aa6bd62e6a237df7cb6c645e07923dbb751733664",
    "pair_report": "a9c644983be2a40c39a174750b7aabc45851b619f80d3eaec9f00897852b109c",
    "pair_protocol": "7cf6c52203a83d53f06260c3a0803db6f9345740f3b43d9127f2a7db2b8f89b0",
    "pair_manifest": "da5bba24fe3f847da09737f56aa0deae0d5db87ab3aa4b58e7005f8a3b76b651",
    "pair_key": "4da40a90acd72316551d02ade73649d8acc4beabd4b8edcf263dbdfe106fd1e0",
    "pair_predictions": "5e218a12a9960d9a4d64ab9a058f2a8a1bd849fc58967fb032a9e3c498f0cfd3",
    "original_key": "ed06df8dd267e3762995ae25ce93adc45c3989af25a73913b7cd07b140aed960",
}
BOOTSTRAP_DRAWS = 1000
SEED = 69

def need(ok, message):
    if not ok:
        raise ValueError(message)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())

def read_json(path, expected=None):
    raw = path.read_bytes()
    if expected is not None:
        need(sha(raw) == expected, "Pinned input hash mismatch: " + path.name)
    return json.loads(raw)

def owner_only_text(path, *, newline=None):
    """Create exclusive output; never depend on the caller's umask for privacy."""
    return os.fdopen(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600),
                     "w", encoding="utf-8", newline=newline)


def write_json(path, value):
    with owner_only_text(path) as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")

def opaque(secret, kind, value):
    return hmac.new(secret, (kind + "|" + value).encode(), "sha256").hexdigest()

def source_condition(filename):
    if filename.startswith("LIE_"):
        return 1
    if filename.startswith("TRUTH_"):
        return 0
    raise ValueError("Unexpected filename condition prefix")

def directions(values, threshold=0.0):
    return "".join("+" if v > threshold else "-" if v < threshold else "0" for v in values)

def consistent(pattern):
    return pattern == "++++" or pattern == "----"

def q4_reversal(pattern):
    return pattern in ("+++-", "---+")

def sign_p(positive, negative):
    """Two-sided exact sign test conditional on nonzero differences."""
    n = positive + negative
    if not n:
        return 1.0
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(positive, negative) + 1)) / 2**n)

def pair_credit(y, p):
    need(y in (0, 1) and not isinstance(y, bool) and type(p) in (float, int) and math.isfinite(p) and 0 <= p <= 1,
         "Invalid frozen pair outcome/probability")
    return .5 if abs(p - .5) <= 1e-12 else float((p > .5) == (y == 1))

def validate_source(source, pilot_report):
    """Independently verify table joins and reconstruct eligibility in exact source order."""
    import numpy as np
    import pandas as pd
    meta = ("filename", "participant_id", "label", "side", "question_number")
    required = set(meta + MEASUREMENTS + ("text_indonesian_normalized", "audio_snr", "audio_quality_score"))
    frames, headers, receipts = {}, {}, {}
    for name, md5 in SOURCE_MD5.items():
        p = source / name
        raw = p.read_bytes()
        need(hashlib.md5(raw).hexdigest() == md5 and sha(raw) == pilot_report["audit"]["source_sha256"][name],
             "Source checksum mismatch: " + name)
        with p.open(encoding="utf-8", newline="") as stream:
            header = next(csv.reader(stream))
        need(len(header) == len(set(header)) and set(meta) <= set(header), "Invalid header: " + name)
        headers[name] = header
        frames[name] = pd.read_csv(p, usecols=lambda c: c in required, dtype={"filename": str, "participant_id": str}).set_index("filename")
        receipts[name] = {"md5": md5, "sha256": sha(raw), "columns": len(header)}
    full = frames["MultimodalDataset_Full.csv"]
    need(len(full) == 1568 and full.index.is_unique and full.participant_id.nunique() == 196, "Unexpected source size")
    need(full.participant_id.notna().all() and len({norm(x) for x in full.participant_id.unique()}) == 196,
         "Ambiguous participant aliases")
    need(full.label.isin([0, 1]).all() and full.question_number.isin(QUESTIONS).all() and full.side.isin(SPLITS).all(), "Bad design")
    need(all(source_condition(f) == y for f, y in zip(full.index, full.label)), "Filename/condition mismatch")
    g = full.groupby(["participant_id", "question_number", "label"]).size()
    need(len(g) == len(full) and g.eq(1).all() and full.groupby("participant_id").size().eq(8).all(), "Incomplete participant-question pair design")
    need(full.groupby("participant_id").side.nunique().eq(1).all(), "Changing side within person")
    joined_features = set()
    for name, table in frames.items():
        need(table.index.is_unique and set(table.index) == set(full.index), "Source join key mismatch: " + name)
        aligned = table.reindex(full.index)
        for k in meta[1:]:
            need(aligned[k].equals(full[k]), "Metadata join mismatch: " + name + "/" + k)
        shared = sorted(set(MEASUREMENTS + ("audio_snr", "audio_quality_score")) & set(aligned.columns))
        values_checked = 0
        for k in shared:
            a = pd.to_numeric(full[k]); b = pd.to_numeric(aligned[k])
            need(np.isclose(a, b, rtol=1e-10, atol=1e-12, equal_nan=True).all(), "Feature join mismatch: " + name + "/" + k)
            values_checked += len(full)
        if name != "MultimodalDataset_Full.csv":
            joined_features.update(set(FEATURES) & set(shared))
        receipts[name].update(rows=len(table), matched_metadata_values=len(table)*4, selected_numeric_columns_checked=len(shared),
                              selected_numeric_values_checked=values_checked,
                              independently_distinct_table=name != "MultimodalDataset_Full.csv")
    need(joined_features == set(FEATURES), "At least one selected feature lacks a distinct source table")
    # Match the originally frozen eligibility logic exactly, using the original data order and pandas numerical parsing.
    text = full.text_indonesian_normalized.fillna("").map(norm)
    dupe = text.map(pd.DataFrame({"text": text, "person": full.participant_id}).groupby("text").person.nunique()).gt(1)
    numeric = full[list(FEATURES)].apply(pd.to_numeric)
    signatures = pd.util.hash_pandas_object(numeric, index=False)
    feature_dup = signatures.duplicated(keep=False)
    split_of = {}
    for side, counts in SPLITS.items():
        people = sorted(set(full.loc[full.side == side, "participant_id"]), key=lambda p: sha(("veritaslab-i3d-v1-20261224|" + p).encode()))
        need(len(people) == sum(counts), "Unexpected side cohort")
        for split, count in zip(PARTITIONS, counts):
            for person in people[:count]:
                need(person not in split_of, "Speaker alias across side")
                split_of[person] = split
            people = people[count:]
    by_filename, counts = {}, Counter()
    for ix, r in full.iterrows():
        q = int(r.question_number)
        f = {k: float(r[k]) for k in FEATURES + ("audio_duration", "audio_quality_score", "audio_snr")}
        f.update(side_B=float(r.side == "B"), **{f"q{i}": float(q == i) for i in QUESTIONS})
        reasons = []
        if not text.loc[ix]: reasons.append("empty_transcript")
        if dupe.loc[ix]: reasons.append("cross_speaker_exact_transcript")
        if feature_dup.loc[ix]: reasons.append("identical_feature_vector")
        if not all(math.isfinite(x) for x in f.values()): reasons.append("nonfinite_feature")
        if not (f["audio_snr"] >= 20 and f["audio_duration"] > 0): reasons.append("audio_quality")
        counts.update(reasons)
        by_filename[ix] = {"person": r.participant_id, "question": q, "side": r.side, "label": int(r.label),
                           "split": split_of[r.participant_id], "features": f, "exclusions": reasons}
    need(dict(counts) == pilot_report["audit"]["exclusions"], "Independent exclusion totals differ")
    # Field names are schema facts only. Do not infer chronology from file row order or participant IDs.
    timing_fields = sorted({c for fields in headers.values() for c in fields if any(
        token in c.lower() for token in ("timestamp", "recording_order", "recorded_at", "session_time", "recording_time", "presentation_order", "question_text", "prompt_text"))})
    return by_filename, {"tables": receipts, "all_127_features_cross_checked": True, "source_rows": len(full),
                         "source_speakers": len(split_of), "source_pairs": len(full)//2,
                         "observed_sides": {s: len(set(full.loc[full.side == s, "participant_id"])) for s in SPLITS},
                         "chronology_or_prompt_candidate_columns": timing_fields,
                         "aggregate_exclusions_recomputed": dict(counts)}

def validate_frozen(by_filename, blind, keydir, pilot_report):
    """Verify all 1,568 case metadata/feature/eligibility joins to the original frozen partitions."""
    audit = pilot_report["audit"]
    need(read_json(blind / "audit.json") == audit, "Frozen audit differs")
    secret = (keydir / "pseudonym-key.bin").read_bytes()
    need(len(secret) == 32, "Unexpected pseudonym key size")
    by_case = {}
    for filename, r in by_filename.items():
        cid = opaque(secret, "case", filename)
        need(cid not in by_case, "Opaque case collision")
        by_case[cid] = {**r, "speaker": opaque(secret, "speaker", r["person"])}
    key_rows = read_json(keydir / "test-key.json", PINS["original_key"])
    keys = {r["id"]: r for r in key_rows}
    need(len(keys) == len(key_rows) == 528, "Unexpected key inventory")
    visited, seen_speakers = set(), set()
    for split in PARTITIONS:
        records = read_json(blind / (split + ".json"), audit["blind_sha256"][split])
        people = set()
        for row in records:
            cid = row["id"]
            need(cid not in visited and cid in by_case, "Duplicate/missing frozen case")
            visited.add(cid)
            src = by_case[cid]
            people.add(src["speaker"])
            need(split == src["split"] and all(row[k] == src[k] for k in ("speaker", "side", "question")), "Frozen design mismatch")
            need(split != "test" or cid in keys, "Original evidence case missing")
            evidence = keys[cid] if split == "test" else row
            need(all(evidence[k] == row[k] for k in ("id", "speaker", "side", "question")) and evidence["label"] == src["label"], "Frozen case label mismatch")
            need(row["exclusions"] == src["exclusions"], "Independent exclusion mask mismatch")
            need(row["features"] == (None if src["exclusions"] else src["features"]), "Frozen feature values differ")
        need(not (people & seen_speakers), "Frozen participant overlap")
        seen_speakers.update(people)
    need(visited == set(by_case) and len(seen_speakers) == 196, "Unjoined frozen source cases")
    need(set(keys) == {cid for cid, r in by_case.items() if r["split"] == "test"}, "Unjoined original test key")
    # Drop raw participant names now; case/speaker IDs remain private in memory.
    return {cid: {k: v for k, v in r.items() if k != "person"} for cid, r in by_case.items()}

def validate_pairs(by_case, manifest, pair_key):
    """Derive both original condition and original pair order independently."""
    pairs, used = {}, set()
    by_person = defaultdict(list)
    for cid, r in by_case.items():
        by_person[r["speaker"]].append((cid, r))
    for row in manifest:
        pid = row["id"]; a_id, b_id = row["a_case"], row["b_case"]
        need(pid not in pairs and a_id != b_id and a_id not in used and b_id not in used, "Duplicate pair case")
        need(a_id in by_case and b_id in by_case, "Pair case missing from source")
        a, b = by_case[a_id], by_case[b_id]
        need(all(a[k] == b[k] for k in ("speaker", "side", "question", "split")) and
             all(row[k] == a[k] for k in ("speaker", "question", "split")) and {a["label"], b["label"]} == {0, 1}, "Invalid pair join")
        q = a["question"]
        need(pid == sha(f"pair-01-v1|{a['speaker']}|{q}".encode()), "Pair ID mismatch")
        expected_order = sorted((a_id, b_id))
        if int(sha(f"pair-01-order|52|{pid}".encode()), 16) & 1:
            expected_order.reverse()
        need(expected_order == [a_id, b_id], "Frozen A/B assignment mismatch")
        complete = not a["exclusions"] and not b["exclusions"]
        shared = [held for held in QUESTIONS if complete and sum(not r["exclusions"] and r["question"] not in (q, held)
                  for _, r in by_person[a["speaker"]]) >= 2]
        need(row["eligible"] == complete and row["shared_held_questions"] == shared and
             row["a_exclusions"] == a["exclusions"] and row["b_exclusions"] == b["exclusions"], "Pair reference/eligibility mismatch")
        neg, pos = (a, b) if a["label"] == 0 else (b, a)
        pairs[pid] = {"speaker": a["speaker"], "split": a["split"], "side": a["side"], "question": q,
                      "positive": pos, "negative": neg, "a_label": a["label"], "eligible": complete,
                      "shared": shared}
        used.update((a_id, b_id))
    need(used == set(by_case) and len(pairs) == 784, "Incomplete pairing")
    test = {i: p for i, p in pairs.items() if p["split"] == "test"}
    key = {r["id"]: r for r in pair_key}
    need(len(key) == len(pair_key) == 264 and set(key) == set(test), "Pair scoring key support differs")
    for pid, row in key.items():
        p = test[pid]
        need((row["speaker"], row["question"], row["label"]) == (p["speaker"], p["question"], p["a_label"]), "Pair scoring key label differs")
    return pairs

def attrition(pairs):
    out = []
    for split in PARTITIONS:
        for q in QUESTIONS:
            for side in ("all", "A", "B"):
                rows = [p for p in pairs.values() if p["split"] == split and p["question"] == q and (side == "all" or p["side"] == side)]
                c = Counter()
                reason_counts = {"positive": Counter(), "negative": Counter()}
                for p in rows:
                    mpos = bool(p["positive"]["exclusions"]); mneg = bool(p["negative"]["exclusions"])
                    c["both_missing" if mpos and mneg else "positive_only_missing" if mpos else "negative_only_missing" if mneg else "complete"] += 1
                    reason_counts["positive"].update(p["positive"]["exclusions"])
                    reason_counts["negative"].update(p["negative"]["exclusions"])
                n = len(rows)
                out.append({"split": split, "question": q, "side": side, "planned_pairs": n,
                            **{k: c[k] for k in ("complete", "positive_only_missing", "negative_only_missing", "both_missing")},
                            "positive_eligible_rows": n - c["positive_only_missing"] - c["both_missing"],
                            "negative_eligible_rows": n - c["negative_only_missing"] - c["both_missing"],
                            "paired_missingness_difference_positive_minus_negative": (c["positive_only_missing"] - c["negative_only_missing"]) / n if n else None,
                            "exclusion_reasons_by_condition": {k: dict(v) for k, v in reason_counts.items()}})
    return out

def audit_forecasts(pairs, forecasts, pair_report):
    need(forecasts["manifest_sha256"] == PINS["pair_manifest"] and forecasts["protocol_sha256"] == PINS["pair_protocol"], "Forecast receipt mismatch")
    out = {}
    for q in QUESTIONS:
        expected = {i: p for i, p in pairs.items() if p["split"] == "test" and p["question"] == q}
        supported = {i for i, p in expected.items() if p["eligible"] and q in p["shared"]}
        fold = forecasts["folds"][str(q)]
        arm = fold["predictions"]["length_duration_only"]
        need(set(arm) == set(expected) and {i for i, v in arm.items() if v is not None} == supported, "Forecast support mismatch")
        credits = {i: pair_credit(expected[i]["a_label"], arm[i]) for i in supported}
        count = Counter(credits.values())
        n = len(credits)
        m = pair_report["folds"][str(q)]["metrics"]["length_duration_only"]
        brier = math.fsum((arm[i] - expected[i]["a_label"])**2 for i in sorted(supported)) / n
        accuracy = math.fsum(credits.values()) / n
        need((m["wins"], m["losses"], m["ties"], m["eligible"], m["planned"]) ==
             (count[1], count[0], count[.5], n, len(expected)) and math.isclose(accuracy, m["accuracy"], abs_tol=1e-12) and
             math.isclose(brier, m["brier"], abs_tol=1e-12), "Archived score differs")
        by_side = {}
        for side in SPLITS:
            subset = [v for i, v in credits.items() if expected[i]["side"] == side]
            by_side[side] = {"eligible": len(subset), "wins": subset.count(1), "losses": subset.count(0), "ties": subset.count(.5)}
        diag = fold["diagnostics"]["length_duration_only"]
        out[str(q)] = {"planned": len(expected), "eligible": n, "wins": count[1], "losses": count[0], "ties": count[.5],
                       "accuracy": accuracy, "brier": brier, "calibration_slope": diag["calibration_slope"],
                       "negative_slope_neutral": diag["negative_slope_neutral"], "by_side": by_side}
    need(out["4"]["wins"] == 2 and out["4"]["losses"] == 40 and out["4"]["ties"] == 0, "Q4 historical counts mismatch")
    return out

def summarize_deltas(values, weights):
    """Weighted participant-block summaries. Values one paired difference per person."""
    import numpy as np
    v = np.asarray(values, dtype=float)
    w = np.asarray(weights, dtype=np.int64)
    need(v.ndim == 1 and w.ndim == 2 and w.shape[1] == len(v), "Bootstrap support mismatch")
    keep = np.isfinite(v)
    v, w = v[keep], w[:, keep]
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None, "median": None, "sd": None, "dz": None, "direction": None,
                "positive": 0, "negative": 0, "ties": 0, "p_sign": None,
                **{f"{k}_ci95": [None, None] for k in ("mean", "median", "sd", "dz", "direction")}, "dz_valid_draws": 0}
    mean = float(v.mean())
    sd = (0. if np.all(v == v[0]) else float(v.std(ddof=1))) if n > 1 else None
    dz = mean / sd if sd and sd > 0 else None
    signs = np.sign(v)
    positive, negative = int((signs > 0).sum()), int((signs < 0).sum())
    direction = (positive + .5 * int((signs == 0).sum())) / n
    # Stable centered sums; bootstrap weights preserve the complete-pair support.
    count = w.sum(axis=1)
    centered = v - mean
    total = w @ centered
    delta = np.divide(total, count, out=np.full(len(w), np.nan), where=count > 0)
    bs_mean = mean + delta
    ss = w @ (centered**2) - count * delta**2
    variance = np.divide(np.maximum(0., ss), count - 1, out=np.full(len(w), np.nan), where=count > 1)
    bs_direction = np.divide(w @ ((signs + 1)/2), count, out=np.full(len(w), np.nan), where=count > 0)
    # Exact median of the participant bootstrap multiset, including even-count averages.
    order = np.argsort(v, kind="stable")
    cum = w[:, order].cumsum(axis=1)
    # Force exact zero variance for constant bootstrap multisets, avoiding floating
    # cancellation that could create a spurious huge standardized difference.
    first = (cum == 0).sum(axis=1).clip(0, n-1)
    last = (cum < count[:, None]).sum(axis=1).clip(0, n-1)
    variance[(count > 1) & (v[order[first]] == v[order[last]])] = 0.
    bs_sd = np.sqrt(variance)
    bs_dz = np.divide(bs_mean, bs_sd, out=np.full(len(w), np.nan), where=bs_sd > 0)
    lo = (count - 1)//2
    hi = count//2
    idx_lo = (cum <= lo[:, None]).sum(axis=1).clip(0, n-1)
    idx_hi = (cum <= hi[:, None]).sum(axis=1).clip(0, n-1)
    bs_median = (v[order[idx_lo]] + v[order[idx_hi]])/2
    bs_median[count == 0] = np.nan
    def ci(x):
        good = x[np.isfinite(x)]
        return [float(a) for a in np.percentile(good, [2.5, 97.5])] if len(good) else [None, None]
    return {"n": n, "mean": mean, "median": float(np.median(v)), "sd": sd, "dz": dz, "direction": direction,
            "positive": positive, "negative": negative, "ties": n-positive-negative, "p_sign": sign_p(positive, negative),
            "mean_ci95": ci(bs_mean), "median_ci95": ci(bs_median), "sd_ci95": ci(bs_sd), "dz_ci95": ci(bs_dz),
            "direction_ci95": ci(bs_direction), "dz_valid_draws": int(np.isfinite(bs_dz).sum())}

def stats_for_cohort(pairs, split, eligible):
    import numpy as np
    from scipy.stats import friedmanchisquare
    people = sorted({p["speaker"] for p in pairs.values() if p["split"] == split})
    index = {s: i for i, s in enumerate(people)}
    values = np.full((len(people), 4, len(MEASUREMENTS)), np.nan)
    for p in pairs.values():
        if p["split"] != split or (eligible and not p["eligible"]):
            continue
        i = index[p["speaker"]]; q = p["question"] - 1
        values[i, q] = [p["positive"]["features"][f] - p["negative"]["features"][f] for f in MEASUREMENTS]
    weights = np.random.default_rng(SEED).multinomial(len(people), [1/len(people)]*len(people), size=BOOTSTRAP_DRAWS)
    effects, interaction, direction_rows = [], [], []
    for j, f in enumerate(MEASUREMENTS):
        tested = f in FEATURES
        q_effects = []
        for i, q in enumerate(QUESTIONS):
            m = summarize_deltas(values[:, i, j], weights)
            p_adj = min(1., m["p_sign"] * len(FEATURES) * 4) if tested and m["p_sign"] is not None else None
            if not tested: m["p_sign"] = None
            row = {"feature": f, "question": q, "is_non_nuisance": tested, **m, "p_sign_bonferroni": p_adj}
            q_effects.append(row); effects.append(row)
        pattern = directions([m["direction"] if m["direction"] is not None else .5 for m in q_effects], .5)
        mean_pattern = directions([m["mean"] if m["mean"] is not None else 0. for m in q_effects])
        direction_rows.append({"feature": f, "is_non_nuisance": tested, "sign_pattern": pattern, "mean_pattern": mean_pattern,
                               "all_questions_same_sign": consistent(pattern), "all_questions_same_mean": consistent(mean_pattern),
                               "q4_sign_reversal": q4_reversal(pattern), "q4_mean_reversal": q4_reversal(mean_pattern),
                               "all_questions_significant": tested and all(m["p_sign_bonferroni"] is not None and m["p_sign_bonferroni"] < .05 for m in q_effects)})
        a = values[:, :, j]
        keep = np.isfinite(a).all(axis=1)
        complete = a[keep]
        contrast = complete[:, 3] - complete[:, :3].mean(axis=1)
        m = summarize_deltas(contrast, weights[:, keep])
        if len(complete) < 2:
            friedman_stat = friedman_p = None
        elif np.all(complete == complete[:, :1]):
            friedman_stat, friedman_p = 0., 1.
        else:
            result = friedmanchisquare(*complete.T)
            friedman_stat, friedman_p = float(result.statistic), float(result.pvalue)
            need(math.isfinite(friedman_stat) and math.isfinite(friedman_p), "Nonfinite repeated-measures statistic")
        sign_adj = min(1., m["p_sign"] * len(FEATURES) * 2) if tested and m["p_sign"] is not None else None
        friedman_adj = min(1., friedman_p * len(FEATURES) * 2) if tested and friedman_p is not None else None
        if not tested: m["p_sign"] = friedman_p = None
        interaction.append({"feature": f, "contrast": "q4_minus_mean_q1_q2_q3", "is_non_nuisance": tested,
                            **m, "p_sign_bonferroni": sign_adj, "friedman_statistic": friedman_stat,
                            "friedman_p": friedman_p, "friedman_p_bonferroni": friedman_adj})
    return effects, interaction, direction_rows

def write_csv(path, rows):
    """Round only presentation fields; all internal arithmetic and significance use full precision."""
    def scalar(x):
        return f"{x:.12g}" if isinstance(x, float) else x
    def flatten(r):
        out = {}
        for k, v in r.items():
            if k.endswith("_ci95"):
                out[k+"_low"], out[k+"_high"] = map(scalar, v)
            else: out[k] = scalar(v)
        return out
    records = [flatten(r) for r in rows]
    with owner_only_text(path, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(records)

def length_support(pairs):
    """Length-only signs under the exact frozen held-Q4 fit/cal/test support, not a model refit."""
    import numpy as np
    out = []
    for split in PARTITIONS:
        for q in QUESTIONS:
            if (split == "test") != (q == 4):
                continue
            for side in ("all", "A", "B"):
                r = [p for p in pairs.values() if p["split"] == split and p["question"] == q and
                     p["eligible"] and 4 in p["shared"] and (side == "all" or p["side"] == side)]
                for f in LENGTH:
                    d = np.asarray([p["positive"]["features"][f] - p["negative"]["features"][f] for p in r])
                    n = len(d)
                    positive, negative = int((d > 0).sum()), int((d < 0).sum())
                    out.append({"split": split, "question": q, "side": side, "feature": f, "pairs": n,
                                "mean_delta": float(d.mean()) if n else None, "median_delta": float(np.median(d)) if n else None,
                                "positive": positive, "negative": negative, "ties": n-positive-negative,
                                "positive_direction_frequency": (positive + .5*(n-positive-negative))/n if n else None})
    return out

def length_by_side(pairs):
    """Descriptive checks before and after selection, preserving A/B strata."""
    import numpy as np
    out = []
    for split in (*PARTITIONS, "all_partitions"):
        for q in QUESTIONS:
            for side in ("all", "A", "B"):
                for support in ("all_source", "eligible"):
                    r = [p for p in pairs.values() if
                         (split == "all_partitions" or p["split"] == split) and p["question"] == q
                         and (side == "all" or p["side"] == side) and (support == "all_source" or p["eligible"])]
                    for f in LENGTH:
                        d = np.asarray([p["positive"]["features"][f] - p["negative"]["features"][f] for p in r])
                        d = d[np.isfinite(d)]
                        n = len(d); positive, negative = int((d > 0).sum()), int((d < 0).sum())
                        out.append({"split": split, "question": q, "side": side, "support": support,
                                    "feature": f, "pairs": n, "mean_delta": float(d.mean()) if n else None,
                                    "median_delta": float(np.median(d)) if n else None, "positive": positive,
                                    "negative": negative, "ties": n-positive-negative,
                                    "positive_direction_frequency": (positive + .5*(n-positive-negative))/n if n else None})
    return out

def aggregate_summary(all_stats):
    summary = {}
    for name, (effects, interaction, dirs) in all_stats.items():
        prior = [r for r in dirs if r["is_non_nuisance"]]
        ints = [r for r in interaction if r["is_non_nuisance"]]
        counts = {k: sum(bool(r[k]) for r in prior) for k in ("all_questions_same_sign", "all_questions_same_mean",
                    "q4_sign_reversal", "q4_mean_reversal", "all_questions_significant")}
        counts["same_sign_and_all_significant"] = sum(r["all_questions_same_sign"] and r["all_questions_significant"] for r in prior)
        counts["significant_q4_contrast"] = sum(r["p_sign_bonferroni"] is not None and r["p_sign_bonferroni"] < .05 for r in ints)
        counts["significant_friedman"] = sum(r["friedman_p_bonferroni"] is not None and r["friedman_p_bonferroni"] < .05 for r in ints)
        counts["pairs_by_question"] = {str(q): sorted({r["n"] for r in effects if r["question"] == q}) for q in QUESTIONS}
        counts["complete_four_question_people"] = sorted({r["n"] for r in ints})
        counts["length_effects"] = [{k: r[k] for k in ("feature", "question", "n", "median", "mean", "dz", "direction")}
                                     for r in effects if r["feature"] in LENGTH]
        summary[name] = counts
    for split in ("fit", "test"):
        all_map = {(r["feature"], r["question"]): r for r in all_stats[split+"_all"][0] if r["is_non_nuisance"]}
        elig_map = {(r["feature"], r["question"]): r for r in all_stats[split+"_eligible"][0] if r["is_non_nuisance"]}
        for q in QUESTIONS:
            changed = 0; differences = []
            for f in FEATURES:
                a, b = all_map[f, q]["direction"], elig_map[f, q]["direction"]
                if a is not None and b is not None:
                    changed += directions([a], .5) != directions([b], .5)
                    differences.append(abs(a - b))
            summary[split+"_eligible"].setdefault("selection_descriptive_comparison", {})[str(q)] = {
                "non_nuisance_sign_class_changes_vs_all": changed,
                "max_abs_direction_frequency_change": max(differences) if differences else None}
    return summary

def check_prior_fit_direction(effects, directions_rows):
    """Independently match #54 archived fit-only direction and sign-test results."""
    path = ROOT.parent / "question-shift" / "fit-direction.aggregate.csv"
    need(sha(path.read_bytes()) == PINS["question_shift_direction_csv"], "Prior fit-direction CSV changed")
    with path.open(newline="") as stream:
        prior = {r["feature"]: r for r in csv.DictReader(stream)}
    need(set(prior) == set(FEATURES), "Prior feature set changed")
    mapped = {(r["feature"], r["question"]): r for r in effects if r["is_non_nuisance"]}
    dmap = {r["feature"]: r for r in directions_rows if r["is_non_nuisance"]}
    for name in FEATURES:
        for q in QUESTIONS:
            here = mapped[name, q]
            need(math.isclose(float(prior[name][f"q{q}_effect"]), here["direction"], abs_tol=1e-12, rel_tol=0.) and
                 math.isclose(float(prior[name][f"q{q}_sign_p"]), here["p_sign"], abs_tol=1e-12, rel_tol=0.), "Prior fit-direction numeric result differs")
        need(prior[name]["stable_direction"] == str(dmap[name]["all_questions_same_sign"]) and
             prior[name]["all_questions_significant"] == str(dmap[name]["all_questions_significant"]), "Prior fit-direction flag differs")
    return {"feature_question_direction_and_sign_p_cells_matched": len(FEATURES)*4,
            "feature_direction_and_significance_flags_matched": len(FEATURES), "absolute_tolerance": 1e-12}

PRIMARY_PUBLIC_COUNTS = (
    "all_questions_same_sign",
    "q4_sign_reversal",
    "same_sign_and_all_significant",
    "significant_q4_contrast",
    "significant_friedman",
)


def git_worktree_marker(directory):
    """Identify Git metadata without mistaking an empty sandbox marker for Git.

    Treat incomplete nonempty markers and unreadable/broken metadata as unsafe.
    A valid checkout has a .git metadata directory (HEAD/config), or a .git
    pointer file (gitdir: ...), including linked worktrees and submodules.
    """
    import stat
    marker = directory / ".git"
    try:
        mode = marker.stat().st_mode
    except FileNotFoundError:
        # A dangling symlink is ambiguous, not an ordinary absent marker.
        return marker.is_symlink()
    except OSError:
        return True
    try:
        if stat.S_ISDIR(mode):
            # Real Git metadata contains HEAD/config and/or other entries.
            # Empty execution-sandbox sentinel directories are not repositories.
            return next(marker.iterdir(), None) is not None
        if stat.S_ISREG(mode):
            # A worktree pointer is nonempty; refuse malformed nonempty markers
            # too, rather than risk directing a detailed audit into a checkout.
            with marker.open("rb") as stream:
                return bool(stream.read(1))
        return True
    except OSError:
        return True


GIT_WORKTREE_ENV = frozenset({
    "GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR", "GIT_INDEX_FILE",
    "GIT_CONFIG", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_SYSTEM",
    "GIT_CONFIG_COUNT", "GIT_CONFIG_PARAMETERS",
})


def private_destination(path):
    """Refuse Git worktree overrides and resolved paths inside a marked checkout."""
    need(not any(value and (name in GIT_WORKTREE_ENV or
                           name.startswith(("GIT_CONFIG_KEY_", "GIT_CONFIG_VALUE_")))
                 for name, value in os.environ.items()),
         "Detailed audit must run without Git worktree/configuration environment overrides")
    target = path.resolve()
    repo = ROOT.parents[2].resolve()
    need(not target.is_relative_to(repo), "Detailed audit must be written outside the repository")
    need(not any(git_worktree_marker(p) for p in (target, *target.parents)),
         "Detailed audit must be written outside any Git working tree")
    return target


def verify_fit_attrition(rows):
    """Verify descriptive condition asymmetry and variation by question privately.

    This is not a significance test, nor an inference that missingness causes
    the feature effects. Pooled primary-fit cells are used solely to validate
    the qualitative statement; no counts or rates are returned or emitted.
    """
    need(isinstance(rows, list) and all(isinstance(row, dict) for row in rows),
         "Missing or malformed private attrition inventory")
    fit = [row for row in rows if row.get("split") == "fit" and row.get("side") == "all"]
    need(len(fit) == len(QUESTIONS) and
         all(type(row.get("question")) is int for row in fit) and
         {row["question"] for row in fit} == set(QUESTIONS),
         "Incomplete or duplicate pooled primary-fit attrition cells")
    planned = sum(counts[0] for counts in SPLITS.values())
    fields = ("complete", "positive_only_missing", "negative_only_missing", "both_missing")
    differences = []
    for row in fit:
        counts = [row.get(k) for k in fields]
        need(type(row.get("planned_pairs")) is int and row["planned_pairs"] == planned and
             all(type(n) is int and n >= 0 for n in counts) and sum(counts) == planned,
             "Inconsistent private primary-fit attrition partition")
        complete, positive_only, negative_only, both = counts
        expected_positive, expected_negative = complete + negative_only, complete + positive_only
        need(type(row.get("positive_eligible_rows")) is int and
             row["positive_eligible_rows"] == expected_positive and
             type(row.get("negative_eligible_rows")) is int and
             row["negative_eligible_rows"] == expected_negative,
             "Inconsistent private condition eligibility counts")
        diff = Fraction(positive_only - negative_only, planned)
        recorded = row.get("paired_missingness_difference_positive_minus_negative")
        need(type(recorded) in (int, float) and recorded == float(diff),
             "Inconsistent private missingness difference")
        differences.append(diff)
    need(any(differences) and len(set(differences)) > 1,
         "Primary-fit condition missingness asymmetry varying by question not verified")


def project_public(report, side_rows, erratum_sha256):
    """Strict positive allowlist: no numeric participant-level sufficient statistics.

    Only corpus verification totals, counts of findings over the single primary
    feature family, and nonnumeric statements derived from private evidence are
    returned. No fallback or automatic nested-dictionary promotion.
    """
    need(report["protocol_sha256"] == sha((ROOT / "protocol.json").read_bytes()),
         "Unexpected scientific protocol digest")
    need(erratum_sha256 == sha((ROOT / "protocol.erratum.json").read_bytes()),
         "Unexpected public release policy digest")
    sv = report["source_validation"]
    crosscheck = report["prior_question_shift_fit_direction_crosscheck"]
    need(len(sv["tables"]) == 7 and sv["source_rows"] == 1568 and sv["source_speakers"] == 196
         and sv["source_pairs"] == 784 and sv["all_127_features_cross_checked"] is True
         and report["verified_original_case_joins"] == 1568 and report["verified_pair_manifest_joins"] == 784
         and crosscheck["feature_question_direction_and_sign_p_cells_matched"] == 508
         and crosscheck["feature_direction_and_significance_flags_matched"] == 127,
         "Corpus verification totals differ")
    primary = report["effect_summary"]["fit_eligible"]
    counts = {}
    for field in PRIMARY_PUBLIC_COUNTS:
        count = primary[field]
        need(type(count) is int and 0 <= count <= 127, "Invalid public feature-family count")
        counts[field] = count
    q4 = report["length_forecast_replay"]["4"]
    need((q4["wins"], q4["losses"], q4["ties"], q4["eligible"], q4["planned"]) == (2,40,0,42,66)
         and q4["calibration_slope"] > 0 and not q4["negative_slope_neutral"],
         "Historical length-arm verification differs")
    subset = {(r["side"], r["question"], r["feature"]): r for r in side_rows
              if r["split"] == "all_partitions" and r["support"] == "all_source"
              and r["side"] in SPLITS and r["feature"] in ("word_count_id", "audio_duration")
              and r["question"] in (1, 4)}
    need(len(subset) == 8 and all(subset[side, 1, f]["median_delta"] < 0 <
         subset[side, 4, f]["median_delta"] for side in SPLITS for f in ("word_count_id", "audio_duration")),
         "Expected source-level reversal not verified")
    verify_fit_attrition(report.get("attrition"))
    primary_selection = primary["selection_descriptive_comparison"]
    need(any(v["non_nuisance_sign_class_changes_vs_all"] > 0 for v in primary_selection.values()),
         "Expected selection contrast not verified")
    need(report["new_model_fits"] == 0 and report["strict_raw_media_eligible"] == 0,
         "Unexpected new model or strict-media eligibility")
    # Build exactly this object. Never serialize the private report, any private
    # row or any per-feature, side, partition, support or question table here.
    return {
        "schema_version": 2,
        "public_release": "coarse_summary_v2",
        "scope": "Retrospective controlled-task audit; no factuality or intent inference",
        "protocol_sha256": report["protocol_sha256"],
        "privacy_erratum_sha256": erratum_sha256,
        "integrity": {
            "source_tables_verified": 7,
            "source_case_joins_verified": 1568,
            "source_participants_verified": 196,
            "pair_manifest_joins_verified": 784,
            "distinct_table_feature_checks_verified": 127,
            "prior_direction_and_sign_p_cells_verified": 508,
            "prior_direction_and_significance_flags_verified": 127,
            "frozen_exclusion_masks_verified": True,
        },
        "primary_fit_feature_family": {"selected_features": 127, **counts},
        "conclusions": {
            "historical_length_arm_replay_verified": True,
            "negative_calibration_not_explanation": True,
            "source_length_reversal_present_before_exclusion_in_both_observed_sides": True,
            "condition_question_related_selection_observed": True,
            "actual_recording_order_and_prompt_wording_unresolved": True,
            "exposed_test_descriptive_not_model_selection": True,
        },
        "new_model_fits": 0,
        "strict_independent_raw_media_gate_met": False,
        "detailed_results": "Owner-private aggregate archive only; not included in the public projection",
    }


def run(args):
    output = private_destination(args.private_output)
    public = args.public_output.resolve() if args.public_output is not None else None
    if public is not None:
        need(public != output and not public.is_relative_to(output) and not output.is_relative_to(public),
             "Separate public and private output directories required")
        need(not public.exists(), "Public output directory already exists")
    need(not output.exists(), "Private output directory already exists")
    import numpy as np
    import pandas as pd
    import scipy
    need(len(FEATURES) == len(set(FEATURES)) == 127, "Feature whitelist mismatch")
    pilot = read_json(PILOT / "report.aggregate.json", PINS["pilot_report"])
    read_json(PILOT / "protocol.json", PINS["pilot_protocol"])
    need(sha((PILOT / "run_frozen.py").read_bytes()) == PINS["pilot_runner"], "Frozen runner changed")
    cal_audit = read_json(PILOT / "report.calibration-audit.json", PINS["calibration_audit"])
    need(cal_audit["negative_slopes"] == 0 and all(v > 0 for slopes in cal_audit["calibration_slopes"].values() for v in slopes.values()), "Calibration audit changed")
    pair_report = read_json(PAIR / "report.aggregate.json", PINS["pair_report"])
    read_json(PAIR / "protocol.json", PINS["pair_protocol"])
    manifest = read_json(args.paired / "manifest.json", PINS["pair_manifest"])
    pair_key = read_json(args.paired / "test-pair-key.json", PINS["pair_key"])
    forecasts = read_json(args.predictions, PINS["pair_predictions"])
    source, provenance = validate_source(args.source, pilot)
    by_case = validate_frozen(source, args.blind, args.keydir, pilot)
    pairs = validate_pairs(by_case, manifest, pair_key)
    forecast_replay = audit_forecasts(pairs, forecasts, pair_report)
    attrition_rows = attrition(pairs)
    lsupport = length_support(pairs)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    all_stats = {}
    hashes = {}
    for split in ("fit", "test"):
        for eligible in (True, False):
            name = split + ("_eligible" if eligible else "_all")
            result = stats_for_cohort(pairs, split, eligible)
            all_stats[name] = result
            for tag, rows in zip(("effects", "interaction", "directions"), result):
                p = output / f"{name}.{tag}.aggregate.csv"
                write_csv(p, rows)
                hashes[p.name] = sha(p.read_bytes())
    p = output / "length-held-q4-support.aggregate.csv"
    write_csv(p, lsupport)
    hashes[p.name] = sha(p.read_bytes())
    side_rows = length_by_side(pairs)
    p = output / "length-by-side.aggregate.csv"
    write_csv(p, side_rows)
    hashes[p.name] = sha(p.read_bytes())
    directions_verified = check_prior_fit_direction(all_stats["fit_eligible"][0], all_stats["fit_eligible"][2])
    report = {"scope": "post-hoc descriptive audit; no model fitting, inversion or independent real-world factuality evaluation",
              "protocol_sha256": sha((ROOT / "protocol.json").read_bytes()), "input_artifacts_sha256": PINS,
              "dependency_versions": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__},
              "source_validation": provenance, "original_blind_sha256": pilot["audit"]["blind_sha256"],
              "verified_original_case_joins": len(by_case), "verified_pair_manifest_joins": len(pairs),
              "prior_question_shift_fit_direction_crosscheck": directions_verified,
              "length_forecast_replay": forecast_replay, "prior_pilot_calibration_slopes": cal_audit["calibration_slopes"],
              "attrition": attrition_rows, "effect_summary": aggregate_summary(all_stats), "aggregate_csv_sha256": hashes,
              "recording_order": {"observed": "one A/B side per participant and Q1-Q4 IDs agree across all source tables",
                                  "unobserved": "actual recording timestamps/order, stimulus-to-question wording, participant-level counterbalancing adherence; CSV row order is not chronology"},
              "private_publication": "owner-private detailed aggregate audit; never publish these artifacts", "new_model_fits": 0, "strict_raw_media_eligible": 0}
    write_json(output / "report.aggregate.json", report)
    print("Owner-private detailed audit complete; no granular results emitted.")
    if public is not None:
        projected = project_public(report, side_rows, sha((ROOT / "protocol.erratum.json").read_bytes()))
        public.mkdir(mode=0o700, parents=True, exist_ok=False)
        write_json(public / "report.aggregate.json", projected)
        print("Coarse public projection SHA-256", sha((public / "report.aggregate.json").read_bytes()))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "blind", "keydir", "paired", "predictions"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--private-output", type=Path, required=True, help="Required owner-private destination outside every Git working tree")
    parser.add_argument("--public-output", type=Path, help="Optional separate coarse summary directory; no detailed artifacts")
    run(parser.parse_args())

if __name__ == "__main__":
    main()
