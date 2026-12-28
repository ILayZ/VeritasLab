"""Independent C-05/C-06 synthetic audit tests for POLLY selection (#104, #107, #108).

Author: Google Antigravity (Hydrogen)
Strictly synthetic RFC-2606 (.invalid) data only; no real POLLY records or media.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import random
import unittest

# Only skip when the sibling module is genuinely absent, not if its import fails.
HAS_POLLY_SELECTION = importlib.util.find_spec("veritaslab.polly_selection") is not None
if HAS_POLLY_SELECTION:
    from veritaslab import polly_selection as ps
else:
    ps = None  # type: ignore[assignment]


def _row(
    subject: str,
    url: str,
    start: str | None,
    end: str | None,
    label: str,
    verification_url: str = "",
    country: str = "SYNTH",
    language: str = "en",
    **extra: object,
) -> dict[str, object]:
    out: dict[str, object] = {
        "subject_name": f"SYNTH_{subject}",
        "video_url": url,
        "clip_start": start,
        "clip_end": end,
        "label": label,
        "verification_url": verification_url,
        "country": country,
        "language": language,
    }
    out.update(extra)
    return out


def _parse_mss(raw: str) -> int:
    m, s = raw.split(":")
    return int(m) * 60 + int(s)


def _observable_contrast(rows: list[dict[str, object]]) -> float:
    """Reference A-13 primary contrast using ONLY (subject_name, video_url, label, clip_start)."""
    by_subj: dict[str, list[dict[str, object]]] = {}
    for r in rows:
        by_subj.setdefault(str(r["subject_name"]), []).append(r)
    scores: list[float] = []
    for items in by_subj.values():
        if len(items) != 2:
            continue
        f_rows = [x for x in items if x["label"] == "F"]
        t_rows = [x for x in items if x["label"] == "T"]
        if len(f_rows) != 1 or len(t_rows) != 1:
            continue
        if str(f_rows[0]["video_url"]).strip() != str(t_rows[0]["video_url"]).strip():
            continue
        sf = _parse_mss(str(f_rows[0]["clip_start"]))
        st = _parse_mss(str(t_rows[0]["clip_start"]))
        scores.append(1.0 if sf > st else (0.5 if sf == st else 0.0))
    return sum(scores) / len(scores) - 0.5


class PollyC05StandaloneTests(unittest.TestCase):
    def test_c05_two_scenarios_same_observable_ft_different_truth(self) -> None:
        """C-05: identical observable F/T and metadata with opposite underlying truth."""
        observable_rows = [
            _row("H_S1", "https://synthetic.invalid/watch?v=h01", "2:00", "2:20", "F", "https://factcheck.invalid/h1", language="en"),
            _row("H_S1", "https://synthetic.invalid/watch?v=h01", "1:00", "1:20", "T", "", language="en"),
            _row("H_S2", "https://synthetic.invalid/watch?v=h02", "3:00", "3:20", "F", "https://factcheck.invalid/h2", language="es"),
            _row("H_S2", "https://synthetic.invalid/watch?v=h02", "1:30", "1:50", "T", "", language="es"),
            _row("H_S3", "https://synthetic.invalid/watch?v=h03", "4:00", "4:20", "F", "https://factcheck.invalid/h3", language="fr"),
            _row("H_S3", "https://synthetic.invalid/watch?v=h03", "2:00", "2:20", "T", "", language="fr"),
            _row("H_S4", "https://synthetic.invalid/watch?v=h04", "1:00", "1:20", "F", "https://factcheck.invalid/h4", language="de"),
            _row("H_S4", "https://synthetic.invalid/watch?v=h04", "2:30", "2:50", "T", "", language="de"),
        ]
        # External ground truth (must stay outside observable contrast).
        truth_scenario_a = {
            (r["subject_name"], r["label"]): r["label"] == "F"
            for r in observable_rows
        }
        truth_scenario_b = {key: not value for key, value in truth_scenario_a.items()}
        self.assertEqual(len(truth_scenario_a), 8)
        self.assertEqual(set(truth_scenario_a), set(truth_scenario_b))
        self.assertTrue(all(truth_scenario_a[k] != truth_scenario_b[k] for k in truth_scenario_a))

        world_a = {"observed": copy.deepcopy(observable_rows), "truth": truth_scenario_a}
        world_b = {"observed": copy.deepcopy(observable_rows), "truth": truth_scenario_b}
        self.assertEqual(
            json.dumps(world_a["observed"], sort_keys=True),
            json.dumps(world_b["observed"], sort_keys=True),
        )
        est_a = _observable_contrast(world_a["observed"])
        est_b = _observable_contrast(world_b["observed"])
        self.assertAlmostEqual(est_a, 0.25)
        self.assertEqual(est_a, est_b)

    def test_c05_order_and_side_swap_symmetry_standalone(self) -> None:
        """C-05: row permutation invariance and F<->T sign flip."""
        rows = [
            _row("S1", "https://synthetic.invalid/watch?v=1", "3:00", "3:20", "F", "https://factcheck.invalid/1", language="en"),
            _row("S1", "https://synthetic.invalid/watch?v=1", "1:00", "1:20", "T", "", language="es"),
            _row("S2", "https://synthetic.invalid/watch?v=2", "4:00", "4:20", "F", "https://factcheck.invalid/2", language="en"),
            _row("S2", "https://synthetic.invalid/watch?v=2", "2:00", "2:20", "T", "", language="es"),
            _row("S3", "https://synthetic.invalid/watch?v=3", "1:00", "1:20", "F", "https://factcheck.invalid/3", language="en"),
            _row("S3", "https://synthetic.invalid/watch?v=3", "2:00", "2:20", "T", "", language="es"),
        ]
        ref = _observable_contrast(rows)
        rng = random.Random(20261228)
        perm = list(rows)
        rng.shuffle(perm)
        self.assertAlmostEqual(_observable_contrast(perm), ref)

        swapped = [dict(r, label=("T" if r["label"] == "F" else "F")) for r in rows]
        self.assertAlmostEqual(_observable_contrast(swapped), -ref)


@unittest.skipUnless(HAS_POLLY_SELECTION, "Requires veritaslab.polly_selection (PR #108)")
class PollyC06IntegrationAuditTests(unittest.TestCase):
    def test_c05_leakage_isolation_in_polly_selection(self) -> None:
        rows = [
            _row("L1", "https://synthetic.invalid/watch?v=l1", "1:00", "1:20", "F", "https://factcheck.invalid/1", language="en"),
            _row("L1", "https://synthetic.invalid/watch?v=l1", "1:00", "1:20", "T", "", language="es"),
            _row("L2", "https://synthetic.invalid/watch?v=l2", "2:00", "2:20", "F", "https://factcheck.invalid/2", language="en"),
            _row("L2", "https://synthetic.invalid/watch?v=l2", "2:00", "2:20", "T", "", language="es"),
        ]
        rep = ps.analyze_polly_selection(rows, bootstrap_resamples=100, bootstrap_seed=7)
        self.assertAlmostEqual(rep["primary_contrast"]["estimate_minus_half"], 0.0)

        rows_no_vurl = [dict(r, verification_url="") for r in rows]
        rep2 = ps.analyze_polly_selection(rows_no_vurl, bootstrap_resamples=100, bootstrap_seed=7)
        self.assertEqual(rep["pair_order_sequence_sha256"], rep2["pair_order_sequence_sha256"])
        self.assertNotIn("pair_order_min_digests", rep)
        self.assertEqual(rep["inference"], rep2["inference"])
        self.assertEqual(rep["leakage_positive_control"]["verification_url_presence_all_rows"],
                         {"F": {"present": 2, "absent": 0}, "T": {"present": 0, "absent": 2}})
        self.assertFalse(rep["raw_label_is_ground_truth"])
        self.assertEqual(rep["claim_factuality_status_all"], "U")
        self.assertEqual(rep["primary_contrast"], rep2["primary_contrast"])

        with self.assertRaises(ValueError):
            ps.analyze_polly_selection([dict(r, transcript="leak") for r in rows], bootstrap_resamples=100)

    def test_c06_ce1_youtube_nocookie_alias_blocks_inference(self) -> None:
        rows = [
            _row("Y1", "https://www.youtube.com/watch?v=synth_test_SameClip99", "2:00", "2:20", "F"),
            _row("Y1", "https://www.youtube.com/watch?v=synth_test_SameClip99", "1:00", "1:20", "T"),
            _row("Y2", "https://www.youtube-nocookie.com/embed/synth_test_SameClip99", "3:00", "3:20", "F"),
            _row("Y2", "https://www.youtube-nocookie.com/embed/synth_test_SameClip99", "1:30", "1:50", "T"),
        ]
        rep = ps.analyze_polly_selection(rows, bootstrap_resamples=100, bootstrap_seed=7)
        self.assertEqual(rep["denominators"]["primary_valid_pairs"], 2)
        self.assertEqual(rep["independence_checks"]["cross_pair_aliased_sources"], 1)
        self.assertEqual(rep["independence_checks"]["shared_canonical_sources"], 1)
        self.assertTrue(rep["independence_checks"]["inference_blocked"])
        self.assertEqual(rep["inference"]["bootstrap_ci_95"]["status"], "BLOCKED")
        self.assertEqual(rep["inference"]["exact_two_sided_sign_test"]["status"], "BLOCKED")

    def test_c06_ce2_three_rows_denominator_reconciliation(self) -> None:
        rows = [
            _row("S_THREE", "https://synthetic.invalid/watch?v=s3", "1:00", "1:20", "F"),
            _row("S_THREE", "https://synthetic.invalid/watch?v=s3", "2:00", "2:20", "T"),
            _row("S_THREE", "https://synthetic.invalid/watch?v=s3", "3:00", "3:20", "F"),
            _row("S_OK1", "https://synthetic.invalid/watch?v=ok1", "2:00", "2:20", "F"),
            _row("S_OK1", "https://synthetic.invalid/watch?v=ok1", "1:00", "1:20", "T"),
        ]
        rep = ps.analyze_polly_selection(rows, bootstrap_resamples=100, bootstrap_seed=7)
        denom = rep["denominators"]
        self.assertEqual(denom["total_rows"], 5)
        self.assertEqual(rep["exclusions"]["pairing"], {"not_two_rows": 3})
        self.assertEqual(denom["pairing_excluded_rows"], 3)
        self.assertEqual(denom["eligible_literal_pairs"], 1)
        self.assertEqual(denom["total_rows"], 2 * denom["eligible_literal_pairs"] + denom["pairing_excluded_rows"])

    def test_c06_sensitivity_keeps_separate_denominators(self) -> None:
        rep = ps.analyze_polly_selection(
            ps.generate_synthetic_rows("baseline"), bootstrap_resamples=100, bootstrap_seed=7
        )
        # No assertion about absence/presence of inference on subsets: A-13
        # must freeze that rule. Lock only the separate attrition accounting.
        denom = rep["denominators"]
        self.assertEqual(denom["primary_valid_pairs"], 4)
        self.assertEqual(denom["sensitivity_valid_end_pairs"], 3)
        self.assertEqual(denom["sensitivity_non_overlap_pairs"], 2)
        self.assertEqual(rep["primary_contrast"]["n"], 4)
        self.assertEqual(rep["sensitivity_valid_end_contrast"]["n"], 3)
        self.assertEqual(rep["sensitivity_non_overlap_contrast"]["n"], 2)
        self.assertAlmostEqual(rep["primary_contrast"]["estimate_minus_half"], 0.125)


if __name__ == "__main__":
    unittest.main()
