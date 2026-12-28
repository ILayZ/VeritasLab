"""Synthetic-only unit tests for the preliminary A-13 POLLY selection skeleton (D-12)."""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import random
import re
import unittest
from contextlib import redirect_stderr, redirect_stdout

from veritaslab import polly_selection as ps

EXPECTED_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "protocol_reference",
        "status",
        "synthetic_only",
        "not_a_lie_detector_metric",
        "raw_label_is_ground_truth",
        "claim_factuality_status_all",
        "positive_side",
        "primary_feature_allowlist",
        "hash_policy",
        "denominators",
        "exclusions",
        "independence_checks",
        "primary_contrast",
        "sensitivity_valid_end_contrast",
        "sensitivity_non_overlap_contrast",
        "inference",
        "leakage_positive_control",
        "pair_order_sequence_sha256",
        "unresolved_protocol_rules",
        "d13_blockers",
    }
)
EXPECTED_INDEPENDENCE_KEYS = frozenset(
    {
        "duplicate_literal_sources",
        "shared_canonical_sources",
        "cross_pair_aliased_sources",
        "unresolved_alias_pairs",
        "unmapped_source_pairs",
        "speaker_alias_collision_groups",
        "inference_blocked",
        "inference_blockers",
    }
)
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _make_row(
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
    row: dict[str, object] = {
        "subject_name": subject,
        "video_url": url,
        "clip_start": start,
        "clip_end": end,
        "label": label,
        "verification_url": verification_url,
        "country": country,
        "language": language,
    }
    row.update(extra)
    return row


def _swap_labels(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    swapped: list[dict[str, object]] = []
    for r in rows:
        nr = dict(r)
        nr["label"] = "T" if r["label"] == "F" else "F"
        swapped.append(nr)
    return swapped


class PollySelectionTests(unittest.TestCase):
    def test_forbidden_service_fields_rejected_in_features(self) -> None:
        self.assertEqual(
            ps.assert_feature_allowlist(["clip_start_seconds"]),
            ("clip_start_seconds",),
        )
        forbidden_cases = [
            "subject_name",
            "video_url",
            "verification_url",
            "has_verification_url",
            "clip_end",
            "clip_end_seconds",
            "duration_seconds",
            "label",
            "raw_label",
            "country",
            "language",
            "filename",
            "clip_path",
            "clip_sha256",
            "row_digest",
            "row_order",
            "row_index",
            "claim_factuality_status",
            "ground_truth",
            "transcript",
            "text",
            "unknown_extra_field",
        ]
        for field in forbidden_cases:
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    ps.assert_feature_allowlist([field])
                with self.assertRaises(ValueError):
                    ps.assert_feature_allowlist(["clip_start_seconds", field])
        with self.assertRaises(ValueError):
            ps.assert_feature_allowlist([])

        row = ps.generate_synthetic_rows("baseline")[0]
        self.assertEqual(
            ps.build_primary_feature_vector(row),
            {"clip_start_seconds": 120},
        )
        with self.assertRaises(ValueError):
            ps.build_primary_feature_vector(
                row, requested_features=["clip_start_seconds", "verification_url"]
            )

    def test_strict_synthetic_only_gate_rejects_realistic_and_non_synthetic_inputs(self) -> None:
        base = ps.generate_synthetic_rows("baseline")

        # Non-True synthetic_only flags must fail closed.
        for bad_flag in (False, 0, None, "yes"):
            with self.subTest(synthetic_only=bad_flag):
                with self.assertRaises(ValueError):
                    ps.analyze_polly_selection(base, synthetic_only=bad_flag)  # type: ignore[arg-type]

        # Fabricated realistic-looking row (not synthetic namespace) must fail closed.
        realistic = [
            _make_row(
                "Jane Example",
                "https://www.youtube.com/watch?v=AbCdEfGhIjK",
                "2:00",
                "2:20",
                "F",
                verification_url="https://factcheck.example.org/claim-1",
                country="USA",
                language="English",
            ),
            _make_row(
                "Jane Example",
                "https://www.youtube.com/watch?v=AbCdEfGhIjK",
                "1:00",
                "1:20",
                "T",
                verification_url="",
                country="USA",
                language="English",
            ),
        ]
        with self.assertRaises(ValueError):
            ps.analyze_polly_selection(realistic, bootstrap_resamples=100)

        # Changed-byte / re-encoded CSV parsed via DictReader with realistic rows must fail closed.
        fake_csv_text = (
            "\ufeff"
            + ",".join(ps.RAW_FIELDS)
            + "\r\n"
            + "Jane Example,https://www.youtube.com/watch?v=AbCdEfGhIjK,2:00,2:20,F,,USA,English\r\n"
            + "Jane Example,https://www.youtube.com/watch?v=AbCdEfGhIjK,1:00,1:20,T,,USA,English\r\n"
        )
        reordered_rows = list(reversed(list(csv.DictReader(fake_csv_text.lstrip("\ufeff").splitlines()))))
        with self.assertRaises(ValueError):
            ps.analyze_polly_selection(reordered_rows, bootstrap_resamples=100)

        # Partially disguised rows (SYNTH_ subject but real country, real video host, or real factcheck URL) fail closed.
        disguised_variants = [
            dict(base[0], country="USA"),
            dict(base[0], video_url="https://news-archive.example.org/video/123"),
            dict(base[0], video_url="https://www.youtube.com/watch?v=AbCdEfGhIjK"),
            dict(base[0], verification_url="https://factcheck.example.org/item"),
            dict(base[0], subject_name="Jane Example"),
        ]
        for idx, mutated in enumerate(disguised_variants):
            with self.subTest(disguised_variant=idx):
                rows = [mutated] + base[1:]
                with self.assertRaises(ValueError):
                    ps.analyze_polly_selection(rows, bootstrap_resamples=100)

        # CLI must not accept arbitrary CSV input (--synthetic-csv removed in D-12).
        err_buf = io.StringIO()
        with redirect_stderr(err_buf):
            with self.assertRaises(SystemExit) as cm:
                ps.main(["--synthetic-csv", "fake.csv"])
        self.assertEqual(cm.exception.code, 2)

    def test_do_not_substitute_raw_labels_with_ground_truth(self) -> None:
        base = ps.generate_synthetic_rows("baseline")[:2]
        report = ps.analyze_polly_selection(base, bootstrap_resamples=100, bootstrap_seed=7)
        self.assertFalse(report["raw_label_is_ground_truth"])
        self.assertTrue(report["not_a_lie_detector_metric"])
        self.assertEqual(report["claim_factuality_status_all"], "U")

        with_u = [dict(r, claim_factuality_status="U") for r in base]
        report_u = ps.analyze_polly_selection(with_u, bootstrap_resamples=100, bootstrap_seed=7)
        self.assertEqual(report_u["claim_factuality_status_all"], "U")

        for bad_status in ("F", "T", "true", "false", "", None):
            with self.subTest(bad_status=bad_status):
                rows = [dict(r, claim_factuality_status=bad_status) for r in base]
                with self.assertRaises(ValueError):
                    ps.analyze_polly_selection(rows, bootstrap_resamples=100)

        for gt_col in sorted(ps.FORBIDDEN_GROUND_TRUTH_FIELDS):
            with self.subTest(gt_col=gt_col):
                rows = [dict(r, **{gt_col: r["label"]}) for r in base]
                with self.assertRaises(ValueError):
                    ps.analyze_polly_selection(rows, bootstrap_resamples=100)

        bad_label = copy.deepcopy(base)
        bad_label[0]["label"] = "U"
        with self.assertRaises(ValueError):
            ps.analyze_polly_selection(bad_label, bootstrap_resamples=100)

    def test_missing_and_invalid_timestamps_and_date_strings(self) -> None:
        invalid_cases = [
            (None, "missing"),
            ("", "empty"),
            ("   ", "empty"),
            ("*", "bad_format"),
            ("2026-12-28", "bad_format"),
            ("120", "bad_format"),
            ("1:2:03", "bad_format"),
            ("0:60", "out_of_range_seconds"),
            ("1:60:00", "out_of_range_minutes"),
            ("1:00:61", "out_of_range_seconds"),
            ("60:00", "ambiguous_minutes_ge_60"),
            (" 1:00", "whitespace_padded"),
            ("1:00 ", "whitespace_padded"),
            ("-1:00", "negative"),
            ("\u0967:\u0966\u0966", "non_ascii_characters"),
            (120, "non_string"),
        ]
        for raw, expected_reason in invalid_cases:
            with self.subTest(raw=raw):
                parsed = ps.parse_timestamp_seconds(raw)
                self.assertFalse(parsed.valid)
                self.assertIsNone(parsed.seconds)
                self.assertEqual(parsed.reason, expected_reason)

        self.assertEqual(
            ps.parse_timestamp_seconds("60:00", allow_minutes_ge_60=True).seconds, 3600
        )
        self.assertEqual(
            ps.parse_timestamp_seconds(" 1:05 ", allow_edge_whitespace=True).seconds, 65
        )
        self.assertEqual(ps.parse_timestamp_seconds("1:02:03").seconds, 3723)
        self.assertEqual(ps.parse_timestamp_seconds("0:00").seconds, 0)

        rows = [
            _make_row("SYNTH_S1", "https://synthetic.invalid/v1", "1:00", "2:00", "F"),
            _make_row("SYNTH_S1", "https://synthetic.invalid/v1", "0:30", "0:45", "T"),
            _make_row("SYNTH_S2", "https://synthetic.invalid/v2", "", "2:00", "F"),
            _make_row("SYNTH_S2", "https://synthetic.invalid/v2", "0:30", "1:00", "T"),
            _make_row("SYNTH_S3", "https://synthetic.invalid/v3", "3:00", "2:00", "F"),
            _make_row("SYNTH_S3", "https://synthetic.invalid/v3", "1:00", "1:30", "T"),
            _make_row("SYNTH_S4", "https://synthetic.invalid/v4", "2:00", "*", "F"),
            _make_row("SYNTH_S4", "https://synthetic.invalid/v4", "1:00", "1:30", "T"),
            _make_row("SYNTH_S5", "https://synthetic.invalid/v5", "2026-12-28", "2:00", "F"),
            _make_row("SYNTH_S5", "https://synthetic.invalid/v5", "1:00", "2:00", "T"),
        ]
        report = ps.analyze_polly_selection(rows, bootstrap_resamples=200, bootstrap_seed=11)
        denom = report["denominators"]
        self.assertEqual(denom["eligible_literal_pairs"], 5)
        self.assertEqual(denom["primary_valid_pairs"], 3)
        self.assertEqual(denom["primary_excluded_invalid_start_pairs"], 2)
        self.assertEqual(denom["sensitivity_valid_end_pairs"], 1)
        self.assertEqual(denom["sensitivity_excluded_invalid_end_pairs"], 2)
        self.assertEqual(denom["sensitivity_non_overlap_pairs"], 1)
        self.assertEqual(
            report["exclusions"]["invalid_start_reasons"],
            {"F:bad_format": 1, "F:empty": 1},
        )
        self.assertEqual(
            report["exclusions"]["invalid_end_reasons"],
            {"F:bad_format": 1, "F:end_le_start": 1},
        )

    def test_baseline_denominators_schema_lock_and_leakage_control(self) -> None:
        rows = ps.generate_synthetic_rows("baseline")
        report = ps.analyze_polly_selection(rows, bootstrap_resamples=500, bootstrap_seed=20261228)

        # Lock aggregate output schema: no per-row/per-pair fingerprint lists allowed.
        self.assertEqual(set(report.keys()), EXPECTED_TOP_LEVEL_KEYS)
        self.assertEqual(set(report["independence_checks"].keys()), EXPECTED_INDEPENDENCE_KEYS)
        self.assertNotIn("pair_order_min_digests", report)
        self.assertRegex(report["pair_order_sequence_sha256"], _HEX64)

        self.assertEqual(report["status"], ps.PROTOCOL_STATUS)
        self.assertFalse(report["hash_policy"]["media_bytes_verified_by_this_script"])
        self.assertEqual(report["denominators"]["total_rows"], 9)
        self.assertEqual(report["denominators"]["eligible_literal_pairs"], 4)
        self.assertEqual(report["denominators"]["pairing_excluded_rows"], 1)
        self.assertEqual(report["denominators"]["primary_valid_pairs"], 4)
        self.assertEqual(report["denominators"]["sensitivity_valid_end_pairs"], 3)
        self.assertEqual(report["denominators"]["sensitivity_non_overlap_pairs"], 2)
        self.assertEqual(report["denominators"]["sensitivity_excluded_overlap_pairs"], 1)
        self.assertEqual(report["exclusions"]["pairing"], {"not_two_rows": 1})

        pc = report["primary_contrast"]
        self.assertEqual(pc["n"], 4)
        self.assertEqual(pc["numerator_score_sum"], 2.5)
        self.assertEqual(pc["positive_later_count"], 2)
        self.assertEqual(pc["negative_later_count"], 1)
        self.assertEqual(pc["tie_count"], 1)
        self.assertAlmostEqual(pc["estimate_minus_half"], 0.125)

        st = report["inference"]["exact_two_sided_sign_test"]
        self.assertEqual(st["status"], "OK")
        self.assertEqual(st["n_nonzero"], 3)
        self.assertAlmostEqual(st["p_value"], 1.0)

        self.assertEqual(
            report["leakage_positive_control"]["verification_url_presence_all_rows"],
            {"F": {"present": 4, "absent": 1}, "T": {"present": 1, "absent": 3}},
        )
        self.assertEqual(
            report["leakage_positive_control"]["verification_url_presence_primary_valid_pairs"],
            {"F": {"present": 4, "absent": 0}, "T": {"present": 1, "absent": 3}},
        )

        ci = report["inference"]["bootstrap_ci_95"]
        self.assertEqual(ci["status"], "OK")
        self.assertFalse(ci["matches_pr107_numpy_pcg64"])
        self.assertEqual(ci["engine"], "stdlib_mersenne_twister_synthetic_only")

        serialized = json.dumps(report)
        for leak in ("SYNTH_S01", "synthetic.invalid", "factcheck.invalid", "synth001"):
            self.assertNotIn(leak, serialized)

    def test_pairing_exclusion_rows_reconcile_all_reasons(self) -> None:
        # Distinct rejection reasons cost rows, not one count per subject group.
        rows = [
            _make_row("SYNTH_COUNT3", "https://synthetic.invalid/3", "1:00", "1:10", "F"),
            _make_row("SYNTH_COUNT3", "https://synthetic.invalid/3", "2:00", "2:10", "T"),
            _make_row("SYNTH_COUNT3", "https://synthetic.invalid/3", "3:00", "3:10", "F"),
            _make_row("SYNTH_DUP", "https://synthetic.invalid/dup", "1:00", "1:10", "F"),
            _make_row("SYNTH_DUP", "https://synthetic.invalid/dup", "2:00", "2:10", "F"),
            _make_row("SYNTH_DIFF", "https://synthetic.invalid/diff1", "1:00", "1:10", "F"),
            _make_row("SYNTH_DIFF", "https://synthetic.invalid/diff2", "2:00", "2:10", "T"),
            _make_row("SYNTH_BAD", "https://fixture@synthetic.invalid/bad", "1:00", "1:10", "F"),
            _make_row("SYNTH_BAD", "https://synthetic.invalid/bad", "2:00", "2:10", "T"),
            _make_row("SYNTH_OK", "https://synthetic.invalid/ok", "1:00", "1:10", "F"),
            _make_row("SYNTH_OK", "https://synthetic.invalid/ok", "2:00", "2:10", "T"),
        ]
        report = ps.analyze_polly_selection(rows, bootstrap_resamples=100)
        denom = report["denominators"]
        self.assertEqual(report["exclusions"]["pairing"], {
            "not_two_rows": 3, "duplicate_label": 2, "mismatched_literal_url": 2, "invalid_url": 2,
        })
        self.assertEqual(denom["pairing_excluded_rows"], 9)
        self.assertEqual(denom["eligible_literal_pairs"], 1)
        self.assertEqual(denom["total_rows"], 2 * denom["eligible_literal_pairs"] + denom["pairing_excluded_rows"])

    def test_youtube_privacy_embed_blocks_same_recording_inference(self) -> None:
        watch = "https://www.youtube.com/watch?v=synth_test_privacy"
        embed = "https://www.youtube-nocookie.com/embed/synth_test_privacy"
        rows = [
            _make_row("SYNTH_WATCH", watch, "2:00", "2:10", "F"),
            _make_row("SYNTH_WATCH", watch, "1:00", "1:10", "T"),
            _make_row("SYNTH_EMBED", embed, "3:00", "3:10", "F"),
            _make_row("SYNTH_EMBED", embed, "2:00", "2:10", "T"),
        ]
        report = ps.analyze_polly_selection(rows, bootstrap_resamples=100)
        self.assertEqual(report["denominators"]["primary_valid_pairs"], 2)
        self.assertEqual(report["independence_checks"]["shared_canonical_sources"], 1)
        self.assertEqual(report["independence_checks"]["cross_pair_aliased_sources"], 1)
        self.assertIn("shared_canonical_source_across_pairs", report["independence_checks"]["inference_blockers"])
        self.assertEqual(report["inference"]["bootstrap_ci_95"]["status"], "BLOCKED")
        self.assertEqual(report["inference"]["exact_two_sided_sign_test"]["status"], "BLOCKED")
        # Only privacy-enhanced embed paths are canonically supported.
        self.assertEqual(ps.classify_source_identity(
            "https://www.youtube-nocookie.com/watch?v=synth_test_privacy"
        ).status, "unresolved_alias")

    def test_ties_handling_and_exact_sign_test(self) -> None:
        ties = ps.generate_synthetic_rows("ties_only")
        report = ps.analyze_polly_selection(ties, bootstrap_resamples=200, bootstrap_seed=42)
        self.assertEqual(report["primary_contrast"]["tie_count"], 3)
        self.assertEqual(report["primary_contrast"]["estimate_minus_half"], 0.0)
        self.assertEqual(report["inference"]["bootstrap_ci_95"]["interval"], [0.0, 0.0])
        self.assertEqual(
            report["inference"]["exact_two_sided_sign_test"]["status"],
            "UNDEFINED_ALL_TIES",
        )
        self.assertIsNone(report["inference"]["exact_two_sided_sign_test"]["p_value"])

        exact = ps.exact_two_sided_sign_test(6, 0)
        self.assertAlmostEqual(exact["p_value"], 2 / 64)
        self.assertEqual(exact["n_nonzero"], 6)

    def test_duplicate_aliased_unknown_hosts_and_speaker_alias_block_inference(self) -> None:
        # 1. Literal duplicate source across pairs.
        dup = ps.analyze_polly_selection(
            ps.generate_synthetic_rows("duplicate_source"), bootstrap_resamples=100
        )
        self.assertAlmostEqual(dup["primary_contrast"]["estimate_minus_half"], 0.5)
        self.assertTrue(dup["independence_checks"]["inference_blocked"])
        self.assertIn(
            "duplicate_literal_source_across_pairs",
            dup["independence_checks"]["inference_blockers"],
        )
        self.assertEqual(dup["inference"]["bootstrap_ci_95"]["status"], "BLOCKED")
        self.assertIsNone(dup["inference"]["bootstrap_ci_95"]["interval"])
        self.assertEqual(dup["inference"]["exact_two_sided_sign_test"]["status"], "BLOCKED")

        # 2. Aliased YouTube URLs across pairs (youtube.com/watch vs youtu.be).
        aliased = ps.analyze_polly_selection(
            ps.generate_synthetic_rows("aliased_source"), bootstrap_resamples=100
        )
        self.assertAlmostEqual(aliased["primary_contrast"]["estimate_minus_half"], 0.5)
        self.assertEqual(aliased["independence_checks"]["shared_canonical_sources"], 1)
        self.assertEqual(aliased["independence_checks"]["cross_pair_aliased_sources"], 1)
        self.assertIn(
            "shared_canonical_source_across_pairs",
            aliased["independence_checks"]["inference_blockers"],
        )
        self.assertEqual(aliased["inference"]["bootstrap_ci_95"]["status"], "BLOCKED")

        # 3. Two synthetic unknown-host source aliases MUST remain blocked (descriptive only).
        self.assertEqual(
            ps.classify_source_identity("https://news-mirror-a.example.test/v/1").status,
            "unknown_source_unmapped",
        )
        unknown = ps.analyze_polly_selection(
            ps.generate_synthetic_rows("unknown_host_alias"), bootstrap_resamples=100
        )
        self.assertAlmostEqual(unknown["primary_contrast"]["estimate_minus_half"], 0.5)
        self.assertEqual(unknown["independence_checks"]["unmapped_source_pairs"], 2)
        self.assertIn(
            "unmapped_source_identity_policy_unresolved",
            unknown["independence_checks"]["inference_blockers"],
        )
        self.assertEqual(unknown["inference"]["bootstrap_ci_95"]["status"], "BLOCKED")
        self.assertEqual(unknown["inference"]["exact_two_sided_sign_test"]["status"], "BLOCKED")

        # 4. URL shortener / unresolved alias blocks inference.
        short_rows = [
            _make_row("SYNTH_U1", "https://bit.ly/synth_test_short1", "2:00", "2:10", "F"),
            _make_row("SYNTH_U1", "https://bit.ly/synth_test_short1", "1:00", "1:10", "T"),
            _make_row("SYNTH_U2", "https://synthetic.invalid/watch?v=ok", "3:00", "3:10", "F"),
            _make_row("SYNTH_U2", "https://synthetic.invalid/watch?v=ok", "2:00", "2:10", "T"),
        ]
        short_report = ps.analyze_polly_selection(short_rows, bootstrap_resamples=100)
        self.assertEqual(short_report["independence_checks"]["unresolved_alias_pairs"], 1)
        self.assertIn(
            "unresolved_source_alias",
            short_report["independence_checks"]["inference_blockers"],
        )
        self.assertEqual(short_report["inference"]["bootstrap_ci_95"]["status"], "BLOCKED")

        # 5. Normalized speaker alias collision blocks inference.
        alias_speaker = [
            _make_row("SYNTH_Person", "https://synthetic.invalid/v1", "2:00", "2:10", "F"),
            _make_row("SYNTH_Person", "https://synthetic.invalid/v1", "1:00", "1:10", "T"),
            _make_row("synth_person", "https://synthetic.invalid/v2", "3:00", "3:10", "F"),
            _make_row("synth_person", "https://synthetic.invalid/v2", "2:00", "2:10", "T"),
        ]
        spk_report = ps.analyze_polly_selection(alias_speaker, bootstrap_resamples=100)
        self.assertEqual(spk_report["independence_checks"]["speaker_alias_collision_groups"], 1)
        self.assertIn(
            "normalized_speaker_alias_collision",
            spk_report["independence_checks"]["inference_blockers"],
        )
        self.assertEqual(spk_report["inference"]["bootstrap_ci_95"]["status"], "BLOCKED")

        # 6. Tracking/seek parameter differences still detected as aliased YouTube source.
        tracked = [
            _make_row("SYNTH_TR1", "https://www.youtube.com/watch?v=synth_test_track&t=12", "2:00", "2:10", "F"),
            _make_row("SYNTH_TR1", "https://www.youtube.com/watch?v=synth_test_track&t=12", "1:00", "1:10", "T"),
            _make_row("SYNTH_TR2", "https://m.youtube.com/watch?v=synth_test_track&si=abc", "3:00", "3:10", "F"),
            _make_row("SYNTH_TR2", "https://m.youtube.com/watch?v=synth_test_track&si=abc", "2:00", "2:10", "T"),
        ]
        tr_report = ps.analyze_polly_selection(tracked, bootstrap_resamples=100)
        self.assertEqual(tr_report["independence_checks"]["shared_canonical_sources"], 1)
        self.assertEqual(tr_report["inference"]["bootstrap_ci_95"]["status"], "BLOCKED")

    def test_row_permutation_invariance_and_side_swap_symmetry(self) -> None:
        base = ps.generate_synthetic_rows("baseline")
        ref = ps.analyze_polly_selection(base, bootstrap_resamples=500, bootstrap_seed=20261228)

        rng = random.Random(12345)
        for _ in range(10):
            perm = list(base)
            rng.shuffle(perm)
            got = ps.analyze_polly_selection(perm, bootstrap_resamples=500, bootstrap_seed=20261228)
            self.assertEqual(got, ref)

        swapped = _swap_labels(base)
        swap_rep = ps.analyze_polly_selection(
            swapped, bootstrap_resamples=500, bootstrap_seed=20261228
        )
        self.assertEqual(
            swap_rep["pair_order_sequence_sha256"], ref["pair_order_sequence_sha256"]
        )
        self.assertEqual(swap_rep["denominators"], ref["denominators"])
        self.assertAlmostEqual(
            swap_rep["primary_contrast"]["estimate_minus_half"],
            -ref["primary_contrast"]["estimate_minus_half"],
        )
        ref_lo, ref_hi = ref["inference"]["bootstrap_ci_95"]["interval"]
        sw_lo, sw_hi = swap_rep["inference"]["bootstrap_ci_95"]["interval"]
        self.assertAlmostEqual(sw_lo, -ref_hi)
        self.assertAlmostEqual(sw_hi, -ref_lo)
        self.assertAlmostEqual(
            swap_rep["inference"]["exact_two_sided_sign_test"]["p_value"],
            ref["inference"]["exact_two_sided_sign_test"]["p_value"],
        )

        t_side = ps.analyze_polly_selection(
            base, bootstrap_resamples=500, bootstrap_seed=20261228, positive_side="T"
        )
        self.assertAlmostEqual(
            t_side["primary_contrast"]["estimate_minus_half"],
            -ref["primary_contrast"]["estimate_minus_half"],
        )

    def test_hash_collision_tiebreak_and_manifest_digest_mode(self) -> None:
        base = ps.generate_synthetic_rows("baseline")
        const_digest = lambda _row: "0" * 64
        r1 = ps.analyze_polly_selection(base, digest_fn=const_digest, bootstrap_resamples=100)
        reversed_rows = list(reversed(base))
        r2 = ps.analyze_polly_selection(
            reversed_rows, digest_fn=const_digest, bootstrap_resamples=100
        )
        self.assertEqual(r1, r2)
        self.assertTrue(r1["independence_checks"]["inference_blocked"])
        self.assertIn(
            "duplicate_row_or_clip_digest",
            r1["independence_checks"]["inference_blockers"],
        )

        manifest_rows = [
            dict(
                r,
                clip_sha256=hashlib.sha256(f"synth-clip-{i}".encode("utf-8")).hexdigest(),
            )
            for i, r in enumerate(base)
        ]
        m_rep = ps.analyze_polly_selection(
            manifest_rows,
            hash_mode="trusted_manifest_clip_sha256",
            bootstrap_resamples=100,
        )
        self.assertEqual(m_rep["hash_policy"]["hash_source"], "caller_supplied_manifest_digest")
        self.assertFalse(m_rep["hash_policy"]["media_bytes_verified_by_this_script"])
        self.assertFalse(m_rep["independence_checks"]["inference_blocked"])

        with self.assertRaises(ValueError):
            ps.analyze_polly_selection(base, hash_mode="trusted_manifest_clip_sha256")

    def test_numpy_engine_fails_closed_when_absent_malformed_csv_and_cli_smoke(self) -> None:
        base = ps.generate_synthetic_rows("baseline")
        rep = ps.analyze_polly_selection(
            base, bootstrap_engine="numpy", bootstrap_resamples=100
        )
        ci = rep["inference"]["bootstrap_ci_95"]
        if ci["status"] == "UNAVAILABLE_OPTIONAL_DEPENDENCY":
            self.assertIsNone(ci["interval"])
            self.assertFalse(ci["matches_pr107_numpy_pcg64"])
        else:
            self.assertEqual(ci["status"], "OK")
            self.assertTrue(ci["matches_pr107_numpy_pcg64"])

        for scenario in ("baseline", "ties_only", "aliased_source", "duplicate_source", "unknown_host_alias"):
            with self.subTest(scenario=scenario):
                buf = io.StringIO()
                with redirect_stdout(buf):
                    code = ps.main(["--synthetic", scenario, "--resamples", "100", "--seed", "7"])
                self.assertEqual(code, 0)
                parsed = json.loads(buf.getvalue())
                self.assertEqual(set(parsed.keys()), EXPECTED_TOP_LEVEL_KEYS)

        # Malformed extra CSV column fails closed cleanly (no TypeError).
        bad_csv_text = (
            ",".join(ps.RAW_FIELDS)
            + "\nSYNTH_X,https://synthetic.invalid/1,1:00,2:00,F,,SYNTH,en,EXTRA\n"
        )
        bad_rows = list(csv.DictReader(bad_csv_text.splitlines()))
        with self.assertRaises(ValueError):
            ps.validate_rows(bad_rows)


if __name__ == "__main__":
    unittest.main()
