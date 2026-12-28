"""Synthetic leakage regression tests. No real data or external services."""
import importlib.util
import unittest
from dataclasses import replace

from veritaslab.rlt_replication import (
    Clip, connected_groups, audit_partition, validate_records, synthetic_records,
    clustered_interval, run_experiment, make_plan, plan_nested,
)


def clip(i, speaker, case, case_alt, source, digest=None):
    return Clip(str(i), speaker, case, case_alt, source, digest or f"{i:064x}",
                i % 2, "witness" if i % 2 == 0 else "other", 10., (float(i),))


class GroupTests(unittest.TestCase):
    def test_components_take_transitive_union_of_both_case_maps_speaker_and_source(self):
        rows = [
            clip(1, "same-speaker", "a", "m", "u"),
            clip(2, "same-speaker", "b", "n", "v"),
            clip(3, "different", "c", "n", "w"),
            clip(4, "another", "d", "o", "w"),
            clip(5, "distinct", "e", "p", "q"),
            clip(6, "distinct2", "d", "r", "z"),
        ]
        groups = connected_groups(rows)
        self.assertEqual(len(set(groups)), 2)
        self.assertEqual(groups[0], groups[3])
        self.assertEqual(groups[0], groups[5])
        self.assertNotEqual(groups[0], groups[4])

    def test_namespace_separates_unrelated_case_maps(self):
        rows = [clip(1, "s1", "same", "other1", "u"),
                clip(2, "s2", "other2", "same", "v")]
        self.assertEqual(len(set(connected_groups(rows))), 2)

    def test_exact_duplicate_fails_before_splitting(self):
        rows = [clip(1, "s1", "a", "b", "u"), clip(2, "s2", "c", "d", "v")]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_records([rows[0], replace(rows[1], digest=rows[0].digest)])
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_records([rows[0], replace(rows[1], id=rows[0].id)])

    def test_missing_group_identity_is_fail_closed(self):
        rows = [clip(1, "s1", "a", "b", "u"), clip(2, "", "c", "d", "v")]
        with self.assertRaisesRegex(ValueError, "identity"):
            validate_records(rows)

    def test_random_overlap_is_measured_but_strict_group_leak_is_rejected(self):
        rows = [clip(1, "s1", "a", "b", "u"), clip(2, "s1", "c", "d", "v"),
                clip(3, "s3", "e", "f", "w"), clip(4, "s4", "g", "h", "x")]
        self.assertEqual(audit_partition(rows, [0,3], [1,2], "random")["speaker"], 1)
        with self.assertRaisesRegex(ValueError, "overlap"):
            audit_partition(rows, [0,3], [1,2], "component")
        with self.assertRaisesRegex(ValueError, "partition"):
            audit_partition(rows, [0,1], [1,2], "random")

    def test_duplicate_digest_links_components_but_is_never_scored(self):
        a = clip(1, "s1", "a", "m", "u")
        b = clip(2, "s2", "b", "n", "v", digest=a.digest)
        self.assertEqual(len(set(connected_groups([a, b]))), 1)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            validate_records([a, b])

    def test_nested_partition_guard_does_not_need_optional_dependencies(self):
        rows = [clip(i, f"s{i}", f"c{i}", f"a{i}", f"u{i}") for i in range(8)]
        valid = [([0,1,2,3], [4,5,6,7], [([0,1],[2,3]),([2,3],[0,1])]),
                 ([4,5,6,7], [0,1,2,3], [([4,5],[6,7]),([6,7],[4,5])])]
        self.assertEqual(plan_nested(rows, "component", valid), valid)
        bad_inner = [([0,1,2,3], [4,5,6,7], [([0,1],[2,4]),([2,3],[0,1])]), valid[1]]
        with self.assertRaisesRegex(ValueError, "partition"):
            plan_nested(rows, "component", bad_inner)
        with self.assertRaisesRegex(ValueError, "outer OOF"):
            plan_nested(rows, "component", valid[:1])

    def test_cluster_interval_is_paired_and_deterministic(self):
        a = clustered_interval([1, 0, 1, 0], ["a","a","b","b"], seed=4)
        self.assertEqual(a, [0.5, 0.5])
        delta = clustered_interval([0, 0, 0, 0], ["a","a","b","b"], seed=4)
        self.assertEqual(delta, [0.0, 0.0])


@unittest.skipUnless(importlib.util.find_spec("sklearn"), "optional experiments dependency")
class NestedTests(unittest.TestCase):
    def test_plan_covers_identical_rows_and_isolates_all_strict_outer_and_inner_groups(self):
        rows = synthetic_records()
        for protocol in ("random", "speaker", "trial", "component"):
            folds = make_plan(rows, protocol, 0)
            self.assertEqual(sorted(i for _, test, _ in folds for i in test), list(range(len(rows))))
            for train, test, inner in folds:
                audit_partition(rows, train, test, protocol)
                for inner_train, inner_val in inner:
                    self.assertEqual(set(train), set(inner_train) | set(inner_val))
                    self.assertFalse(set(test) & (set(inner_train) | set(inner_val)))
                    audit_partition(rows, inner_train, inner_val, protocol, universe=train)

    def test_nested_fit_preprocessing_audit_and_controls_on_same_support(self):
        rows = synthetic_records()
        result = run_experiment(rows, seed=0, intervals=100, protocols=("component",))
        arm = result["protocols"]["component"]
        self.assertEqual(arm["n"], len(rows))
        self.assertEqual(arm["outer_overlap"]["component"], 0)
        self.assertEqual(arm["inner_overlap"]["component"], 0)
        self.assertEqual(arm["train_only_scaler_fits_checked"], arm["outer_folds"])
        self.assertEqual(arm["train_only_inner_scaler_fits_checked"], 20 * arm["outer_folds"])
        self.assertEqual(set(arm["accuracy"]), {"speech_logreg", "role_rule", "length_logreg", "majority", "random"})
        self.assertEqual(arm["component_count"], len(set(connected_groups(rows))))

    def test_train_only_fold_guard_detects_bad_partition(self):
        rows = synthetic_records()
        with self.assertRaisesRegex(ValueError, "partition"):
            plan_nested(rows, "component", [([0,1], [1,2], [([0], [1])])])


if __name__ == "__main__":
    unittest.main()
