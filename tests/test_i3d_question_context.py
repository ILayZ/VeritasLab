import copy
import contextlib
import io
import json
import unittest

from veritaslab import i3d_question_context as ctx


class SyntheticContextTests(unittest.TestCase):
    def setUp(self):
        self.desc = {
            1: {"answer_type": "description", "recall_demand": 1, "expected_specificity": 0},
            2: {"answer_type": "count", "recall_demand": 2, "expected_specificity": 2},
            3: {"answer_type": "attribute", "recall_demand": 0, "expected_specificity": 1},
            4: {"answer_type": "description", "recall_demand": 2, "expected_specificity": 1},
        }
        self.row = {"id": "SYNTHETIC_pair1", "speaker": "SYNTHETIC_person1", "question": 1,
                    "features": {"measurement_a": 1.5, "measurement_b": -2.0},
                    "shared_held_questions": [1, 2, 3, 4]}
        self.frozen = self.freeze()

    def freeze(self, **kw):
        args = {"descriptors": self.desc, "feature_names": ["measurement_a", "measurement_b"],
                "pair_manifest_sha256": "a" * 64, "source": "SYNTHETIC_FIXTURE_ONLY"}
        return ctx.freeze_synthetic_context(**(args | kw))

    def test_equal_width_interactions_and_odd_symmetry(self):
        arms = ctx.features_for_arms(self.frozen, self.row)
        self.assertEqual(len(set(map(len, arms.values()))), 1)
        self.assertEqual(len(self.frozen.output_names), 12)
        self.assertEqual(arms["unconditioned"][:2], (1.5, -2.0))
        self.assertEqual(arms["unconditioned"][2:], (0.,) * 10)
        self.assertEqual(arms["conditioned"][2:7], (1.5, 0., 0., .75, 0.))
        self.assertEqual(arms["shuffled_context"][2:7], (0., 1.5, 0., 1.5, 1.5))
        reversed_row = {**self.row, "features": {k: -v for k, v in self.row["features"].items()}}
        rev = ctx.features_for_arms(self.frozen, reversed_row)
        for arm, vec in arms.items():
            self.assertTupleEqual(rev[arm], tuple(-x for x in vec))

    def test_zero_difference_does_not_expose_question(self):
        rows = [{**self.row, "question": question,
                 "features": {"measurement_a": 0., "measurement_b": 0.}}
                for question in ctx.QUESTIONS]
        for row in rows:
            self.assertTrue(all(v == (0.,) * 12 for v in ctx.features_for_arms(self.frozen, row).values()))

    def test_derangement_and_freeze_digest(self):
        self.assertEqual(set(ctx.SHUFFLED), set(ctx.QUESTIONS))
        self.assertTrue(all(a != b for a,b in zip(ctx.SHUFFLED,ctx.QUESTIONS)))
        reorder = dict(reversed(list(self.desc.items())))
        self.assertEqual(self.frozen.freeze_sha256, self.freeze(descriptors=reorder).freeze_sha256)
        self.assertNotEqual(self.frozen.freeze_sha256,
                            self.freeze(pair_manifest_sha256="b" * 64).freeze_sha256)
        changed = copy.deepcopy(self.desc)
        changed[1]["recall_demand"] = 2
        self.assertNotEqual(self.frozen.freeze_sha256, self.freeze(descriptors=changed).freeze_sha256)

    def test_shuffle_descriptor_derangement_for_every_question(self):
        for q, shuffled_q in zip(ctx.QUESTIONS, ctx.SHUFFLED, strict=True):
            with self.subTest(question=q, shuffled_question=shuffled_q):
                self.assertNotEqual(self.frozen.descriptor_vectors[q - 1],
                                    self.frozen.descriptor_vectors[shuffled_q - 1])
                arms = ctx.features_for_arms(self.frozen, {**self.row, "question": q})
                self.assertNotEqual(arms["conditioned"], arms["shuffled_context"])
                collision = copy.deepcopy(self.desc)
                collision[shuffled_q] = copy.deepcopy(collision[q])
                with self.assertRaisesRegex(ValueError, "shuffled descriptor must differ"):
                    self.freeze(descriptors=collision)

    def test_duplicate_nonshuffled_descriptor_values_are_allowed(self):
        # Q1 and Q3 are not adjacent in the fixed 1->2->3->4->1 shuffle.
        # Distinctness across every possible descriptor pair is unnecessary;
        # only the four planned condition/shuffle comparisons must differ.
        descriptors = copy.deepcopy(self.desc)
        descriptors[3] = copy.deepcopy(descriptors[1])
        frozen = self.freeze(descriptors=descriptors)
        self.assertEqual(frozen.descriptor_vectors[0], frozen.descriptor_vectors[2])
        for q in ctx.QUESTIONS:
            arms = ctx.features_for_arms(frozen, {**self.row, "question": q})
            self.assertNotEqual(arms["conditioned"], arms["shuffled_context"])

    def test_exclusion_support_identical_all_arms(self):
        row = {**self.row, "features": None}
        self.assertEqual(ctx.features_for_arms(self.frozen,row), {arm: None for arm in ctx.ARMS})

    def test_fold_support_is_metadata_not_predictor_or_authorization(self):
        baseline = ctx.features_for_arms(self.frozen, self.row)
        for folds in ([], [2, 4], [1]):
            with self.subTest(folds=folds):
                self.assertEqual(ctx.features_for_arms(
                    self.frozen, {**self.row, "shared_held_questions": folds}), baseline)
                self.assertEqual(ctx.features_for_arms(
                    self.frozen, {**self.row, "shared_held_questions": folds, "features": None}),
                    {arm: None for arm in ctx.ARMS})
        for folds in ([0], [5], [True], [1, 1], "1"):
            with self.subTest(folds=folds), self.assertRaises(ValueError):
                ctx.features_for_arms(self.frozen, {**self.row, "shared_held_questions": folds})

    def test_reject_outcome_and_real_ids(self):
        for row in ({**self.row,"label":1}, {**self.row,"id":"a"*64},
                    {**self.row,"speaker":"person1"}, {**self.row,"question":True},
                    {**self.row,"shared_held_questions":[1,1]}, {**self.row,"question":5}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                ctx.features_for_arms(self.frozen,row)
        with self.assertRaisesRegex(ValueError, "real I3D"):
            self.freeze(source="I3D")
        with self.assertRaisesRegex(ValueError, "real I3D"):
            self.freeze(source="VERIFIED")

    def test_schema_refuses_shortcuts_and_nonfinite(self):
        for names in (["speaker_id"], ["question"], ["truth_value"], ["measurement_a","measurement_a"]):
            with self.subTest(names=names), self.assertRaises(ValueError):
                self.freeze(feature_names=names)
        for v in (True, float("nan"), float("inf"), 10 ** 500, "1.5"):
            with self.subTest(v=v), self.assertRaises(ValueError):
                ctx.features_for_arms(self.frozen, {**self.row,"features":{"measurement_a":v,"measurement_b":0}})
        changed = copy.deepcopy(self.desc)
        changed[1]["label"] = 1
        with self.assertRaises(ValueError):
            self.freeze(descriptors=changed)
        changed = copy.deepcopy(self.desc)
        changed[1]["recall_demand"] = True
        with self.assertRaises(ValueError):
            self.freeze(descriptors=changed)
        with self.assertRaises(ValueError):
            self.freeze(descriptors={1:self.desc[1]})
        with self.assertRaises(ValueError):
            self.freeze(pair_manifest_sha256="wrong")

    def test_cli_requires_explicit_synthetic_flag(self):
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
            ctx.main([])
        self.assertEqual(exc.exception.code, 2)
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            ctx.main(["--synthetic"])
        self.assertEqual(json.loads(stream.getvalue()),ctx.demo())

    def test_fixture_explicitly_reports_real_blocker(self):
        report = ctx.demo()
        self.assertTrue(report["synthetic_only"])
        self.assertEqual(report["status"], "BLOCKED_REAL_I3D_QUESTION_WORDING")
        self.assertEqual(report["model_fits"], 0)
        self.assertEqual(report["real_pairs_scored"], 0)
        self.assertTrue(all(report["swap_equivariance"].values()))
        self.assertTrue(report["context_changes_predictors"])
        self.assertTrue(report["shuffle_changes_predictors"])
        self.assertEqual(report, ctx.demo())


if __name__ == "__main__":
    unittest.main()
