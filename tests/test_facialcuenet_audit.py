import importlib
from pathlib import Path
import sys
import unittest

try:
    import numpy as np
except ImportError:
    np = None

FOLDER = str(Path(__file__).parents[1] / "experiments" / "facialcuenet-audit")


def load(name):
    sys.path.insert(0, FOLDER)
    try:
        return importlib.import_module(name)
    finally:
        sys.path.remove(FOLDER)


class ReportedMetricsTests(unittest.TestCase):
    def test_pooled_and_stratified_readings_are_excluded(self):
        m = load("reported_metrics")
        self.assertFalse(m.pooled()[2])
        self.assertLess(float(m.stratified_gap()), (m.SENS + m.SPEC) / 2 - m.ACC - 2 * m.HALF)

    def test_witness_uses_the_reported_clips_and_rounds_to_the_reported_numbers(self):
        m = load("reported_metrics")
        self.assertEqual((sum(f[0] for f in m.WITNESS), sum(f[1] for f in m.WITNESS)), (m.LIE, m.TRUTH))
        for got, want in zip(m.fold_means(m.WITNESS), (m.ACC, m.SENS, m.SPEC)):
            self.assertLessEqual(abs(got - want), m.HALF)


@unittest.skipIf(np is None, "numpy is optional")
class CounterexampleTests(unittest.TestCase):
    def test_folds_keep_groups_whole(self):
        m = load("counterexample")
        rng = np.random.default_rng(0)
        person, case, y = m.world(rng)
        self.assertEqual(len(y), 104)
        fold = m.folds(rng, case)
        for group in (case, person):  # people sit inside cases
            self.assertTrue(all(len(set(fold[group == g])) == 1 for g in set(group)))

    def test_only_the_matching_split_removes_the_shortcut(self):
        m = load("counterexample")
        face, room = np.mean([m.leakage(s) for s in range(40)], 0)
        self.assertGreater(face[0], .7)
        self.assertLess(abs(face[1] - .5), .08)
        self.assertGreater(room[1], .65)
        self.assertLess(abs(room[2] - .5), .08)

    def test_best_test_epoch_beats_the_last_on_noise(self):
        m = load("counterexample")
        last, best, _ = np.mean([m.epochs(s) for s in range(10)], 0)
        self.assertGreater(best - last, .05)

    def test_lookup_ignores_the_test_fold(self):
        m = load("case_overlap")
        key, y = np.array([0, 0, 1, 1]), np.array([True, True, False, False])
        self.assertEqual(m.lookup(key, y, np.array([0, 1, 0, 1])), (1, 1))
        self.assertEqual(m.lookup(key, y, np.array([0, 0, 1, 1]))[0], 0)


if __name__ == "__main__":
    unittest.main()
