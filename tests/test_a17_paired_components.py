"""A-17: synthetic arithmetic only. Conditional on fixed out-of-fold predictions.

Rows are (clip, connected component, truth, random-split prediction,
component-split prediction). A single row per clip pairs the arms by design.
This cannot validate assignment to components or population coverage.
"""
import random
import unittest

DRAWS = 10_000
MIN_VALID = 9_500


def prepare(rows):
    groups = {}
    first = {}
    seen = set()
    for clip, component, truth, random_pred, grouped_pred in rows:
        if clip is None or clip == "":
            raise ValueError("missing clip")
        if clip in seen:
            raise ValueError("duplicate clip")
        if component is None or component == "":
            raise ValueError("missing component")
        # Stable under component renaming. Synthetic clip IDs are ints or strings.
        if type(clip) not in (int, str):
            raise ValueError("invalid clip")
        key = (isinstance(clip, str), clip)
        first[component] = min(first.get(component, key), key)
        seen.add(clip)
        if any(type(x) is not int or x not in (0, 1)
               for x in (truth, random_pred, grouped_pred)):
            raise ValueError("binary labels and both predictions required")
        # Per class: denominator and signed difference in correct counts.
        g = groups.setdefault(component, [0, 0, 0, 0])
        g[truth] += 1
        g[2 + truth] += (random_pred == truth) - (grouped_pred == truth)
    return [groups[key] for key in sorted(groups, key=first.get)]


def delta(groups):
    n0 = n1 = d0 = d1 = 0
    for a, b, c, d in groups:
        n0 += a
        n1 += b
        d0 += c
        d1 += d
    if not n0 or not n1:
        return None
    return (d0 / n0 + d1 / n1) / 2


def interval(values):
    if len(values) < MIN_VALID:
        return None
    ordered = sorted(values)

    def percentile(p):
        index = (len(ordered) - 1) * p
        lo = int(index)
        return ordered[lo] + (index - lo) * (ordered[lo + 1] - ordered[lo])

    return percentile(0.025), percentile(0.975)


def bootstrap(rows):
    groups = prepare(rows)
    point = delta(groups)
    if point is None:
        raise ValueError("both classes required")
    rng = random.Random(20261229)
    values = []
    for _ in range(DRAWS):
        sample = rng.choices(groups, k=len(groups))
        diff = delta(sample)
        if diff is not None:
            values.append(diff)
    return point, DRAWS - len(values), interval(values)


class TestPairedComponents(unittest.TestCase):
    def test_equal_arms_variable_quality(self):
        rows = [(i+1, i//2+1, i%2, i//2%2, i//2%2) for i in range(12)]
        rows[0] = (1, 1, 0, 1, 1)
        self.assertEqual(bootstrap(rows), (0, 0, (0, 0)))

    def test_multiplicity_and_clip_weight(self):
        rows = [(1, 'a', 0, 0, 1), (2, 'a', 1, 0, 1),
                (3, 'b', 0, 1, 0), (4, 'b', 0, 1, 0),
                (5, 'c', 1, 1, 1)]
        a, b, c = prepare(rows)
        self.assertIsNone(delta([b, b, b]))
        self.assertAlmostEqual(delta([a, a, b]), -0.5)
        self.assertAlmostEqual(delta([a, b, b]), -0.8)
        self.assertAlmostEqual(delta([a, b, c]), -5/12)

    def test_boundary_and_interpolation(self):
        self.assertIsNone(interval([0] * 9499))
        lo, hi = interval([i/9499 for i in range(9500)])
        self.assertAlmostEqual(lo, 0.025)
        self.assertAlmostEqual(hi, 0.975)

    def test_one_class_draws_suppress_interval(self):
        rows = [(1, 'a', 0, 0, 1), (2, 'b', 1, 1, 0)]
        point, rejected, ci = bootstrap(rows)
        self.assertEqual(point, 1)
        self.assertTrue(4700 < rejected < 5300)
        self.assertIsNone(ci)

    def test_order_and_swap(self):
        rows = [(i+1, i//2+1, i%2, i//3%2, i//5%2) for i in range(24)]
        original = bootstrap(rows)
        self.assertEqual(original, bootstrap(reversed(rows)))
        point, rejected, (lo, hi) = original
        flip, lost, (left, right) = bootstrap(
            (k, g, y, b, a) for k, g, y, a, b in rows)
        self.assertLess(lo, hi)
        self.assertEqual(rejected, lost)
        self.assertEqual(point, -flip)
        self.assertAlmostEqual(left, -hi)
        self.assertAlmostEqual(right, -lo)

    def test_reference_interval(self):
        rows = [(i, i % 17, i % 2, i//3%2, i//7%2) for i in range(121)]
        # Independent reference expands sampled groups into individual clips
        # and uses statistics.quantiles(n=40, method="inclusive").
        result = bootstrap(rows)
        _, lost, (lo, hi) = result
        self.assertEqual(lost, 0)
        self.assertAlmostEqual(lo, 0.06666666666666668, places=14)
        self.assertAlmostEqual(hi, 0.12641535557398992, places=14)
        self.assertEqual(result, bootstrap(
            (i, str(16-g), y, a, b) for i, g, y, a, b in reversed(rows)))

    def test_keys(self):
        rows = [(0, 0, 0, 1, 0), (1, 1, 1, 1, 0)]
        with self.assertRaisesRegex(ValueError, "^duplicate clip$"):
            prepare(rows + [rows[0]])
        for missing in ("", None):
            with self.assertRaisesRegex(ValueError, "^missing clip$"):
                prepare(rows + [(missing, 2, 1, 0, 0)])
            with self.assertRaisesRegex(ValueError, "^missing component$"):
                prepare(rows + [(2, missing, 1, 0, 0)])

    def test_malformed_pairs(self):
        row = (1, 'a', 0, 1, 0)
        for bad in ((2, 'b', 1, 0, None), (2, 'b', 1, 2, 0),
                    (2, '', 1, 0, 0), (2, 'b', 1, 1)):
            with self.assertRaises(ValueError):
                bootstrap([row, bad])
        with self.assertRaises(ValueError):
            bootstrap([row])


if __name__ == "__main__":
    unittest.main()
