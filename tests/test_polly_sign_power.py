"""A-16. Exact conditional power for the two-sided sign test, no data inputs."""
from fractions import Fraction
from math import comb
from pathlib import Path
import unittest


def sign_p(n, k):
    tail = sum(comb(n, i) for i in range(min(k, n-k) + 1))
    return min(Fraction(1), Fraction(2 * tail, 2**n))


def power(n, tenths):
    """Probability of rejection, conditional on n non-tied pairs."""
    return Fraction(sum(
        comb(n, k) * tenths**k * (10-tenths)**(n-k)
        for k in range(n+1) if sign_p(n, k) <= Fraction(1, 20)
    ), 10**n)


class SignPower(unittest.TestCase):
    def test_reference_table(self):
        doc = Path(__file__).resolve().parents[1] / "docs/research/polly-sign-power.md"
        expected = [line for line in doc.read_text(encoding="utf-8").splitlines()
                    if line.startswith("| ") and line[2:3].isdigit()]
        actual = []
        for n in (20, 40, 49, 59):
            values = [f"{float(power(n, p)):.2%}" for p in (5, 6, 7)]
            actual.append("| " + " | ".join([str(n)] + values) + " |")
        self.assertEqual(expected, actual)

    def test_boundaries(self):
        self.assertAlmostEqual(float(sign_p(59, 22)), 0.067, places=3)
        self.assertEqual(sign_p(59, 22), sign_p(59, 37))
        self.assertLessEqual(sign_p(59, 21), Fraction(1, 20))
        self.assertEqual(power(0, 7), 0)

    def test_null_and_symmetry(self):
        for n in range(1, 60):
            self.assertLessEqual(power(n, 5), Fraction(1, 20))
            self.assertEqual(power(n, 3), power(n, 7))

    def test_known_small_case(self):
        self.assertEqual(power(6, 5), Fraction(2, 64))
        self.assertEqual(power(6, 7), Fraction(7**6 + 3**6, 10**6))


if __name__ == "__main__":
    for size in (20, 40, 49, 59):
        print(size, *(f"{float(power(size, p)):.2%}" for p in (5, 6, 7)))
    unittest.main()
