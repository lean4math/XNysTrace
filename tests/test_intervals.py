"""Unit tests for certificates.py and Algorithm 2 interval repair (intervals.py)."""

from dataclasses import replace
from fractions import Fraction
import unittest
from unittest.mock import patch

import numpy as np

from xnystrace import certify_and_repair, estimate, repair
from xnystrace import certificates as cert


class CertificateTests(unittest.TestCase):
    def setUp(self):
        self.G = np.eye(4)[:, :2]
        self.Y = np.array([[2.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0]])
        self.raw = estimate(self.G, self.Y)

    def test_required_keyword_error_budgets(self):
        with self.assertRaises(TypeError):
            certify_and_repair(self.raw)
        with self.assertRaises(TypeError):
            certify_and_repair(self.raw, dy=0.0)
        with self.assertRaises(TypeError):
            certify_and_repair(self.raw, dg=0.0)
        with self.assertRaises(TypeError):
            certify_and_repair(self.raw, 0.0, 0.0)

    def test_directed_rounding_guarantees(self):
        for x in (Fraction(1, 3), Fraction(2, 3), Fraction(1, 2**1090), Fraction(355, 113)):
            down = cert.round_bound(x)
            up = cert.round_fraction(x, 1)
            self.assertLessEqual(Fraction(down), x)
            self.assertGreater(Fraction(np.nextafter(down, np.inf)), x)
            self.assertGreaterEqual(Fraction(up), x)
            self.assertLess(Fraction(np.nextafter(up, -np.inf)), x)
            self.assertGreaterEqual(cert._sqrt_upper(x) ** 2, x)
        self.assertEqual(cert.round_bound(Fraction(-5, 7)), 0.0)

    def test_gram_certificate_bounds_tall_certificate(self):
        K, C, J = self.raw._grams
        H, shift = self.raw._inverse, self.raw.shift
        budgets = cert.ordinary_dot_bounds(K, J, len(self.G))
        gram = cert.certify_grams(K, C, J, H, shift, gram_error=budgets, dy=0, dg=0)
        tall = cert.certify_tall(self.G, self.Y, H, shift, dy=0, dg=0)
        self.assertLessEqual(gram, tall)
        self.assertAlmostEqual(float(tall), 4.5)

    def test_uncertified_fallback_preserves_raw_interval_including_negative_lower(self):
        wide = replace(self.raw, interval=(-1.5, 20.0))
        for bad_budget in (None, -1.0, np.inf, np.nan):
            out = certify_and_repair(wide, dy=bad_budget, dg=0.0)
            self.assertFalse(out.certified)
            self.assertFalse(out.flag)
            self.assertEqual(out.bound, 0.0)
            self.assertEqual(out.interval, wide.interval)
        bad_inv = replace(wide, _inverse=np.full_like(wide._inverse, np.nan))
        out_single = certify_and_repair(bad_inv, dy=0.0, dg=0.0, policy="single")
        self.assertFalse(out_single.certified)
        self.assertFalse(out_single.flag)
        self.assertEqual(out_single.bound, 0.0)
        self.assertEqual(out_single.interval, wide.interval)
        with patch.object(cert, "shifted_inverse", side_effect=np.linalg.LinAlgError):
            out_three = certify_and_repair(bad_inv, dy=0.0, dg=0.0, policy="three")
            self.assertFalse(out_three.certified)
            self.assertFalse(out_three.flag)
            self.assertEqual(out_three.bound, 0.0)
            self.assertEqual(out_three.interval, wide.interval)

    def test_witness_fallback_tiebreak_and_budget_monotonicity(self):
        first = cert.witness_bounds(self.raw, dg=0.0, dy=0.0, policy="single")
        with patch.object(cert, "shifted_inverse", side_effect=np.linalg.LinAlgError):
            self.assertEqual(cert.witness_bounds(self.raw, dg=0.0, dy=0.0, policy="three"), first)
        base = certify_and_repair(self.raw, dg=0.0, dy=0.0)
        self.assertGreaterEqual(base.bound, first[0])
        for dg, dy in ((1e-3, 0.0), (0.0, 1e-3)):
            self.assertLess(certify_and_repair(self.raw, dg=dg, dy=dy).bound, base.bound)

        with patch("xnystrace.intervals.witness_bounds", return_value=(3.25, 4.5, 4.5)):
            out = certify_and_repair(self.raw, dg=0.0, dy=0.0, policy="three")
            self.assertEqual(out.bound, 4.5)
        self.assertEqual(int(np.argmax([3.25, 4.5, 4.5])), 1)


class IntervalRepairTests(unittest.TestCase):
    def test_strict_flag_at_exact_endpoint_and_one_ulp_neighbors(self):
        upper = 3.0
        for B in (np.nextafter(upper, 0.0), upper, np.nextafter(upper, np.inf)):
            for method in ("cut", "move", "expand"):
                out = repair(2.0, 1.0, upper, B, method=method)
                self.assertEqual(out.flag, B > upper)
                self.assertLessEqual(out.interval[0], 2.0)
                self.assertGreaterEqual(out.interval[1], max(upper, B if method != "cut" or B <= upper else 2.0))
        with self.assertRaises(ValueError):
            repair(2.0, 1.0, 3.0, 5.0, method="expand", alpha=0.51)

    def test_zero_width_and_one_ulp_width_intervals(self):
        for method in ("cut", "move", "expand"):
            unchanged = repair(5.0, 5.0, 5.0, 5.0, method=method)
            self.assertFalse(unchanged.flag)
            self.assertEqual(unchanged.interval, (5.0, 5.0))

            flagged = repair(5.0, 5.0, 5.0, 6.0, method=method)
            self.assertTrue(flagged.flag)
            self.assertEqual(flagged.interval[0], 5.0)
            if method in ("cut", "expand"):
                self.assertGreaterEqual(flagged.interval[1], 6.0)
            else:
                self.assertEqual(flagged.interval, (5.0, 5.0))

        t = 10.0
        lo = float(np.nextafter(t, -np.inf))
        hi = float(np.nextafter(t, np.inf))
        for B in (lo, t, hi, float(np.nextafter(hi, np.inf))):
            for method in ("cut", "move", "expand"):
                out = repair(t, lo, hi, B, method=method)
                self.assertEqual(out.flag, B > hi)
                self.assertTrue(out.interval[0] <= t <= out.interval[1])

    def test_point_retention_and_proposition_3_winkler_monotonicity(self):
        def winkler(lo, hi, tau):
            return (hi - lo) + 40 * (max(lo - tau, 0) + max(tau - hi, 0))

        for method in ("cut", "move", "expand"):
            for B in (0.0, 1.0, 1.75, 2.0, 3.0, 3.75, 12.0):
                out = repair(2.0, 1.0, 3.0, B, method=method)
                lo, hi = map(Fraction, out.interval)
                self.assertTrue(lo <= 2 <= hi)
                for tau in map(Fraction, [B, max(B, 1.0), max(B, 3.0), max(B, 20.0)]):
                    self.assertLessEqual(winkler(lo, hi, tau), winkler(1, 3, tau))
                    if 1 <= tau <= 3:
                        self.assertTrue(lo <= tau <= hi)


if __name__ == "__main__":
    unittest.main()
