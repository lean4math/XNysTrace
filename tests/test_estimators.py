"""Unit tests for Algorithm 1 (estimators.py) including boundary regimes, decay, and scale underflow."""

import unittest

import numpy as np

from experiments.paired import evaluate_batch
from xnystrace import certify_and_repair, estimate
from xnystrace.estimators import factor_grams, gram_matrices, loo_terms, variance_estimates


class EstimatorTests(unittest.TestCase):
    def test_known_trace_variance_and_zero_v0_vs_positive_m(self):
        # Leave-one-out trace values coincide (V0 = 0), while residual dispersion M = 1 > 0.
        G = np.eye(3)[:, :2]
        Y = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        raw = estimate(G, Y)
        self.assertAlmostEqual(raw.trace, 4.0)
        self.assertAlmostEqual(raw.variance, 3.0)
        self.assertTrue(raw._dot_certified)
        with self.assertRaises(ArithmeticError):
            evaluate_batch(G[None], Y[None], np.zeros(1), np)

    def test_scalar_operator_zero_m_singleton_interval(self):
        G = np.eye(16)[:, :2]
        for scale in (1.0, float(np.ldexp(1.0, -200))):
            raw = estimate(G, scale * G)
            self.assertEqual(raw.variance, 0.0)
            self.assertAlmostEqual(raw.trace, 16.0 * scale)
            self.assertEqual(raw.interval, (raw.trace, raw.trace))
        raw0 = estimate(G, G)
        out = certify_and_repair(raw0, dg=0.0, dy=0.0, policy="three", method="expand")
        self.assertTrue(out.certified)
        self.assertFalse(out.flag)
        self.assertLessEqual(out.bound, 16.0)
        self.assertEqual(out.interval, (raw0.trace, raw0.trace))

    def test_shift_retries_only_failing_sketch_and_caps_at_twelve(self):
        K = np.stack([np.eye(2)] * 2)
        C = K.copy()
        C[1, 1, 1] = -2e-15
        _, _, _, _, shift, attempts = factor_grams(K, C, K, 4)
        np.testing.assert_array_equal(attempts, [1, 3])
        self.assertEqual(shift[1], 64.0 * shift[0])

        C_bad = np.array([[[1.0, 0.0], [0.0, -10.0]]])
        with self.assertRaises(ArithmeticError):
            factor_grams(np.eye(2)[None], C_bad, np.eye(2)[None], 4)

    def test_nonsymmetric_gram_and_stage_two_cancellation_rescue(self):
        G = np.eye(4)[:, :2]
        Y = G.copy()
        Y[0, 1], Y[1, 0] = 1e-6, -1e-6
        g, y = G[None], Y[None]
        K, C, J = gram_matrices(g, y, np)
        terms = loo_terms(g, y, K, C, J, np)
        self.assertTrue(bool(terms.rescue[0]))
        np.testing.assert_allclose(terms.delta, 1e-12, rtol=1e-10, atol=0.0)
        np.testing.assert_array_equal(
            terms.trace, terms.base - 4 * terms.shift + (3 * terms.z - terms.q).mean(-1)
        )
        raw = estimate(G, Y)
        np.testing.assert_array_equal(raw._grams[1], G.T @ Y)

    def test_severe_cancellation_near_identity(self):
        rng = np.random.default_rng(7)
        G = rng.standard_normal((80, 6))
        Y = G + (1e-9 * np.arange(80)[:, None]) * G
        K, C, J = gram_matrices(G[None], Y[None], np)
        terms = loo_terms(G[None], Y[None], K, C, J, np)
        self.assertTrue(bool(terms.rescue[0]))
        self.assertTrue(np.all(terms.delta >= 0.0))
        raw = estimate(G, Y)
        self.assertTrue(np.isfinite(raw.variance) and raw.variance >= 0.0)

    def test_rapidly_decaying_exponential_spectrum_and_certification_fallback(self):
        rng = np.random.default_rng(42)
        G = rng.standard_normal((100, 10))
        lam = np.exp(-15.0 * np.arange(100))
        Y = lam[:, None] * G

        nonzero_y = np.abs(Y[Y != 0.0])
        self.assertLess(float(nonzero_y.min()), 2.0**-400)

        raw = estimate(G, Y, alpha=0.05)
        self.assertTrue(np.isfinite(raw.trace))
        self.assertTrue(np.isfinite(raw.variance) and raw.variance > 0.0)
        self.assertAlmostEqual(raw.trace, float(lam.sum()), places=5)
        self.assertFalse(raw._dot_certified)

        for policy in ("single", "three"):
            for method in ("cut", "move", "expand"):
                out = certify_and_repair(raw, dg=0.0, dy=0.0, policy=policy, method=method)
                self.assertFalse(out.certified)
                self.assertFalse(out.flag)
                self.assertEqual(out.bound, 0.0)
                self.assertEqual(out.interval, raw.interval)

        with self.assertRaises(ArithmeticError):
            gram_matrices(G[None], Y[None], np, require_dot_range=True)
        with self.assertRaises(ArithmeticError):
            evaluate_batch(G[None], Y[None], np.zeros(1), np)

    def test_tiny_scale_subnormal_and_positive_moment_underflow(self):
        G = np.random.default_rng(42).standard_normal((32, 4))
        Y = G.copy()
        Y[:16] *= 2.0
        base = estimate(G, Y)
        self.assertGreater(base.variance, 3.9)

        # Moderate power-of-two downscaling stays in normal binary64 and scales homogeneously.
        scaled = estimate(G, np.ldexp(Y, -200))
        self.assertAlmostEqual(scaled.trace, float(np.ldexp(base.trace, -200)), delta=1e-70)
        np.testing.assert_allclose(scaled.variance, np.ldexp(base.variance, -400), rtol=1e-13)

        # Extreme downscaling where Y^T Y / z * delta underflows must raise ArithmeticError
        # rather than misreporting variance == 0.0 and a singleton interval.
        for exp_shift in (-537, -665):
            with self.subTest(exp_shift=exp_shift):
                with self.assertRaises(ArithmeticError):
                    estimate(G, np.ldexp(Y, exp_shift))

        # Direct check on variance_estimates when B2 > 0 is normal (z ~ 2^-505)
        # while positive z_i * delta_i (~ 2^-1080) underflows to 0.0.
        z = np.full((1, 4), np.ldexp(1.0, -505))
        delta = np.full((1, 4), np.ldexp(1.0, -575))
        with np.errstate(under="ignore"):
            with self.assertRaises(ArithmeticError):
                variance_estimates(z, delta, 29)

        # Positive residual moment M = 2^-1074 > 0 whose intermediate marginal variance
        # U = (2 * d / m) * M = 0.5 * 2^-1074 underflows to 0.0 must also raise ArithmeticError.
        G9 = np.eye(9)[:, :8]
        Y9 = G9.copy()
        Y9[-1] = 2.0**-26
        self.assertGreater(estimate(G9, Y9).variance, 0.0)
        with self.assertRaises(ArithmeticError):
            estimate(G9, np.ldexp(Y9, -511))

    def test_standalone_matches_batch_evaluation(self):
        rng = np.random.default_rng(42)
        G = rng.standard_normal((3, 64, 5))
        Y = G.copy()
        Y[:, :12] *= 8.0
        batch = evaluate_batch(G, Y, np.zeros(len(G)), np)
        for i in range(len(G)):
            raw = estimate(G[i], Y[i])
            self.assertAlmostEqual(raw.trace, batch["trace"][i])
            self.assertAlmostEqual(raw.variance, batch["rational"][i])
            for j, policy in enumerate(("single", "three")):
                out = certify_and_repair(raw, dg=0.0, dy=0.0, policy=policy)
                self.assertTrue(out.certified)
                self.assertLessEqual(out.bound, 148.0)
                self.assertAlmostEqual(out.bound, batch["bound"][i, j])
                np.testing.assert_allclose(
                    out.interval, batch["endpoints"][i, j, 4, 3], rtol=5e-13, atol=5e-14
                )
                self.assertEqual(raw.trace, out.trace)
                self.assertEqual(raw.variance, out.variance)

    def test_invalid_inputs(self):
        G = np.eye(8)[:, :3]
        with self.assertRaises(TypeError):
            estimate(G.astype(np.float32), G)
        with self.assertRaises(ArithmeticError):
            estimate(G, np.zeros_like(G))
        with self.assertRaises(ValueError):
            estimate(G, G, alpha=0.0)
        with self.assertRaises(ValueError):
            estimate(G[:, :1], G[:, :1])
        with self.assertRaises(ArithmeticError):
            G_nan = G.copy()
            G_nan[0, 0] = np.nan
            estimate(G_nan, G)
        with self.assertRaises(np.linalg.LinAlgError):
            estimate(np.zeros_like(G), G)


if __name__ == "__main__":
    unittest.main()
