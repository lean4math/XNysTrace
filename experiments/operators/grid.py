"""Separable 2D Grid covariance A_G = D_0 (x) D_0 + 2^-32 I_n (Appendix H.1-H.2)."""

import time
from fractions import Fraction
from functools import lru_cache

import numpy as np

from xnystrace.certificates import round_fraction
from .common import enclose_fraction, sync_device, to_host


@lru_cache(maxsize=24)
def grid_factor(side, width):
    """Build the 1D quantized covariance factor D_0 and its exact rational trace."""
    if side > 1024 or side < 4 or width <= 0:
        raise ValueError("invalid 2D Grid parameters")
    r = np.arange(side)
    dx = (r[:, None] - r[None, :]) / float(side)
    Z = np.rint(np.exp(-0.5 * (dx / width) ** 2) * (2.0**20 / np.sqrt(side))).astype(np.int64)
    if int(abs(Z).max()) ** 2 * side >= 2**53:
        raise OverflowError("1D grid dot product exceeds 53-bit exact integer limit")
    B = Z @ Z.T
    return B.astype(np.float64) / 2**40, Fraction(int(B.trace()), 2**40)


def truth(case, features):
    s = case["side"]
    if s * s != case["n"]:
        raise ValueError("inconsistent 2D Grid dimensions")
    _, t = grid_factor(s, case["width"])
    exact_trace = t * t + Fraction(s * s, 2 ** case["nugget_bits"])
    return enclose_fraction(exact_trace)


def make(case, features, xp):
    s, n = case["side"], case["n"]
    B, t = grid_factor(s, case["width"])
    A = xp.asarray(B)
    nug = 2.0 ** (-case["nugget_bits"])
    gamma = Fraction(2 * s, 2**53 - 2 * s)
    u = Fraction(1, 2**53)
    coeff = round_fraction(
        ((1 + gamma) ** 2 * (1 + u) - 1) * t * t + Fraction(nug) * ((1 + u) ** 2 - 1),
        1,
    )

    def apply_operator(g):
        b, nn, m = g.shape
        if nn != n or n != s * s or g.dtype != xp.float64:
            raise ValueError("invalid probe batch shape or dtype for 2D Grid")
        X = xp.ascontiguousarray(g.transpose(0, 2, 1)).reshape(-1, s, s)
        result = (A @ X) @ A
        y = xp.ascontiguousarray(result.reshape(b, m, n).transpose(0, 2, 1)) + nug * g
        sync_device(xp)
        start = time.perf_counter()
        mx = to_host(xp.max(xp.abs(g), axis=(1, 2)))
        fac = np.nextafter(np.sqrt(float(n * m)), np.inf)
        dy = np.nextafter(np.nextafter(fac * mx, np.inf) * coeff, np.inf)
        sync_device(xp)
        ver = (time.perf_counter() - start) / b
        return (
            y,
            dy,
            dict(
                iterations=np.zeros(b, int),
                iterations_matvec=np.zeros(b, int),
                residual_rel=np.zeros(b),
                converged=np.ones(b, bool),
                verification_matvec=np.zeros(b, int),
                verify_seconds=np.full(b, ver),
            ),
        )

    return apply_operator
