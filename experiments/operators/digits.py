"""Quantized RBF kernel A_D = Phi_D Phi_D^T + 2^-30 I_n on UCI Digits (Appendix H.1)."""

import hashlib
import math
import time
from fractions import Fraction
from functools import lru_cache

import numpy as np

from xnystrace.certificates import round_fraction
from .common import (
    DATA_DIR,
    check_batch,
    enclose_fraction,
    norm_upper,
    pad_error_radius,
    sync_device,
    to_host,
)

_FEATURE_SHA256 = "8f26b2bd9d135c256808f68f14fdabddde6d9c7f869ae419704b051f0f14b3b3"
_K, _Q = 20, 6


@lru_cache(maxsize=1)
def _pixels():
    with np.load(DATA_DIR / "digits.npz", allow_pickle=False) as z:
        x = z["features"]
    if (
        x.shape != (1797, 64)
        or x.dtype != np.uint8
        or x.max() > 16
        or hashlib.sha256(x.tobytes(order="C")).hexdigest() != _FEATURE_SHA256
    ):
        raise ValueError("unexpected UCI Digits feature array")
    return np.ascontiguousarray(x, dtype=np.int32)


@lru_cache(maxsize=4)
def _build(n, sigma):
    """Form the quantized RBF factor Phi_D and its exact rational squared Frobenius norm."""
    if not (1 <= n <= 1797 and math.isfinite(sigma) and sigma > 0):
        raise ValueError("invalid Digits dimension or bandwidth")
    X = _pixels()[:n]
    s = (X * X).sum(axis=1, dtype=np.int32)
    d2 = s[:, None] + s[None, :] - 2 * (X @ X.T)
    if d2.min() < 0 or d2.max() > 64 * 16**2:
        raise ArithmeticError("unexpected squared pixel distance")
    with np.errstate(over="ignore", under="ignore"):
        u = np.arange(1 + int(d2.max()), dtype=np.float64) / sigma
        table = np.rint(np.exp(-0.5 * u / sigma) * 2.0**_K).astype(np.int64)
    if not (
        table[0] == 2**_K
        and table.min() >= 0
        and table.max() <= 2**_K
        and n * n * 2 ** (2 * _K) < 2**63
    ):
        raise ArithmeticError("quantized RBF sum-of-squares exceeds int64 range")
    R = table[d2]
    square = int(np.sum(R * R, dtype=np.int64))
    B = np.ascontiguousarray(R * 2.0 ** (-(_K + _Q)))
    B.setflags(write=False)
    return B, Fraction(square, 2 ** (2 * (_K + _Q)))


def _params(case):
    n, sigma, bits = int(case["n"]), float(case["sigma"]), int(case.get("nugget_bits", 30))
    if case["kind"] != "digits" or not 0 <= bits <= 52:
        raise ValueError("invalid Digits operator configuration")
    return n, sigma, bits


def factor(case):
    """Return the stored binary64 factor Phi_D."""
    n, sigma, _ = _params(case)
    return _build(n, sigma)[0]


def truth(case, features):
    n, sigma, bits = _params(case)
    norm2 = _build(n, sigma)[1]
    return enclose_fraction(norm2 + Fraction(n, 2**bits))


def make(case, features, xp):
    n, sigma, bits = _params(case)
    m = int(case["m"])
    if not 1 <= m or n * m > 2**30:
        raise ValueError("invalid Digits sketch dimensions")
    B, norm2 = _build(n, sigma)
    A = xp.asarray(B)
    eta = 2.0 ** (-bits)
    k = 4 * n + 4
    coeff = round_fraction(Fraction(k, 2**53 - k) * (norm2 + Fraction(1, 2**bits)), 1)

    def apply_operator(g):
        check_batch(g, n, m)
        batch = g.shape[0]
        G = xp.ascontiguousarray(g.transpose(1, 0, 2)).reshape(n, batch * m)
        image = A @ (A.T @ G) + eta * G
        y = xp.ascontiguousarray(image.reshape(n, batch, m).transpose(1, 0, 2))
        sync_device(xp)
        t0 = time.perf_counter()
        gn = norm_upper(to_host(xp.sum(g * g, axis=(1, 2))), n * m)
        dy = pad_error_radius(coeff * gn)
        if not bool(to_host(xp.isfinite(y).all())):
            raise ArithmeticError("nonfinite Digits kernel output")
        seconds = (time.perf_counter() - t0) / batch
        return (
            y,
            dy,
            dict(
                iterations=np.zeros(batch, dtype=np.int32),
                residual_rel=np.zeros(batch),
                converged=np.ones(batch, dtype=bool),
                verification_matvec=np.zeros(batch, dtype=np.int32),
                iterations_matvec=np.zeros(batch, dtype=np.int32),
                verify_seconds=np.full(batch, seconds),
            ),
        )

    return apply_operator
