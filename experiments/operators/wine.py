"""Quantized White Wine covariance operator A_W = Phi_W Phi_W^T + 2^-b I_n (Appendix H.1)."""

import math
import time

import numpy as np

from .common import check_batch, norm_upper, pad_error_radius, sync_device, to_host


def wine_factors(n, features, bits):
    """Construct the dyadic quantized feature factor Phi_W and its exact squared Frobenius norm."""
    x = np.asarray(features[:n], dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != n or x.shape[1] != 11:
        raise ValueError("expected at least n rows and 11 physicochemical features")
    if not np.isfinite(x).all():
        raise ArithmeticError("nonfinite input features")
    scale = x.std(axis=0)
    z = (x - x.mean(axis=0)) / np.where(scale > 0.0, scale, 1.0)
    z = np.rint(z * (2.0**18 / math.sqrt(n)))
    if not np.isfinite(z).all() or np.max(np.abs(z)) > 2**19:
        raise ArithmeticError("dyadic feature quantization out of range")
    zz = sum(int(v) ** 2 for v in z.flat)
    if not 0 <= bits <= 36 or zz + n * 2 ** (36 - bits) >= 2**53:
        raise ArithmeticError("exact trace exceeds 53-bit integer precision")
    return np.ascontiguousarray(z * 2.0**-18), zz * 2.0**-36


def truth(case, features):
    n = int(case["n"])
    bits = int(case.get("nugget_bits", 20))
    _, f2 = wine_factors(n, features, bits)
    tau = f2 + n * 2.0 ** (-bits)
    return tau, tau


def make(case, features, xp):
    n, m = int(case["n"]), int(case["m"])
    if min(n, m) < 1 or n * m > 2**30:
        raise ValueError("invalid operator dimensions")

    bits = int(case.get("nugget_bits", 20))
    design, f2 = wine_factors(n, features, bits)
    nugget = 2.0 ** (-bits)
    f = xp.asarray(design)
    p = design.shape[1]
    k = 2 * (n + p + 2)
    gamma = k / (2**53 - k)

    def apply_operator(g):
        check_batch(g, n, m)
        batch = g.shape[0]
        y = f @ (f.T @ g) + nugget * g
        sync_device(xp)
        t0 = time.perf_counter()
        gn = norm_upper(to_host(xp.sum(g * g, axis=(1, 2))), n * m)
        dy = pad_error_radius(gamma * (f2 + nugget) * gn)
        if not bool(to_host(xp.isfinite(y).all())):
            raise ArithmeticError("nonfinite Wine covariance output")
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
