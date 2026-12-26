"""White Wine kernel ridge smoother evaluated via batched conjugate gradients (Appendix H.1-H.2)."""

import math
import time
from fractions import Fraction

import numpy as np

from .common import (
    check_batch,
    enclose_fraction,
    norm_upper,
    pad_error_radius,
    sync_device,
    to_host,
)
from .wine import wine_factors


def ridge_system(case, features):
    n, bits = int(case["n"]), int(case.get("nugget_bits", 30))
    if case["kind"] != "ridge" or n < 1:
        raise ValueError("expected ridge operator configuration")
    f, f2 = wine_factors(n, features, bits)
    z = (f * 2.0**18).astype(np.int64)
    # Integer entries of 2^36 * (Phi_W^T Phi_W + (1/16) I_11) fit in exact 53-bit binary64.
    if int(f2 * 2.0**36) + 2**32 >= 2**53:
        raise ArithmeticError("Gram entries exceed 53-bit exact integer representation")
    h_int = z.T @ z + 2**32 * np.eye(z.shape[1], dtype=np.int64)
    return f, f2, h_int, bits


def exact_gram_inverse(h_int):
    """Exact rational Gauss-Jordan inversion of M_R = h_int / 2^36."""
    r = len(h_int)
    a = [
        [Fraction(int(x), 2**36) for x in row] + [Fraction(int(i == j)) for j in range(r)]
        for i, row in enumerate(h_int)
    ]
    for i in range(r):
        pivot = a[i][i]
        if pivot <= 0:
            raise ArithmeticError("nonpositive pivot in M_R")
        a[i] = [x / pivot for x in a[i]]
        for j in range(r):
            if i != j:
                w = a[j][i]
                a[j] = [x - w * y for x, y in zip(a[j], a[i])]
    return [row[r:] for row in a]


def truth(case, features):
    f, _, h_int, bits = ridge_system(case, features)
    n, r = f.shape
    inv = exact_gram_inverse(h_int)
    exact_trace = r - sum(inv[i][i] for i in range(r)) / 16 + Fraction(n, 2**bits)
    return enclose_fraction(exact_trace)


def _gamma(k):
    return k / (2**53 - k)


def make(case, features, xp):
    design, f2, h_int, bits = ridge_system(case, features)
    n, p = design.shape
    m, tol, cap = int(case["m"]), float(case["tol"]), int(case.get("maxiter", 64))
    if m <= 0 or max(n, p) * m > 2**30 or not 0 < tol < 1 or cap < 1:
        raise ValueError("invalid ridge CG configuration")
    f = xp.asarray(design)
    h = xp.asarray(h_int.astype(np.float64) * 2.0**-36)
    eta = 2.0 ** (-bits)
    fn = np.nextafter(math.sqrt(f2), np.inf)

    def solve(g):
        check_batch(g, n, m)
        batch = g.shape[0]
        b = f.T @ g
        x = xp.zeros_like(b)
        res, d_vec = b.copy(), b.copy()
        b2 = xp.sum(b * b, axis=1)
        rr = b2.copy()
        target = (0.8 * tol) ** 2 * b2
        active = rr > target
        its = xp.zeros((batch, m), dtype=np.int32)
        for step in range(1, cap + 1):
            hd = h @ d_vec
            den = xp.sum(d_vec * hd, axis=1)
            alpha = xp.where(active, rr / xp.where(active, den, 1.0), 0.0)
            x += alpha[:, None, :] * d_vec
            res -= alpha[:, None, :] * hd
            nxt = xp.sum(res * res, axis=1)
            its += active
            live = active & (nxt > target)
            beta = xp.where(live, nxt / xp.where(live, rr, 1.0), 0.0)
            d_vec *= beta[:, None, :]
            d_vec += res
            rr, active = nxt, live
            if step % 4 == 0 and not bool(to_host(active.any())):
                break
        y = f @ x + eta * g
        sync_device(xp)
        t0 = time.perf_counter()

        # Recompute R_0 = fl(Y_Phi - M_R X) independently of the CG recurrence (Appendix H.2).
        recomputed = b - h @ x
        sums = to_host(xp.stack([b2, xp.sum(x * x, axis=1), xp.sum(recomputed * recomputed, axis=1)]))
        bn, xn, rn = norm_upper(np.sum(sums, axis=-1), p * m)
        gn = norm_upper(to_host(xp.sum(g * g, axis=(1, 2))), n * m)
        # Since lambda_R = 1/16, ||Phi_W M_R^-1||_2 <= 1 / (2 sqrt(lambda_R)) = 2.
        db = _gamma(2 * n) * fn * gn
        dr = _gamma(2 * p + 1) * (bn + (f2 + p / 16.0) * xn)
        dout = _gamma(2 * p + 2) * (fn * xn + eta * gn)
        dy = pad_error_radius(2.0 * (db + rn + dr) + dout)
        if not bool(to_host(xp.isfinite(y).all())):
            raise ArithmeticError("nonfinite ridge smoother output")
        rel = np.sqrt(sums[2] / np.where(sums[0] > 0, sums[0], 1.0)).max(axis=1)
        counts = to_host(its.max(axis=1))
        seconds = (time.perf_counter() - t0) / batch
        return (
            y,
            dy,
            dict(
                iterations=counts,
                residual_rel=rel,
                converged=(rel <= tol),
                iterations_matvec=np.full(batch, step, dtype=np.int32),
                verification_matvec=np.ones(batch, dtype=np.int32),
                verify_seconds=np.full(batch, seconds),
            ),
        )

    return solve
