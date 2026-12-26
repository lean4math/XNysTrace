"""Five-point 2D shifted Dirichlet Laplacian inverse A_P = K_0^-1 via batched CG (Appendix H.1-H.2)."""

import math
import time
from fractions import Fraction
from functools import lru_cache

import numpy as np

from .common import check_batch, norm_upper, pad_error_radius, sync_device, to_host


def _pi_enclosure():
    """Rational enclosure of pi via Machin's formula with alternating Taylor bounds."""

    def arctan_bounds(q):
        v = sum(((-1) ** j) * Fraction(1, (2 * j + 1) * q ** (2 * j + 1)) for j in range(24))
        return v, v + Fraction(1, 49 * q**49)

    a, b = arctan_bounds(5)
    c, d = arctan_bounds(239)
    return 16 * a - 4 * d, 16 * b - 4 * c


@lru_cache(maxsize=12)
def _elliptic_trace_enclosure(side):
    """Enclose tr(K_0^-1) analytically from the exact sine eigenvalues on a 2^-80 rational grid."""
    if not 1 <= side <= 4096:
        raise ValueError("invalid grid side length")
    q = 1 << 80
    p, P = _pi_enclosure()
    lo, hi = [], []
    for j in range(1, side + 1):
        x = math.floor(p * j * q / (2 * (side + 1)))
        err = math.ceil(P * j * q / (2 * (side + 1))) - x
        t = T = l = h = x
        for k in range(1, 20):
            b = q * q * 2 * k * (2 * k + 1)
            t, T = t * x * x // b, (T * x * x + b - 1) // b
            if k % 2:
                l -= T
                if k < 19:
                    h -= t
            else:
                l += t
                h += T
        lo.append(4 * max(0, l - err) ** 2 // q)
        hi.append((4 * (h + err) ** 2 + q - 1) // q)
    # Eigenvalues of K_0 = (65/16) I - E are 1/16 + 4 sin^2(pi*i/(2*side+2)) + 4 sin^2(pi*j/(2*side+2)).
    unit, shift = q * q, q // 16
    a = sum(unit // (shift + u + v) for u in hi for v in hi)
    b = sum(1 + unit // (shift + u + v) for u in lo for v in lo)
    return (
        math.nextafter(float(Fraction(a, q)), -math.inf),
        math.nextafter(float(Fraction(b, q)), math.inf),
    )


def truth(case, features):
    if int(case["side"]) ** 2 != int(case["n"]):
        raise ValueError("inconsistent 2D Elliptic grid dimensions")
    return _elliptic_trace_enclosure(int(case["side"]))


def apply_stencil(x, side):
    """Apply K_0 = (65/16) I - E with zero Dirichlet boundary values."""
    z = x.reshape(x.shape[0], x.shape[1], side, side)
    y = (65.0 / 16.0) * z
    y[..., 1:, :] -= z[..., :-1, :]
    y[..., :-1, :] -= z[..., 1:, :]
    y[..., :, 1:] -= z[..., :, :-1]
    y[..., :, :-1] -= z[..., :, 1:]
    return y.reshape(x.shape)


def make(case, features, xp):
    n, m = int(case["n"]), int(case["m"])
    if min(n, m) < 1 or n * m > 2**30:
        raise ValueError("invalid operator dimensions")

    s, tol = int(case["side"]), float(case["tol"])
    cap = int(case.get("maxiter", 384))
    if s * s != n or s < 1 or not 0 < tol < 1 or cap < 1:
        raise ValueError("invalid Elliptic CG configuration")

    def solve(g):
        check_batch(g, n, m)
        batch = g.shape[0]
        # Freeze each column once its recursive relative residual drops below 0.8 * tol;
        # check batch termination every 8 iterations.
        b = xp.ascontiguousarray(g.transpose(0, 2, 1))
        x = xp.zeros_like(b)
        r = b.copy()
        p = r.copy()
        g2 = xp.sum(b * b, axis=-1)
        rr = g2.copy()
        target = (0.8 * tol) ** 2 * g2
        active = rr > target
        its = xp.zeros((batch, m), dtype=np.int32)
        for step in range(1, cap + 1):
            kp = apply_stencil(p, s)
            den = xp.sum(p * kp, axis=-1)
            alpha = xp.where(active, rr / xp.where(active, den, 1.0), 0.0)
            x += alpha[..., None] * p
            r -= alpha[..., None] * kp
            rrnew = xp.sum(r * r, axis=-1)
            its += active
            live = active & (rrnew > target)
            beta = xp.where(live, rrnew / xp.where(live, rr, 1.0), 0.0)
            p *= beta[..., None]
            p += r
            rr, active = rrnew, live
            if step % 8 == 0 and not bool(to_host(active.any())):
                break
        del r, p, kp
        y = xp.ascontiguousarray(x.transpose(0, 2, 1))
        sync_device(xp)
        t0 = time.perf_counter()

        # Recompute R_0 = fl(G - K_0 Y) directly; ||K_0^-1||_2 <= 16 and |||K_0|||_2 <= 129/16.
        res = b - apply_stencil(x, s)
        sums = to_host(xp.stack([g2, xp.sum(x * x, axis=-1), xp.sum(res * res, axis=-1)]))
        gn, yn, rn = norm_upper(np.sum(sums, axis=-1), n * m)
        dy = pad_error_radius(16.0 * (rn + 2.0**-49 * (gn + (129.0 / 16.0) * yn)))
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
