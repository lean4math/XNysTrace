"""Normalized XNysTrace point and variance estimation from three Gram matrices (Algorithm 1)."""

from dataclasses import dataclass, field
from statistics import NormalDist
from typing import NamedTuple

import numpy as np


@dataclass(frozen=True)
class Estimate:
    """Point estimate, Rational variance, nominal interval, and Gram state for Algorithm 2."""

    trace: float
    variance: float
    interval: tuple[float, float]
    shift: float
    alpha: float
    _n: int = field(repr=False)
    _grams: tuple = field(repr=False, compare=False)
    _inverse: np.ndarray = field(repr=False, compare=False)
    _dot_certified: bool = field(default=True, repr=False, compare=False)


class Terms(NamedTuple):
    trace: np.ndarray
    z: np.ndarray
    q: np.ndarray
    delta: np.ndarray
    base: np.ndarray
    shift: np.ndarray
    inverse: np.ndarray
    condition: np.ndarray
    attempts: np.ndarray
    rescue: np.ndarray


class Variances(NamedTuple):
    marginal: np.ndarray
    leading: np.ndarray
    rational: np.ndarray
    B2: np.ndarray
    M: np.ndarray
    k_hat: np.ndarray


def estimate(G, Y, *, alpha=0.05):
    """Compute the normalized XNysTrace point estimate and Rational variance (Algorithm 1).

    Parameters
    ----------
    G, Y : array_like of shape (n, m), dtype float64
        Standard Gaussian probe matrix G and operator image Y ≈ A G with 2 <= m < n.
    alpha : float, default 0.05
        Target two-sided miscoverage level in (0, 1).
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1)")
    if hasattr(G, "__cuda_array_interface__"):
        import cupy as xp
    else:
        xp = np
    G, Y = xp.asarray(G), xp.asarray(Y)
    if G.ndim != 2 or Y.shape != G.shape:
        raise ValueError("G and Y must have the same 2D shape (n, m)")
    n, m = G.shape
    if not 2 <= m < n <= 2**30:
        raise ValueError("expected dimensions satisfying 2 <= m < n <= 2**30")

    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        grams, dot_ok = gram_matrices(G[None], Y[None], xp, return_dot_mask=True)
        terms = loo_terms(G[None], Y[None], *grams, xp)
        reports = variance_estimates(terms.z, terms.delta, n - m + 1)
        trace = float(terms.trace[0])
        variance = float(reports.rational[0])
        if reports.M[0] == 0:
            interval = (trace, trace)
        else:
            tail = float(alpha) / 2
            if tail == 0:
                raise ValueError("alpha / 2 underflows in binary64")
            p = 1 - tail
            normal = NormalDist()
            quantile = normal.inv_cdf(p) if p < 1 else -normal.inv_cdf(tail)
            width = quantile * np.sqrt(variance)
            interval = (float(trace - width), float(trace + width))
        if not np.all(np.isfinite(interval)):
            raise ArithmeticError("nonfinite trace interval")

    # Retain only the m x m unsymmetrized Gram matrices and shifted inverse for Algorithm 2.
    K, C, J = (v[0] for v in grams)
    H = terms.inverse[0]
    for matrix in (K, C, J, H):
        matrix.setflags(write=False)
    return Estimate(
        trace=trace,
        variance=variance,
        interval=interval,
        shift=float(terms.shift[0]),
        alpha=float(alpha),
        _n=n,
        _grams=(K, C, J),
        _inverse=H,
        _dot_certified=bool(dot_ok[0]),
    )


def _host(a):
    return a if isinstance(a, np.ndarray) else a.get()


def _tr(a):
    return a.swapaxes(-1, -2)


def _diag(a):
    return np.diagonal(a, axis1=-2, axis2=-1)


def _check_estimation_range(a, xp):
    # Bounds each entry so length-n dot products (n <= 2**30) remain below binary64 overflow.
    return xp.all(xp.isfinite(a) & (xp.abs(a) <= 2.0**400))


def _certified_dot_mask(a, xp):
    # Underflow-free dot-product regime required by Appendix G (ordinary_dot_bounds):
    # for n <= 2**30, partial sums stay bounded by 2**832 without subnormal products.
    mag = xp.abs(a)
    ok = (a == 0) | ((mag >= 2.0**-400) & (mag <= 2.0**400))
    return _host(xp.all(ok, axis=(-2, -1)))


def gram_matrices(g, y, xp, *, require_dot_range=False, return_dot_mask=False):
    """Form the unsymmetrized m x m Gram matrices (G^T G, G^T Y, Y^T Y) on the host."""
    if g.dtype != np.float64 or y.dtype != np.float64:
        raise TypeError("G and Y must be binary64 (float64) arrays")
    if not (_check_estimation_range(g, xp) & _check_estimation_range(y, xp)).item():
        raise ArithmeticError("Gram operands contain nonfinite values or magnitudes above 2**400")

    dot_ok = _certified_dot_mask(g, xp) & _certified_dot_mask(y, xp)
    if require_dot_range and not np.all(dot_ok):
        raise ArithmeticError("Gram operands fall outside the underflow-free certification range")

    grams = _host(xp.stack([_tr(g) @ g, _tr(g) @ y, _tr(y) @ y]))
    if return_dot_mask:
        return grams, dot_ok
    return grams


def factor_grams(K, C, J, n):
    """Cholesky factorization of symmetrized Gram matrices with adaptive diagonal shift (Step 1)."""
    K, C, J = ((a + _tr(a)) * 0.5 for a in (K, C, J))
    Ginv = np.linalg.inv(np.linalg.cholesky(K))
    tr_j = _diag(J).sum(-1)
    if not np.isfinite(tr_j).all() or np.any(tr_j <= 0):
        raise ArithmeticError("zero or nonfinite sketch image")
    if np.any(tr_j < np.finfo(float).tiny):
        raise ArithmeticError("sketch image Gram matrix underflowed into subnormal range")
    nu = np.finfo(float).eps * np.sqrt(tr_j / n)
    if not np.all(nu > 0) or not np.isfinite(nu).all():
        raise ArithmeticError("zero or nonfinite sketch shift")

    shifted = C + nu[:, None, None] * K
    attempts = np.ones(len(K), dtype=np.int16)
    try:
        L = np.linalg.inv(np.linalg.cholesky(shifted))
    except np.linalg.LinAlgError:
        L = np.empty_like(shifted)
        for i in range(len(K)):
            for step in range(1, 13):
                shifted[i] = C[i] + nu[i] * K[i]
                try:
                    L[i] = np.linalg.inv(np.linalg.cholesky(shifted[i]))
                except np.linalg.LinAlgError:
                    if step == 12:
                        raise ArithmeticError(f"Cholesky retries exhausted on sketch {i}")
                    nu[i] *= 8
                else:
                    attempts[i] = step
                    break
    u = nu[:, None, None]
    return Ginv, L, shifted, J + 2 * u * C + u * u * K, nu, attempts


def loo_terms(g, y, K, C, J, xp):
    """Evaluate leave-one-out scalars via Eq. (2.8) with the two-stage safeguard (Step 2)."""
    _, n, m = g.shape
    Ginv, L, shifted, J_shifted, nu, attempts = factor_grams(K, C, J, n)
    H = _tr(L) @ L
    a = _diag(H)
    z = (Ginv * Ginv).sum(-2) / a
    E = H @ J_shifted
    base = _diag(E).sum(-1)
    q = (E * H).sum(-1) / a
    delta = q - z
    cond = np.linalg.norm(shifted, np.inf, axis=(-2, -1)) * np.linalg.norm(H, np.inf, axis=(-2, -1))
    small = (delta / np.maximum(q, z)).min(-1) < 1e-8
    rescue = (cond > 2e6) | small | (q.min(-1) <= 0)

    if rescue.any():
        idx = np.flatnonzero(rescue)
        ii = xp.asarray(idx)
        Y_shifted = y[ii] + xp.asarray(nu[idx, None, None]) * g[ii]
        Z = Y_shifted @ xp.asarray(_tr(L[idx]).copy())
        base[idx] = _host((Z * Z).sum(axis=(-2, -1)))
        W = Z @ xp.asarray(L[idx] / np.sqrt(a[idx])[:, None, :])
        q[idx] = _host((W * W).sum(-2))
        delta[idx] = q[idx] - z[idx]

        # Stage 2 updates only delta via the cancellation-safe Euclidean square so T_nu stays fixed.
        small = (delta[idx] / np.maximum(q[idx], z[idx])).min(-1) < 1e-8
        if small.any():
            jj = idx[small]
            Q = xp.asarray(Ginv[jj])
            Qg = (g[xp.asarray(jj)] @ _tr(Q)) @ Q / xp.asarray(np.sqrt(a[jj])[:, None, :])
            err = W[xp.asarray(np.flatnonzero(small))] - Qg
            delta[jj] = _host((err * err).sum(-2))

    trace = base - n * nu + ((n - m + 1) * z - q).mean(-1)
    if not np.all(q > 0) or not np.isfinite(trace).all() or not np.isfinite(cond).all():
        raise ArithmeticError("invalid leave-one-out terms")
    return Terms(trace, z, q, delta, base, nu, H, cond, attempts, rescue)


def variance_estimates(z, delta, d):
    """Form Marginal (U), Leading-term (L_lead), and Rational (L) variance estimates (Eqs. 2.4-2.6)."""
    m = z.shape[-1]
    D = d + 1
    B2 = (z * z).mean(axis=-1)
    M = (z * delta).mean(axis=-1)
    underflowed_M = (M == 0) & ((z > 0) & (delta > 0)).any(axis=-1)
    if not np.all(B2 > 0) or not np.all(M >= 0) or np.any(underflowed_M):
        raise ArithmeticError("expected B2 > 0 and M >= 0 without moment product underflow")
    k_hat = np.clip((D * B2 - M) / (B2 + M), 2, D)
    s = 1 + M / B2
    marginal = (2 * d / m) * M
    leading = marginal * (1 + (m - 1) * (1 + np.minimum(D, s)) / D)
    rational = marginal * (1 + (m - 1) * (D + k_hat + 1) / (D * (k_hat + 2)))
    underflowed_var = (M > 0) & ((marginal <= 0) | (leading <= 0) | (rational <= 0))
    if not np.isfinite(rational).all() or np.any(underflowed_var):
        raise ArithmeticError("positive residual moment M underflowed to zero variance in binary64")
    return Variances(marginal, leading, rational, B2, M, k_hat)
