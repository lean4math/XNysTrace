"""Certified trace lower bounds from unsymmetrized Gram matrices (Proposition 2, Appendix G)."""

from fractions import Fraction
import math
import sys

import numpy as np


OFFSETS = (0.0, 1e-4, 1e-2)


def witness_bounds(raw, *, dg, dy, policy="three"):
    """Evaluate certified lower bounds across candidate witness shifts (Algorithm 2, Steps 1-3).

    Returns a tuple of downward-rounded binary64 lower bounds on tr(A), or an empty tuple
    when error budgets or Gram preconditions cannot be validated.
    """
    if policy not in ("single", "three"):
        raise ValueError("policy must be 'single' or 'three'")
    if not getattr(raw, "_dot_certified", True):
        return ()
    K, C, J = raw._grams
    if np.trace(C) <= 0 or np.trace(K) <= 0:
        return ()
    try:
        dg, dy = _exact(dg), _exact(dy)
        if min(dg, dy) < 0:
            return ()
        radii = ordinary_dot_bounds(K, J, raw._n)
    except (TypeError, ValueError, ArithmeticError):
        return ()

    offsets = OFFSETS[:1] if policy == "single" else OFFSETS
    bounds = []
    for delta in offsets:
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                shift = raw.shift + delta * np.trace(C) / np.trace(K)
                # At delta == 0, reuse the shifted inverse H already computed in Algorithm 1.
                H = raw._inverse if delta == 0 else shifted_inverse(K, C, shift)
                if not np.isfinite(H).all():
                    continue
                value = certify_grams(K, C, J, H, shift, gram_error=radii, dy=dy, dg=dg)
        except (np.linalg.LinAlgError, ArithmeticError):
            continue
        bounds.append(round_bound(value))
    return tuple(bounds)


def shifted_inverse(K, C, shift):
    """Invert sym(C) + omega * sym(K) via Cholesky; unsymmetrized Grams enter certify_grams."""
    A = (C + C.swapaxes(-1, -2)) * 0.5
    A += shift * ((K + K.swapaxes(-1, -2)) * 0.5)
    L = np.linalg.inv(np.linalg.cholesky(A))
    return L.swapaxes(-1, -2) @ L


def _exact(x):
    if isinstance(x, np.integer):
        return Fraction(int(x))
    if isinstance(x, np.floating):
        p, q = x.as_integer_ratio()
        return Fraction(int(p), int(q))
    value = Fraction(x)
    return Fraction(int(value.numerator), int(value.denominator))


def _sqrt_upper(x):
    x = _exact(x)
    if x < 0:
        raise ValueError("negative squared norm")
    if not x:
        return Fraction()
    shift = max(0, 128 + (x.denominator.bit_length() - x.numerator.bit_length()) // 2)
    root = math.isqrt((x.numerator << (2 * shift)) // x.denominator)
    return Fraction(root + 1, 1 << shift)


def round_fraction(q, direction):
    """Round an exact rational value to binary64 toward +inf (direction > 0) or -inf (direction < 0)."""
    q = _exact(q)
    v = float(q)
    if direction > 0 and Fraction(v) < q:
        return math.nextafter(v, math.inf)
    if direction < 0 and Fraction(v) > q:
        return math.nextafter(v, -math.inf)
    return v


def round_bound(bound, *, m=0, shift=0.0, allowance=0.0):
    """Subtract any exact shift or allowance and round the nonnegative lower bound downward."""
    b, nu, err = map(_exact, (bound, shift, allowance))
    if not isinstance(m, (int, np.integer)) or isinstance(m, bool) or m < 0:
        raise ValueError("m must be a nonnegative integer")
    if nu < 0 or err < 0 or (nu and m == 0):
        raise ValueError("invalid shift, m, or error allowance")
    limit = max(Fraction(), b - int(m) * nu - err)
    if limit >= sys.float_info.max:
        return sys.float_info.max
    return round_fraction(limit, -1)


def upper_endpoint(t, variance, q):
    """Upper rational enclosure of T + q * sqrt(variance) for a stored binary64 variance."""
    if _exact(q) < 0:
        raise ValueError("negative quantile multiplier")
    return _exact(t) + _exact(q) * _sqrt_upper(variance)


def _dyadic(a):
    """Represent a finite binary64 matrix exactly as integer numerators over a common power-of-two denominator."""
    arr = np.asarray(a)
    if arr.dtype != np.float64 or arr.ndim != 2 or not np.isfinite(arr).all():
        raise ValueError("expected a finite 2D binary64 matrix")
    ratios = [float(x).as_integer_ratio() for x in arr.flat]
    den = max(d for _, d in ratios)
    nums = np.array([n * (den // d) for n, d in ratios], dtype=object)
    return nums.reshape(arr.shape), den


def _finish(lower, dnorm, dy, dg):
    dy, dg = _exact(dy), _exact(dg)
    if min(dy, dg) < 0:
        raise ValueError("error budgets must be nonnegative")
    return max(Fraction(), (lower - dy * dnorm) / (1 + dg * dnorm))


def certify_tall(g, y, h, shift, *, dy, dg):
    """Evaluate Proposition 2 directly on the n x m matrices in exact dyadic arithmetic (for verification)."""
    g, gd = _dyadic(g)
    y, yd = _dyadic(y)
    h, hd = _dyadic(h)
    nu = _exact(shift)
    if g.shape != y.shape or h.shape != (g.shape[1],) * 2:
        raise ValueError("shape mismatch")
    wd = math.lcm(yd, gd * nu.denominator)
    w = (wd // yd) * y + nu.numerator * (wd // (gd * nu.denominator)) * g
    r = w @ h
    rd = wd * hd
    s = r.T @ r
    d = 2 * gd * rd * r - g @ s
    dd = gd * rd * rd
    f = Fraction(int((y * d).sum()), yd * dd)
    dn = _sqrt_upper(Fraction(int((d * d).sum()), dd * dd))
    return _finish(f, dn, dy, dg)


def _norm(matrix, den):
    return _sqrt_upper(Fraction(int((matrix * matrix).sum()), den * den))


def _trace(matrix, den):
    return Fraction(int(matrix.trace()), den)


def ordinary_dot_bounds(k, j, n):
    """Frobenius error budgets (eps_K, eps_C, eps_J) for binary64 Gram products (Appendix G).

    Valid under round-to-nearest dot products of length n (2n * 2^-53 < 1/2) without
    overflow, underflow, reduced-precision intermediates, or repeated summands.
    """
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool):
        raise TypeError("integer dot-product length required")
    nu2 = Fraction(2 * int(n), 1 << 53)
    if not 0 < nu2 < Fraction(1, 2):
        raise ValueError("dot-product length outside supported binary64 error model")
    gamma = nu2 / (1 - nu2)
    kg = _trace(*_dyadic(k)) / (1 - gamma)
    jy = _trace(*_dyadic(j)) / (1 - gamma)
    if min(kg, jy) < 0:
        raise ValueError("negative Gram trace")
    return gamma * kg, gamma * _sqrt_upper(kg * jy), gamma * jy


def certify_grams(k, c, j, h, shift, *, gram_error, dy, dg, details=None):
    """Enclose Proposition 2 from unsymmetrized m x m Gram matrices via Theorem G.1."""
    ek, ec, ej = map(_exact, gram_error)
    if min(ek, ec, ej) < 0:
        raise ValueError("negative Gram error budget")
    k, kd = _dyadic(k)
    c, cd = _dyadic(c)
    j, jd = _dyadic(j)
    h, hd = _dyadic(h)
    m = len(k)
    if any(a.shape != (m, m) for a in (k, c, j, h)):
        raise ValueError("Gram and witness inverse matrices must have shape (m, m)")

    # Form J_omega = J + omega * (C + C^T) + omega^2 * K over a single common denominator.
    nu = _exact(shift)
    u, v = nu.numerator, nu.denominator
    wd = math.lcm(jd, v * cd, v * v * kd)
    w = (wd // jd) * j + (wd // (v * cd)) * u * (c + c.T) + (wd // (v * v * kd)) * u * u * k
    s = h.T @ w @ h
    sd = hd * hd * wd
    f = 2 * (_trace(j @ h, jd * hd) + nu * _trace(c.T @ h, cd * hd)) - _trace(c @ s, cd * sd)

    hn = _norm(h, hd)
    sn = _norm(s, sd)
    ew = ej + 2 * abs(nu) * ec + nu * nu * ek
    es = ew * hn * hn
    penalty = 2 * (ej + abs(nu) * ec) * hn + ec * (sn + es) + ew * _norm(h @ c @ h.T, hd * cd * hd)
    dn = 2 * _sqrt_upper(_trace(s, sd) + _sqrt_upper(m) * es) + _sqrt_upper(_norm(k, kd) + ek) * (
        sn + es
    )
    if details is not None:
        details.update(f_lower=f - penalty, d_upper=dn)
    return _finish(f - penalty, dn, dy, dg)
