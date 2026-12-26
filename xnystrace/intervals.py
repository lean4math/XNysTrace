"""Score-preserving one-sided interval repair on binary64 endpoints (Algorithm 2, Proposition 3)."""

from dataclasses import dataclass

import numpy as np

from .certificates import witness_bounds


@dataclass(frozen=True)
class Repair:
    trace: float
    bound: float
    flag: bool
    interval: tuple[float, float]


@dataclass(frozen=True)
class CertifiedReport(Repair):
    """Repaired interval report; when certification falls back, certified is False and interval is unchanged."""

    variance: float
    certified: bool


def _check_method(method, alpha):
    if method not in ("cut", "move", "expand") or not 0 < alpha < 1:
        raise ValueError("method must be 'cut', 'move', or 'expand' with 0 < alpha < 1")
    if method == "expand" and alpha > 0.5:
        raise ValueError("expand repair requires alpha <= 0.5")


def certify_and_repair(raw, *, dg, dy, policy="three", method="expand"):
    """Certify a trace lower bound from an Estimate and apply one-sided repair (Algorithm 2).

    Parameters
    ----------
    raw : Estimate
        Output returned by ``estimate(G, Y, alpha=...)``.
    dg, dy : float or Fraction
        Frobenius error budgets satisfying ||G_stored - G||_F <= dg and ||Y_stored - A G||_F <= dy.
    policy : {'single', 'three'}, default 'three'
        Single witness (delta = 0) or maximum over three shifts (delta in {0, 1e-4, 1e-2}).
    method : {'cut', 'move', 'expand'}, default 'expand'
        One-sided repair rule from Section 5.1 (Eq. 5.2).
    """
    _check_method(method, raw.alpha)
    bounds = witness_bounds(raw, dg=dg, dy=dy, policy=policy)
    if not bounds:
        return CertifiedReport(raw.trace, 0.0, False, raw.interval, raw.variance, False)

    result = repair(raw.trace, *raw.interval, max(bounds), method=method, alpha=raw.alpha)
    return CertifiedReport(
        raw.trace, result.bound, result.flag, result.interval, raw.variance, True
    )


def repair(trace, lower, upper, bound, *, method="cut", alpha=0.05):
    """Apply Proposition 3 to scalar binary64 endpoints given a certified lower bound B <= tr(A)."""
    _check_method(method, alpha)
    if any(np.ndim(v) for v in (trace, lower, upper, bound)):
        raise ValueError("expected scalar trace, endpoints, and bound")
    low, high, flag = _repair_arrays(trace, lower, upper, bound, method)
    return Repair(float(trace), float(bound), bool(flag), (float(low), float(high)))


def _down(x):
    return np.maximum(0.0, np.nextafter(x, -np.inf))


def _repair_arrays(trace, lower, upper, bound, method):
    """Vectorized directed-rounding endpoint update implementing Proposition 3."""
    data = tuple(np.asarray(x) for x in (trace, lower, upper, bound))
    if any(x.dtype != np.float64 for x in data):
        raise TypeError("trace, endpoints, and bound must be binary64 (float64)")
    t, lo, hi, B = np.broadcast_arrays(*data)
    if not all(np.isfinite(x).all() for x in data) or np.any(t < lo) or np.any(t > hi):
        raise ValueError("finite inputs satisfying lower <= trace <= upper are required")

    a = np.maximum(lo, np.minimum(t, B))
    v = np.maximum(hi, B)
    if method != "cut":
        # nextafter(+inf, -inf) saturates at the largest finite binary64 value under overflow.
        with np.errstate(under="ignore", over="ignore", invalid="raise"):
            budget = _down(a - lo)
            if method == "move":
                v = hi
            else:
                # Since v = max(hi, B), v already incorporates one copy of Delta = (B - hi)_+.
                budget = _down(budget + _down(3.0 * _down(v - hi)))
            v = np.maximum(v, np.nextafter(v + budget, -np.inf))
    return a, v, hi < B


def repair_batch(trace, lower, upper, bound, *, method="cut", alpha=0.05):
    """Apply Proposition 3 across broadcastable arrays of intervals and lower bounds."""
    _check_method(method, alpha)
    lo, hi, flag = _repair_arrays(trace, lower, upper, bound, method)
    shape = np.shape(lo)
    return dict(
        trace=np.broadcast_to(trace, shape),
        bound=np.broadcast_to(bound, shape),
        flag=flag,
        lower=lo,
        upper=hi,
    )
