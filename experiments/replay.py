"""Replay Gaussian probes and recompute variance estimates from stored sketches."""

import math

import numpy as np

from xnystrace.estimators import variance_estimates
from . import design


# ---------------------------------------------------------------------------
# Linux glibc / Sun fdlibm normal-tail replay for archived Linux probes.
# Origin of reduced log constants and arithmetic (Python implementation):
# https://codebrowser.dev/glibc/glibc/sysdeps/ieee754/dbl-64/s_log1p.c.html
# Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
# Developed at SunPro, a Sun Microsystems, Inc. business.
# Permission to use, copy, modify, and distribute this software is freely
# granted, provided that this notice is preserved.
# NumPy double normal tail: numpy/random/src/distributions/distributions.c.
# ---------------------------------------------------------------------------
_ZIGGURAT_R = 3.6541528853610087963519472518
_ZIGGURAT_INV_R = 0.27366123732975827203338247596
_LN2_H = 6.93147180369123816490e-01
_LN2_L = 1.90821492927058770002e-10
_FDLIBM_P = (
    6.666666666666735130e-1,
    3.999999999940941908e-1,
    2.857142874366239149e-1,
    2.222219843214978396e-1,
    1.818357216161805012e-1,
    1.531383769920937332e-1,
    1.479819860511658591e-1,
)


def _fdlibm_tail_log1m(u):
    """Evaluate log(1 - u) on the 53-bit uniform grid using the Sun fdlibm log1p grouping."""
    if u < 2.0**-29:
        return -u if u < 2.0**-54 else -u - 0.5 * u * u
    if u < float.fromhex("0x1.2bec4p-2"):
        k, f = 0, -u
    else:
        a, k = math.frexp(1.0 - u)
        if a < float.fromhex("0x1.6a09ep-1"):
            k -= 1
            a *= 2
        f = a - 1.0
    h = f * f * 0.5
    s = f / (2.0 + f)
    z = s * s
    a0, a1, a2, a3, a4, a5, a6 = _FDLIBM_P
    z2 = z * z
    z4 = z2 * z2
    term = math.fma(z, a0, z2 * math.fma(z, a2, a1))
    term = math.fma(z4, math.fma(z, a4, a3), term)
    term = math.fma(z4 * z2, math.fma(z, a6, a5), term)
    return k * _LN2_H - ((h - (s * (h + term) + k * _LN2_L)) - f)


def replay_fdlibm_probe(seed, stream, index, n, m):
    """Regenerate a PCG64DXSM Gaussian sketch matching Linux glibc Ziggurat tail rounding."""
    if not hasattr(math, "fma"):
        raise RuntimeError("fdlibm normal-tail replay requires math.fma (Python 3.13+)")
    key = [seed, stream, int(index)]
    out = np.random.Generator(np.random.PCG64DXSM(key)).standard_normal(n * m)
    bg = np.random.PCG64DXSM(key)
    rng = np.random.Generator(bg)
    start = 0
    for j in np.flatnonzero(np.abs(out) >= _ZIGGURAT_R):
        j = int(j)
        rng.standard_normal(j + 1 - start)
        bg.advance(-2)
        u = float(rng.random(2)[0])
        start = j + 1
        old = float(out[j])
        if abs(old) != _ZIGGURAT_R - _ZIGGURAT_INV_R * math.log1p(-u):
            raise ArithmeticError(f"unexpected normal tail draw at sketch {index}, entry {j}")
        out[j] = math.copysign(_ZIGGURAT_R - _ZIGGURAT_INV_R * _fdlibm_tail_log1m(u), old)
    return out.reshape(n, m)


def check_probe_digest(case, seed, index, expected_digest, mode="native"):
    """Regenerate sketch (seed, stream, index) and compare its SHA-256 against expected_digest."""
    if mode == "native":
        g = design.generate_probes(case, seed, [index])[0]
    elif mode == "fdlibm":
        g = replay_fdlibm_probe(seed, case["stream"], index, case["n"], case["m"])
    else:
        raise ValueError(f"unknown probe replay mode {mode!r}")
    expected_str = expected_digest.decode() if isinstance(expected_digest, bytes) else str(expected_digest)
    if design.array_sha256(g) != expected_str:
        raise ArithmeticError(
            f"{case['name']} sketch {index}: {mode} probe SHA-256 mismatch "
            "(use mode='fdlibm' on Windows to match archived Linux normal-tail rounding)"
        )


def verify_moments(case, block):
    """Check the trace, residual moments and variance estimates against the leave-one-out terms."""
    b = len(block["id"])
    n, m = int(case["n"]), int(case["m"])
    d = n - m + 1
    moment_keys = (
        "z", "q", "delta", "base", "nu", "B2", "M", "k_hat",
        "trace", "native", "marginal", "leading", "rational",
    )
    missing_m = [k for k in moment_keys if k not in block]
    if missing_m:
        raise ValueError(f"{case['name']}: missing moment/variance fields {missing_m}")
    z, q, delta = block["z"], block["q"], block["delta"]
    if z.shape != (b, m) or q.shape != (b, m) or delta.shape != (b, m):
        raise ValueError(f"{case['name']}: unexpected leave-one-out moment array shape")
    if (
        not np.all(np.isfinite(z) & (z > 0))
        or not np.all(np.isfinite(q) & (q > 0))
        or not np.all(np.isfinite(delta) & (delta >= 0))
        or not np.all(np.isfinite(block["B2"]) & (block["B2"] > 0))
        or not np.all(np.isfinite(block["M"]) & (block["M"] > 0))
        or not np.all(np.isfinite(block["native"]) & (block["native"] > 0))
    ):
        raise ArithmeticError(f"{case['name']}: nonpositive or nonfinite paired moments")

    v_re = variance_estimates(z, delta, d)
    ti = d * z - q
    trace_re = block["base"] - n * block["nu"] + ti.mean(axis=-1)
    native_re = ti.var(axis=1, ddof=1) / m
    for field_name, actual, expected in (
        ("trace", block["trace"], trace_re),
        ("native", block["native"], native_re),
        ("B2", block["B2"], v_re.B2),
        ("M", block["M"], v_re.M),
        ("k_hat", block["k_hat"], v_re.k_hat),
        ("marginal", block["marginal"], v_re.marginal),
        ("leading", block["leading"], v_re.leading),
        ("rational", block["rational"], v_re.rational),
    ):
        atol = 0.0 if field_name in ("B2", "M") else 5e-14
        if not np.allclose(actual, expected, rtol=5e-12, atol=atol):
            raise ArithmeticError(
                f"{case['name']}: stored {field_name!r} is inconsistent with stored leave-one-out moments"
            )
