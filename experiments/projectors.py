"""Variance risk experiments on rank-R orthogonal projectors (Table 1) and fixed-m spectra (Section 2.4)."""

import argparse
from fractions import Fraction as Q
import json
from math import comb, isqrt
import os
from statistics import NormalDist

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")

import numpy as np

from .operators.common import CONFIG_DIR
from .sampling import diag, projector_batches, save_rows, spectral_batch, tr


def exact_variance(n, m, R, terms):
    """Exact rational partial sum of the Beta-mixture series in Lemma 1 (Eq. 3.2)."""
    d = n - m + 1
    D = d + 1
    k = R - m + 2
    v = Q(2 * (k - 1) * (D - k), D + 1)
    ell = Q(D + k + 1, D * (k + 2))
    w = Q(D * D - 1, D * (D + 2))
    p = q = Q()

    def rising_table(a):
        z = [Q(1)]
        for j in range(terms):
            z.append(z[-1] * (a + j))
        return z

    a, b, c = rising_table(Q(k, 2)), rising_table(Q(D - k + 2, 2)), rising_table(Q(D + 2, 2))
    for t in range(terms):
        p += w
        for j in range(t + 1):
            q += w * comb(t, j) * a[j] * b[t - j] / c[t] * Q(2 * j, k + 2 + 2 * j)
        w *= Q(t + 2, t + 1) * Q(2 * t + 1, D + 4 + 2 * t)
    if not (0 <= 1 - p < Q(1, 10**20)):
        raise ArithmeticError("insufficient series terms for 10^-20 tail bound")
    rho = ell + (1 - ell) * q
    return float(v * (1 + (m - 1) * rho) / m), float(1 - p)


def variance(n, m, rank):
    """Evaluate Var_G(T) via Lemma 1 until remaining series weight falls below 10^-15."""
    d = n - m + 1
    D = d + 1
    k = rank - m + 2
    h = D - k
    w = Q(D * D - 1, D * (D + 2))
    remain = Q(1)
    z = 0.0
    for t in range(4096):
        weight = total = 1.0
        expect = 0.0
        for j in range(1, t + 1):
            weight *= (t + 1 - j) * (k + 2 * j - 2) / (j * (h + 2 + 2 * (t - j)))
            total += weight
            expect += weight * (2 * j) / (k + 2 + 2 * j)
        z += float(w) * expect / total
        remain -= w
        if remain < Q(1, 10**15):
            break
        w *= Q((t + 2) * (2 * t + 1), (t + 1) * (D + 4 + 2 * t))
    if not (0 <= remain < Q(1, 10**15)):
        raise ArithmeticError("series tail did not fall below 10^-15 within 4096 terms")
    ell = (D + k + 1) / (D * (k + 2))
    V = 2 * (k - 1) * h / (D + 1) * (1 + (m - 1) * (ell + (1 - ell) * z)) / m
    return V, float(remain)


def growth_reports(n, m, g, Y):
    """Projector variance estimates using q_i = 1 along the growing-rank regime (Section 3.2)."""
    d = n - m + 1
    D = d + 1
    z = diag(np.linalg.inv(tr(g) @ g)) / diag(np.linalg.inv(tr(Y) @ Y))
    xbar = d * z.mean(-1)
    m2 = ((d * z) ** 2).mean(-1)
    s = d * xbar / m2
    raw_k = (D + 1) / s - 1
    k_hat = np.clip(raw_k, 2, D)
    b = 1 / m + (1 - 1 / m) / D
    c = (1 - 1 / m) * (1 - 1 / D)
    M_half = xbar - m2 / d
    rational = 2 * M_half * (b + c / (k_hat + 2))
    leading = 2 * M_half * (b + (1 - 1 / m) * np.minimum(s, D) / D)
    clipped = raw_k < 2
    return np.column_stack([rational, leading, xbar, m2, clipped])


def proportional_reports(n, g, y):
    """Evaluate point and variance estimators from compressed projector Gram blocks."""
    m = g.shape[-1]
    d = n - m + 1
    D = d + 1
    K, C, J = tr(g) @ g, tr(g) @ y, tr(y) @ y
    H = np.linalg.inv(C)
    z = diag(np.linalg.inv(K)) / diag(H)
    q = diag(tr(H) @ J @ H) / diag(H)
    B2 = (z * z).mean(axis=1)
    M = (z * (q - z)).mean(axis=1)
    k_hat = np.clip((D * B2 - M) / (B2 + M), 2, D)
    marginal = 2 * d * M / m
    p_rat = (D + k_hat + 1) / (D * (k_hat + 2))
    rational = marginal * (1 + (m - 1) * p_rat)
    s = 1 + M / B2
    leading = marginal * (1 + (m - 1) * (1 + np.minimum(D, s)) / D)
    clipped = s > (D + 1) / 3
    raw = diag(J) / diag(K) - (diag(C) / diag(K)) ** 2
    sphere_proxy = 2 * D * (n + 2) * raw.mean(axis=1) / (m * n)
    t_i = d * z - q
    trace = diag(H @ J).sum(axis=1) + t_i.mean(axis=1)
    native = t_i.var(axis=1, ddof=1) / m
    return np.column_stack((trace, rational, leading, marginal, sphere_proxy, clipped, native))


def fixed_reports(n, m, probes):
    """Projector variance estimates using row norms of the inverse range factor."""
    d = n - m + 1
    D = d + 1
    inv_range = np.linalg.inv(probes[:, :m, :])
    inv_full = diag(np.linalg.inv(tr(probes) @ probes))
    x = d * inv_full / (inv_range * inv_range).sum(axis=-1)
    xbar = x.mean(-1)
    m2 = (x * x).mean(-1)
    s = d * xbar / m2
    k_hat = np.clip((D + 1) / s - 1, 2, D)
    marginal = 2 * (xbar - m2 / d) / m
    rational = marginal * (1 + (m - 1) * (D + k_hat + 1) / (D * (k_hat + 2)))
    leading = marginal * (1 + (m - 1) * (1 + np.minimum(D, s)) / D)
    native = x.var(-1, ddof=1) / m
    return np.column_stack([native, marginal, leading, rational, xbar])


def _paired_risk_row(design_tag, n, m, R, V, vals):
    N = len(vals)
    risks = (vals / V - 1) ** 2
    mean = risks.mean(0)
    result = {"design": design_tag, "n": n, "m": m, "rank": R, "r": R - m + 1, "paths": N, "V": V}
    for j, method in enumerate(("native", "marginal", "leading", "rational")):
        result[method + "_risk"] = mean[j]
        result[method + "_risk_se"] = risks[:, j].std(ddof=1) / np.sqrt(N)
        result[method + "_mean_over_V"] = vals[:, j].mean() / V
        if j < 3:
            diff = risks[:, j] - risks[:, 3]
            result[method + "_minus_rational"] = diff.mean()
            result[method + "_minus_rational_se"] = diff.std(ddof=1) / np.sqrt(N)
    return result


def _run_proportional(cfg, baselines):
    rows = []
    z = NormalDist().inv_cdf(0.975)
    for n, m, R in cfg["cells"]:
        paths = cfg["paths"]
        batches = projector_batches(n, m, R, paths, cfg["batch"], [cfg["seed"], n, m, R])
        x = np.vstack([proportional_reports(n, G, Y) for G, Y in batches])
        trace, rational, leading, marginal, proxy, clipped, native = x.T
        V, rem = exact_variance(n, m, R, cfg["terms"])
        if (n, m) == (4096, 16):
            reports = np.column_stack([native, marginal, leading, rational])
            baselines.append(_paired_risk_row("priority", n, m, R, V, reports))
        target = 2 * (1 / (R / n * (1 - R / n)) - 4)
        loss0 = (rational / V - 1) ** 2
        for key, v in [
            ("rational", rational),
            ("leading", leading),
            ("marginal", marginal),
            ("sphere_proxy", proxy),
        ]:
            half = z * np.sqrt(v)
            score = 2 * half + 40 * np.maximum(abs(trace - R) - half, 0)
            loss = (v / V - 1) ** 2
            dlt = m * n * (loss - loss0)
            rows.append(
                {
                    "n": n,
                    "m": m,
                    "rank": R,
                    "paths": paths,
                    "method": key,
                    "variance": V,
                    "tail_mass_bound": rem,
                    "leading_B": target,
                    "scaled_risk": n * m * loss.mean(),
                    "risk_se": n * m * loss.std(ddof=1) / np.sqrt(paths),
                    "diff_scaled": dlt.mean(),
                    "diff_se": dlt.std(ddof=1) / np.sqrt(paths),
                    "mean_ratio": v.mean() / V,
                    "relative_score": score.mean() / R,
                    "clipped": int(clipped.sum()),
                }
            )
    return rows


def _run_fixed(cfg, baselines):
    rows = []
    for m, r, d, paths in cfg["cells"]:
        n = m + d - 1
        rank = m + r - 1
        V, tail = variance(n, m, rank)
        batches = projector_batches(n, m, rank, paths, cfg["batch"], [cfg["seed"], m, r, d])
        vals = np.vstack([fixed_reports(n, m, G) for G, _ in batches])
        if n == 2 * m:
            baselines.append(_paired_risk_row("fixed", n, m, rank, V, vals[:, :4]))
        leading, rational, y = vals[:, 2:].T
        le = (rational / V - 1) ** 2
        we = (leading / V - 1) ** 2
        delta = r * r * (we - le)
        rows.append(
            {
                "seed": cfg["seed"],
                "n": n,
                "m": m,
                "rank": rank,
                "r": r,
                "d": d,
                "paths": paths,
                "V": V,
                "tail_bound": tail,
                "y_bias": (y - r).mean(),
                "y_mse": ((y - r) ** 2).mean(),
                "risk_L": le.mean(),
                "risk_W": we.mean(),
                "se_L": le.std(ddof=1) / np.sqrt(paths),
                "se_W": we.std(ddof=1) / np.sqrt(paths),
                "r2_W_minus_L": delta.mean(),
                "paired_se": delta.std(ddof=1) / np.sqrt(paths),
            }
        )
    return rows


def _run_growth(cfg, baselines):
    rows = []
    for r, paths in cfg["cells"]:
        m, n = r * r, 4 * r * r
        R = m + r - 1
        d = n - m + 1
        V, rem = exact_variance(n, m, R, cfg["terms"])
        batch = max(1, min(128, 1200000 // (m * m)))
        batches = projector_batches(n, m, R, paths, batch, [cfg["seed"], r])
        L, W, y, w, clip = np.vstack([growth_reports(n, m, G, Y) for G, Y in batches]).T
        marginal = 2 * (y - w / d) / m
        native = (w - y * y) / (m - 1)
        baselines.append(_paired_risk_row("growth", n, m, R, V, np.column_stack([native, marginal, W, L])))
        le = (L / V - 1) ** 2
        we = (W / V - 1) ** 2
        rows.append(
            {
                "r": r,
                "m": m,
                "n": n,
                "R": R,
                "paths": paths,
                "V": V,
                "tail_bound": rem,
                "clipped": int(clip.sum()),
                "Lrisk": le.mean(),
                "Wrisk": we.mean(),
                "relative_ratio": le.mean() / we.mean(),
                "Lr4": r**4 * le.mean(),
                "Lr4_se": r**4 * le.std(ddof=1) / np.sqrt(paths),
                "Lr3": r**3 * le.mean(),
                "Wr2": r * r * we.mean(),
                "r2bias": r * r * (L.mean() / V - 1),
                "r2bias_se": r * r * L.std(ddof=1) / V / np.sqrt(paths),
                "empirical_V": y.var(ddof=1),
            }
        )
    return rows


def spectral_reports(g, y, n):
    """Zero-shift variance estimators on compressed two-level spectra (Section 2.4)."""
    m = g.shape[-1]
    d = n - m + 1
    D = d + 1
    R = np.linalg.inv(tr(g) @ g)
    H = np.linalg.inv(tr(g) @ y)
    w = y @ H
    den = diag(H)
    z = diag(R) / den
    q = (w * w).sum(1) / den
    # Cancellation-safe Euclidean difference from Section 2.3.
    dif = ((w - g @ R) ** 2).sum(1) / den
    base = (w * y).sum((1, 2))
    T = base + (d * z - q).mean(-1)
    V0 = (d * z - q).var(axis=1, ddof=1) / m
    M = (z * dif).mean(-1)
    B2 = (z * z).mean(-1)
    U = 2 * d * M / m
    k_hat = np.clip((D * B2 - M) / (B2 + M), 2, D)
    L = U * (1 + (m - 1) * (D + 1 + k_hat) / (D * (k_hat + 2)))
    lead = U * (1 + (m - 1) * (1 + np.minimum(D, 1 + M / B2)) / D)
    return T, V0, U, lead, L


def _two_level_spectrum(family, n, m):
    if family == "thin_projector":
        return isqrt(n), 1.0, 0.0
    if family == "near_scalar":
        return n // 2, 1.0 + 1 / np.sqrt(n), 1.0 - 1 / np.sqrt(n)
    if family == "single_spike":
        return 1, 2.0, 1.0
    if family == "critical_projector":
        return m, 1.0, 0.0
    raise ValueError(f"unknown spectral family {family!r}")


def run_spectra(check=False):
    """Run the fixed-m dispersed vs spiked spectral calibration checks (Section 2.4)."""
    plan = json.loads((CONFIG_DIR / "section2_checks.json").read_text(encoding="utf-8"))
    m, N = plan["m"], plan["paths"]
    rows = []
    for j, family in enumerate(plan["streams"]):
        for n in plan["n"]:
            r, a, c = _two_level_spectrum(family, n, m)
            tau = r * a + (n - r) * c
            eig = np.array([a - c, c - a]) * np.array([n - r, r]) / n
            counts = np.array([r, n - r])
            F2 = counts @ (eig**2)
            b2 = 2 * F2 / m
            rng = np.random.Generator(np.random.PCG64DXSM([plan["seed"], j, n]))
            vals = []
            for k in range(0, N, plan["batch"]):
                size = min(N - k, plan["batch"])
                g, y = spectral_batch([(r, a), (n - r, c)], m, size, rng)
                T, V0, U, lead, L = spectral_reports(g, y, n)
                vals.append(np.stack([(T - tau) / np.sqrt(b2), V0 / b2, U / b2, lead / b2, L / b2]))
            X, V0, U, lead, L = np.concatenate(vals, axis=1)
            row = {
                "family": family,
                "n": n,
                "m": m,
                "r": int(r),
                "paths": N,
                "eta": max(abs(eig)) / np.sqrt(F2),
                "trace_over_F": tau / np.sqrt(F2),
                "fourth_proxy": 2 * (counts @ (eig**4)) / (m * F2**2),
                "center_mean": X.mean(),
                "var_over_b2": X.var(ddof=1),
                "center_skew": ((X - X.mean()) ** 3).mean() / X.std() ** 3,
            }
            for key, scaled in [("native", V0), ("marginal", U), ("leading", lead), ("rational", L)]:
                data = (scaled - 1) ** 2
                row[key + "_loss_b2"] = data.mean()
                row[key + "_mcse"] = data.std(ddof=1) / np.sqrt(N)
            rows.append(row)

    legacy_cols = {
        "native_loss_b2": "V0_loss_b2",
        "native_mcse": "V0_mcse",
        "marginal_loss_b2": "U_loss_b2",
        "marginal_mcse": "U_mcse",
        "leading_loss_b2": "lead_loss_b2",
        "leading_mcse": "lead_mcse",
        "rational_loss_b2": "Lite_loss_b2",
        "rational_mcse": "Lite_mcse",
    }
    save_rows(rows, "section2_checks.csv", check, atol=2e-8, rtol=2e-7, legacy_aliases=legacy_cols)
    return rows


_BASELINE_LEGACY_COLS = {
    "native_risk": "V0_risk",
    "native_risk_se": "V0_risk_se",
    "native_mean_over_V": "V0_mean_over_V",
    "native_minus_rational": "V0_minus_Lite",
    "native_minus_rational_se": "V0_minus_Lite_se",
    "marginal_risk": "U_risk",
    "marginal_risk_se": "U_risk_se",
    "marginal_mean_over_V": "U_mean_over_V",
    "marginal_minus_rational": "U_minus_Lite",
    "marginal_minus_rational_se": "U_minus_Lite_se",
    "leading_risk": "L_plugin_risk",
    "leading_risk_se": "L_plugin_risk_se",
    "leading_mean_over_V": "L_plugin_mean_over_V",
    "leading_minus_rational": "L_plugin_minus_Lite",
    "leading_minus_rational_se": "L_plugin_minus_Lite_se",
    "rational_risk": "Lite_risk",
    "rational_risk_se": "Lite_risk_se",
    "rational_mean_over_V": "Lite_mean_over_V",
}

_PROP_VALUE_ALIASES = {
    ("method", "rational"): "Lite",
    ("method", "leading"): "same_directions_W3",
    ("method", "marginal"): "marginal_U",
}


def run(check=False):
    """Run all three projector variance-risk designs (Table 1 and auxiliary grids)."""
    cfg = json.loads((CONFIG_DIR / "projectors.json").read_text(encoding="utf-8"))
    baselines = []
    prop_rows = _run_proportional(cfg["proportional"], baselines)
    save_rows(prop_rows, "priority_probe.csv", check, value_aliases=_PROP_VALUE_ALIASES)
    fixed_rows = _run_fixed(cfg["fixed"], baselines)
    save_rows(fixed_rows, "ra_probe.csv", check)
    growth_rows = _run_growth(cfg["growth"], baselines)
    save_rows(growth_rows, "excess_rank_check.csv", check)
    save_rows(
        baselines,
        "projector_baselines.csv",
        check,
        rtol=1e-9,
        legacy_aliases=_BASELINE_LEGACY_COLS,
    )
    return baselines


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare against archived CSV tables.")
    parser.add_argument(
        "--spectra",
        action="store_true",
        help="Run the Section 2.4 fixed-m two-level spectral experiments.",
    )
    args = parser.parse_args()
    if args.spectra:
        run_spectra(args.check)
    else:
        run(args.check)
