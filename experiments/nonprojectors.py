"""Two-stream zero-shift variance risk on non-projector matrices (Table 2, Section 6.1)."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from statistics import NormalDist

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")

import numpy as np

from .operators import digits, wine
from .operators.common import CONFIG_DIR, DATA_DIR
from .sampling import save_rows

CONFIG = CONFIG_DIR / "nonprojector_risk.json"
COMP_NAMES = ("T", "native", "marginal", "leading", "rational")


def _wine_data(n, bits):
    with np.load(DATA_DIR / "uci_wine_white.npz", allow_pickle=False) as data:
        return wine.wine_factors(n, data["features"], bits)


def eval_compressed_tall(g_tall, lam_tall, n_ambient):
    """Evaluate zero-shift leave-one-out estimators via thin QR of G and A^{1/2} G."""
    m = g_tall.shape[-1]
    d = n_ambient - m + 1
    D = d + 1
    sq_lam = np.sqrt(lam_tall)
    f_tall = g_tall * sq_lam[None, :, None]

    QG, RG = np.linalg.qr(g_tall, mode="reduced")
    QB, RB = np.linalg.qr(f_tall, mode="reduced")
    WG = np.linalg.inv(RG)
    WB = np.linalg.inv(RB)

    b_diag = np.sum(WG * WG, axis=2)
    a_diag = np.sum(WB * WB, axis=2)
    z = b_diag / a_diag

    AQB = QB * sq_lam[None, :, None]
    base = np.sum(AQB * AQB, axis=(1, 2))

    YH = np.einsum("bqi,bji->bqj", AQB, WB)
    GRK = np.einsum("bqi,bji->bqj", QG, WG)
    q = np.sum(YH * YH, axis=1) / a_diag
    diff_vec = YH - GRK
    dif = np.sum(diff_vec * diff_vec, axis=1) / a_diag

    ti = d * z - q
    T = base + ti.mean(axis=1)
    native = ti.var(axis=1, ddof=1) / m
    B2 = (z * z).mean(axis=1)
    M = (z * dif).mean(axis=1)
    marginal = (2.0 * d / m) * M
    s = 1.0 + M / B2
    p_lead = (1.0 + np.minimum(D, s)) / D
    leading = marginal * (1.0 + (m - 1.0) * p_lead)
    k_hat = np.clip((D * B2 - M) / (B2 + M), 2.0, D)
    p_rat = (D + k_hat + 1.0) / (D * (k_hat + 2.0))
    rational = marginal * (1.0 + (m - 1.0) * p_rat)
    return T, native, marginal, leading, rational


def refit_full_columnwise(G_full, F_factor, nugget):
    """Direct column-by-column leave-one-out QR refit in R^n for cross-checking."""
    n, m = G_full.shape
    d, D = n - m + 1, n - m + 2
    sq_nug = math.sqrt(nugget)
    T_i = np.empty(m)
    z_i = np.empty(m)
    dif_i = np.empty(m)
    for i in range(m):
        idx = [j for j in range(m) if j != i]
        Gm = G_full[:, idx]
        gi = G_full[:, i]
        Qm, _ = np.linalg.qr(Gm, mode="reduced")
        pg = gi - Qm @ (Qm.T @ gi)
        xi = pg / np.linalg.norm(pg)
        Bm_half = np.vstack([F_factor.T @ Gm, sq_nug * Gm])
        QBm, _ = np.linalg.qr(Bm_half, mode="reduced")
        p_dim = F_factor.shape[1]
        AQBm = F_factor @ QBm[:p_dim, :] + sq_nug * QBm[p_dim:, :]
        tr_Nm = float(np.sum(AQBm * AQBm))
        b_xi = np.concatenate([F_factor.T @ xi, sq_nug * xi])
        proj_coeff = QBm.T @ b_xi
        Sxi = (F_factor @ (F_factor.T @ xi) + nugget * xi) - AQBm @ proj_coeff
        zi = float(xi @ Sxi)
        Sxi_perp = Sxi - zi * xi
        difi = float(Sxi_perp @ Sxi_perp) / zi
        z_i[i] = zi
        dif_i[i] = difi
        T_i[i] = tr_Nm + d * zi
    T = float(T_i.mean())
    native = float(T_i.var(ddof=1) / m)
    B2 = float(np.mean(z_i * z_i))
    M = float(np.mean(z_i * dif_i))
    marginal = (2.0 * d / m) * M
    leading = marginal * (1.0 + (m - 1.0) * (1.0 + min(D, 1.0 + M / B2)) / D)
    kh = min(D, max(2.0, (D * B2 - M) / (B2 + M)))
    rational = marginal * (1.0 + (m - 1.0) * (D + kh + 1.0) / (D * (kh + 2.0)))
    return np.array([T, native, marginal, leading, rational])


def sample_bartlett_tall(rng, b, p_head, d_null, m):
    """Sample compressed active modes plus a Bartlett null-space block for Wine."""
    G_head = rng.standard_normal((b, p_head, m))
    B_null = np.zeros((b, m, m), dtype=np.float64)
    iu = np.triu_indices(m, k=1)
    B_null[:, iu[0], iu[1]] = rng.standard_normal((b, len(iu[0])))
    for j in range(m):
        B_null[:, j, j] = np.sqrt(rng.chisquare(d_null - j, size=b))
    return np.concatenate([G_head, B_null], axis=1)


def verify_compression_accuracy(seed_verify, draws=44):
    """Compare eigenbasis-compressed Wine evaluation against full n-dimensional leave-one-out QR refits."""
    F, _ = _wine_data(4898, 30)
    nugget = 2.0**-30
    eig_vals, eig_vecs = np.linalg.eigh(F.T @ F)
    pos = eig_vals > 0
    lam_head = eig_vals[pos]
    U_head = (F @ eig_vecs[:, pos]) / np.sqrt(lam_head)[None, :]
    rng = np.random.Generator(np.random.PCG64DXSM(seed_verify))
    atol, rtol = 1e-11, 1e-10

    worst_abs = 0.0
    for m in (10, 11, 12):
        lam_tall = np.concatenate([lam_head + nugget, np.full(m, nugget)])
        for draw_idx in range(draws):
            G_full = rng.standard_normal((4898, m))
            ref = refit_full_columnwise(G_full, F, nugget)
            G1 = U_head.T @ G_full
            G_perp = G_full - U_head @ G1
            _, R_null = np.linalg.qr(G_perp, mode="reduced")
            g_tall = np.concatenate([G1, R_null], axis=0)[None, :, :]
            comp = np.array([x[0] for x in eval_compressed_tall(g_tall, lam_tall, 4898)])
            diffs = np.abs(ref - comp)
            budgets = atol + rtol * np.maximum(np.abs(ref), np.abs(comp))
            worst_abs = max(worst_abs, float(diffs.max()))
            if not np.all(diffs <= budgets):
                j = int(np.argmax(diffs / budgets))
                raise ArithmeticError(
                    f"Wine m={m}, draw={draw_idx}: {COMP_NAMES[j]} differs by {diffs[j]:.3e}"
                )
    return worst_abs


def prepare_operator(case):
    kind = case["kind"]
    n = int(case["n"])
    m = int(case["m"])
    if kind == "wine":
        bits = int(case["bits"])
        nugget = 2.0 ** (-bits)
        F, f2 = _wine_data(n, bits)
        tau = f2 + n * nugget
        eigs = np.linalg.eigvalsh(F.T @ F)
        lam_tall = np.concatenate([eigs + nugget, np.full(m, nugget)])
        d_null = n - len(eigs)

        def draw_fn(rng, b):
            return sample_bartlett_tall(rng, b, len(eigs), d_null, m), lam_tall

        return tau, draw_fn
    if kind == "digits":
        bits = int(case["bits"])
        nugget = 2.0 ** (-bits)
        sigma = float(case["sigma"])
        B_mat, norm2 = digits._build(n, sigma)
        tau = float(norm2) + n * nugget
        eigs = np.maximum(0.0, np.linalg.eigvalsh(B_mat @ B_mat.T)) + nugget

        def draw_fn(rng, b):
            return rng.standard_normal((b, n, m)), eigs

        return tau, draw_fn
    if kind == "pde_exact":
        s = int(case["side"])
        idx = np.arange(1, s + 1, dtype=np.float64)
        a = 4.0 * np.sin(np.pi * idx / (2.0 * s + 2.0)) ** 2
        eigs = (1.0 / (0.0625 + a[:, None] + a[None, :])).ravel()
        tau = float(np.sum(eigs))

        def draw_fn(rng, b):
            return rng.standard_normal((b, n, m)), eigs

        return tau, draw_fn
    raise ValueError(f"unknown operator kind: {kind!r}")


def eval_well_conditioned_grams(g_tall, lam_tall, n_ambient):
    """Direct three-Gram zero-shift evaluation (Eq. 2.8) for well-conditioned operators (P_256)."""
    m = g_tall.shape[-1]
    d = n_ambient - m + 1
    D = d + 1
    y_tall = g_tall * lam_tall[None, :, None]
    gt = g_tall.swapaxes(1, 2)
    yt = y_tall.swapaxes(1, 2)
    K = gt @ g_tall
    C = 0.5 * ((gt @ y_tall) + (gt @ y_tall).swapaxes(1, 2))
    J = yt @ y_tall
    RK = np.linalg.inv(K)
    H = np.linalg.inv(C)
    b_diag = np.diagonal(RK, axis1=1, axis2=2)
    a_diag = np.diagonal(H, axis1=1, axis2=2)
    z = b_diag / a_diag
    HJ = H @ J
    base = np.diagonal(HJ, axis1=1, axis2=2).sum(axis=1)
    q = np.sum(HJ * H, axis=2) / a_diag
    dif = np.maximum(0.0, q - z)
    ti = d * z - q
    T = base + ti.mean(axis=1)
    native = ti.var(axis=1, ddof=1) / m
    B2 = (z * z).mean(axis=1)
    M = (z * dif).mean(axis=1)
    marginal = (2.0 * d / m) * M
    s = 1.0 + M / B2
    leading = marginal * (1.0 + (m - 1.0) * (1.0 + np.minimum(D, s)) / D)
    k_hat = np.clip((D * B2 - M) / (B2 + M), 2.0, D)
    rational = marginal * (1.0 + (m - 1.0) * (D + k_hat + 1.0) / (D * (k_hat + 2.0)))
    return T, native, marginal, leading, rational


def run_stream(seed, case_index, paths, batch, n, draw, evaluate, workers):
    """Evaluate one independent N-sketch stream with chunk-deterministic PCG64DXSM seeds."""

    def worker(chunk):
        start = chunk * batch
        size = min(batch, paths - start)
        rng = np.random.Generator(np.random.PCG64DXSM([seed, case_index, chunk]))
        g, spectrum = draw(rng, size)
        return evaluate(g, spectrum, n)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(worker, range(math.ceil(paths / batch))))
    return np.concatenate(parts, axis=1)


def _ratio_and_se(numerator, denominator):
    n_obs = len(numerator)
    x_bar = float(np.mean(numerator))
    y_bar = float(np.mean(denominator))
    ratio = x_bar / y_bar
    resid = numerator - ratio * denominator
    se = float(np.std(resid, ddof=1) / (math.sqrt(n_obs) * y_bar))
    return ratio, se


def summarize(case, tau, T_ref, test, level=0.95):
    """Summarize test-stream risks and raw coverage against the independent reference variance V_ref."""
    n, m, N = case["n"], case["m"], len(T_ref)
    trace, native, marginal, leading, rational = test
    V_ref = float(T_ref.var(ddof=1))
    sq_dev_ref = (T_ref - T_ref.mean()) ** 2
    delta_se = float(np.std(sq_dev_ref, ddof=1) / math.sqrt(N))
    mu4 = float(np.mean((T_ref - T_ref.mean()) ** 4))
    V_se = math.sqrt(max(0.0, (mu4 - ((N - 3.0) / (N - 1.0)) * (V_ref**2)) / N))

    native_risk = float(np.mean((native / V_ref - 1.0) ** 2))
    marginal_risk = float(np.mean((marginal / V_ref - 1.0) ** 2))
    leading_risk = float(np.mean((leading / V_ref - 1.0) ** 2))
    rational_risk = float(np.mean((rational / V_ref - 1.0) ** 2))
    mean_ratio = float(rational.mean() / V_ref)
    med_ratio = float(np.median(rational) / V_ref)

    z = NormalDist().inv_cdf((1 + level) / 2)

    def count_hits(report):
        half_width = z * np.sqrt(report)
        return int(np.sum((trace - half_width <= tau) & (tau <= trace + half_width)))

    rational_hits = count_hits(rational)
    marginal_hits = count_hits(marginal)
    leading_hits = count_hits(leading)
    cov_raw = rational_hits / N

    u_mean = float(np.mean(marginal))
    l_mean = float(np.mean(rational))
    lu_ratio, lu_se = _ratio_and_se(rational, marginal)
    l2u2_ratio, l2u2_se = _ratio_and_se(rational**2, marginal**2)
    u_over_v = u_mean / V_ref
    cov_diag_arr = ((m - 1.0) / m) * ((trace - tau) ** 2 - native)
    cov_diag_mean = float(np.mean(cov_diag_arr))
    cov_diag_se = float(np.std(cov_diag_arr, ddof=1) / math.sqrt(N))

    loss_difference = (rational / V_ref - 1.0) ** 2 - (marginal / V_ref - 1.0) ** 2
    risk_diff = float(np.mean(loss_difference))
    deriv_v = (-2.0 / (V_ref**2)) * float(
        np.mean(rational * (rational / V_ref - 1.0) - marginal * (marginal / V_ref - 1.0))
    )
    risk_diff_se = math.sqrt(float(np.var(loss_difference, ddof=1)) / N + (deriv_v * delta_se) ** 2)

    splits = min(32, N // 2)
    L_gt_U = 0
    for indices in np.array_split(np.arange(N), splits):
        v = float(T_ref[indices].var(ddof=1))
        if v > 0:
            L_gt_U += int(
                np.mean((rational[indices] / v - 1) ** 2) > np.mean((marginal[indices] / v - 1) ** 2)
            )

    top1_share = float(np.sum(np.sort(rational**2)[-max(1, N // 100) :]) / np.sum(rational**2))
    return {
        "case": case["id"],
        "label": case["label"],
        "n": n,
        "m": m,
        "paths_per_stream": N,
        "tau": f"{tau:.10f}",
        "V_ref": f"{V_ref:.10e}",
        "V_ref_se": f"{V_se:.10e}",
        "L_mean_over_V": f"{mean_ratio:.6f}",
        "L_median_over_V": f"{med_ratio:.6e}",
        "native_risk": f"{native_risk:.6e}",
        "marginal_risk": f"{marginal_risk:.6e}",
        "leading_risk": f"{leading_risk:.6e}",
        "rational_risk": f"{rational_risk:.6e}",
        "raw_rational_cov_pct": f"{100.0 * cov_raw:.3f}",
        "splits_rational_gt_marginal": L_gt_U,
        "top1pct_L2_share": f"{top1_share:.6f}",
        "U_mean": f"{u_mean:.10e}",
        "L_mean": f"{l_mean:.10e}",
        "L_over_U_mean": f"{lu_ratio:.6f}",
        "L_over_U_se": f"{lu_se:.6f}",
        "L2_over_U2_mean": f"{l2u2_ratio:.6f}",
        "L2_over_U2_se": f"{l2u2_se:.6f}",
        "U_mean_over_V": f"{u_over_v:.6f}",
        "cov_diag_mean": f"{cov_diag_mean:.10e}",
        "cov_diag_se": f"{cov_diag_se:.10e}",
        "risk_diff_L_minus_U": f"{risk_diff:.6e}",
        "risk_diff_L_minus_U_se": f"{risk_diff_se:.6e}",
        "raw_rational_hits": rational_hits,
        "raw_marginal_hits": marginal_hits,
        "raw_leading_hits": leading_hits,
    }


_LEGACY_COLS = {
    "native_risk": "V0_risk",
    "marginal_risk": "U_risk",
    "leading_risk": "L_lead_risk",
    "rational_risk": "Lite_risk",
    "raw_rational_cov_pct": "raw_Lite_cov_pct",
    "splits_rational_gt_marginal": "splits_Lite_gt_U",
    "raw_rational_hits": "raw_Lite_hits",
    "raw_marginal_hits": "raw_U_hits",
    "raw_leading_hits": "raw_L_lead_hits",
}


def run(check=False, *, paths=None, workers=2, verify_qr=False):
    if paths is not None and (paths < 2 or check):
        raise ValueError("use --paths N (N >= 2) for a short run without --check")
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    if verify_qr:
        err = verify_compression_accuracy(cfg["seed_verify"], draws=44 if paths is None else 2)
        print(f"Verified compressed Wine QR equivalence (max discrepancy {err:.3e}).", flush=True)

    rows = []
    for idx, case in enumerate(cfg["cases"]):
        n = case["n"]
        N = paths or case["paths"]
        tau, draw = prepare_operator(case)
        evaluate = eval_well_conditioned_grams if case["kind"] == "pde_exact" else eval_compressed_tall
        args = (idx, N, case["batch"], n, draw, evaluate, workers)
        ref = run_stream(cfg["seed_ref"], *args)[0]
        test = run_stream(cfg["seed_eval"], *args)
        row = summarize(case, tau, ref, test, cfg["normal_quantile_level"])
        rows.append(row)
        print(
            f"{row['case']}: N={N} per stream, V_ref={row['V_ref']}, "
            f"raw coverage {row['raw_rational_cov_pct']}%",
            flush=True,
        )

    filename = "nonprojector_risk.csv" if paths is None else f"nonprojector_risk_n{paths}.csv"
    save_rows(rows, filename, check, rtol=5e-6, atol=1e-10, legacy_aliases=_LEGACY_COLS)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Compare against archived CSV results.")
    mode.add_argument("--paths", type=int, help="Run N sketches per stream to a separate CSV.")
    parser.add_argument("--workers", type=int, default=2, help="Number of worker threads.")
    parser.add_argument("--verify-qr", action="store_true", help="Cross-check QR compression.")
    args = parser.parse_args()
    run(args.check, paths=args.paths, workers=args.workers, verify_qr=args.verify_qr)
