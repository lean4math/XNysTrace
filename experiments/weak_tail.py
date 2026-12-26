"""Simulated rank-16 projector misses and archived weak-tail counts (Section 4.3)."""

import argparse
import json
from math import gamma, sqrt
import os

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "1")

import numpy as np

from .operators.common import CONFIG_DIR, results_dir
from .sampling import save_rows


def simulate(cfg):
    """Simulate 32,768 zero-shift draws on the (n, m) = (4096, 16) rank-16 projector."""
    m, n, q = cfg["m"], cfg["n"], cfg["normal_quantile"]
    d, D = n - m + 1, n - m + 2
    cm = 2 / m * (1 + (m - 1) * (D + 3) / (4 * D))
    tm = 2 / (2 + q * q * cm + np.sqrt((2 + q * q * cm) ** 2 - 4))
    rng = np.random.default_rng(cfg["seed"])
    ix = np.arange(m)
    out = []
    for _ in range(cfg["batches"]):
        U = rng.standard_normal((cfg["batch"], m, m))
        R = np.triu(rng.standard_normal(U.shape), 1)
        R[:, ix, ix] = np.sqrt(rng.chisquare(n - m - ix, size=(len(U), m)))
        X = 1 / (np.linalg.inv(U) ** 2).sum(axis=-1)
        K = U.transpose(0, 2, 1) @ U + R.transpose(0, 2, 1) @ R
        z = X * np.linalg.inv(K)[:, ix, ix]
        B2, M = (z * z).mean(1), (z * (1 - z)).mean(1)
        k_hat = np.clip((D * B2 - M) / (B2 + M), 2, D)
        L = 2 * d / m * M * (1 + (m - 1) * (D + k_hat + 1) / (D * (k_hat + 2)))
        xbar = d * z.mean(1)
        rbar = X.mean(1)
        L_inf = 2 * rbar / m * (1 + (m - 1) / np.maximum(4, 1 + (X * X).mean(1) / rbar))
        w, w_inf = q * np.sqrt(L), q * np.sqrt(L_inf)
        out.append(
            np.column_stack(
                [
                    xbar < tm,
                    xbar + w < 1,
                    xbar - w > 1,
                    abs(xbar - 1) <= w,
                    rbar + w_inf < 1,
                    rbar - w_inf > 1,
                    abs(rbar - 1) <= w_inf,
                ]
            )
        )
    return tm, np.vstack(out)


def event_counts(name, upper_miss, lower_miss, covered, envelope_event=None):
    return {
        "case": name,
        "paths": len(upper_miss),
        "covered": int(covered.sum()),
        "upper_below_truth": int(upper_miss.sum()),
        "lower_above_truth": int(lower_miss.sum()),
        "proxy": "" if envelope_event is None else int(envelope_event.sum()),
        "proxy_and_upper_below": (
            "" if envelope_event is None else int((envelope_event & upper_miss).sum())
        ),
    }


def run(check=False):
    cfg = json.loads((CONFIG_DIR / "projector_interval.json").read_text(encoding="utf-8"))
    tm, out = simulate(cfg)
    small, upper, lower, covered, upper_inf, lower_inf, covered_inf = out.T
    m, n = cfg["m"], cfg["n"]
    d = n - m + 1
    Cm = sqrt(2 / m) * gamma((m + 1) / 2) / gamma(m / 2)
    beta_m = tm * (n - 2 * m - 1) / d
    zeta0 = beta_m / 2
    bound = Cm * (zeta0 - (1 - 1 / (2 * m)) * zeta0**3 / 3) - (1 - 1 / m) * zeta0 * zeta0 / beta_m
    print(f"Envelope root t_16 = {tm:.7f}, analytical miss lower bound = {bound:.9f}")

    records = [
        event_counts("pure_projector", upper, lower, covered, small),
        event_counts("fixed_m_limit", upper_inf, lower_inf, covered_inf),
    ]
    wt_path = results_dir() / "weak_tail.npz"
    if wt_path.is_file():
        q = cfg["normal_quantile"]
        with np.load(wt_path, allow_pickle=False) as f:
            T, L = f["TL"].T
            truth = float(f["truth"])
        u_miss, l_miss = T + q * np.sqrt(L) < truth, T - q * np.sqrt(L) > truth
        records.append(
            event_counts("archived_weak_tail", u_miss, l_miss, ~u_miss & ~l_miss, T - (m - 1) < tm)
        )
        print(f"Projector misses: {upper.sum()}/{len(out)}, archived weak-tail misses: {u_miss.sum()}/{len(T)}")
    elif check:
        raise FileNotFoundError(f"missing {wt_path} required for --check")

    save_rows(
        records,
        "projector_interval.csv",
        check,
        value_aliases={("case", "archived_weak_tail"): "historical_weak_tail"},
    )
    return records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare against archived CSV counts.")
    run(parser.parse_args().check)
