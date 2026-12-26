"""Statistical summaries, Winkler scores, paired-t intervals, and Holm adjustments (Section 6.2)."""

from dataclasses import dataclass
from itertools import combinations
import math

import numpy as np
from scipy.stats import t as student

from xnystrace.certificates import OFFSETS
from xnystrace.intervals import repair_batch
from .design import BUDGET_MULTIPLIERS, METHODS, MODELS, POLICIES, SWEEP_OFFSETS


def wilson_limit(k, n, sign):
    """Pointwise 95% Wilson confidence limit (sign = -1 for lower, +1 for upper)."""
    if not n:
        return None
    if sign < 0 and k == 0:
        return 0.0
    if sign > 0 and k == n:
        return 1.0
    z = 1.959963984540054
    p = k / n
    x = (k + z * z / 2 + sign * z * math.sqrt(n * p * (1 - p) + z * z / 4)) / (n + z * z)
    return min(1.0, max(0.0, x))


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _count(mask):
    return int(np.count_nonzero(mask))


def _mean(x):
    return float(np.mean(x)) if len(x) else None


def interval_stats(l, u, lo, hi):
    """Trace-normalized Winkler score decomposition (Eq. 6.1) and containment over [tau_-, tau_+]."""
    tau = lo + (hi - lo) / 2
    width = (u - l) / tau
    pL = 40 * np.maximum(l - tau, 0) / tau
    pR = 40 * np.maximum(tau - u, 0) / tau
    score = width + pL + pR
    slo = ((u - l) + 40 * (np.maximum(l - hi, 0) + np.maximum(lo - u, 0))) / hi
    shi = ((u - l) + 40 * (np.maximum(l - lo, 0) + np.maximum(hi - u, 0))) / lo
    _require(np.isfinite(shi).all(), "nonfinite interval score")
    ok, possible = (l <= lo) & (u >= hi), (l <= hi) & (u >= lo)
    return (score, slo, shi, ok, possible), (width, pL, pR)


def paired_stats(ids, lhs, rhs, denominator, critical=None):
    """Paired score differences and coverage discordance across aligned sketch IDs."""
    s, sl, sh, ok, possible = lhs
    t, tl, th, base_ok, base_possible = rhs
    nv = len(ids)
    _require(denominator >= nv and s.shape == t.shape == (nv,), "unpaired score arrays")
    if nv > 1 and critical is None:
        critical = float(student.ppf(0.975, nv - 1))
    diff = s - t
    avg = _mean(diff)
    se = float(diff.std(ddof=1) / math.sqrt(nv)) if nv > 1 else None
    tol = 64 * np.finfo(float).eps * (abs(s) + abs(t) + 1.0)
    mag = np.abs(diff)
    mass = float(mag.sum())
    if mass:
        top = np.flatnonzero(mag == mag.max())
        i = top[np.argmin(ids[top])]
        share = float(mag[i] / mass)
        influential = int(ids[i])
        omit = _mean(np.delete(diff, i))
    else:
        share = influential = omit = None
    lhs_only = _count(ok & ~base_possible)
    base_only = _count(base_ok & ~possible)
    return dict(
        score_diff=avg,
        score_se=se,
        score_ci_lo=avg - critical * se if nv > 1 else None,
        score_ci_hi=avg + critical * se if nv > 1 else None,
        score_diff_ref_lo=_mean(sl - th),
        score_diff_ref_hi=_mean(sh - tl),
        nontrivial_diff=_count(mag > tol),
        max_abs_diff_share=share,
        influential_id=influential,
        leave_that_out_mean=omit,
        coverage_denominator=int(denominator),
        coverage_diff_lo=(_count(ok) - _count(base_possible)) / denominator if denominator else None,
        coverage_diff_hi=(_count(possible) - _count(base_ok)) / denominator if denominator else None,
        covered_lhs_only=lhs_only,
        covered_base_only=base_only,
        coverage_discordant=lhs_only + base_only,
        coverage_ambiguous=_count((ok != possible) | (base_ok != base_possible)),
    )


def holm_adjust(p_values):
    """Step-down Holm multiplicity adjustment across a family of p-values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def _gather_blocks(blocks, sizes, key, tail=(), dtype=float):
    rows = []
    for size, block in zip(sizes, blocks):
        x = np.asarray(block[key], dtype=dtype)
        if x.ndim == 0 and not tail:
            x = np.full(size, x.item(), dtype=dtype)
        _require(x.shape == (size,) + tail, f"unexpected shape for {key}: {x.shape}")
        rows.append(x)
    return np.concatenate(rows)


def _timing_row_for_subset(
    common,
    blocks,
    sizes,
    *,
    mask=None,
    session_group=None,
    include_group=False,
    session_groups=None,
):
    row = dict(common)
    if include_group:
        row["session_group"] = session_group
    valid_all = ~_gather_blocks(blocks, sizes, "failed", dtype=bool)
    sel = valid_all if mask is None else (valid_all & mask)
    if mask is not None:
        n_sub = _count(mask)
        nv_sub = _count(sel)
        row.update(
            paths=n_sub,
            missing=int(common["total_expected"]) - n_sub,
            valid=nv_sub,
            failed=n_sub - nv_sub,
            unconverged=_count(sel & ~_gather_blocks(blocks, sizes, "converged", dtype=bool)),
        )
    else:
        nv_sub = int(common["valid"])

    for key in (
        "action_s",
        "verify_s",
        "gram_s",
        "estimate_s",
        "cert_single_s",
        "cert_s",
        "repair_s",
        "wall_s",
    ):
        values = _gather_blocks(blocks, sizes, key)
        values_sel = values[sel]
        values_sub = values[mask] if mask is not None else values
        _require(np.all(np.isfinite(values_sel) & (values_sel >= 0)), f"invalid timer {key}")
        measured = values_sub[np.isfinite(values_sub) & (values_sub >= 0)]
        row[key] = _mean(measured)
        row[key + "_count"] = len(measured)

    def sub_checked(key, tail=()):
        x = _gather_blocks(blocks, sizes, key, tail)[sel]
        _require(np.isfinite(x).all(), f"nonfinite {key} in valid sketch")
        return x

    B_sub = sub_checked("bound", (2,))
    row["retries"] = _count(sub_checked("attempt") > 1)
    row["rescue"] = _count(sub_checked("rescue"))
    row["picked_alt"] = _count(sub_checked("selected_witness") != 0)
    row["three_stricter"] = _count(B_sub[:, 1] > B_sub[:, 0])
    for key in ("nu", "cond", "dy"):
        x = sub_checked(key)
        _require((x >= 0).all(), f"negative {key}")
        row[key + "_median"] = float(np.median(x)) if nv_sub else None
        row[key + "_max"] = float(np.max(x)) if nv_sub else None
    if "batch_used" in blocks[0]:
        b_all = _gather_blocks(blocks, sizes, "batch_used", dtype=int)
        b_sub = b_all[mask] if mask is not None else b_all
        row["batch_min"] = int(min(b_sub)) if len(b_sub) else None
        row["batch_max"] = int(max(b_sub)) if len(b_sub) else None
    if "oom_retries_block" in blocks[0]:
        if mask is None or not session_groups:
            row["oom_retries"] = sum(int(b["oom_retries_block"][0]) for b in blocks)
        else:
            row["oom_retries"] = sum(
                int(b["oom_retries_block"][0])
                for b in blocks
                if "session" in b
                and any(session_groups.get(str(s), str(s)) == session_group for s in np.unique(b["session"]))
            )
    return row


def summarize_case(case, blocks, ref, total_expected, *, session_groups=None):
    """Compute per-method metrics, paired contrasts, and stage timings for one configuration."""
    lo, hi = map(float, ref)
    _require(0 < lo <= hi and math.isfinite(hi), "invalid positive reference trace enclosure")
    tau = lo + (hi - lo) / 2
    blocks = list(blocks)
    _require(len(blocks) > 0, "no completed blocks available")
    sizes = [len(b["id"]) for b in blocks]
    n = sum(sizes)
    _require(0 < n <= total_expected, "unexpected sketch count")

    ids = _gather_blocks(blocks, sizes, "id", dtype=None)
    _require(len(np.unique(ids)) == n, "duplicate sketch IDs")
    valid = ~_gather_blocks(blocks, sizes, "failed", dtype=bool)
    nv = _count(valid)
    common = dict(
        case=case["name"],
        kind=case["kind"],
        n=int(case["n"]),
        m=int(case["m"]),
        total_expected=int(total_expected),
        paths=n,
        missing=int(total_expected) - n,
        valid=nv,
        failed=n - nv,
        unconverged=_count(valid & ~_gather_blocks(blocks, sizes, "converged", dtype=bool)),
        tau_lo=lo,
        tau_hi=hi,
    )

    def checked(key, tail=()):
        x = _gather_blocks(blocks, sizes, key, tail)[valid]
        _require(np.isfinite(x).all(), f"nonfinite {key} in valid sketch")
        return x

    T = checked("trace")
    B = checked("bound", (2,))
    E = checked("endpoints", (2, 5, 4, 2))
    _require(np.all((0 <= B) & (B <= hi)), "certified lower bound exceeds reference trace")
    _require(np.all(B[:, 1] >= B[:, 0]), "three-witness bound below single-witness bound")
    _require(np.array_equal(E[:, 0, :, 0], E[:, 1, :, 0]), "raw endpoints differ across policies")
    _require(
        np.all((E[..., 0] <= T[:, None, None, None]) & (E[..., 1] >= T[:, None, None, None])),
        "interval does not contain point estimate",
    )

    multi_group = bool(session_groups) and len(set(session_groups.values())) > 1
    if multi_group and "session" in blocks[0]:
        sess_arr = np.asarray([str(x) for x in _gather_blocks(blocks, sizes, "session", dtype=None)])
        grp_arr = np.asarray([session_groups.get(s, s) for s in sess_arr])
        distinct_groups = sorted(set(grp_arr.tolist()))
        timing_rows = [
            _timing_row_for_subset(
                common,
                blocks,
                sizes,
                mask=(grp_arr == g),
                session_group=g,
                include_group=True,
                session_groups=session_groups,
            )
            for g in distinct_groups
        ]
    else:
        timing_rows = [_timing_row_for_subset(common, blocks, sizes)]

    metrics, paired, stats = [], [], {}
    for j, policy in enumerate(POLICIES):
        bound = B[:, j]
        for i, model in enumerate(MODELS):
            l0, u0 = E[:, j, i, 0].T
            raw_ok = (l0 <= lo) & (u0 >= hi)
            raw_miss = (l0 > hi) | (u0 < lo)
            flag = bound > u0
            false = _count(flag & (u0 >= hi))
            _require(false == 0, "false upper-miss flag observed")
            for h, method in enumerate(METHODS):
                l, u = E[:, j, i, h].T
                _require(
                    ((u >= u0) & (l >= l0) & (l <= np.maximum(l0, bound))).all(),
                    "repaired endpoint monotonicity violated",
                )
                record, (width, pL, pR) = interval_stats(l, u, lo, hi)
                score, slo, shi, ok, possible = record
                left, right = l > hi, u < lo
                lost = _count(raw_ok & ~possible)
                _require(lost == 0, "covered raw draw lost after repair")
                a, b = _count(ok), _count(possible)
                metrics.append(
                    dict(
                        common,
                        policy=policy,
                        model=model,
                        method=method,
                        positive_bound=_count(bound > 0),
                        above_lower=_count(bound > l0),
                        flagged=_count(flag),
                        false_flags=false,
                        flags_ref_ambiguous=_count(flag & (u0 >= lo)),
                        changed=_count((l != l0) | (u != u0)),
                        recovered=_count(raw_miss & ok),
                        lost=lost,
                        covered=a,
                        ambiguous=b - a,
                        miss_left=_count(left),
                        miss_right=_count(right),
                        raw_miss_right=_count(u0 < lo),
                        flagged_of_raw_right=_count(flag & (u0 < lo)) / _count(u0 < lo)
                        if _count(u0 < lo)
                        else None,
                        coverage_lo=a / n,
                        coverage_hi=b / n,
                        wilson_lo=wilson_limit(a, n, -1),
                        wilson_hi=wilson_limit(b, n, 1),
                        width=_mean(width),
                        pL=_mean(pL),
                        pR=_mean(pR),
                        score=_mean(score),
                        score_ref_lo=_mean(slo),
                        score_ref_hi=_mean(shi),
                    )
                )
                stats[policy, model, method] = record

    critical = float(student.ppf(0.975, nv - 1)) if nv > 1 else None

    def add_pair(label, lhs, rhs, primary):
        paired.append(
            dict(
                common,
                comparison=label,
                primary=primary,
                policy=lhs[0],
                model=lhs[1],
                method=lhs[2],
                base_policy=rhs[0],
                base_model=rhs[1],
                base_method=rhs[2],
                **paired_stats(ids[valid], stats[lhs], stats[rhs], n, critical),
            )
        )

    for policy in POLICIES:
        for model in MODELS:
            for method in METHODS[1:]:
                add_pair(
                    "vs_raw",
                    (policy, model, method),
                    (policy, model, "raw"),
                    model == "rational" and method == "expand",
                )
        for model in MODELS[:-1]:
            for method in METHODS:
                add_pair(
                    "same_repair",
                    (policy, "rational", method),
                    (policy, model, method),
                    model == "student" and method == "expand",
                )
    for model in MODELS:
        for method in METHODS[1:]:
            add_pair("witness", ("three", model, method), ("single", model, method), False)
    for policy in POLICIES:
        for model in MODELS:
            for method in ("cut", "move"):
                add_pair(
                    "expand_vs_alternative",
                    (policy, model, "expand"),
                    (policy, model, method),
                    False,
                )
    return dict(metrics=metrics, paired=paired, timing=timing_rows)


def budget_diagnostics(case, blocks, ref):
    """Per-witness error-budget and lower-bound diagnostics when candidate arrays are stored."""
    blocks = list(blocks)
    if "candidate_bounds" not in blocks[0]:
        return []
    sizes = [len(b["id"]) for b in blocks]
    n = sum(sizes)
    lo, hi = map(float, ref)
    tau = lo + (hi - lo) / 2
    w = len(OFFSETS)
    valid = ~_gather_blocks(blocks, sizes, "failed", dtype=bool)
    nv = _count(valid)

    def checked(key, tail=()):
        return _gather_blocks(blocks, sizes, key, tail)[valid]

    def describe(row, name, x):
        vals = np.quantile(x, [0.5, 0.9, 1.0]) if len(x) else (None,) * 3
        for label, value in zip(("median", "p90", "max"), vals):
            row[name + "_" + label] = float(value) if value is not None else None

    solved = _gather_blocks(blocks, sizes, "converged", dtype=bool)[valid]
    converged = _count(solved)
    common = dict(
        case=case["name"],
        kind=case["kind"],
        n=int(case["n"]),
        m=int(case["m"]),
        tol=case.get("tol"),
        nugget_bits=case.get("nugget_bits"),
        width=case.get("width"),
        tau_lo=lo,
        tau_hi=hi,
        paths=n,
        valid=nv,
        failed=n - nv,
        converged=converged,
        unconverged=nv - converged,
    )
    dy = checked("dy")
    describe(common, "dy", dy)
    for key in ("cond", "residual_rel", "iterations", "iterations_matvec", "verification_matvec"):
        if key in blocks[0]:
            describe(common, key, checked(key))

    cands = checked("candidate_bounds", (w,))
    pick = cands.argmax(axis=1)
    idx = np.arange(nv)
    shifts = checked("witness_shift", (w,))
    f = checked("f_lower", (w,))
    d = checked("d_upper", (w,))
    l, u = checked("endpoints", (2, 5, 4, 2))[:, 0, 4, 0].T
    rows = []
    for j in range(w + 1):
        selected = j == w
        policy_label = "three" if selected else ("single" if j == 0 else f"offset_{j}")
        ix = (idx, pick if selected else j)
        B, F, D = cands[ix], f[ix], d[ix]
        flagged = _count(B > u)
        row = dict(
            common,
            policy=policy_label,
            multiplier=None if selected else float(OFFSETS[j]),
            picked=nv if selected else _count(pick == j),
            bound_zero=_count(B == 0),
            f_nonpositive=_count(F <= 0),
            zero_after_positive_f=_count((F > 0) & (B == 0)),
            f_gt_upper_unflagged=_count((F > u) & (B <= u)),
            above_lower=_count(B > l),
            flagged=flagged,
            flag_rate=flagged / n,
            flag_wilson_lo=wilson_limit(flagged, n, -1),
            flag_wilson_hi=wilson_limit(flagged, n, 1),
            flag_unconverged=_count((B > u) & ~solved),
        )
        for name, x in [
            ("shift", shifts[ix]),
            ("bound", B),
            ("bound_rel", B / tau),
            ("f_lower", F),
            ("d_upper", D),
            ("dy_d_upper", dy * D),
            ("dy_d_upper_rel", dy * D / tau),
            ("dy_cap", np.maximum(F[D > 0], 0) / D[D > 0]),
        ]:
            describe(row, name, x)
        rows.append(row)
    return rows


def sensitivity_tables(case, blocks, ref):
    """Summarize extended witness-shift and error-budget inflation sweeps when present."""
    result = {}
    sweep_blocks = [b for b in blocks if "sweep_bound" in b]
    if sweep_blocks:
        def cat(key):
            return np.concatenate([b[key] for b in sweep_blocks])

        lo, hi = ref
        tau = lo + (hi - lo) / 2
        T = cat("trace")
        n = len(T)
        l0, u0 = cat("endpoints")[:, 0, 4, 0].T
        raw_ok = (l0 <= lo) & (u0 >= hi)
        raw_miss = (l0 > hi) | (u0 < lo)
        data = cat("sweep_bound")
        k0 = len(OFFSETS)

        def rel_score(l, u):
            return (u - l) / tau + 40 * np.maximum(l - tau, 0) / tau + 40 * np.maximum(tau - u, 0) / tau

        rows = []
        for j, r in enumerate(BUDGET_MULTIPLIERS):
            A = data[:, :, j]
            select = A.argmax(axis=1)
            three_grid = A[:, :k0].max(1)
            base = repair_batch(T, l0, u0, three_grid, method="expand")
            S0 = rel_score(base["lower"], base["upper"])
            for k in range(len(SWEEP_OFFSETS) + 2):
                if k < len(SWEEP_OFFSETS):
                    B, label, delta = A[:, k], "fixed", SWEEP_OFFSETS[k]
                elif k == len(SWEEP_OFFSETS):
                    B, label, delta = three_grid, "three", None
                else:
                    B, label, delta = A.max(1), "extended_max", None
                out = repair_batch(T, l0, u0, B, method="expand")
                l, u = out["lower"], out["upper"]
                ok = (l <= lo) & (u >= hi)
                miss = (l > hi) | (u < lo)
                if np.any(raw_ok & miss):
                    raise ArithmeticError("coverage lost in sensitivity sweep")
                f = _count(B > u0)
                sc = rel_score(l, u)
                diff = sc - S0
                rows.append(
                    dict(
                        case=case["name"],
                        n=case["n"],
                        m=case["m"],
                        paths=n,
                        planned=case["sweep_paths"],
                        radius_multiplier=r,
                        policy=label,
                        delta=delta,
                        chosen_by_extended=_count(select == k) if delta is not None else None,
                        bound_zero=_count(B == 0),
                        median_B_over_tau=float(np.median(B / tau)),
                        stronger_than_three=_count(B > three_grid),
                        above_lower=_count(B > l0),
                        flagged=f,
                        flag_rate=f / n,
                        flag_lo=wilson_limit(f, n, -1),
                        flag_hi=wilson_limit(f, n, 1),
                        changed=_count((l != l0) | (u != u0)),
                        recovered=_count(raw_miss & ok),
                        coverage_lo=float(ok.mean()),
                        coverage_hi=float(1 - miss.mean()),
                        score=float(sc.mean()),
                        score_minus_three=float(diff.mean()),
                        paired_se=float(diff.std(ddof=1) / math.sqrt(n)) if n > 1 else None,
                        sweep_s_per_path=float(cat("sweep_s").mean()),
                    )
                )
        result["shift_budget"] = rows

    scale_limit = int(case.get("scale_paths", 0))
    scale_blocks = [b for b in blocks if np.any(b["id"] < scale_limit)]
    if scale_blocks and all("batch_used" in b for b in scale_blocks):
        def cat_s(key):
            return np.concatenate([b[key] for b in scale_blocks])

        ids_s = cat_s("id")
        batches_s = cat_s("batch_used")
        if (
            np.any(ids_s >= scale_limit)
            or len(np.unique(ids_s)) != len(ids_s)
            or not np.array_equal(ids_s, np.arange(len(ids_s), dtype=ids_s.dtype))
            or not np.all(batches_s == 1)
        ):
            raise ArithmeticError(
                f"{case['name']}: scale_timing requires contiguous IDs < scale_paths and batch_used == 1"
            )
        sessions = (
            cat_s("session") if "session" in scale_blocks[0] else np.full(len(ids_s), "default")
        )
        rows_scale = []
        for sess in sorted(set(map(str, sessions))):
            ix = np.asarray([str(x) == sess for x in sessions], dtype=bool)
            row = dict(
                case=case["name"],
                session=sess,
                n=case["n"],
                m=case["m"],
                paths=int(ix.sum()),
                planned=scale_limit,
                batch=int(batches_s[ix][0]),
                tol=case.get("tol"),
                width=case.get("width"),
                tall_mib=case["n"] * case["m"] * 8 / (2**20),
                dense_equivalent_gib=case["n"] ** 2 * 8 / (2**30),
                unconverged=_count(~cat_s("converged")[ix]),
                rescued=_count(cat_s("rescue")[ix]),
            )
            for key in (
                "action_s",
                "verify_s",
                "gram_s",
                "estimate_s",
                "cert_s",
                "repair_s",
                "wall_s",
                "input_s",
                "export_s",
                "compute_io_s",
                "iterations",
                "iterations_matvec",
            ):
                if key in scale_blocks[0]:
                    x = cat_s(key)[ix]
                    row[key + "_median"] = float(np.median(x))
                    row[key + "_p90"] = float(np.quantile(x, 0.9))
            rows_scale.append(row)
        result["scale_timing"] = rows_scale
    return result


def interaction_row(case_record, policy):
    """Compare raw vs expand score gap between Leading-term and Rational on one configuration."""
    c = case_record.config
    B = case_record.bound(policy)
    t = sum(c["ref"]) / 2

    def endpoints(method):
        return np.stack(
            [case_record.interval(policy, k, method) for k in ("leading", "rational")], axis=1
        )

    raw = endpoints("raw")
    fin = endpoints("expand")

    def gap(ends):
        l, u = ends[..., 0], ends[..., 1]
        S = (u - l) / t + 40 * np.maximum(l - t, 0) / t + 40 * np.maximum(t - u, 0) / t
        return S[:, 1] - S[:, 0]

    before, after = gap(raw), gap(fin)
    interaction = after - before
    n = len(interaction)
    ci = student.ppf(0.975, n - 1) * interaction.std(ddof=1) / np.sqrt(n) if n > 1 else 0.0
    q = case_record.arrays["trace"]
    flags = B[:, None] > raw[:, :, 1]
    both = flags.all(1)
    one = flags[:, 1] & ~flags[:, 0]
    moved = (B > q) & ~flags[:, 1]
    below = B <= q
    cats = {
        "below_T": below,
        "above_T_neither": moved,
        "rational_flag_only": one,
        "both_flag": both,
    }
    r = dict(
        case=c["name"],
        policy=policy,
        paths=n,
        raw_gap=float(before.mean()),
        repaired_gap=float(after.mean()),
        interaction=float(interaction.mean()),
        int_ci_low=float(interaction.mean() - ci),
        int_ci_hi=float(interaction.mean() + ci),
        raw_rational_narrower=_count(raw[:, 1, 1] < raw[:, 0, 1]),
        expanded_rational_upper_higher=_count(fin[:, 1, 1] > fin[:, 0, 1]),
    )
    for tag, mask in cats.items():
        r[tag + "_count"] = _count(mask)
        r[tag + "_contribution"] = float(interaction[mask].sum() / n)
    return r


def secondary_comparisons(metrics, paired):
    """Apply Holm multiplicity adjustment within each three-witness Rational baseline group."""
    comparisons = []
    index = {(r["case"], r["policy"], r["model"], r["method"]): r for r in metrics}
    for r in paired:
        if r["policy"] != "three" or r["model"] != "rational" or r["comparison"] == "witness":
            continue
        a = index[r["case"], "three", "rational", r["method"]]
        b = index[r["case"], "three", r["base_model"], r["base_method"]]
        label = f"{r['method']}_vs_{r['base_model']}_{r['base_method']}"
        delta = {
            k: float(a[k]) - float(b[k]) for k in ("score", "coverage_lo", "width", "pL", "pR")
        }
        se = float(r["score_se"]) if r["score_se"] is not None else 0.0
        v = float(r["score_diff"])
        nt = int(r["nontrivial_diff"])
        p = 2 * student.sf(abs(v / se), int(r["paths"]) - 1) if se and nt and int(r["paths"]) > 1 else 1.0
        comparisons.append(
            dict(
                case=r["case"],
                group=label,
                paths=r["paths"],
                score_diff=v,
                rel_pct=100 * v / float(b["score"]),
                width_diff=delta["width"],
                left_diff=delta["pL"],
                right_diff=delta["pR"],
                coverage_pp=100 * delta["coverage_lo"],
                nontrivial=nt,
                lo=r["score_ci_lo"],
                hi=r["score_ci_hi"],
                p_two=float(p),
            )
        )
    for g in sorted({r["group"] for r in comparisons}):
        sub = [r for r in comparisons if r["group"] == g]
        for r, p_adj in zip(sub, holm_adjust([r["p_two"] for r in sub])):
            r["p_holm26"] = float(p_adj)
    return comparisons


def paired_tolerances(cases, case_blocks):
    """Compare looser minus tighter CG tolerances on shared probes for Ridge and Elliptic families."""
    rows = []
    compact = {}
    for c in cases:
        if c["kind"] not in ("ridge", "pde") or not case_blocks.get(c["name"]):
            continue
        blocks = case_blocks[c["name"]]
        if "g_sha256" not in blocks[0]:
            continue
        compact[c["name"]] = dict(
            id=np.concatenate([b["id"] for b in blocks]),
            g_sha256=np.concatenate([b["g_sha256"] for b in blocks]),
            failed=np.concatenate([b["failed"] for b in blocks]).astype(bool),
            converged=np.concatenate([b["converged"] for b in blocks]).astype(bool),
            ends=np.concatenate([b["endpoints"][:, 1, 4, 3, :] for b in blocks]),
            flag=np.concatenate([b["bound"][:, 1] > b["endpoints"][:, 1, 4, 0, 1] for b in blocks]),
        )

    active = [c for c in cases if c["name"] in compact]
    for c, d in combinations(active, 2):
        if (
            any(c.get(k) != d.get(k) for k in ("kind", "n", "m", "stream", "side", "nugget_bits"))
            or c["tol"] == d["tol"]
        ):
            continue
        if c["tol"] < d["tol"]:
            c, d = d, c
        if list(c["ref"]) != list(d["ref"]) or c.get("factor_sha256") != d.get("factor_sha256"):
            raise ValueError(f"mismatched reference or operator factor between {c['name']} and {d['name']}")
        a, b = compact[c["name"]], compact[d["name"]]
        ids, i, j = np.intersect1d(a["id"], b["id"], assume_unique=True, return_indices=True)
        if not len(ids):
            continue
        if not np.array_equal(a["g_sha256"][i], b["g_sha256"][j]):
            raise ValueError(f"shared probe digest mismatch between {c['name']} and {d['name']}")
        match = len(ids)
        valid = ~(a["failed"][i] | b["failed"][j])
        i, j, ids = i[valid], j[valid], ids[valid]
        count = len(ids)
        lo, hi = map(float, c["ref"])
        lhs, _ = interval_stats(*a["ends"][i].T, lo, hi)
        rhs, _ = interval_stats(*b["ends"][j].T, lo, hi)
        p, q = a["flag"][i], b["flag"][j]
        rows.append(
            dict(
                case=c["name"],
                base_case=d["name"],
                kind=c["kind"],
                n=int(c["n"]),
                m=int(c["m"]),
                tol=float(c["tol"]),
                base_tol=float(d["tol"]),
                policy="three",
                model="rational",
                method="expand",
                expected=int(c["paths"]),
                base_expected=int(d["paths"]),
                available=len(a["id"]),
                base_available=len(b["id"]),
                common_ids=match,
                valid_pairs=count,
                failed_either=match - count,
                unconverged_either=_count(~a["converged"][i] | ~b["converged"][j]),
                flag_lhs_only=_count(p & ~q),
                flag_base_only=_count(~p & q),
                flag_discordant=_count(p != q),
                **paired_stats(ids, lhs, rhs, count),
            )
        )
    return rows


SUMMARY_TABLE_NAMES = (
    "metrics",
    "paired",
    "primary",
    "comparisons",
    "interactions",
    "timing",
    "budgets",
    "tolerance_pairs",
    "shift_budget",
    "scale_timing",
)


@dataclass
class PairedSummary:
    metrics: list
    paired: list
    primary: list
    comparisons: list
    interactions: list
    timing: list
    budgets: list
    tolerance_pairs: list
    shift_budget: list
    scale_timing: list

    def expected_tables(self):
        """Return all non-empty summary tables in canonical export and audit order."""
        return {name: getattr(self, name) for name in SUMMARY_TABLE_NAMES if getattr(self, name)}


def summarize_study(cases, case_blocks, case_records=None, *, session_groups=None):
    """Aggregate all completed cases into summary tables for Section 6.2 and Appendix I."""
    metrics, paired, interactions, timing, budgets, shift_budget, scale_timing = (
        [], [], [], [], [], [], []
    )
    for cfg in cases:
        blocks = case_blocks.get(cfg["name"], [])
        if not blocks:
            continue
        stats = summarize_case(
            cfg, blocks, cfg["ref"], cfg["paths"], session_groups=session_groups
        )
        metrics.extend(stats["metrics"])
        paired.extend(stats["paired"])
        timing.extend(stats["timing"])
        budgets.extend(budget_diagnostics(cfg, blocks, cfg["ref"]))
        extra = sensitivity_tables(cfg, blocks, cfg["ref"])
        shift_budget.extend(extra.get("shift_budget", []))
        scale_timing.extend(extra.get("scale_timing", []))
        if case_records and cfg["name"] in case_records:
            rec = case_records[cfg["name"]]
            for pol in POLICIES:
                interactions.append(interaction_row(rec, pol))

    primary = [p for p in paired if p["primary"]]
    comparisons = secondary_comparisons(metrics, paired) if metrics else []
    tol_pairs = paired_tolerances(cases, case_blocks)
    return PairedSummary(
        metrics=metrics,
        paired=paired,
        primary=primary,
        comparisons=comparisons,
        interactions=interactions,
        timing=timing,
        budgets=budgets,
        tolerance_pairs=tol_pairs,
        shift_budget=shift_budget,
        scale_timing=scale_timing,
    )
