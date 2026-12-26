"""Format Tables 1-3 and Appendices F and I directly from computed summaries and CSV records."""

import json
import math
from statistics import median

from scipy.stats import t as student

from experiments import statistics
from experiments.operators.common import CONFIG_DIR
from verification import bounds as exact_bounds

PROJECTOR_DESIGNS = {
    "fixed": r"Fixed residual rank, $n=2m$",
    "growth": r"Growing residual rank, $m=r^2$ and $n=4m$",
    "priority": r"Fixed sketch size, $n=4096$ and $m=16$",
}


def _col(row, *names):
    for name in names:
        if name in row:
            return row[name]
    raise KeyError(f"none of {names!r} found in row columns {list(row)}")


def dec(x, digits=3):
    """Format x to a fixed number of significant digits without scientific notation above 1."""
    x = float(x)
    if x == 0:
        return "0"
    n = max(0, digits - 1 - int(math.floor(math.log10(abs(x)))))
    return f"{x:.{n}f}"


def sci(x, digits=3):
    """Format small magnitudes (< 10^-3) in LaTeX scientific notation."""
    x = float(x)
    if not x or abs(x) >= 0.001:
        return dec(x, digits)
    power = math.floor(math.log10(abs(x)))
    return dec(x / (10**power), digits) + r"\cdot10^{" + str(power) + "}"


def line(items):
    """Render a sequence of math-mode cells as one LaTeX table row."""
    return " & ".join("$" + str(x) + "$" for x in items) + r"\\"


def case_label(name):
    """Convert internal configuration IDs (e.g. wine_m11_b30) to manuscript math notation."""
    family, *parts = name.split("_")
    a = parts[0][1:]
    if family == "wine":
        return r"\mathrm{W}_{" + a + "," + parts[1][1:] + "}"
    if family == "ridge":
        return r"\mathrm{R}_{" + a + "}"
    if family == "digits":
        return r"\mathrm{D}_{" + a + "," + parts[1][2:] + "}"
    if family == "grid":
        return r"\mathrm{G}_{" + a + ",0." + parts[1][1:] + "}"
    if family != "pde":
        raise ValueError(f"unrecognized configuration family in {name!r}")
    return r"\mathrm{P}_{" + a + "," + parts[1][1:] + "}"


def ci(values, factor=1000, digits=3):
    """Format (estimate, lo, hi) scaled by factor as 'x [l, h]' in math mode."""
    vals = [float(v) * factor for v in values]
    if not any(vals):
        return "0"
    if max(abs(x) for x in vals) < 1e-10:
        return r"0^{\dagger}"
    x, l, h = [dec(v, digits) for v in vals]
    return x + r"\,[" + l + r"," + h + "]"


def validate_risk_tables(proj_rows, nonproj_rows):
    """Verify that zero-shift risk CSVs match configs/projectors.json and configs/nonprojector_risk.json."""
    proj_cfg = json.loads((CONFIG_DIR / "projectors.json").read_bytes())
    expected_proj = {}
    for n, m, rank in proj_cfg["proportional"]["cells"]:
        if (n, m) == (4096, 16):
            expected_proj[("priority", int(n), int(m), int(rank), int(rank - m + 1))] = int(
                proj_cfg["proportional"]["paths"]
            )
    for m, r, d, paths in proj_cfg["fixed"]["cells"]:
        n = m + d - 1
        rank = m + r - 1
        if n == 2 * m:
            expected_proj[("fixed", int(n), int(m), int(rank), int(r))] = int(paths)
    for r, paths in proj_cfg["growth"]["cells"]:
        m = r * r
        n = 4 * m
        rank = m + r - 1
        expected_proj[("growth", int(n), int(m), int(rank), int(r))] = int(paths)

    seen_proj = {}
    for row in proj_rows:
        try:
            key = (row["design"], int(row["n"]), int(row["m"]), int(row["rank"]), int(row["r"]))
            paths = int(row["paths"])
            v_pop = float(row["V"])
            nat = float(_col(row, "native_risk", "V0_risk"))
            marg = float(_col(row, "marginal_risk", "U_risk"))
            lead = float(_col(row, "leading_risk", "L_plugin_risk"))
            rat = float(_col(row, "rational_risk", "Lite_risk"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"malformed row in projector_baselines.csv: {row}") from exc
        if (
            not all(math.isfinite(x) for x in (v_pop, nat, marg, lead, rat))
            or v_pop <= 0.0
            or lead <= 0.0
            or min(nat, marg, rat) < 0.0
        ):
            raise ValueError(f"nonfinite or out-of-range value in projector_baselines.csv for {key}")
        if key in seen_proj:
            raise ValueError(f"duplicate configuration {key} in projector_baselines.csv")
        seen_proj[key] = paths

    missing_proj = [k for k in expected_proj if k not in seen_proj]
    extra_proj = [k for k in seen_proj if k not in expected_proj]
    if missing_proj or extra_proj:
        raise ValueError(
            f"projector_baselines.csv configuration mismatch: missing={missing_proj}, unexpected={extra_proj}"
        )
    for key, exp_paths in expected_proj.items():
        if seen_proj[key] != exp_paths:
            raise ValueError(
                f"projector_baselines.csv configuration {key} has paths={seen_proj[key]}, expected {exp_paths}"
            )

    nonproj_cfg = json.loads((CONFIG_DIR / "nonprojector_risk.json").read_bytes())
    expected_cases = list(nonproj_cfg["cases"])
    expected_by_id = {c["id"]: c for c in expected_cases}
    seen_nonproj = {}
    ordered_ids = []
    for row in nonproj_rows:
        try:
            cid = row["case"]
            n_val = int(row["n"])
            m_val = int(row["m"])
            paths_val = int(row["paths_per_stream"])
            label_val = row["label"]
            pos_vals = (
                float(row["V_ref"]),
                float(row["L_mean_over_V"]),
                float(row["L_median_over_V"]),
                float(_col(row, "native_risk", "V0_risk")),
                float(_col(row, "marginal_risk", "U_risk")),
                float(_col(row, "leading_risk", "L_lead_risk")),
                float(_col(row, "rational_risk", "Lite_risk")),
            )
            v_se = float(row["V_ref_se"])
            cov = float(_col(row, "raw_rational_cov_pct", "raw_Lite_cov_pct"))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"malformed row in nonprojector_risk.csv: {row}") from exc
        if (
            not all(math.isfinite(x) and x > 0.0 for x in pos_vals)
            or not (math.isfinite(v_se) and v_se >= 0.0)
            or not (math.isfinite(cov) and 0.0 <= cov <= 100.0)
        ):
            raise ValueError(f"nonfinite or out-of-range metric in nonprojector_risk.csv for {cid!r}")
        if cid in seen_nonproj:
            raise ValueError(f"duplicate case {cid!r} in nonprojector_risk.csv")
        seen_nonproj[cid] = (label_val, n_val, m_val, paths_val)
        ordered_ids.append(cid)

    missing_np = [c["id"] for c in expected_cases if c["id"] not in seen_nonproj]
    extra_np = [cid for cid in seen_nonproj if cid not in expected_by_id]
    if missing_np or extra_np:
        raise ValueError(
            f"nonprojector_risk.csv case mismatch: missing={missing_np}, unexpected={extra_np}"
        )
    if ordered_ids != [c["id"] for c in expected_cases]:
        raise ValueError("nonprojector_risk.csv rows differ from canonical configuration order")
    for c in expected_cases:
        cid = c["id"]
        label_val, n_val, m_val, paths_val = seen_nonproj[cid]
        if (label_val, n_val, m_val) != (c["label"], int(c["n"]), int(c["m"])):
            raise ValueError(f"nonprojector_risk.csv metadata mismatch for {cid!r}")
        if paths_val != int(c["paths"]):
            raise ValueError(
                f"nonprojector_risk.csv case {cid!r} has paths_per_stream={paths_val}, expected {c['paths']}"
            )


def table1_rows(proj_rows):
    """Filter the 11 Table 1 projector configurations and attach unrounded risk ratios."""
    extra = {(64, 8), (144, 12), (16, 2033)}
    for tag in PROJECTOR_DESIGNS:
        group = (row for row in proj_rows if row["design"] == tag)
        for r in sorted(group, key=lambda x: (int(x["r"]), int(x["m"]))):
            if (int(r["m"]), int(r["r"])) not in extra:
                rat = float(_col(r, "rational_risk", "Lite_risk"))
                lead = float(_col(r, "leading_risk", "L_plugin_risk"))
                yield dict(r, risk_ratio=rat / lead)


def risk_rows(proj_rows):
    """Render LaTeX rows for Table 1 (% BEGIN AUTO RISK ... % END AUTO RISK)."""
    out = []
    previous = None
    cols = (
        ("native_risk", "V0_risk"),
        ("marginal_risk", "U_risk"),
        ("leading_risk", "L_plugin_risk"),
        ("rational_risk", "Lite_risk"),
    )
    for r in table1_rows(proj_rows):
        tag = r["design"]
        if tag != previous:
            if previous:
                out.append(r"\addlinespace[3pt]")
            out.append(r"\multicolumn{9}{@{}l}{\small\itshape " + PROJECTOR_DESIGNS[tag] + r"}\\")
            previous = tag
        ratio = r["risk_ratio"]
        risks = [sci(_col(r, can, leg), 4 if tag == "priority" else 3) for can, leg in cols]
        out.append(
            line(
                [
                    r["m"],
                    r["r"],
                    r["paths"],
                    dec(r["V"], 4),
                    *risks,
                    f"{ratio:.4f}" if ratio > 0.99 else f"{ratio:.3f}",
                ]
            )
        )
    return "\n".join(out)


def nonprojector_rows(rows):
    """Render LaTeX rows for Table 2 (% BEGIN AUTO NONPROJ ... % END AUTO NONPROJ)."""

    def fmt_v(val_s, se_s):
        v, s = float(val_s), float(se_s)
        if v >= 100.0:
            return f"{v:.0f}\\pm{s:.0f}"
        if v >= 0.01:
            return f"{v:.4f}\\pm{s:.4f}"
        pw = int(math.floor(math.log10(abs(v))))
        return f"({v / 10**pw:.3f}\\pm{s / 10**pw:.3f})\\cdot10^{{{pw}}}"

    def fmt_num(x_s, digits=3):
        x = float(x_s)
        if x >= 100.0:
            return f"{x:.1f}"
        if x >= 0.01:
            n_dec = max(0, digits - 1 - int(math.floor(math.log10(abs(x)))))
            return f"{x:.{n_dec}f}"
        pw = int(math.floor(math.log10(abs(x))))
        mant = x / (10**pw)
        return f"{mant:.2f}\\cdot10^{{{pw}}}"

    out = []
    for i, r in enumerate(rows):
        if i in (3, 5):
            out.append(r"\addlinespace[3pt]")
        cells = [
            f"${r['label']}$",
            f"${r['m']}$",
            f"${r['paths_per_stream']}$",
            f"${fmt_v(r['V_ref'], r['V_ref_se'])}$",
            f"${float(r['L_mean_over_V']):.3f}$",
            f"${fmt_num(r['L_median_over_V'], 3)}$",
            f"${fmt_num(_col(r, 'native_risk', 'V0_risk'), 3)}$",
            f"${fmt_num(_col(r, 'marginal_risk', 'U_risk'), 3)}$",
            f"${fmt_num(_col(r, 'leading_risk', 'L_lead_risk'), 3)}$",
            f"${fmt_num(_col(r, 'rational_risk', 'Lite_risk'), 3)}$",
            f"${float(_col(r, 'raw_rational_cov_pct', 'raw_Lite_cov_pct')):.2f}$",
        ]
        out.append(" & ".join(cells) + r"\\")
    return "\n".join(out)


def baseline_rows(summary):
    """Aggregate per-configuration score votes for Table 3 (repaired Rational vs three baselines)."""
    rows = []
    for model in ("student", "marginal", "leading"):
        group = f"expand_vs_{model}_expand"
        data = [row for row in summary.comparisons if row["group"] == group]
        rows.append(
            dict(
                baseline=model,
                configurations=len(data),
                lower=sum(r["score_diff"] < 0 for r in data),
                below_zero=sum(r["hi"] < 0 for r in data),
                above_zero=sum(r["lo"] > 0 for r in data),
                median_relative_pct=median(r["rel_pct"] for r in data),
                holm_lower=sum(r["p_holm26"] < 0.05 and r["score_diff"] < 0 for r in data),
                holm_higher=sum(r["p_holm26"] < 0.05 and r["score_diff"] > 0 for r in data),
            )
        )
    return rows


def layers_tex(rows):
    """Render LaTeX rows for Table 3 (% BEGIN AUTO LAYERS ... % END AUTO LAYERS)."""
    titles = {
        "student": r"Student $(V_0,t_{m-1,0.05})$",
        "marginal": r"Marginal $(U,z_{0.05})$",
        "leading": r"Leading-term $(\LL,z_{0.05})$",
    }
    out = []
    for r in rows:
        counts = [f"${r[k]}/{r['configurations']}$" for k in ("lower", "below_zero", "above_zero")]
        percentage = f"${r['median_relative_pct']:.4f}\\%$"
        out.append(" & ".join([titles[r["baseline"]], *counts, percentage]) + r"\\")
    return "\n".join(out)


def configuration_rows(summary):
    """Extract three-witness per-configuration counts, Wilson limits, and unscaled contrasts (Appendix I)."""
    metrics = {
        (r["case"], r["model"], r["method"]): r
        for r in summary.metrics
        if r["policy"] == "three"
    }
    pairs = {
        (r["case"], r["comparison"]): r
        for r in summary.primary
        if r["policy"] == "three"
    }
    rows = []
    for name in dict.fromkeys(r["case"] for r in summary.metrics):
        raw = metrics[name, "rational", "raw"]
        exp = metrics[name, "rational", "expand"]
        student = metrics[name, "student", "expand"]
        row = dict(
            case=name,
            paths=raw["paths"],
            flags=exp["flagged"],
            recovered=exp["recovered"],
            raw_hits=raw["covered"],
            expanded_hits=exp["covered"],
            student_hits=student["covered"],
        )
        for label, comparison in (("DS", "same_repair"), ("DR", "vs_raw")):
            pair = pairs[name, comparison]
            row[label] = pair["score_diff"]
            row[label + "_lo"] = pair["score_ci_lo"]
            row[label + "_hi"] = pair["score_ci_hi"]
        for tag, source in [("raw", raw), ("repaired", exp)]:
            for field in ("coverage_lo", "wilson_lo", "wilson_hi", "width", "score"):
                row[tag + "_" + field] = source[field]
        rows.append(row)
    return rows


def appendix_tex(rows):
    """Render LaTeX rows for Appendix I (% BEGIN AUTO GRID ... % END AUTO GRID)."""
    lines = []
    previous = None
    for row in rows:
        name = row["case"]
        family = "million" if "_s1024_" in name else name.split("_")[0]
        if previous is not None and family != previous:
            lines.append(r"\addlinespace[3pt]")
        previous = family
        counts = [
            row[k]
            for k in ("paths", "flags", "recovered", "raw_hits", "expanded_hits", "student_hits")
        ]
        differences = [ci([row[label + s] for s in ("", "_lo", "_hi")]) for label in ("DS", "DR")]
        lines.append(line([case_label(name), *counts, *differences]))
    return "\n".join(lines)


def miss_bounds():
    """Render LaTeX rows for Appendix F (% BEGIN MISS BOUNDS ... % END MISS BOUNDS)."""
    equal = exact_bounds.weak_tail_bins(exact_bounds.T_BASE)
    band = exact_bounds.weak_tail_bins(exact_bounds.T_BAND)
    rows = []
    for j, (left, right) in enumerate(zip(equal, band, strict=True)):
        interval = f"[{0.03 * j:.2f},{0.03 * (j + 1):.2f})"
        v = 0.003 + 0.00072 * j * (j + 1)
        rows.append(
            f"{j} & ${interval}$ & {v:.5f} & {exact_bounds.show(left, 10)} & {exact_bounds.show(right, 10)}"
            + r"\\"
        )
    return "\n".join(rows)


HETEROGENEITY_CONTRASTS = (
    "leading_vs_marginal",
    "rational_vs_marginal",
    "rational_vs_leading",
    "rational_vs_student",
)


def heterogeneity_rows(summary, case_records):
    """Per-configuration three-witness expand score heterogeneity and raw-to-expand ordering reversals."""
    metrics = {
        (r["case"], r["model"], r["method"]): r
        for r in summary.metrics
        if r["policy"] == "three"
    }
    comp_by_group = {
        (r["case"], r["group"]): r
        for r in summary.comparisons
    }
    interactions = {
        r["case"]: r
        for r in summary.interactions
        if r["policy"] == "three"
    }
    case_names = list(dict.fromkeys(r["case"] for r in summary.metrics))
    missing_records = [name for name in case_names if name not in case_records]
    if missing_records:
        raise ValueError(f"complete CaseRecord entries required for heterogeneity analysis; missing {missing_records}")

    lvm_stats = {}
    lvm_pvals = []
    for name in case_names:
        rec = case_records[name]
        lo, hi = map(float, rec.reference)
        valid = ~rec.arrays["failed"].astype(bool)
        ids = rec.arrays["id"][valid]
        n = len(ids)
        lead_iv = rec.interval("three", "leading", "expand")[valid]
        marg_iv = rec.interval("three", "marginal", "expand")[valid]
        st_lead, _ = statistics.interval_stats(*lead_iv.T, lo, hi)
        st_marg, _ = statistics.interval_stats(*marg_iv.T, lo, hi)
        ps = statistics.paired_stats(ids, st_lead, st_marg, n)
        se = float(ps["score_se"]) if ps["score_se"] is not None else 0.0
        diff = float(ps["score_diff"])
        nt = int(ps["nontrivial_diff"])
        p_two = float(2.0 * student.sf(abs(diff / se), n - 1)) if se > 0 and nt > 0 and n > 1 else 1.0
        lvm_stats[name] = (ps, p_two)
        lvm_pvals.append(p_two)

    lvm_holm = statistics.holm_adjust(lvm_pvals) if lvm_pvals else []

    rows = []
    for idx, name in enumerate(case_names):
        m_stud = metrics[name, "student", "expand"]
        m_marg = metrics[name, "marginal", "expand"]
        m_lead = metrics[name, "leading", "expand"]
        m_rat = metrics[name, "rational", "expand"]
        inter = interactions[name]

        mean_stud = float(m_stud["score"])
        mean_marg = float(m_marg["score"])
        mean_lead = float(m_lead["score"])
        mean_rat = float(m_rat["score"])

        lead_flags = int(m_lead["flagged"])
        rat_flags = int(m_rat["flagged"])
        raw_gap = float(inter["raw_gap"])
        exp_gap = float(inter["repaired_gap"])
        reversed_order = bool((raw_gap < 0.0 and exp_gap > 0.0) or (raw_gap > 0.0 and exp_gap < 0.0))
        both_unflagged = bool(lead_flags == 0 and rat_flags == 0)

        row = dict(
            case=name,
            paths=int(m_rat["paths"]),
            mean_student=mean_stud,
            mean_marginal=mean_marg,
            mean_leading=mean_lead,
            mean_rational=mean_rat,
            leading_flags=lead_flags,
            rational_flags=rat_flags,
            leading_above_lower=int(m_lead["above_lower"]),
            rational_above_lower=int(m_rat["above_lower"]),
            both_unflagged_all_draws=both_unflagged,
        )

        ps_lm, p_lm = lvm_stats[name]
        row.update(
            leading_vs_marginal_diff=float(ps_lm["score_diff"]),
            leading_vs_marginal_ci_lo=ps_lm["score_ci_lo"],
            leading_vs_marginal_ci_hi=ps_lm["score_ci_hi"],
            leading_vs_marginal_rel_pct=100.0 * (mean_lead / mean_marg - 1.0),
            leading_vs_marginal_p_two=p_lm,
            leading_vs_marginal_p_holm=float(lvm_holm[idx]),
        )

        for tag, base_model, mean_base in (
            ("rational_vs_marginal", "marginal", mean_marg),
            ("rational_vs_leading", "leading", mean_lead),
            ("rational_vs_student", "student", mean_stud),
        ):
            comp = comp_by_group[name, f"expand_vs_{base_model}_expand"]
            row.update(
                {
                    f"{tag}_diff": float(comp["score_diff"]),
                    f"{tag}_ci_lo": comp["lo"],
                    f"{tag}_ci_hi": comp["hi"],
                    f"{tag}_rel_pct": 100.0 * (mean_rat / mean_base - 1.0),
                    f"{tag}_p_two": float(comp["p_two"]),
                    f"{tag}_p_holm": float(comp["p_holm26"]),
                }
            )

        row.update(
            raw_gap_rational_minus_leading=raw_gap,
            expand_gap_rational_minus_leading=exp_gap,
            interaction_expand_minus_raw=float(inter["interaction"]),
            interaction_ci_lo=float(inter["int_ci_low"]),
            interaction_ci_hi=float(inter["int_ci_hi"]),
            ordering_reversed=reversed_order,
            unflagged_ordering_reversal=bool(reversed_order and both_unflagged),
        )
        rows.append(row)
    return rows


def heterogeneity_summary_rows(het_rows):
    """Aggregate equal-weighted configuration counts and medians for Section 6.2 claims."""
    if not het_rows:
        raise ValueError("cannot summarize empty heterogeneity table")
    n_cfg = len(het_rows)
    rev_cases = [r["case"] for r in het_rows if r["ordering_reversed"]]
    unflag_rev_cases = [r["case"] for r in het_rows if r["unflagged_ordering_reversal"]]
    out = []
    for tag in HETEROGENEITY_CONTRASTS:
        diffs = [float(r[f"{tag}_diff"]) for r in het_rows]
        los = [r[f"{tag}_ci_lo"] for r in het_rows]
        his = [r[f"{tag}_ci_hi"] for r in het_rows]
        rels = [float(r[f"{tag}_rel_pct"]) for r in het_rows]
        abs_rels = [abs(x) for x in rels]
        holms = [float(r[f"{tag}_p_holm"]) for r in het_rows]
        is_rl = tag == "rational_vs_leading"
        out.append(
            dict(
                contrast=tag,
                configurations=n_cfg,
                mean_lower=sum(d < 0.0 for d in diffs),
                mean_higher=sum(d > 0.0 for d in diffs),
                ci_below_zero=sum(h is not None and float(h) < 0.0 for h in his),
                ci_above_zero=sum(l is not None and float(l) > 0.0 for l in los),
                holm_lower=sum(p < 0.05 and d < 0.0 for p, d in zip(holms, diffs)),
                holm_higher=sum(p < 0.05 and d > 0.0 for p, d in zip(holms, diffs)),
                median_rel_pct=float(median(rels)),
                median_abs_rel_pct=float(median(abs_rels)),
                abs_rel_gt_5pct=sum(x > 5.0 for x in abs_rels),
                abs_rel_gt_10pct=sum(x > 10.0 for x in abs_rels),
                raw_to_expand_reversals=len(rev_cases) if is_rl else None,
                unflagged_reversals=len(unflag_rev_cases) if is_rl else None,
                reversal_cases=";".join(rev_cases) if is_rl else "",
                unflagged_reversal_cases=";".join(unflag_rev_cases) if is_rl else "",
            )
        )
    return out


def million_timings(case_records):
    """Section 6.2 reports the median of the per-sketch shares."""
    for name, rec in case_records.items():
        count = rec.config.get("scale_paths", 0)
        if rec.config["n"] != 1024**2 or not count:
            continue
        times = rec.arrays["wall_s"][:count]
        cert = rec.arrays["cert_s"][:count]
        yield dict(
            case=name, n=rec.config["n"], m=rec.config["m"], paths=len(times),
            wall_ms=1000 * median(times), cert_ms=1000 * median(cert),
            cert_share_pct=100 * median(cert / times),
        )


def format_heterogeneity_report(het_rows, summary_rows, *, source_dir=None):
    """Format a concise verification digest of Section 6.2 post-repair Winkler heterogeneity."""
    lines = ["Section 6.2 Post-Repair Winkler Score Heterogeneity (three-witness expand)"]
    if source_dir is not None:
        lines.append(f"Paired study source: {source_dir}")
    lines.append("-" * 78)
    labels = {
        "leading_vs_marginal": "Leading-term vs Marginal",
        "rational_vs_marginal": "Rational vs Marginal",
        "rational_vs_leading": "Rational vs Leading-term",
        "rational_vs_student": "Rational vs Student",
    }
    for s in summary_rows:
        n = s["configurations"]
        lines.append(
            f"{labels[s['contrast']]:24s} | lower={s['mean_lower']:2d}/{n} | "
            f"95%CI<0={s['ci_below_zero']:2d}/{n} | 95%CI>0={s['ci_above_zero']:2d}/{n} | "
            f"Holm(<0/>0)={s['holm_lower']:2d}/{s['holm_higher']:d} | "
            f"median={s['median_rel_pct']:+7.4f}% | "
            f"median|rel|={s['median_abs_rel_pct']:6.4f}% | "
            f"|rel|>5%={s['abs_rel_gt_5pct']:2d}/{n} | |rel|>10%={s['abs_rel_gt_10pct']:2d}/{n}"
        )

    reversals = [r for r in het_rows if r["ordering_reversed"]]
    unflagged = [r for r in het_rows if r["unflagged_ordering_reversal"]]
    n_cfg = len(het_rows)
    lines.append("-" * 78)
    lines.append(
        f"Raw-to-expand ordering reversals (Rational - Leading-term): "
        f"{len(reversals)}/{n_cfg} configurations ({len(unflagged)}/{n_cfg} with zero flags on all draws)"
    )
    for r in reversals:
        tag = "zero-flag shift" if r["both_unflagged_all_draws"] else "flagged+shifted"
        lines.append(
            f"  {r['case']:16s} | raw_gap={r['raw_gap_rational_minus_leading']:+.6e} -> "
            f"expand_gap={r['expand_gap_rational_minus_leading']:+.6e} | "
            f"flags(L_lead/L)={r['leading_flags']:3d}/{r['rational_flags']:3d} | "
            f"B>l0(L_lead/L)={r['leading_above_lower']:4d}/{r['rational_above_lower']:4d} [{tag}]"
        )
    return "\n".join(lines)

