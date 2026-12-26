"""Reproduce the paper results or inspect a separate run of the paired study."""

import argparse
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path
import tempfile
import zipfile

import numpy as np

from experiments import design, followup, paired, records as exp_records, statistics, weak_tail
from experiments.operators.common import CONFIG_DIR, DATA_DIR, results_dir
from experiments.sampling import read_csv
from . import bounds, certificates, records

_CANONICAL_TO_LEGACY_POLICY = {"single": "trace", "three": "grid_max"}
_CANONICAL_TO_LEGACY_MODEL = {
    "native": "V0",
    "student": "Student",
    "marginal": "U",
    "leading": "Lw",
    "rational": "Lite",
}
_CANONICAL_TO_LEGACY_METHOD = {"raw": "raw", "cut": "cut", "move": "move", "expand": "expand4"}


def _check_csv_rows(saved_rows, computed_rows, label):
    if len(computed_rows) != len(saved_rows):
        raise ValueError(f"{label}: expected {len(computed_rows)} rows, found {len(saved_rows)} in saved CSV")
    for idx, (a, b) in enumerate(zip(computed_rows, saved_rows)):
        if set(a) != set(b):
            raise ValueError(f"{label} row {idx} columns differ: {set(a) ^ set(b)}")
        for k, v in a.items():
            target = "" if v is None else str(v)
            if b[k] == target:
                continue
            if isinstance(v, (float, np.floating)) and math.isclose(
                float(v), float(b[k]), rel_tol=1.0e-11, abs_tol=1.0e-14
            ):
                continue
            raise ValueError(f"{label} row {idx} column {k}: computed {v!r} != saved {b[k]!r}")


def _check_csv_file(saved_path, computed_rows, label=None):
    saved_path = Path(saved_path)
    if not saved_path.is_file():
        raise FileNotFoundError(f"missing expected summary CSV {saved_path}")
    _check_csv_rows(read_csv(saved_path), computed_rows, label or saved_path.name)


def _check_paired_by_semantic_key(saved_rows, computed_rows, label):
    """Compare full paired contrast tables by semantic contrast key and direction."""
    key_cols = (
        "case",
        "comparison",
        "strategy",
        "model",
        "method",
        "base_strategy",
        "base_model",
        "base_method",
    )
    if len(computed_rows) != len(saved_rows):
        raise ValueError(f"{label}: expected {len(computed_rows)} rows, found {len(saved_rows)}")

    def index_by_key(rows, src):
        out = {}
        for r in rows:
            key = tuple(str(r[c]) for c in key_cols)
            if key in out:
                raise ValueError(f"duplicate semantic key {key} in {src}")
            out[key] = r
        return out

    comp_map = index_by_key(computed_rows, f"computed {label}")
    save_map = index_by_key(saved_rows, f"saved {label}")
    if set(comp_map) != set(save_map):
        diff = sorted(set(comp_map) ^ set(save_map))[:5]
        raise ValueError(f"{label} semantic keys differ (sample: {diff})")
    ordered_saved = [save_map[k] for k in comp_map]
    ordered_comp = [comp_map[k] for k in comp_map]
    _check_csv_rows(ordered_saved, ordered_comp, label)


def _legacy_metric_row(r):
    out = dict(r)
    out["strategy"] = _CANONICAL_TO_LEGACY_POLICY[out.pop("policy")]
    out["model"] = _CANONICAL_TO_LEGACY_MODEL[out["model"]]
    out["method"] = _CANONICAL_TO_LEGACY_METHOD[out["method"]]
    out["positive_floor"] = out.pop("positive_bound")
    return out


def _legacy_paired_row(r):
    out = dict(r)
    out["strategy"] = _CANONICAL_TO_LEGACY_POLICY[out.pop("policy")]
    out["base_strategy"] = _CANONICAL_TO_LEGACY_POLICY[out.pop("base_policy")]
    out["model"] = _CANONICAL_TO_LEGACY_MODEL[out["model"]]
    out["base_model"] = _CANONICAL_TO_LEGACY_MODEL[out["base_model"]]
    out["method"] = _CANONICAL_TO_LEGACY_METHOD[out["method"]]
    out["base_method"] = _CANONICAL_TO_LEGACY_METHOD[out["base_method"]]
    if out["comparison"] == "expand_vs_alternative":
        out["comparison"] = "expand4_vs_alternative"
    return out


def _legacy_comparison_row(r):
    out = dict(r)
    m_part, rest = out["group"].split("_vs_", 1)
    bm_part, bmeth_part = rest.rsplit("_", 1)
    out["group"] = (
        f"{_CANONICAL_TO_LEGACY_METHOD[m_part]}_vs_"
        f"{_CANONICAL_TO_LEGACY_MODEL[bm_part]}_{_CANONICAL_TO_LEGACY_METHOD[bmeth_part]}"
    )
    return out


def _legacy_interaction_row(r):
    out = dict(r)
    out["strategy"] = _CANONICAL_TO_LEGACY_POLICY[out.pop("policy")]
    out["raw_Lite_narrower"] = out.pop("raw_rational_narrower")
    out["expanded_Lite_upper_higher"] = out.pop("expanded_rational_upper_higher")
    out["Lite_flag_only_count"] = out.pop("rational_flag_only_count")
    out["Lite_flag_only_contribution"] = out.pop("rational_flag_only_contribution")
    return out


def _legacy_xl_primary_row(r):
    out = dict(r)
    out["strategy"] = _CANONICAL_TO_LEGACY_POLICY[out.pop("policy")]
    return out


def verify_endpoints_and_decisions(case_record):
    """Independently rebuild all 2 x 5 x 4 interval endpoints and check rtol=5e-13, atol=5e-14 plus decisions."""
    a = case_record.arrays
    rebuilt = paired.build_endpoints(a, case_record.config["m"])["endpoints"]
    original = a["endpoints"]
    np.testing.assert_allclose(rebuilt, original, rtol=5e-13, atol=5e-14)

    def decisions(ends):
        lower, upper = ends[..., 0], ends[..., 1]
        low, high = case_record.reference
        hits = (lower <= low) & (high <= upper)
        point = a["trace"][:, None, None, None]
        if not ((lower <= point) & (point <= upper)).all():
            raise ArithmeticError("point estimate outside interval")
        if not np.array_equal(hits, (lower <= high) & (low <= upper)):
            raise ArithmeticError("ambiguous hit on trace enclosure")
        flags = a["bound"][:, :, None] > upper[..., 0]
        return flags, hits, hits & ~hits[..., :1]

    for before, after in zip(decisions(original), decisions(rebuilt), strict=True):
        np.testing.assert_array_equal(before, after)


def verify_weak_tail_archive(res_root):
    """Recount the 2,048 archived weak-tail observations against projector_interval.csv."""
    cfg = json.loads((CONFIG_DIR / "projector_interval.json").read_bytes())
    m, n, q = cfg["m"], cfg["n"], cfg["normal_quantile"]
    D = n - m + 2
    cm = 2 / m * (1 + (m - 1) * (D + 3) / (4 * D))
    tm = 2 / (2 + q * q * cm + np.sqrt((2 + q * q * cm) ** 2 - 4))
    with np.load(res_root / "weak_tail.npz", allow_pickle=False) as data:
        T, L = data["TL"].T
        truth = float(data["truth"])
    u_miss, l_miss = T + q * np.sqrt(L) < truth, T - q * np.sqrt(L) > truth
    row = weak_tail.event_counts("historical_weak_tail", u_miss, l_miss, ~u_miss & ~l_miss, T - (m - 1) < tm)
    saved = next(r for r in read_csv(res_root / "projector_interval.csv") if r["case"] == "historical_weak_tail")
    if {k: str(v) for k, v in row.items()} != saved:
        raise ValueError("weak_tail.npz recount differs from projector_interval.csv")
    print(f"Recounted {len(T):,} archived weak-tail observations.")


def _audit_study_tree(study_dir, *, deep=False, probes="native", require_complete=False):
    study_dir = Path(study_dir)
    inv, status, _ = exp_records.inspect_study_directory(
        study_dir,
        allow_legacy=False,
        require_complete=require_complete,
        require_status=True,
        check_status_counts=True,
    )
    plan = inv.plan
    study_id = inv.study_id
    if inv.completed == 0 or inv.block_count == 0:
        raise ValueError(f"study {study_id} contains zero completed blocks")

    witnesses_checked = 0
    probes_checked = 0
    for c in plan["cases"]:
        for b in inv.case_blocks.get(c["name"], []):
            nw, np_chk = certificates.audit_block(
                c,
                b,
                plan["seed"],
                deep=deep,
                probes=probes,
                require_witness_grams=True,
                allow_legacy=False,
            )
            witnesses_checked += nw
            probes_checked += np_chk
        if c["name"] in inv.case_records:
            verify_endpoints_and_decisions(inv.case_records[c["name"]])

    summary = statistics.summarize_study(plan["cases"], inv.case_blocks, inv.case_records)
    measured_unconv = sum(r["unconverged"] for r in summary.timing)
    if status.get("unconverged") != measured_unconv:
        raise ValueError(f"status.json unconverged={status.get('unconverged')} != measured {measured_unconv}")

    reserved_csv_set = {f"{name}.csv" for name in statistics.SUMMARY_TABLE_NAMES}
    expected_tables = summary.expected_tables()
    expected_csv_set = {f"{name}.csv" for name in expected_tables}
    actual_csv_set = {p.name for p in study_dir.glob("*.csv") if p.is_file()}
    missing_csv = sorted(expected_csv_set - actual_csv_set)
    stale_reserved = sorted((reserved_csv_set - expected_csv_set) & actual_csv_set)
    if missing_csv or stale_reserved:
        raise ValueError(
            f"summary CSV inventory mismatch in {study_dir}: missing={missing_csv}, stale={stale_reserved}"
        )

    for name, rows in expected_tables.items():
        csv_path = study_dir / f"{name}.csv"
        if name == "paired":
            saved_rows = read_csv(csv_path)
            _check_csv_rows(saved_rows, rows, "paired.csv")
        else:
            _check_csv_file(csv_path, rows, f"{name}.csv")

    state_label = "COMPLETE" if inv.complete else "PARTIAL"
    probe_label = "skipped" if probes == "stored" else f"{probes_checked:,} {probes}"
    print(
        f"Verified {state_label} study {study_id}: "
        f"{inv.block_count}/{inv.expected_blocks} blocks, "
        f"{inv.completed:,}/{inv.expected:,} sketches, "
        f"{witnesses_checked:,} recomputed Gram certificates, "
        f"{probe_label} probes, "
        f"{len(expected_tables)} CSV tables (deep={deep})."
    )
    return summary, inv


def verify_study_directory(study_path, *, deep=False, probes="native"):
    """Audit a candidate study directory or exported study ZIP archive."""
    study_path = Path(study_path)
    if study_path.is_file() and study_path.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            with zipfile.ZipFile(study_path) as zf:
                zf.extractall(tmp_dir)
            return _audit_study_tree(tmp_dir, deep=deep, probes=probes)[0]
    if not study_path.is_dir():
        raise FileNotFoundError(f"study directory not found: {study_path}")
    return _audit_study_tree(study_path, deep=deep, probes=probes)[0]


def _check_paper(summary, res_root, manuscript):
    from paper.build import FILENAMES, check_manuscript, render_all

    blocks_tex, _, _ = render_all(summary, risk_dir=res_root)
    for key, text in blocks_tex.items():
        saved_tex = (res_root / "paper" / FILENAMES[key]).read_text(encoding="utf-8").strip()
        if saved_tex != text.strip():
            raise ValueError(f"generated TeX fragment differs from results/paper/{FILENAMES[key]}")
    print(f"Matched all {len(blocks_tex)} archived TeX table and figure fragments.")
    if manuscript is not None:
        check_manuscript(blocks_tex, Path(manuscript))


def verify_results(root, *, manuscript=None, deep=False, probes="fdlibm"):
    """Check the A100 study and the separate CPU experiments used in the paper."""
    from paper.tables import million_timings

    summary, inv = _audit_study_tree(
        root / "paired", deep=deep, probes=probes, require_complete=True
    )
    if inv.plan["profile"] != "FULL":
        raise ValueError("The published results require a FULL study.")
    bounds.verify_all_bounds(csv_output=False)
    verify_weak_tail_archive(root)

    # The supplementary CPU probes were drawn on Windows.
    cpu_mode = "native" if sys.platform == "win32" and probes != "stored" else "stored"
    followup.compare_directory(root / "followup", check=True, probes=cpu_mode)
    _check_paper(summary, root, manuscript)
    scores = [row for rec in inv.case_records.values() for row in certificates.independent_score_audit(rec)]
    timings = list(million_timings(inv.case_records))
    _check_csv_file(root / "paper" / "score_decomposition.csv", scores)
    _check_csv_file(root / "paper" / "million_timing.csv", timings)
    print(f"Matched {len(scores)} score decompositions and {len(timings)} timing summaries.")
    return summary


def verify_historical_results(res_root=None, *, archive=None, manuscript=None):
    """Check the previous compact archive and its optional original FULL ZIP."""
    from paper.tables import heterogeneity_rows, heterogeneity_summary_rows

    bounds.verify_all_bounds(csv_output=False)
    res_root = Path(res_root) if res_root is not None else results_dir()
    frozen = records.default_paired_dir(res_root)

    plan, _ = records.read_study_plan(frozen)
    status = json.loads((frozen / "status.json").read_bytes())
    plan_digest = hashlib.sha256((frozen / "plan.json").read_bytes()).hexdigest()
    if status["study"] != "FULL-" + plan_digest[:16]:
        raise ValueError("historical plan.json digest mismatch")

    if "sources" in plan:
        for name in ("digits.npz", "uci_wine_white.npz"):
            key = f"data/{name}" if f"data/{name}" in plan["sources"] else name
            if hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest() != plan["sources"][key]:
                raise ValueError(f"packaged dataset {name} differs from historical plan")

    stripped_cases = [{k: v for k, v in c.items() if k not in ("ref", "factor_sha256")} for c in plan["cases"]]
    template = design.study_plan("FULL")
    if stripped_cases != template["cases"] or plan["seed"] != template["seed"]:
        raise ValueError("FULL case design or seed differs from historical archive")
    print(f"Matched {status['study']} plan and inputs across all {len(plan['cases'])} configurations.")

    verify_weak_tail_archive(res_root)
    n_wit, _ = certificates.verify_sampled_witnesses(res_root)
    print(
        f"Verified {n_wit} sampled Gram witness certificates (sketch ID 0 x 3 shifts across 26 cases; "
        "non-initial Gram matrices are omitted in the compact archive)."
    )

    inv = exp_records.collect_study_blocks(
        plan,
        frozen,
        allow_legacy=True,
        require_witnesses=False,
        require_complete=True,
    )
    xl_audit_rows = []
    for cfg in plan["cases"]:
        rec = inv.case_records[cfg["name"]]
        verify_endpoints_and_decisions(rec)
        xl_audit_rows.extend(certificates.independent_score_audit(rec))
    print(
        f"Recomputed all 2 x 5 x 4 interval endpoints, decisions, and exact integer Winkler gains across "
        f"{inv.block_count} blocks and {inv.completed:,} paired observations."
    )

    summary = statistics.summarize_study(plan["cases"], inv.case_blocks, inv.case_records)
    is_legacy = "strategies" in plan
    for path, rows in [
        (frozen / "metrics.csv", [_legacy_metric_row(r) for r in summary.metrics] if is_legacy else summary.metrics),
        (frozen / "primary.csv", [_legacy_paired_row(r) for r in summary.primary] if is_legacy else summary.primary),
        (
            frozen.parent / "posthoc_comparison.csv",
            [_legacy_comparison_row(r) for r in summary.comparisons] if is_legacy else summary.comparisons,
        ),
        (
            frozen.parent / "posthoc_Lw.csv",
            [_legacy_interaction_row(r) for r in summary.interactions] if is_legacy else summary.interactions,
        ),
        (
            res_root / "xl_primary.csv",
            [_legacy_xl_primary_row(r) for r in xl_audit_rows] if is_legacy else xl_audit_rows,
        ),
    ]:
        _check_csv_file(path, rows, path.name)
        print(f"Matched {len(rows):,} rows in {path.name}.")

    followup.compare_directory(res_root / "xl_followup", check=True, probes="native")

    _check_paper(summary, res_root, manuscript)
    het_rows = heterogeneity_rows(summary, inv.case_records)
    het_sum = {r["contrast"]: r for r in heterogeneity_summary_rows(het_rows)}
    rl = het_sum["rational_vs_leading"]
    witness_rows = sum(1 for r in summary.paired if r["comparison"] == "witness")
    print(
        f"Recomputed full paired table ({len(summary.paired):,} rows, including {witness_rows} witness contrasts) "
        f"and Section 6.2 heterogeneity summary (|rel| median={rl['median_abs_rel_pct']:.2f}%, "
        f">5%={rl['abs_rel_gt_5pct']}/26, reversals={rl['raw_to_expand_reversals']}/26)."
    )

    if archive is not None:
        info = certificates.match_full_archive(archive, res_root)
        with zipfile.ZipFile(archive) as zf:
            if "paired.csv" not in zf.namelist():
                raise ValueError(f"paired.csv missing from {archive}")
            archived_paired = list(csv.DictReader(io.StringIO(zf.read("paired.csv").decode("utf-8-sig"))))
        mapped_paired = [_legacy_paired_row(r) for r in summary.paired] if is_legacy else summary.paired
        _check_paired_by_semantic_key(archived_paired, mapped_paired, "FULL.zip:paired.csv")
        print(
            f"Verified FULL archive SHA-256, matched {info['arrays']:,} arrays across "
            f"{info['blocks']} blocks and {info['rows']:,} observations, and matched all "
            f"{len(mapped_paired):,} rows in FULL.zip:paired.csv."
        )
    else:
        print("Note: Pass --archive <FULL.zip> to verify all 12,672 full-archive arrays and FULL.zip:paired.csv.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, help="Extracted results directory.")
    parser.add_argument("--study-dir", type=Path, help="Audit a specific candidate study directory or ZIP.")
    parser.add_argument("--deep", action="store_true", help="Audit every witness and probe in --study-dir.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--fdlibm",
        dest="probes",
        action="store_const",
        const="fdlibm",
        help="Use Linux glibc fdlibm tail rounding when regenerating probes.",
    )
    mode.add_argument(
        "--stored-only",
        dest="probes",
        action="store_const",
        const="stored",
        help="Skip probe regeneration in --study-dir and audit stored arrays/certificates only.",
    )
    parser.add_argument("--archive", type=Path, help="Compare earlier compact records against their original FULL ZIP.")
    parser.add_argument("--check-tex", type=Path, help="Verify the 6 marked data blocks in manuscript.tex.")
    args = parser.parse_args()

    root = args.results_dir or results_dir()
    if args.study_dir is not None:
        summary = verify_study_directory(args.study_dir, deep=args.deep, probes=args.probes or "native")
        if args.check_tex:
            from paper.build import check_manuscript, render_all
            check_manuscript(render_all(summary, risk_dir=root)[0], args.check_tex)
    elif (root / "paired").is_dir():
        if args.archive:
            parser.error("--archive is for the earlier compact format. Use --study-dir for a run ZIP.")
        verify_results(root, manuscript=args.check_tex, deep=args.deep, probes=args.probes or "fdlibm")
    else:
        verify_historical_results(root, archive=args.archive, manuscript=args.check_tex)


if __name__ == "__main__":
    main()
