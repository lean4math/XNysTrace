"""Generate manuscript CSV tables, Section 6.2 heterogeneity summaries, LaTeX fragments, and Figure 2 PDF."""

import argparse
from difflib import unified_diff
from pathlib import Path

from experiments import records, statistics
from experiments.operators.common import BUILD_DIR, results_dir
from experiments.sampling import read_csv, write_csv

from verification.certificates import independent_score_audit

from .figures import FIGURE2_CASES, figure2_tex, plot_figure2_pdf
from .tables import (
    appendix_tex,
    baseline_rows,
    configuration_rows,
    format_heterogeneity_report,
    heterogeneity_rows,
    heterogeneity_summary_rows,
    layers_tex,
    million_timings,
    miss_bounds,
    nonprojector_rows,
    risk_rows,
    table1_rows,
    validate_risk_tables,
)

FILENAMES = {
    "AUTO RISK": "table1.tex",
    "AUTO NONPROJ": "table2.tex",
    "AUTO LAYERS": "table3.tex",
    "AUTO GRID": "appendix_I.tex",
    "AUTO FIGURE": "figure2.tex",
    "MISS BOUNDS": "appendix_F.tex",
}

REQUIRED_RISK_CSVS = ("projector_baselines.csv", "nonprojector_risk.csv")


def _resolve_risk_dir(risk_dir=None):
    """Resolve one consistent directory containing both zero-shift risk CSV files."""
    if risk_dir is not None:
        chosen = Path(risk_dir).resolve()
    else:
        res = results_dir()
        fresh = (BUILD_DIR / "experiments").resolve()
        if all((res / f).is_file() for f in REQUIRED_RISK_CSVS):
            chosen = res
        elif all((fresh / f).is_file() for f in REQUIRED_RISK_CSVS):
            chosen = fresh
        else:
            chosen = res
    missing = [f for f in REQUIRED_RISK_CSVS if not (chosen / f).is_file()]
    if missing:
        raise FileNotFoundError(
            f"risk CSV directory {chosen} is missing {missing}; do not mix partial risk outputs"
        )
    return chosen


def load_paired_study(paired_dir=None):
    """Validate ownership, environment, and block completeness for a paired study, then summarize."""
    inv, _, _ = records.inspect_study_directory(
        paired_dir,
        allow_legacy=True,
        require_complete=True,
        summary_only=True,
    )
    summary = statistics.summarize_study(inv.plan["cases"], inv.case_blocks, inv.case_records)
    return summary, inv.case_records, inv.directory


def load_paired_summary(paired_dir=None):
    """Return only the PairedSummary for a complete paired study directory."""
    summary, _, _ = load_paired_study(paired_dir)
    return summary


def _load_validated_risk_tables(risk_dir=None):
    r_dir = _resolve_risk_dir(risk_dir)
    proj_rows = read_csv(r_dir / "projector_baselines.csv")
    nonproj_rows = read_csv(r_dir / "nonprojector_risk.csv")
    validate_risk_tables(proj_rows, nonproj_rows)
    return r_dir, proj_rows, nonproj_rows


def render_all(summary, risk_dir=None, *, risk_tables=None):
    """Render all six TeX fragments and tabular summaries without modifying any manuscript file."""
    _, proj_rows, nonproj_rows = risk_tables or _load_validated_risk_tables(risk_dir)
    rows = configuration_rows(summary)
    layers = baseline_rows(summary)
    by_case = {r["case"]: r for r in rows}
    blocks = {
        "AUTO RISK": risk_rows(proj_rows),
        "AUTO NONPROJ": nonprojector_rows(nonproj_rows),
        "AUTO LAYERS": layers_tex(layers),
        "AUTO GRID": appendix_tex(rows),
        "AUTO FIGURE": figure2_tex(by_case),
        "MISS BOUNDS": miss_bounds(),
    }
    return blocks, layers, rows


def check_manuscript(blocks, source):
    """Verify that the six marked data blocks inside a manuscript TeX file match rendered values."""
    source = Path(source)
    text = source.read_text(encoding="utf-8-sig")
    for key, block in blocks.items():
        first, last = f"% BEGIN {key}", f"% END {key}"
        if first not in text or last not in text:
            raise ValueError(f"missing {key} markers in {source}")
        saved = text.split(first, 1)[1].split(last, 1)[0].strip()
        if saved != block.strip():
            diff = unified_diff(saved.splitlines(), block.strip().splitlines(), n=1, lineterm="")
            raise ValueError(f"{key} mismatch:\n" + "\n".join(diff))
    print(f"Matched all six marked numerical and figure blocks in {source.name}.")


def build_paper(
    out_dir,
    *,
    paired_dir=None,
    risk_dir=None,
    manuscript=None,
    summary=None,
    case_records=None,
    write_pdf=True,
):
    """Write CSV tables, Section 6.2 heterogeneity outputs, TeX fragments, and Figure 2 vector PDF."""
    out_dir = Path(out_dir)
    r_dir, proj_rows, nonproj_rows = _load_validated_risk_tables(risk_dir)
    resolved_paired = None
    if summary is None or case_records is None:
        loaded_summary, loaded_records, resolved_paired = load_paired_study(paired_dir)
        if summary is None:
            summary = loaded_summary
        if case_records is None:
            case_records = loaded_records

    if resolved_paired is not None:
        print(f"Paired study input : {resolved_paired}")
    print(f"Zero-shift risk dir: {r_dir}")

    blocks, layers, rows = render_all(summary, risk_tables=(r_dir, proj_rows, nonproj_rows))
    het_rows = heterogeneity_rows(summary, case_records)
    het_summary = heterogeneity_summary_rows(het_rows)
    het_report = format_heterogeneity_report(het_rows, het_summary)

    if manuscript is not None:
        check_manuscript(blocks, manuscript)

    out_dir.mkdir(parents=True, exist_ok=True)
    for key, text in blocks.items():
        (out_dir / FILENAMES[key]).write_text(text + "\n", encoding="utf-8")

    here = Path(__file__).parent
    for src_name, dst_name in (("recovery.tex", "figure1.tex"), ("preview.tex", "preview.tex")):
        (out_dir / dst_name).write_bytes((here / src_name).read_bytes())

    write_csv(out_dir / "table1.csv", list(table1_rows(proj_rows)))
    write_csv(out_dir / "table2.csv", nonproj_rows)
    write_csv(out_dir / "table3.csv", layers)
    write_csv(out_dir / "appendix_I.csv", rows)
    timing_rows = list(million_timings(case_records))
    if timing_rows:
        write_csv(out_dir / "million_timing.csv", timing_rows)
    write_csv(out_dir / "score_decomposition.csv", (
        row for rec in case_records.values() for row in independent_score_audit(rec)
    ))
    write_csv(out_dir / "section6_heterogeneity.csv", het_rows)
    write_csv(out_dir / "section6_heterogeneity_summary.csv", het_summary)
    (out_dir / "section6_heterogeneity.txt").write_text(het_report + "\n", encoding="utf-8")

    by_case = {r["case"]: r for r in rows}
    pdf_path = None
    if write_pdf and all(c in by_case for c in FIGURE2_CASES):
        pdf_path = plot_figure2_pdf(by_case, out_dir / "figure2.pdf")

    print(het_report)
    msg = f"Wrote manuscript CSV tables, heterogeneity summaries, and TeX fragments to {out_dir}"
    if pdf_path is not None:
        msg += f" (including {pdf_path.name})"
    print(msg + ".")
    return blocks, layers, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=BUILD_DIR / "paper",
        help="Output directory for generated TeX, CSV, and PDF artifacts.",
    )
    parser.add_argument(
        "--paired-dir",
        type=Path,
        default=None,
        help="Complete paired study directory containing plan.json and all planned blocks/.",
    )
    parser.add_argument(
        "--risk-dir",
        type=Path,
        default=None,
        help="Directory containing both projector_baselines.csv and nonprojector_risk.csv.",
    )
    parser.add_argument(
        "--check-tex",
        type=Path,
        default=None,
        help="Verify against a manuscript TeX file containing the six marked blocks.",
    )
    parser.add_argument(
        "--no-pdf",
        action="store_true",
        help="Skip Matplotlib Figure 2 PDF generation.",
    )
    args = parser.parse_args()
    build_paper(
        args.out,
        paired_dir=args.paired_dir,
        risk_dir=args.risk_dir,
        manuscript=args.check_tex,
        write_pdf=not args.no_pdf,
    )


if __name__ == "__main__":
    main()
