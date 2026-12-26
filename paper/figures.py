"""Figure 2 builders: standalone Matplotlib vector PDF and native LaTeX picture export."""

from pathlib import Path

from .tables import case_label

FIGURE2_CASES = (
    "wine_m10_b30",
    "wine_m11_b30",
    "wine_m12_b30",
    "wine_m11_b20",
    "ridge_e4",
    "ridge_e6",
    "ridge_e11",
)

_COLOR_RAW = "#CC6600"
_COLOR_REP = "#006E6A"
_COLOR_INK = "#152F48"
_COLOR_DIM = "#496376"
_COLOR_GRID = "#D8E0E7"


def plot_figure2_pdf(rows_by_case, out_path):
    """Render Figure 2 (coverage with 95% Wilson whiskers and relative width) as a vector PDF."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    missing = [c for c in FIGURE2_CASES if c not in rows_by_case]
    if missing:
        raise KeyError(f"Figure 2 requires all seven Wine/Ridge cases; missing {missing}")

    y_centers = [6.35, 5.35, 4.35, 3.35, 2.0, 1.0, 0.0]
    y_sep = 2.675
    offsets = {"raw": 0.165, "repaired": -0.165}

    rc = {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "mathtext.fontset": "cm",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.edgecolor": _COLOR_DIM,
        "axes.linewidth": 0.8,
        "xtick.color": _COLOR_INK,
        "ytick.color": _COLOR_INK,
    }

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(rc):
        fig, (ax_cov, ax_wid) = plt.subplots(
            1,
            2,
            figsize=(6.8, 3.55),
            sharey=True,
            gridspec_kw={"width_ratios": [1.0, 1.06], "wspace": 0.11},
        )

        for ax in (ax_cov, ax_wid):
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.axhline(y_sep, color=_COLOR_DIM, linewidth=0.6, alpha=0.45, zorder=1)
            ax.tick_params(axis="x", labelsize=8.5, length=3.0, width=0.7)

        for x_tick in (80, 85, 90, 100):
            ax_cov.axvline(x_tick, color=_COLOR_GRID, linewidth=0.65, zorder=0)
        ax_cov.axvline(95.0, color=_COLOR_DIM, linestyle=(0, (4.0, 2.5)), linewidth=1.05, zorder=1)

        for x_tick in range(0, 26, 5):
            ax_wid.axvline(x_tick, color=_COLOR_GRID, linewidth=0.65, zorder=0)

        for yc, case_name in zip(y_centers, FIGURE2_CASES):
            row = rows_by_case[case_name]
            for tag, color, mfc in (
                ("raw", _COLOR_RAW, "white"),
                ("repaired", _COLOR_REP, _COLOR_REP),
            ):
                yy = yc + offsets[tag]
                cov = 100.0 * float(row[f"{tag}_coverage_lo"])
                w_lo = 100.0 * float(row[f"{tag}_wilson_lo"])
                w_hi = 100.0 * float(row[f"{tag}_wilson_hi"])
                wid = 100.0 * float(row[f"{tag}_width"])

                ax_cov.errorbar(
                    cov,
                    yy,
                    xerr=[[max(0.0, cov - w_lo)], [max(0.0, w_hi - cov)]],
                    fmt="s",
                    markersize=4.8,
                    markerfacecolor=mfc,
                    markeredgecolor=color,
                    markeredgewidth=1.25,
                    ecolor=color,
                    elinewidth=1.1,
                    capsize=2.6,
                    capthick=0.95,
                    zorder=3,
                )

                ax_wid.hlines(yy, 0.0, wid, colors=color, linewidth=1.55, zorder=2)
                ax_wid.plot(
                    wid,
                    yy,
                    marker="s",
                    markersize=4.8,
                    markerfacecolor=mfc,
                    markeredgecolor=color,
                    markeredgewidth=1.25,
                    zorder=3,
                )

        ax_cov.set_xlim(79.4, 100.6)
        ax_cov.set_xticks([80, 85, 90, 95, 100])
        ax_cov.set_title("(a) Coverage (%)", loc="left", fontsize=9.5, fontweight="bold", color=_COLOR_INK, pad=8)

        ax_wid.set_xlim(0.0, 26.2)
        ax_wid.set_xticks([0, 5, 10, 15, 20, 25])
        ax_wid.set_title(
            "(b) Mean width / trace (%)", loc="left", fontsize=9.5, fontweight="bold", color=_COLOR_INK, pad=8
        )

        ax_cov.set_ylim(-0.62, 6.95)
        ax_cov.set_yticks(y_centers)
        ax_cov.set_yticklabels([f"${case_label(c)}$" for c in FIGURE2_CASES], fontsize=9.5)
        ax_cov.tick_params(axis="y", length=0, pad=5)
        ax_wid.tick_params(axis="y", left=False)

        handles = [
            Line2D(
                [0], [0], color=_COLOR_RAW, lw=1.1, marker="s", markersize=5.0,
                markerfacecolor="white", markeredgecolor=_COLOR_RAW, markeredgewidth=1.25,
                label="Raw Rational",
            ),
            Line2D(
                [0], [0], color=_COLOR_REP, lw=1.1, marker="s", markersize=5.0,
                markerfacecolor=_COLOR_REP, markeredgecolor=_COLOR_REP, markeredgewidth=1.25,
                label="Rational with expand",
            ),
            Line2D(
                [0], [0], color=_COLOR_DIM, lw=1.05, linestyle=(0, (4.0, 2.5)),
                label="Nominal coverage (95%)",
            ),
        ]
        fig.legend(
            handles=handles,
            loc="lower center",
            ncol=3,
            frameon=False,
            fontsize=8.6,
            handlelength=1.8,
            columnspacing=1.8,
            bbox_to_anchor=(0.52, 0.005),
        )
        fig.subplots_adjust(left=0.105, right=0.985, top=0.885, bottom=0.175)
        fig.savefig(out_path, format="pdf")
        plt.close(fig)
    return out_path


def figure2_tex(rows_by_case):
    """Native LaTeX picture export retained for manuscript block verification."""
    out = [r"\setlength{\unitlength}{1pt}\begin{picture}(440,226)"]

    def put(x, y, body):
        out.append(rf"\put({x:.2f},{y:.2f})" + "{" + body + "}")

    def label(x, y, body, anchor=""):
        put(x, y, r"\makebox(0,0)[" + anchor + "]{" + body + "}")

    def bar(x, y, w, h, col):
        put(x, y, r"\color{" + col + "}" + rf"\rule{{{w:.2f}pt}}{{{h:.2f}pt}}")

    colors = ["orange!80!black", "sea"]

    def point(x, y, j):
        bar(x - 2.5, y - 2.5, 5, 5, colors[j])
        if j == 0:
            bar(x - 1.4, y - 1.4, 2.8, 2.8, "white")

    for i, (origin, width, minimum, maximum, step, title) in enumerate(
        [
            (50, 166, 80, 100, 5, r"(a) Coverage (\%)"),
            (254, 180, 0, 26, 5, r"(b) Mean width / trace (\%)"),
        ]
    ):

        def pos(v):
            assert minimum <= v <= maximum
            return origin + (v - minimum) * width / (maximum - minimum)

        label(origin, 217, r"\small\sffamily\bfseries\color{ink}" + title, "l")
        for v in range(minimum, maximum + 1, step):
            if (i, v) == (0, 95):
                for y in range(42, 202, 5):
                    bar(pos(v), y, 0.8, 3, "dimmed")
            else:
                bar(pos(v), 42, 0.45, 160, "dimmed!28")
            label(pos(v), 32, r"\scriptsize\sffamily " + str(v))
        bar(origin, 42, width, 0.6, "dimmed")
        bar(origin, 111, width, 0.45, "dimmed!38")
        for k, c in enumerate(FIGURE2_CASES):
            y = 191 - 22 * k - (7 if k > 3 else 0)
            if i == 0:
                label(1, y, "$" + case_label(c) + "$", "l")
            row = rows_by_case[c]
            for j, tag in enumerate(("raw", "repaired")):
                yy = y + 3.5 - 7 * j
                if i == 0:
                    a, x, b = (
                        pos(100 * float(row[tag + "_" + s]))
                        for s in ("wilson_lo", "coverage_lo", "wilson_hi")
                    )
                    bar(a, yy - 0.5, b - a, 1, colors[j])
                    for end in (a, b):
                        bar(end, yy - 2, 0.7, 4, colors[j])
                else:
                    x = pos(100 * float(row[tag + "_width"]))
                    bar(origin, yy - 0.65, x - origin, 1.3, colors[j])
                point(x, yy, j)
    for j, (x, t) in enumerate([(53, "Raw Rational"), (155, "Rational with expand")]):
        point(x, 9, j)
        label(x + 8, 9, r"\small\sffamily " + t, "l")
    for x in range(300, 320, 5):
        bar(x, 9, 3, 0.8, "dimmed")
    label(325, 9, r"\small\sffamily Nominal coverage", "l")
    out.append(r"\end{picture}")
    return "\n".join(out)
