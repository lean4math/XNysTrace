# XNysTrace

Code and experiments for *Single-sketch variance estimation and one-sided interval repair for normalized XNysTrace* by Zhuo Sun.

Given Gaussian probes $G$ and an approximate operator image $\widetilde Y \approx AG$, the estimator uses three small Gram matrices to estimate the trace and its variance. The same sketch supplies a lower bound on the trace. If that bound exceeds the lower endpoint, the interval can move even when the upper endpoint has raised no flag.

## Try the estimator

Run the commands from the directory containing `run_study.py`. We used Python 3.13. The estimator needs NumPy alone. The experiments and figures also use SciPy and Matplotlib.

```sh
python -m pip install -r requirements.txt
python example.py
python -m unittest discover
```

For a diagonal operator with trace 240, the first 16 entries of each probe are multiplied by 8.

```python
import numpy as np
from xnystrace import certify_and_repair, estimate

G = np.random.default_rng(42).standard_normal((128, 12))
Y = G.copy()
Y[:16] *= 8.0

raw = estimate(G, Y, alpha=0.05)
out = certify_and_repair(raw, dg=0.0, dy=0.0, policy="three", method="expand")
print(raw.trace, raw.variance, raw.interval)
print(out.bound, out.flag, out.interval)
```

Here the products are exact in binary64, so both error budgets are zero. For an iterative solver, `dy` must account for the error in the operator image. See the [Ridge implementation](experiments/operators/ridge.py) for an example.

## Reproduce the paper on a CPU

Download [XNysTrace-Results.zip](https://github.com/lean4math/XNysTrace/releases/download/paper/XNysTrace-Results.zip) and place it next to the repository directory. From inside the repository, run

```sh
python -m zipfile -e ../XNysTrace-Results.zip .
python -m paper.build
python -m verification.reproduce
```

The first command creates `results/`. If you already extracted the archive elsewhere, set `XNYSTRACE_RESULTS` to the directory containing `paired/` and `followup/`. The [verification guide](verification/README.md) gives examples for both shells.

The build reads the original records and writes tables, TeX fragments and figures to `build/paper/`. To inspect the numbers immediately, open `results/paper/preview.pdf`. The A100 study is `FULL-a69504a682311f0d` (26 configurations, 47,872 sketches). The zero-shift risk studies and the seven-case CPU replication use separate samples.

To follow three sketches behind one row of Appendix I, run

```sh
python -m verification.records wine_m11_b30 --ids 1 43 206
```

The output identifies the block, row, certified bound, original and expanded endpoints for each sketch. In this Wine configuration, expansion recovers 631 missed intervals, including 12 without a flag.

## From the paper to the code

| Paper | Implementation | Output in `build/paper/` |
| --- | --- | --- |
| Section 2 and Algorithm 1 | [Leave-one-out terms and variance estimates](xnystrace/estimators.py) | |
| Section 3 and Table 1 | [Projector experiments](experiments/projectors.py) | `table1.csv` |
| Section 4 and Appendix F | [Miss bounds](verification/bounds.py), [weak-tail experiment](experiments/weak_tail.py) | `appendix_F.tex` |
| Section 5, Algorithm 2 and Figure 1 | [Gram certificates](xnystrace/certificates.py), [interval updates](xnystrace/intervals.py), [recovery regions](paper/recovery.tex) | `figure1.tex` |
| Table 2 | [Two independent streams](experiments/nonprojectors.py) | `table2.csv` |
| Table 3 and Section 6.2 | [Paired contrasts](experiments/statistics.py), [summary tables](paper/tables.py) | `table3.csv`, `section6_heterogeneity.csv`, `section6_heterogeneity_summary.csv` |
| Section 6.2, million-dimensional cases | [Per-sketch timings](experiments/paired.py) | `million_timing.csv` |
| Figure 2 | [Wine and Ridge panels](paper/figures.py) | `figure2.pdf`, `figure2.tex` |
| Appendices H and I | [Operators](experiments/operators/), [study design](experiments/design.py), [score components](verification/certificates.py) | `appendix_I.csv`, `score_decomposition.csv` |

## New experiments

```sh
python run_study.py SMOKE --zip
python -m experiments.projectors
python -m experiments.projectors --spectra
python -m experiments.nonprojectors --workers 2
python -m experiments.weak_tail
python -m experiments.followup --workers 2
```

`SMOKE` and `PILOT` run on a CPU. `QUICK` and `FULL` use a CUDA GPU with CuPy. In Colab, open [colab.ipynb](colab.ipynb), upload `XNysTrace.zip` in the Files pane, and select a profile. For the paper run select `FULL`. The notebook records the GPU model in `environment.json`.

For a local GPU run, install CuPy for the installed CUDA version and run `python run_study.py FULL --zip`. A repeat of the same command resumes the study from `build/studies/`. Use `--output DIR` to choose a different parent directory. With the published configuration, the paper build for a fresh run is

```sh
python -m paper.build --paired-dir build/studies/FULL-a69504a682311f0d --risk-dir build/experiments --out build/new_paper
```

The directory name comes from the study plan. If it differs, use the path printed by the runner. To use the archived zero-shift tables, omit `--risk-dir`.

## Numerical inputs

`estimate(G, Y, *, alpha=0.05)` takes finite binary64 arrays of shape `(n, m)`, with `2 <= m < n <= 2**30`. The target operator is symmetric positive semidefinite. The input magnitude limit is $2^{400}$. The estimator accepts rapidly decaying spectra. A zero or subnormal image Gram trace, or an underflow that erases a positive moment or variance, raises `ArithmeticError`. A genuine zero moment gives a singleton interval. A failed Cholesky factorization of the probe Gram matrix raises `numpy.linalg.LinAlgError`.

For `certify_and_repair(raw, *, dg, dy, policy="three", method="expand")`, the supplied budgets bound $\|\widetilde G-G\|_F$ and $\|\widetilde Y-AG\|_F$. The certificate accounts separately for Gram rounding. The dot-product bound requires nonzero input magnitudes of at least $2^{-400}$. If certification fails, the result retains the original interval with `certified=False`. Exact dyadic arithmetic on the CPU costs $O(m^3)$ big-integer operations per witness.

For an independently established lower bound, call `repair(trace, lower, upper, bound, *, method="cut", alpha=0.05)`. Methods are `cut`, `move` and `expand`. With a valid bound, repair preserves hits and cannot increase the Winkler score for $\alpha\le 1/2$. Empirical coverage can still fall below the nominal level.

## Data

The [data notes](data/README.md) give the original UCI citations, licenses and preprocessing for Wine Quality and Optical Recognition of Handwritten Digits. The grid and elliptic operators are generated from their configuration parameters.

## License

The XNysTrace code is distributed under the [BSD 3-Clause License](LICENSE).

The two [UCI datasets](data/README.md) are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The `fdlibm` code adapted in [experiments/replay.py](experiments/replay.py) retains the copyright and permission notice from Sun Microsystems.
