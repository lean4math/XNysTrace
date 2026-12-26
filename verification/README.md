# Checking the numerical results

With Python 3.13 and the two archives, start in the directory containing the ZIP files.

```sh
python -m zipfile -e XNysTrace.zip .
python -m zipfile -e XNysTrace-Results.zip XNysTrace
cd XNysTrace
python -m pip install -r requirements.txt
python -m verification.reproduce
python -m paper.build
```

The repository reads `results/` and writes new outputs under `build/`. To keep the records elsewhere, set the variable below to the extracted directory holding `paired/plan.json`.

```sh
export XNYSTRACE_RESULTS=/path/to/results
```

In PowerShell use

```powershell
$env:XNYSTRACE_RESULTS = (Resolve-Path ..\results).Path
```

## Scope of a check

The standard check recomputes moments, interval endpoints, decisions and all ten summary tables from the 528 blocks. It recomputes the three Gram certificates for the first sketch of each block and regenerates the first Gaussian probe matrix of each configuration. It also checks the exact probability bounds, counts the weak-tail misses, checks the independent CPU replication, and compares six archived TeX fragments, 52 score decompositions and four timing rows.

```sh
python -m verification.reproduce --deep
python -m verification.reproduce --stored-only
python -m verification.reproduce --check-tex ../XNysTrace_NLAA_Manuscript_Final.tex
```

Use these commands separately as needed. The deep pass recomputes all 143,616 main certificates and the sensitivity bounds and regenerates probes throughout the A100 study. `--stored-only` omits probe generation. The checks use stored Gram matrices and witness factors. Repeating the operator products requires a new study.

The optional manuscript argument checks the six marked blocks of TeX. The timing paragraph is outside those blocks. Its four rows come from `paper/million_timing.csv` in the results archive. Certification shares are medians of per-sketch ratios. The two zero-shift risk tables are rebuilt from the CPU summaries. To draw fresh samples and compare the results with those summaries, run

```sh
python -m experiments.projectors --check
python -m experiments.projectors --spectra --check
python -m experiments.nonprojectors --workers 2 --check
python -m experiments.weak_tail --check
```

## Probe replay

The A100 run used Linux glibc. For the published results, the verifier uses the arithmetic in [replay.py](../experiments/replay.py) for normal-tail draws. This requires Python 3.13 or later for `math.fma`. The independent follow-up used Windows. On Windows the verifier also regenerates its 4,096 distinct probe matrices. Elsewhere it checks the saved moments, Gram witnesses, shared digests and 140 contrasts. To run the follow-up check separately on the original platform, use

```sh
python -m experiments.followup --check --directory results/followup
```

## Inspecting a different run

Use the directory or ZIP printed by `run_study.py`. The native math library is the default for a separate run. Add `--fdlibm` when replaying a Linux study on Windows.

```sh
python -m verification.reproduce --study-dir path/to/study.zip
python -m verification.records wine_m11_b30 --ids 1 43 206 --paired-dir path/to/study
```

A partially completed study can be inspected with `--study-dir`. The paper build requires all planned blocks. Readers with an earlier compact supplement can still use `--results-dir` with that supplement and `--archive` with its corresponding raw ZIP.
