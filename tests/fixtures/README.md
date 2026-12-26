# Paired Reference Fixture

`paired_reference.npz` stores synthetic CPU input-output pairs tested by `python -m unittest tests.test_regression`. These synthetic matrices are independent of the experimental configurations reported in the paper.

## Construction of the Synthetic Sketches

Six $32 \times 5$ Gaussian probe matrices are generated from `np.random.default_rng(20261226).standard_normal((6, 32, 5))`:

- For sketches 0, 4, and 5, $Y$ scales the leading 8, 3, and 4 rows of $G$ by 8, 128, and 16, respectively.
- For sketches 1–3, $G$ consists of the first five coordinate basis vectors; the top $5 \times 5$ block of $Y$ is $\operatorname{diag}(4, 1, 2, 1, 2)$, the next five rows are $\operatorname{diag}(0, 0.5, 2, 4, 0.25)$, $\operatorname{diag}(8, 16, 64, 16, 16)$, and $\operatorname{diag}(4, 4, 8, 12, 16)$ respectively, and remaining entries vanish.
- The stored operator error budgets `dy` exercise all three witness shifts (`0`, `1e-4`, `1e-2`). Sketch 1 triggers tall cancellation-safe recomputation and sketch 2 triggers an upper-miss flag ($B > u$).

For these six sketches the shifted condition numbers are below 46; floating-point outputs are compared with `rtol = 5e-12` and `atol = 5e-13` (accommodating BLAS and Student-$t$ quantile rounding across platforms), while witness selection indices and recomputation flags are checked for exact equality.

## Ill-Conditioned Stress Sketch

`stress_G` and `stress_Y` apply $\operatorname{diag}(1, 1, 1, 1, 2^{-26}, \dots, 2^{-26})$ to the first probe matrix, yielding a shifted condition estimate above $2 \times 10^6$. The regression test verifies that the tall recomputation safeguard activates, produces a finite nonnegative variance estimate containing the point estimate, and certifies trace lower bounds strictly between $0$ and $\operatorname{tr}(A) = 4 + 28 \cdot 2^{-26}$.
