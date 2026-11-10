# Solver examples

Build the Python modules first:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
```

Then open the notebooks from this directory or the repository root.

- `01_qdldl_vs_numpy_scipy.ipynb`: compares the QDLDL wrapper against NumPy and SciPy sparse solves.
- `02_osqp_vs_scipy_unconstrained_qp.ipynb`: compares the OSQP-style solver against the analytic and SciPy solution of an unconstrained QP.
- `03_piqp_vs_scipy_constrained_qp.ipynb`: compares PIQP against SciPy SLSQP on a small constrained QP.
- `04_ipm_vs_highs_pulp.ipynb`: compares the IPM nanobind module against SciPy HiGHS and optionally PuLP.
- `05_custom_ldlt_vs_numpy_scipy.ipynb`: compares the custom simplicial LDLT (from `linear_system/ldlt.h`) against NumPy and SciPy, plus sparse inputs and regularization.

## PDLP accuracy benchmark

With NumPy, SciPy, and the built `pdlp` extension available:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=build \
  python examples/benchmark_pdlp_accuracy.py --seeds 100 --device cpu --output pdlp_accuracy.json
```

Use `--device both` to include CUDA (requires a CUDA build and usable GPU).
The benchmark creates seeded sparse LPs with known primal/dual optima, including
active inequalities and variable bounds, then checks the optimum with SciPy's
HiGHS backend. Each LP is also solved after independent row and column scaling
by factors between `1e-2` and `1e2`. The JSON report records versions, settings,
iterations, and independently recomputed feasibility, objective error, and
primal-dual gap. It exits unsuccessfully if a reference fails validation or any
PDLP case fails the `1e-6` accuracy gate. Solver tolerance is `1e-7` with a
50,000-iteration limit.

Baseline on 2026-11-09: all 400 runs passed (100 seeds × two scalings × CPU/CUDA).
Worst independently measured errors:

| Backend | Relative objective error | Relative primal-dual gap | Relative row residual |
| --- | ---: | ---: | ---: |
| CPU | 1.76e-7 | 5.45e-7 | 9.89e-8 |
| CUDA | 2.13e-7 | 5.30e-7 | 9.86e-8 |

Environment: Python 3.14.8, NumPy 2.5.2, SciPy 1.18.1, Release build with GCC
16.2.1, CUDA 13.4, RTX 5090. These small synthetic LPs establish a reproducible
accuracy baseline; they do not establish performance or coverage on industrial
LP collections. Infeasibility and unboundedness have separate regression tests.

## PIQP predictor-corrector benchmark

```bash
g++ -std=c++20 -O3 -DNDEBUG -march=haswell -I. -I/usr/include/eigen3 \
  examples/benchmark_piqp.cpp -o /tmp/benchmark_piqp
/tmp/benchmark_piqp
```

This seeded benchmark uses dense convex QPs with known primal/dual optima,
twice as many inequality rows as variables, and `n/10` equality rows. It reports
median solve time over seven repetitions, excluding setup, and checks the
solution and original-data KKT residuals. Solver tolerances are `1e-8`.

Sharing a numerical Newton factorization between predictor and corrector
produced the following local measurements on 2026-11-09 (median of three
alternating before/after runs, each containing seven repetitions):

| Variables | Before (ms) | After (ms) | Speedup |
| --- | ---: | ---: | ---: |
| 60 | 2.45 | 1.32 | 1.85× |
| 120 | 15.43 | 8.03 | 1.92× |
| 240 | 114.83 | 58.88 | 1.95× |

All cases took five iterations before and after, with identical solution errors
(maximum `3.55e-10`). Environment: Ryzen 9 9950X, GCC 16.2.1, Eigen 3.4.0,
using the flags above. These measurements cover this dense workload; sparse
workloads and end-to-end setup costs require separate measurements.

### Sparse Python baseline

PIQP's `solve()` and `piqp_solver.setup()` accept SciPy CSC/CSR matrices for
`P`, `A`, and `G`, retaining sparse storage through the binding. Dense calls
remain supported; use sparse matrices consistently within a sparse call.

```bash
PYTHONPATH=build python examples/benchmark_piqp_sparse.py --output piqp_sparse.json
```

This benchmark uses tridiagonal Hessians, sparse equality rows, and lower-bound
inequalities with planted optima. Its timings include Python conversion, setup,
and solve; each repetition must pass independent feasibility, stationarity,
complementarity, and solution checks at `1e-6`. The report records versions,
settings, input storage, and timing samples.

Local baseline on 2026-11-09 (Ryzen 9 9950X, Release build, median of three runs):

| Variables | Total matrix nonzeros | Input matrix storage | End-to-end time |
| --- | ---: | ---: | ---: |
| 1,000 | 4,098 | 61,188 bytes | 0.91 ms |
| 10,000 | 40,998 | 611,988 bytes | 9.01 ms |
| 50,000 | 204,998 | 3,059,988 bytes | 46.23 ms |

All cases took four iterations; worst absolute KKT/solution error was `1.14e-8`.
Storage counts cover the three CSC input matrices, excluding vectors and solver
workspace. These are structured sparse problems, not an industrial QP suite or
a before/after comparison of sparse factorization performance.

OSQP's function and class `solve()` APIs also accept SciPy CSC/CSR `P` and `A`
without densifying them. Supply a full symmetric Hessian, as for dense calls.
The same benchmark can select this backend:

```bash
PYTHONPATH=build python examples/benchmark_piqp_sparse.py --solver osqp --output osqp_sparse.json
```

With polishing refined against the original KKT equations, the OSQP baseline
measured 1.85 ms, 19.20 ms, and 101.46 ms end to end at 1,000, 10,000, and
50,000 variables respectively. All cases took 41 ADMM iterations; worst
independently checked error was `5.56e-16` (previously `1.98e-8`). Accepted
polishing updates the returned primal, dual, objective, and residuals together.
The 50,000-variable binding inputs occupied 2,859,984 bytes in CSC storage,
excluding vectors and workspace. This records the current sparse API baseline;
it does not compare against a previous dense call at these sizes.

OSQP penalty tuning uses `Settings.rho0`. A nondefault `rho0` takes precedence
over the deprecated `rho` alias; if `rho0` retains its default (`0.1`), a
nondefault legacy `rho` is still honored. Effective penalties must be finite
and positive. Previously `rho0` was overwritten unconditionally. On
`min 0.5*x*x - 2*x` with `0 <= x <= 1`, adaptation/polishing/scaling disabled,
and `1e-8` tolerances, selecting `rho0=1` reduced ADMM iterations from 116 to 36
relative to `rho0=0.1`. This is a tuning example, not a universal penalty choice.

## Supernodal LDLT from Python

The `ldlt` extension now exposes `SupernodalLDLT` alongside `LDLTSolver`:

```python
from ldlt import SupernodalLDLT  # installed package: from solvers.ldlt import ...

solver = SupernodalLDLT()
solver.set_supernodal_factorization(True)  # select frontal factorization
solver.compute_sparse(A)                  # or compute_dense(A)
x = solver.solve(b)
print(solver.info(), solver.supernode_ranges())
```

Frontal factorization is opt-in; the default uses the simplicial path with
supernode analysis. Both paths accept full symmetric storage or a single
triangle. `set_regularization(eps)` controls pivot regularization. The Python
suite checks both modes against original-data residuals and covers sparse and
dense inputs, indefinite matrices, triangle storage, and returned-array lifetime.

## SIMD numerical regression variants

On an x86-64 host supporting AVX-512, enable the optional instruction-set tests:

```bash
cmake -S . -B build -DBUILD_SOLVER_TESTS=ON -DBUILD_SOLVER_SIMD_TESTS=ON
cmake --build build --target test_simd_kernels_sse2 test_simd_kernels_avx2 test_simd_kernels_avx512 test_ldlt_pattern_reuse_sse2 test_ldlt_pattern_reuse_avx2 test_ldlt_pattern_reuse_avx512 test_supernodal_numerics_sse2 test_supernodal_numerics_avx2 test_supernodal_numerics_avx512
ctest --test-dir build -L simd --output-on-failure
```

These compile the same kernel, changing-pattern refactorization, and full
supernodal numerical regressions independently for SSE2, AVX2/FMA, and AVX-512.
The numerical cases check original-matrix residuals and factor reconstruction
across full and triangular storage, SPD and indefinite matrices, and both
supernodal modes. The option defaults to off because the AVX-512 binaries
require that instruction set on the machine running CTest.

## PIQP equality proximal metric and continuation

PIQP uses a diagonal equality proximal metric `M_ii = ||A_i||_inf^2`.
Its reduced Newton matrix contains `(1/delta) A.T M^-1 A`, computed as the
Gram matrix of row-normalized `A`. The RHS and dual recovery use the same
metric. Original problem data, returned duals, objectives, and stopping
residuals retain their public units. Zero rows use a unit metric; row scales
are clipped to `[1e-75, 1e75]` before squaring to bound weight magnitudes.
Numeric updates to `A` refresh the metric and Gram matrix; RHS-only updates
reuse them. This is equality preconditioning, not general Ruiz/cost scaling;
the legacy scaling settings still do not enable those algorithms.

For QPs without inequalities, PIQP halves both proximal penalties each
iteration, down to their configured floors, while advancing the proximal
centers. The complementarity-based reduction previously stayed zero in this
case, retaining the initial penalties indefinitely.

The regression family uses 12-variable strictly convex QPs with duplicated,
proportional, and zero equality rows. Across three seeds, uniform equality
row scales from `1e-9` to `1e9` all solve in six iterations at
`eps_abs=eps_rel=1e-10`; worst solution error is `7.51e-12`. Before the metric,
the seed-0 `1e-6` case reached 300 iterations with solution error `0.192`,
even with penalty continuation. The 48 dense/sparse regression cases include
mixed row scales and check feasibility in original row units, stationarity,
and the independently planted optimum. Native tests additionally change row
magnitudes across repeated `update_values()` calls.

## PIQP inequality proximal metric

Inequality rows now use `N_ii = ||G_i||_inf^2` in their dual proximal term.
The reduced weights are `1 / (s/z + delta*N_ii)`. Initial slack/multiplier
pairs are `s_i=||G_i||_inf` and `z_i=1/||G_i||_inf`; positivity floors apply
in these normalized units. Zero rows use unit scale and positive scales are
clipped to `[1e-75, 1e75]`. Warm starts and public results still use input
units. Updating `G` refreshes the metric; RHS-only updates retain it.

On three seeded eight-variable convex QPs with five active and five inactive
inequalities, uniform row scales from `1e-9` to `1e9` solve in 5–6 iterations
at `eps_abs=eps_rel=1e-9`; worst solution error is `7.72e-9`. Previously the
seed-0 `1e-6` case reached 300 iterations with solution error `2.50`.
The 36 dense/sparse regression cases include mixed row scales and independently
check feasibility, stationarity, multiplier signs, complementarity, and returned
slacks in original units. Native update tests vary `G` across the same scale
range while retaining the solver instance.

## Sparse QP row-scale benchmark

The sparse benchmark can preserve the same QP while multiplying all constraint
rows and right-hand sides by several positive scale factors:

```bash
PYTHONPATH=build python examples/benchmark_piqp_sparse.py --sizes 1000 10000 50000 --row-scales 1e-6 1 1e6 --output piqp_scaled_sparse.json
```

Checks use the original matrices and convert returned multipliers back to
original row units. Reports retain each timing and iteration sample, plus
separate worst solution, equality, inequality, stationarity, dual-sign, and
complementarity errors. Default row scale remains `1`; the OSQP backend
accepts the same option.

On the development Ryzen 9 9950X, all nine PIQP cases (three repeats each)
passed the `1e-6` original-data accuracy gate with four iterations. Across
scales at 50,000 variables, the latest median end-to-end times were
49.38–49.52 ms, with worst KKT/solution error `1.13e-8`. Timings include Python
conversion, setup, and solve, excluding problem generation and external
validation. This is a seeded synthetic baseline, not an industrial benchmark
or a comparison against another solver's implementation.

OSQP's primal-infeasibility certificate now normalizes the dual ray by
`||diag(row_inf_norm(A)) * y||_inf`. Rescaling a nonzero constraint row by a
positive factor and its dual component by the inverse factor preserves this
norm. Previously using `||y||_inf` could accept an inaccurate certificate
when rows were small: the feasible 1,000-variable sparse benchmark at row
scale `1e-6` was incorrectly labeled `primal_infeasible`.

With the correction, row scales `1e-6`, `1`, and `1e6` solve in 36, 41, and
51 iterations respectively; worst original-data KKT/solution errors are
`1.38e-7`, `5.56e-16`, and `2.22e-16`. Regressions check both this feasible
family and genuinely contradictory rows at all three scales. The latter
uses `1e-9` solve tolerances so the tiny contradiction exceeds the allowed
absolute feasibility error. This certificate correction does not change
OSQP's absolute/relative stopping-tolerance semantics.

Ruiz equilibration computes all row infinity norms in one CSC pass per
iteration. Its row-norm work is now `O(nnz(A) + rows(A))` instead of scanning
the entire matrix once for every row. On the same scaled sparse OSQP input
(`row_scale=1e6`, median of three), end-to-end times changed from 4.73 to
2.23 ms at 1,000 variables and from 72.74 to 10.91 ms at 5,000 variables
(2.12x and 6.67x). Iteration samples and all six independent error metrics
were identical before and after.

The nine-case 1,000/10,000/50,000-variable sweep across row scales `1e-6`,
`1`, and `1e6` passes the original-data `1e-6` accuracy gate after this change.
At 50,000 variables the latest medians were 98.98, 97.37, and 113.72 ms
respectively, taking 36, 41, and 51 iterations. Worst KKT/solution error across
the sweep was `1.38e-7`. These measurements use the benchmark and environment
described above and do not imply a universal solver speedup.

OSQP also tests dual-infeasibility ray curvature relative to the largest
absolute Hessian entry, rather than against an absolute zero-curvature
threshold. Previously the bounded scalar QP `min .5*p*x*x - x` was reported
`dual_infeasible` after one iteration for `p=1e-4` through `1e-10`.
Equilibration now also runs for badly scaled nonzero Hessians without
constraint rows; the previous heuristic required a nonempty constraint
matrix. All four cases now solve in 36 iterations at `1e-8` tolerances,
with stationarity error `1.04e-8` or less, including the optimum `x=1e10`.
Tests additionally disable equilibration to verify certificate safety and
check true null-space unbounded rays across Hessian scales `1e-8` to `1e8`.

OSQP's dual-infeasibility recession check also scales each row's tolerance by
its infinity norm. This prevents a small but nonzero bounded row from being
ignored when testing `A*dx`. The bounded LP `min -x, x<=1` previously returned
`dual_infeasible` after one iteration with its constraint scaled by `1e-6`.
Equilibration now handles badly scaled constraint matrices even when `P=0`.
Fifteen regressions cover upper, lower, and two-sided bounded LPs and genuine
one-sided recession rays across row scales `1e-6`, `1`, and `1e6`. Bounded
cases check the original optimum and stationarity, and certificate-only tests
disable equilibration to isolate the corrected test. As with other absolute
stopping tolerances, requested feasibility precision must match input units.

OSQP polishing now normalizes selected active rows and their RHS values
before building the regularized KKT system, then divides recovered duals by
the row norms. Regularization therefore no longer overwhelms tiny active
constraint coefficients. The scalar LP at row scale `1e-6` improved from
`x=1.00026145` to `x=1` with the same `1e-9` solve tolerances. Sixteen
regressions cover upper/lower bounds, nonzero-width intervals, and equalities
at row scales `1e-9` through `1e6`, checking primal, dual, objective, and
returned polishing-result consistency.

After this change, the full nine-case sparse benchmark sweep up to 50,000
variables has worst original-data KKT/solution error `5.56e-16`, down from
`1.38e-7` in the small-row cases. Latest 50,000-variable medians are
98.27/97.23/114.75 ms for row scales `1e-6`/`1`/`1e6`, respectively.

OSQP handles zero-variable QPs analytically: a row is feasible exactly when
its interval contains zero. Feasible cases return `solved` in zero iterations;
contradictory cases return `primal_infeasible` with a single-row unit Farkas
certificate, including violations as small as `1e-300`. This avoids accepting
an exactly decidable contradiction merely because it falls below an iterative
absolute tolerance. Dense/sparse regressions check empty problems, feasible
intervals, positive and negative contradictions, returned projections, and
certificate support signs.

OSQP reports `numerical_error` for nonfinite Newton RHS/directions, candidate
ADMM iterates, stopping residuals/thresholds, or final diagnostics. Candidate
updates commit together only after finite checks, preserving the prior iterate
when a direction or step overflows. The nonfinite-residual restart loop was
removed because changing rho cannot recover a NaN iterate. Regression cases
use finite extreme inputs with equilibration enabled and disabled; a nearby
representable quadratic with `P=q_magnitude=1e308` still converges. A numerical
error can include an unrepresentable objective/residual diagnostic, so those
fields should only be interpreted together with the returned status.

## KLU-style LU pivoting

Both LU working-matrix backends use threshold partial row
pivoting. `setPivotTolerance(t)` accepts finite `t` in `[0,1]`: a nonzero
current diagonal is retained if its magnitude is at least `t` times the
largest candidate in its column; otherwise that largest candidate is used.
Zero diagonals always pivot when a nonzero candidate exists. Whole-row swaps
include earlier L multipliers, and native forward/transpose solves use the
same final row permutation. No absolute coefficient-dropping threshold is
applied. Duplicate input coordinates accumulate their values.

The nonsingular matrix `[[0,2],[1,3]]` previously failed as singular; it now
solves correctly. Native regressions verify both solve directions and
`P*A=L*U` across scales `1e-200` to `1e200`. Eighteen Python dense/sparse cases
check seeded nonsymmetric zero-diagonal matrices across scales `1e-100` to
`1e100` against planted solutions and original-data residuals. The sparse elimination backend described below avoids dense workspace on
low-density inputs; AMD ordering and structural BTF are described below.

KLU forward solves now traverse U by CSC columns in reverse order, dividing
by the cached diagonal and scattering into earlier rows. This removes the
nested column searches; forward/back substitution visits each factor entry
once. Fused updates also preserve a finite result when an intermediate
product would overflow.

Reproduce the solve-only microbenchmark (factorization excluded):

```bash
g++ -std=c++20 -O3 -DNDEBUG -march=haswell -I. -I/usr/include/eigen3 examples/benchmark_klu.cpp linear_system/klu/klu_impl.cpp -o /tmp/benchmark_klu
/tmp/benchmark_klu
```

On the development CPU, medians of three batches of 20 repeated solves changed
from 18.44 to 5.77 microseconds at n=100, 282.02 to 29.55 at n=200, and
1241.34 to 139.70 at n=400 (3.20x, 9.54x, 8.89x). Worst independently planted
solution error after the change was `1.67e-15`. This measures the existing
backend's triangular solve, not its dense factorization or sparse scalability.

KLU's row-scaling setting is now implemented: mode 0 disables it, mode 1 uses
row absolute sums, and mode 2 (the existing default) uses row maxima. Numeric
factors retain divisors in original-row order and satisfy `P*R^-1*A*Q=L*U`.
Forward solves scale the RHS before permutation; transpose solves undo both
permutation and scaling on the result. Division is used directly to avoid
reciprocal overflow for tiny row norms. Row sums exceeding double's range
are capped at the largest finite double divisor.

Native tests verify reconstruction and both solve directions for row scales
`1e-200`, `1`, and `1e200` in sum/max modes; separate unscaled tests retain
the `P*A=L*U` check. Six Python dense/sparse seeded cases span individual row
scales `1e-100` to `1e100`, checking planted solutions and residuals after
removing the row-unit factors. Sparse elimination handles low-density input as described below; dense
inputs retain the contiguous working-matrix kernel.

The KLU Python `solve(A,b)` binding now consumes SciPy CSC/CSR input through
sparse arrays instead of calling `toarray()`. Dense and sparse paths share
native factorization and result handling. Binding regressions use CSC/CSR
subclasses whose `toarray()` raises, checking float32/float64 inputs against
planted solutions. This removes the redundant dense input conversion; the sparse factorization backend below removes the remaining dense
workspace on low-density inputs.

## Sparse LU factorization workspace

KLU now selects sparse row elimination when input density is at most 25%,
retaining the contiguous kernel for denser matrices. Sparse rows track numeric
fill with ordered maps; column incidence sets identify pivot candidates and
rows requiring elimination. Whole-row pivot swaps update those incidence
sets, including prior L multipliers. Row equilibration and the existing
forward/transpose factor format are shared by both kernels. Workspace grows
with evolving fill rather than allocating an `n*n` matrix up front. Fill can
still be large; AMD ordering and structural BTF are described below.

```bash
PYTHONPATH=build python examples/benchmark_klu_sparse.py --output klu_sparse.json
```

On the development CPU, median end-to-end times over three runs were
0.31/3.23/17.36 ms at 1,000/10,000/50,000 variables for a nonsymmetric
tridiagonal family. The 50,000-variable case stored 149,998 factor entries;
worst solution error was `8.89e-16` and normwise backward error `1.67e-16`.
Reports retain timings, versions, sparse input bytes, factor counts, and
independent planted-solution/residual checks. This structured synthetic case
does not characterize fill-heavy matrices or compare against SuiteSparse KLU.
Native tests cover sparse pivoting, fill, transpose solves, row scaling, and
factor reconstruction; Python cases include individual row scales spanning
200 orders of magnitude. Sanitizers pass these native cases.

The Python LU API also exposes the native transpose solve:

```python
result = klu.solve(A, b, transpose=True)  # solve A.T @ x = b
```

The default remains `transpose=False`. Dense, CSC, and CSR representations
use the same factors and undo row scaling/permutation in the transpose
solution. Thirty Python cases compare transpose solves against SciPy and
planted solutions, including dense/sparse kernels, row permutations, and
row-unit ranges spanning 200 orders of magnitude. Forty additional forward
cases compare sparse pivot/fill behavior against SciPy with and without
row scaling, in both CSC and CSR storage.

## LU fill-reducing ordering

Sparse matrices outside the natural tridiagonal band now use approximate
minimum-degree ordering of the symmetrized structural graph. Rows and columns
are ordered together before numeric row pivoting; factors retain original-row
and original-column maps for both solve directions. The factor relation is
`P*R^-1*A*Q=L*U`. Dense inputs and tridiagonal inputs retain natural order.
The native AMD API's `new -> old` convention is used explicitly.

```bash
PYTHONPATH=build python examples/benchmark_klu_sparse.py --family grid --sizes 400 1600 --output klu_grid.json
```

On the 40-by-40 five-point grid, stored factor entries fell from 126,478 to
42,070 (3.01x fewer), and median end-to-end time fell from 57.56 to 33.26 ms
(1.73x faster). Worst planted-solution error was `3.56e-15`. A structural
regression checks that a smaller grid retains reduced fill, without relying
on timing thresholds. The 50,000-variable tridiagonal benchmark retains
149,998 stored factor entries and `8.89e-16` worst solution error; its latest
median was 18.12 ms. More specialized unsymmetric ordering remains open
work; structural BTF has since been implemented as described below.

The shared AMD wrapper now inverts the native routine's `new -> old` result
to honor its documented `old -> new` contract. LDLT callers previously used
the inverse elimination order, retaining correct algebra but losing much of
AMD's fill reduction. On the 20-by-20 grid, simplicial L storage fell from
12,551 to 3,356 entries (3.74x fewer); on the 12-by-12 grid, from 2,557 to
881. Python regressions cover simplicial, supernodal fallback, and frontal
modes with independent solve residuals and broad structural fill gates.

The standalone frontal LDLT helper also now uses the correct old-to-new map
when assembling columns. It selects the original stored triangle before
permutation and mirrors entries into the permuted lower triangle. A native
contract test checks AMD against its direct output and solves full,
upper-only, and lower-only storage through this helper.

## LU residual refinement

Python LU solves now default to two refinement attempts, reusing the same
factors. `klu.solve(A,b,transpose=False,refine_steps=2)` computes original-data
residuals and componentwise backward error with `long double` intermediates,
solves for a correction, and accepts it only when that error strictly drops.
Nonfinite or worsening corrections leave the best iterate intact.
`refine_steps=0` selects the direct solve; negative counts are rejected.
Native callers can use `Solver::solveRefined(A,factors,b,steps,transpose)`.

On Hilbert systems of sizes 5 and 7, componentwise backward errors improved
from `2.93e-17` to `4.67e-18` and from `5.35e-17` to `5.14e-18`; at size 8,
a worsening correction was rejected. Independent wide-arithmetic tests cover
dense/sparse input and transpose solves. Wider intermediates depend on the
platform's `long double` range and precision.

The sparse benchmark accepts `--refine-steps 0` or `--refine-steps 2` for the
cost/accuracy comparison. At 50,000 variables, the latest three-run median
changed from 17.73 to 23.24 ms while measured normwise backward error changed
from `1.67e-16` to `5.55e-17`. These timings include conversion, factorization,
and solve. Refinement does not guarantee improved forward error on an
ill-conditioned matrix; the acceptance criterion concerns backward error.

## Reusable Python LU factors

```python
factor = klu.Factorization(pivot_tolerance=.01, row_scaling=2)
factor.compute(A)                       # dense, CSC, or CSR
x = factor.solve(b)                     # default: two refinement attempts
xt = factor.solve(bt, transpose=True)   # reuses the same factors
factor.compute(A_new)                   # numeric refactor; ordering reused if CSC pattern matches
print(factor.info())
```

Repeated RHS solves retain numeric factors. Recomputations compare matrix
dimension, column pointers, and row indices before reusing symbolic analysis;
structural changes trigger reanalysis automatically. Failed conversions or
factorizations invalidate the numeric factors, so later solves raise rather
than silently using old data. Returned vectors own their storage.
`info()` reports readiness, matrix/factor sizes, and symbolic analysis count.

The sparse benchmark's `--reuse` mode reports setup time separately and
records `median_solve_sec` instead of `median_end_to_end_sec`. On the
1,600-variable grid with five repetitions and two refinement attempts, the
one-shot median was 35.24 ms; reused RHS solves took 0.246 ms after a one-time
33.75 ms setup (143x faster per repeated call). Measured solution and
backward errors were identical. These are different timing scopes; the first
reused call still requires factorization setup.

## LU structural block triangular decomposition

Symbolic analysis now computes strongly connected components of the matrix
pattern rather than labeling every variable as a block. Iterative Kosaraju
traversals avoid recursion proportional to matrix size. The component DAG is
ordered deterministically into block-upper-triangular form, then AMD runs
inside nontrivial sparse blocks. Row/column maps retain the original matrix
coordinates throughout numeric pivoting and solves. `nblocks` now reports
actual structural components; explicitly stored zeros participate in the
symbolic graph, preserving reuse when numeric values change.

Tests verify a scrambled three-block system, component boundary orientation,
forward/transpose solves with extreme row units, and a 10,000-node directed
chain. The latest 50,000-variable tridiagonal benchmark takes 24.94 ms with
default refinement and stores 149,998 factor entries; worst solution error is
`4.45e-16`. The 1,600-variable grid retains 42,070 factor entries and takes
33.76 ms. These structured baselines verify that decomposition preserves the
existing fill/accuracy properties; they are not a general BTF speedup claim.

## Public Matrix Market accuracy benchmark

Real-matrix validation uses unmodified public NIST Matrix Market files:
[ARC130](https://math.nist.gov/MatrixMarket/data/Harwell-Boeing/smtape/arc130.html)
(a laser-model Jacobian) and
[1138_bus](https://sparse.tamu.edu/HB/1138_bus) (power-network admittance).
External datasets are not bundled in the repository.

```bash
curl -L --fail https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/smtape/arc130.mtx.gz -o /tmp/arc130.mtx.gz
curl -L --fail https://math.nist.gov/pub/MatrixMarket2/Harwell-Boeing/psadmit/1138_bus.mtx.gz -o /tmp/1138_bus.mtx.gz
PYTHONPATH=build python examples/benchmark_klu_matrix_market.py /tmp/arc130.mtx.gz /tmp/1138_bus.mtx.gz --output klu_real.json
```

Reports include input SHA-256, known source URLs, matrix/factor statistics,
versions, timing samples, and independent componentwise residual,
planted-solution, and SciPy-comparison errors. Each matrix uses deterministic
linspace/random RHS families, normal/transpose solves, and three repetitions.
The hard accuracy gate is finite output and componentwise backward error
below `1e-12`; forward error is reported separately because conditioning
controls how backward error translates to solution error.

All 24 refined runs passed. ARC130 (130 variables, 1,037 numerical nonzeros)
reported 55 structural blocks, with worst componentwise backward error
`3.30e-16` and relative planted-solution error `3.59e-11`; median calls took
0.40–0.43 ms. The 1,138-variable power matrix (4,054 numerical nonzeros)
reported one block, worst backward error `1.54e-16`, and relative solution
error `1.25e-12`; medians were 1.98–2.44 ms. SciPy solutions were computed
outside the timed region. Repeating with `--refine-steps 0` also passed;
refinement improved several forward errors but slightly worsened others,
consistent with its backward-error acceptance contract. These two matrices
are a real-data baseline, not a comprehensive industrial workload survey.

The same real-matrix harness accepts `--solver simplicial`, `--solver
supernodal` (supernode analysis with fallback factorization), or `--solver
frontal` for the LDLT backends. These modes require symmetric input, record
pivot/factor diagnostics, and use the explicitly reported pivot
regularization (`--regularization`, default `1e-12`). `--refine-steps` applies
to KLU; LDLT runs here are direct solves and report zero refinement attempts.

```bash
PYTHONPATH=build python examples/benchmark_klu_matrix_market.py /tmp/1138_bus.mtx.gz --solver frontal --output frontal_real.json
```

All three LDLT modes passed 36 power-network runs (two planted RHS families,
normal/transpose requests, three repetitions). Across them, worst measured
componentwise backward error was `8.97e-16` and relative planted-solution error
`1.33e-12`. Each stored 2,133 strict-lower factor entries plus 1,138 diagonal
entries and reported zero perturbed pivots. Nonsymmetric ARC130 is rejected
for these modes rather than being silently interpreted as symmetric. This
extends real-data correctness coverage; it is not a performance comparison
between the backends.

## Main interior-point LP termination status

The `ipm_solver` API returns `solved`, `max_iter`, or `numerical_error`,
plus `result.iterations`; exact zero-matrix cases additionally return certified
`primal_infeasible` or `dual_infeasible` as described below. Previously it returned the generic `ipm` label
whenever the objective was finite, even when convergence had not been proven.
`solved` now comes only from the native primal/dual/gap stopping test;
nonfinite metrics, failed linear factorizations, or nonfinite final outputs
report `numerical_error`.

```python
solver = ipm_solver.ip_solver()
solver.max_iter = 500  # default; zero is a valid no-update limit
result = solver.solve(A, b, c, lb, ub, sense, 1e-9)
print(result.status, result.iterations)
```

Iteration counts represent completed update steps. The former hard-coded
500-iteration loop now honors the configured limit. Tolerances must be finite
and positive, and limits nonnegative. Tests check zero/one-step limits and
subsequent recovery across all four linear backends, while the existing
original-data accuracy cases now require `solved`. Iteration limits and
numerical errors do not themselves certify infeasibility or unboundedness.

The main IPM now preserves greater-than row senses during standard-form
conversion. Numeric senses are `-1` for `>=`, `0` for `<=`, and `1` for `=`;
inequalities receive one signed slack/surplus column. Previously `>=` was
parsed as `-1` but conversion only recognized `0`, effectively turning the
row into an equality while also miscounting slack columns. Consequently
`min -x` with `x>=2` and `0<=x<=5` reported `solved` at x=2; it now returns
the correct x=5 across all four linear backends. Mixed-sense LP regressions
also match HiGHS in original matrix units.

Native optimization validates all dimensions, finite objective/RHS/matrix
entries, supported numeric senses, and variable-bound ordering/infinity
signs before conversion. Unknown string senses now raise rather than
silently becoming `<=`. Dense/sparse rejection tests exercise the class API
so native validation is checked independently of convenience-wrapper checks.

## Exact IPM zero-matrix and bound-only cases

When every constraint coefficient is zero, IPM now decides constant-row
feasibility exactly and optimizes the remaining independent bound intervals
without barrier iterations. This includes zero-variable/zero-row problems,
fixed variables, and exactly zero or tiny nonzero objective coefficients.
The impossible constraint `0>=1e-12` previously returned `solved`; it now
returns `primal_infeasible` in zero iterations.

`result.y_cert` contains a single-row certificate for an impossible constant
row: its multiplier is nonnegative for `>=`, nonpositive for `<=`, unrestricted
for equality, and has `b.T@y_cert>0`. If constant rows are feasible but a
bound interval admits an improving infinite direction, `dual_infeasible`
returns a unit `result.x_cert` with negative objective slope and compatible
finite-bound signs. The returned primal anchor remains finite and within
its bounds. Contradictory rows take precedence over unbounded objective
components. Certificates are empty on ordinary successful solves.

Twenty-five regressions cover dense/sparse constant rows, tiny contradictions
and costs, all four backend selections, finite anchors, certificate signs,
and fixed-variable optima. A 100,000-variable bound-only LP took a median
3.91 ms over three runs including result conversion, with exact planted
coordinates and zero iterations. Combined-row certificate checks are described below; these analytic statuses
use exact bound-only and row-activity decisions.

Constant-row presolve also applies inside nonzero matrices. An impossible
exactly zero row returns `primal_infeasible` before factorization, with
`y_cert` indexed by original rows. For example, combining `x=1` with
`0>=1e-12` previously returned `solved` after nine iterations; it now returns
a single-row certificate immediately. The certificate obeys `A.T@y=0`, the
original sense-dependent multiplier sign, and `b.T@y>0`. Thirty-five
regressions cover all four linear backends, dense/CSC input (including
explicit stored zeros), tiny contradictions, and feasible constant rows.

## IPM row-activity infeasibility presolve

IPM also bounds each row's attainable activity over the original variable
box. Products and accumulation use outward `nextafter` rounding in
`long double`, so rounding near a feasible boundary cannot manufacture a
contradiction. A RHS provably outside the permitted activity interval returns
`primal_infeasible` before factorization. This includes nonzero rows and
partially infinite boxes, not only constant rows.

For these certificates, `y_cert` has one nonzero multiplier with the original
sense-compatible sign. Let `g=A.T@y_cert`; the general proof is
`b.T@y_cert > support_box(g)`, where the support uses the upper bound for
positive g components and the lower bound for negative components. Zero
components contribute zero even with infinite bounds. The constant-row
certificate above is the special case `g=0`.

For example, `x+2*y>=4` with both variables in `[0,1]` is now certified
infeasible in zero iterations. Twenty-nine Python cases check row scales
`1e-100` through `1e100`, multiplier/support proofs, attainable boundaries,
and infinite bounds. Native tests check severe cancellation and outward
rounding at a double-ULP boundary; sanitizer checks pass. This is single-row bound-activity presolve; the combined-row verifier below
handles additional conflicts during iteration.

## IPM combined-row infeasibility certificates

IPM now checks candidate dual directions every five updates and on an
unsuccessful exit. Candidate multipliers are projected onto the original
row-sense signs and normalized, then verified against the original data via
`b.T@y > support_box(A.T@y)`. Products, sums, and box support are enclosed
outward in `long double`; only a strict proven gap can produce
`primal_infeasible`. Candidate verification does not use the requested solve
tolerance as a substitute for a proof. Accepted certificates are returned
in `y_cert`; unsuccessful candidates retain the existing failure/limit status.

The contradictory equalities `x=1` and `x=2` with bounds `[-10,10]` now return
a verified two-row certificate after five updates. One hundred sixty-eight Python cases
cover equality/opposing-inequality conflicts, all four linear backends,
dense/sparse input, and row scales `1e-100` to `1e100`. Native verifier tests reject
feasible candidates and invalid multiplier signs. Sanitizers pass.

For free variables, an integer accumulator now proves exact cancellation of
binary64 products, including products that would overflow or underflow double
precision. Near-null candidate directions also receive bounded reconstruction:
rounding multiples 1 through 32 proposes small integral multipliers, and the
same verifier must prove every accepted certificate. Small residuals alone
never establish cancellation. This recovers the free-variable contradictions
`x=1, x=2` and `3*x=3, x=2` after five updates, with certificates `[-1,1]`
and `[-1,3]`. Thirty-two additional cases cover dense/sparse input, all four
backends, and equality/opposing-inequality conflicts; four feasible free-variable
cases guard against false certificates. Native tests cover exact cancellation,
one-ULP rejection, extreme exponents, and randomized distributive identities.
General certificate recovery remains open work.

## IPM numerical breakdown handling

Newton directions must now be finite before step-length or correction logic
uses them. Diagonal scalings must remain finite and positive; the scalar
Schur complement denominator must be finite and nonzero. An unusable optional
higher-order correction leaves the preceding valid direction intact. Step
lengths are capped at one before fraction-to-boundary back-off.

Updates are staged in reused correction buffers. Only a completely finite
update with positive primal slacks, dual slacks, and homogeneous scalars is
committed. Failure returns `numerical_error` with the preceding iterate and
counts only committed updates. Previously, finite RHS/objective/bound inputs
of magnitude `1e200` or `1e300` could produce NaN primals and duals after one
update. New regressions cover 64 combinations of extreme matrix/RHS/objective/
bound scales, dense/sparse input, and all four backends, including reuse after
failure. Extreme matrix cases that keep finite directions may still return
`max_iter`; these checks do not resolve all sources of ill conditioning or
certify those models as solved.

## IPM constraint row normalization

During standard-form construction, each nonzero movable-variable row and its
shifted RHS are scaled by a power of two approximating the largest active
coefficient. Fixed-column elimination and exact shifting are described below. Zero
rows keep divisor one. A row keeps its original units if any division cannot
preserve its coefficient or RHS exactly, including partial subnormal rounding.
The exact scaling policy is described in the power-of-two section below. The passes take O(nnz + rows)
work; the temporary scaled sparse matrix is released after standard-form
construction. This stage normalizes rows; objective normalization is described
below. Movable-coordinate equilibration is described in its own section below.

Returned duals use the original row units (`lambda / tau / row_divisor`).
Certificate candidates receive the same row-unit conversion before their
original-data proof checks; infeasibility cannot be inferred from scaled data
alone.

A two-variable equality LP with rows `[1,2]`, `[2,-1]` and unique solution
`[2,3]` exposed false success when the rows used opposing scales. For scales
`1e9` and `1e12`, the previous result reported `solved` with maximum primal error
about 2. For `1e-9` and `1e-12`, it reached 100 updates with much larger errors.
All five tested opposing scales (`1e-12`, `1e-9`, `1`, `1e9`, `1e12`) now converge
in 10 updates with maximum primal error about `3.1e-10`.

Another 216 regression cases check the known optimum and original-unit duals
with row scales from `1e-300` to `1e300`, equality and opposing inequality rows,
dense/sparse inputs, and all four backends. Forty seeded cases use eight coupled
free variables and mixed row units `1e-12` to `1e12`. Combined-row certificate
coverage also includes scales `1e-100` through `1e100`. These are controlled
conditioning regressions, rather than an industrial LP benchmark.

## IPM objective normalization and recovery

A nonzero objective is now divided by its infinity norm before iteration.
A zero objective keeps divisor one. If normalization would erase a nonzero
coefficient through underflow, it is disabled. Returned row duals are multiplied
by the objective divisor as well as divided by their row divisors; certificate
rays omit the positive global objective factor because it cancels during ray
normalization. Objective values are evaluated using the original costs and
returned primals, using the exact binary64 product sum and one nearest-even
rounding to double (see the objective-rounding section below).

For `min scale * (x + 2*y)`, `x+y=1`, `0<=x,y<=1`, the earlier solver reported
`solved` near `[0.5,0.5]` for scales `1e-200` and `1e-12`; `1e200` caused numerical
breakdown. Scales `1e-200`, `1e-12`, `1`, `1e12`, and `1e200` now all converge in
38 updates with maximum primal error below `6.3e-10`. This is a consistency and
accuracy improvement, with a performance tradeoff: the previous unit-scale
case took 10 updates.

Fifty-six regressions use an unbounded-above simplex with unique optimum and
check primals, objective, and original-unit duals for scales `1e-300` through
`1e300`, all four backends, and dense/sparse inputs. Sixteen more combine
objective and opposing row scales with free variables. Four recovery tests
check cancelling objective products that overflow double individually but have
a representable sum; their reference now uses exact rational arithmetic. Such
cancellation can amplify small primal errors into a large objective error;
the tests verify evaluation of the returned iterate, not forward accuracy of
the exact optimal objective. This does not resolve within-objective dynamic
range or general ill conditioning. Movable-coordinate equilibration has since
been added, as described below.

## IPM bound complementarity and higher-order corrections

The centrality mean now includes every complementarity pair:
`mu = (x.T@s + v.T@w + tau*kappa) / (n + nu + 1)`.
Previously the upper-bound term `v.T@w` was omitted while its pair count `nu`
remained in the denominator. Higher-order corrections now solve with the
clipped-minus-trial product as their complementarity RHS and add that result
to the existing Newton direction. Previously that path negated the RHS and
replaced the direction with the correction alone. Optional corrections still
require finite directions and an improved admissible step before acceptance.

A seeded probe of bounded equality LPs (16 variables, 6 rows, seeds 0–29,
all four backends, 100-update budget, solver tolerance `1e-9`) improved as follows:

| Implementation | Solved / 120 | Median updates | Worst objective error vs HiGHS, including unsuccessful runs |
| --- | ---: | ---: | ---: |
| Before these fixes | 92 | 72.5 | 0.236 |
| Centrality mean fixed | 108 | 66 | 0.0256 |
| Centrality and correction fixes | 120 | 11 | 1.88e-9 |

The bounded simplex in the preceding objective-normalization section now takes
10 updates instead of 38; its reported slowdown described the intermediate
implementation before these correction fixes. Tests add 240 dense/sparse cases
for the 30 seeded LPs and check feasibility, bounds, and objective against HiGHS.

A separate held-out run (32 variables, 12 rows, seeds 30–129) passed all 400
backend/case combinations at `1e-7` feasibility and objective-error gates.
Median updates were 11, maximum 12; worst primal error was `9.85e-10` and worst
objective error `2.49e-9`. These remain synthetic LPs, without a claim about
industrial performance. Reproduce the held-out run with:

```bash
PYTHONPATH=/tmp/solvers-accuracy-build python examples/benchmark_ipm_accuracy.py \
  --start-seed 30 --seeds 100 --variables 32 --equalities 12 \
  --output /tmp/ipm-bounded-heldout.json
```

The JSON records seeds, dimensions, versions, backend, status, updates, solve
latency, errors, and pass/fail. Reference solves are outside the measured
latency. Each LP is feasible by construction and has bounds `[0,1]`; this
benchmark does not assess infeasibility detection or unbounded LPs.

## IPM verified recession directions

For constrained LPs, IPM now checks primal embedding directions every five
updates and on unsuccessful exit. Recovery maps split free variables and
upper-only substitutions back to original coordinates and sets directions
of variables with two finite bounds to zero. Acceptance requires a proof of
strict cost descent, the bound recession signs, and every original row's
recession condition: `A*d=0` for equality, `A*d>=0` for `>=`, or `A*d<=0` for
`<=`. Products and sums use outward interval bounds; exact binary-product
accumulation proves cancellation where needed. A small residual alone is
insufficient.

Recovery first tests the candidate, then rounded multiples 1 through 32.
It can also propose `[a1,-a0]` directions from at most 32 two-entry rows,
checking both orientations against the entire original model. These products
cancel exactly even when rounded decimal coefficients have no small integral
ratio. Recovered rays are not subsequently normalized in a way that could
break their exact cancellation.

Accepted rays are returned in `x_cert` with status `dual_infeasible`. This
establishes dual infeasibility; without an independently feasible primal point
it is not a proof that the primal objective is unbounded. Returned `x` is a
finite bound-compatible anchor, not a claimed feasible solution. Primal
infeasibility proof checks retain priority at each certificate checkpoint.

The examples `x-y=0`, `x,y>=0`, `min -x-y` and `3*x-y=2`, `x,y>=0`,
`min -x-y` now return verified rays after five updates instead of reaching
100 updates without a certificate. Added coverage comprises 144 cases across
all backends, dense/sparse inputs, equality and inequality rows, free/lower-only/
upper-only variables, and opposing row/cost scales `1e-100` to `1e100`, plus
four fixed-coordinate cases. Native tests reject one-ULP equality violations,
wrong recession signs, and missing strict descent, and check extreme-product
cancellation. General ray recovery remains incomplete.

## Published MPS LP validation

`benchmark_ipm_mps.py` reads continuous linear MPS models through `highspy`,
keeps sparse CSC storage, and checks every IPM backend against a HiGHS reference.
Ranged rows become separate lower/upper inequalities; free rows are omitted;
maximization costs are negated for IPM, and original objective offsets are
restored for evaluation. Integer and quadratic models are rejected. Six tests
cover ranged-row conversion, maximization, offsets, integer rejection, per-bound
residual checks, and rejection of nonfinite activities.

The report records source URLs supplied with `--source-url NAME=URL`, file
SHA256, dimensions, versions, status, updates, solve latency, original objective,
and both absolute and normalized row/bound violations. The gate requires
`solved`, finite output, relative objective error, and every normalized violation
below its threshold. A violation is normalized by `1+abs(the violated bound)`;
reference objective error uses `1+abs(reference objective)`. These are explicit
benchmark gates, not exact certificates. Reference solves and parsing are outside
the timing, and each model/backend is timed only once.

The initial two published instances come from the HiGHS test collection:
[AFIRO](https://raw.githubusercontent.com/ERGO-Code/HiGHS/master/check/instances/afiro.mps)
and [ADLITTLE](https://raw.githubusercontent.com/ERGO-Code/HiGHS/master/check/instances/adlittle.mps).
Downloaded files remain outside the repository. With HiGHS 1.15.1, all four
backends passed for both instances:

| Model | Rows / columns | Updates at tol 1e-9 | Worst relative objective error | Updates at tol 1e-11 | Worst relative objective error |
| --- | ---: | ---: | ---: | ---: | ---: |
| AFIRO | 27 / 32 | 13 | 1.39e-8 | 15 | 1.40e-10 |
| ADLITTLE | 56 / 97 | 15 | 1.56e-9 | 17 | 1.57e-11 |

The first run used a `1e-7` gate and the tighter run a `1e-9` gate; all 16
model/backend/tolerance runs passed. Worst normalized row violation was
`4.87e-9` in the first run and `4.92e-11` in the tighter run. Absolute row
violations are also reported: ADLITTLE's first run reached `1.01e-7`, illustrating
why the chosen normalized gate must be stated. Two small published models do
not establish industrial-scale reliability or performance leadership.

Source file SHA256 values:

- AFIRO: `9cd304f02717cbd6f85068cb777b69d28539b22a4868ae0f0fb425f514f0eea5`
- ADLITTLE: `ed99da009e35279828219ff7f04a2cd4f170692bedf58f704b622338e4adc1f9`

Example, using locally downloaded files:

```bash
PYTHONPATH=/tmp/solvers-accuracy-build python examples/benchmark_ipm_mps.py \
  /tmp/solvers-real-lp/afiro.mps /tmp/solvers-real-lp/adlittle.mps \
  --tolerance 1e-11 --gate 1e-9 --output /tmp/ipm-mps-report.json
```

Add `--source-url afiro.mps=URL` and `--source-url adlittle.mps=URL` to include
source URLs alongside the mandatory file hashes. Reports for this session are
`/tmp/solvers-real-lp-baseline.json` and `/tmp/solvers-real-lp-tight.json`.

## Exact decisions for fixed rows

For fixed rows, row-activity presolve compares
`sum(A[i,j]*lower[j]) - b[i]` with zero using exact binary64 product accumulation
and an exact sign comparison. This refinement has since been generalized to
ambiguous endpoints of nonfixed box rows, as described below. The sparse row
copy for exact refinement is created only when needed.
The proof does not use the requested feasibility tolerance or rounded
standard-form data.

For fixed `x=y=z=1`, the equality
`1e200*x + y - 1e200*z = nextafter(1,2)` previously returned `solved` after 10
updates. Its exact left-hand side is 1, so it is infeasible. Presolve now returns
`primal_infeasible` at zero updates, with multiplier `+1`; RHS `nextafter(1,0)`
returns multiplier `-1`. RHS exactly 1 remains feasible. The refinement also
works when unrelated variables remain free.

When every variable is fixed, passing row presolve proves primal feasibility
and determines the optimizer. IPM now returns the fixed values without Newton
iterations, even at `max_iter=0`, with zero row duals (fixed-variable bound
normals can absorb any cost). Objective evaluation now uses exact product
accumulation with one rounding to double, as described below. An objective that
rounds outside the finite double range produces `numerical_error`.

Added tests cover 144 combinations of backend, sparse/dense input, equality/
inequality sense, adjacent RHS values, and cancellation magnitudes `1e200` and
`1e308`, plus four cases with unrelated free variables. Native accumulator tests
check positive/negative/zero signs and invalid-input handling. All 2,042 Python
tests, 22 native tests, and the native presolve address/undefined sanitizer
checks pass. AFIRO and ADLITTLE were rechecked at tolerance `1e-11`; all eight
backend/model runs still pass the `1e-9` accuracy gate.

## Correctly rounded IPM objectives

All IPM objective return paths now accumulate binary64 products exactly and
round the final sum once, to nearest with ties to even. This includes fixed and
bound-only optima, certificate anchors, and iterated solution recovery. The
existing integer accumulator has gained magnitude subtraction and guard/sticky
bit rounding, including subnormal results, signed underflow to zero, and
infinite overflow. It does not depend on a wider `long double` type. NaN or
infinite inputs invalidate the accumulator; native problem validation continues
to reject such input data.

Previously, fixed costs `[1e200,1,-1e200]` at point `[1,1,1]` returned objective
zero rather than one; `[1e308,1e-300,-1e308]` lost the `1e-300` term. Both are now
returned exactly. Products can individually exceed double's exponent range and
still cancel before the final rounding. Rounding of an exactly zero sum yields
positive zero; a tiny negative nonzero sum can round to negative zero.

An independent Python `Fraction` oracle checks 536 cases: normal/subnormal
halfway ties, the overflow boundary, signed zeros, random binary64 mantissas
and exponents, large cancelling products, and shuffled term order. Four more
cases cover bound-only and certificate return paths. Native tests check rounding
and invalid-input handling under address/undefined sanitizers. Objective recovery
checks for the iterated overflowing-cancellation example now also use exact
rational references instead of a rounded long-double sum.

This improves evaluation of the returned double-precision iterate. It cannot
remove errors in that iterate or make an ill-conditioned optimal objective
accurate independently of primal errors. The output remains binary64, and a
nonfinite rounded objective on a claimed optimum yields `numerical_error`.

## Cancellation-safe bound shifts

Standard-form conversion now forms each shifted RHS `b - A*offset` with the
exact binary64 product accumulator, followed by one rounding to double. An
offset is the finite lower bound, the upper bound for an upper-only variable,
or zero for a free variable. Models with no nonzero offsets in nonempty columns
retain direct RHS scaling without exact accumulation; shifted models use a
temporary sparse row copy.
The per-column triplet construction no longer subtracts offsets sequentially.

This fixes a reproduced false optimum: with `x=z=1e200`, `1<=y<=3`, and
`x+y-z=2`, minimizing `y` previously returned `solved` near `y=1`. Sequential
subtraction erased the shifted RHS of one. The corrected conversion returns
`y` about `1.9999999998` in 10 updates. Four cancelling offsets of magnitude
`1e308` also work when an intermediate sequential sum would overflow double.

Added 320 regression cases check all four backends, dense/sparse input, all
row senses, finite/lower-only/upper-only/free bounds for `y`, magnitudes
`1e20` through `1e308`, all six column orders, and intermediate overflow.
Original-row checks use exact rational arithmetic so a second floating dot
product cannot hide the same cancellation. All 2,902 Python tests and 22 native
tests pass; AFIRO/ADLITTLE still pass all eight backend/model runs at tolerance
`1e-11` and a `1e-9` accuracy gate.

Bound shifts now use original input data and round once in their final scaled
units, as described in the fixed-column section below. Row normalization uses
exact power-of-two divisors. The final RHS is still a double; the entire
optimization algorithm is not exact arithmetic.

## Exact power-of-two row normalization

Row divisors now use `2^floor(log2(max(abs(row))))`. For a nonzero row this
places the largest scaled coefficient in `[1,2)`, provided scaling is accepted.
Every scaled coefficient and RHS must multiply back to its exact original
binary64 value. If any value fails that check, the entire row retains divisor
one. This rejects partial subnormal rounding as well as overflow and erasure
to zero. Normalization remains O(nnz + rows), without per-term exact arithmetic
in its main passes.

The previous arbitrary row-maximum divisor could change a cancellation before
bound-shift evaluation. With `x=2^600`, `z=a*x`, and `a*x+y-z=2`, `1<=y<=3`,
coefficients `a=3,5,7` produced numerical breakdown at zero updates despite the
exact requirement `y=2`. Dividing by `a` rounded coefficients such as `1/3`;
the large offsets amplified that rounding. The power-of-two policy preserves
the cancellation and all three cases now solve in 10 updates, with primal
errors below `5e-9`.

Added 216 end-to-end cases cover all backends, dense/sparse inputs, three row
coefficients, three middle coefficients, and fixed-offset exponents 60, 600,
and 1018. Original constraints are evaluated with rational arithmetic. Native
checks use 2,000 randomized matrices and exact product comparisons to verify
that scaling preserves each stored coefficient and RHS. Explicit subnormal
cases check both successful exact scaling and fallback to original units.

All 3,118 Python tests, 22 native tests, and address/undefined sanitizer checks
pass. The larger held-out bounded LP benchmark still passes 400/400 cases,
with median 11 updates. AFIRO and ADLITTLE still pass all eight backend/model
runs at tolerance `1e-11` and a `1e-9` accuracy gate; worst relative objective
error is `1.40e-10`. Objective normalization and iterative arithmetic retain
independent rounding; exact row scaling is not an exact-arithmetic optimizer.

## Exact box-endpoint contradiction checks

Row-activity presolve now encloses both sides of each minimum and maximum
activity, rather than only a lower minimum and upper maximum. If an endpoint
interval cannot rule out a strict contradiction, the selected bound products
are summed exactly and compared with the original RHS. Routine rows retain
interval decisions; exact refinement uses a sparse row copy only when needed.
The interval pass takes O(nnz + rows) work and four O(rows) long-double arrays.
An infinite selected bound invalidates that exact endpoint proof.

This extends the fixed-row refinement to rows with nonfixed variables. For
`x=z=1`, `1<=y<=3`, and `1e200*x+y-1e200*z>=4`, the previous solver reported
`solved` after 10 updates, although the row maximum is exactly 3. Both RHS 4
and `nextafter(3,4)` now return `primal_infeasible` with a checked single-row
certificate at zero updates. No feasibility tolerance substitutes for the
strict sign proof. Rows with all contributing variables nonfixed are covered
as well, when cancellation occurs at their selected box endpoints.

Added 144 cases cover all backends, sparse/dense inputs, upper/lower endpoint
violations, equality and inequality senses, adjacent RHS values, and coefficients
`1e100` to `1e308`. Each returned certificate is independently checked with
Python rational arithmetic against the original box support. Native tests also
ensure attainable endpoints remain acceptable and infinite endpoints cannot
supply finite proofs.

All 3,262 Python tests, 22 native tests, and native presolve sanitizer checks
pass. The 400-case held-out bounded LP run and all eight tight-tolerance
AFIRO/ADLITTLE backend/model runs still pass. These presolve proofs do not fix
all remaining conditioning problems in feasible LPs with large fixed terms.

## Fixed-column elimination and mapped recovery

IPM standard-form construction now removes variables with identical lower and
upper bounds before row scaling and factorization. Their coefficients no longer
dominate the scaling of movable variables, and zero-width upper-bound pairs
are absent from the interior-point system. Objective normalization uses only
movable costs; even a fixed cost of `1e300` cannot erase a movable cost of
`1e-200`. Fixed costs remain in final original-data objective evaluation.

`ipm/standard_form.h` owns the transformation and explicit original-to-positive/
negative coordinate maps. It handles interspersed fixed, free, upper-only,
lower-only, and two-sided variables; upper-bound indices refer to the reduced
coordinates. Primal recovery restores fixed values exactly, and rays restore
zero fixed coordinates. Row duals keep their original row units, and all
certificates still require original-model verification. That verifier now
recognizes exact zero gradients even on finite-bound columns, avoiding spurious
box-support uncertainty from large eliminated coefficients.

All offsets are summed against the original matrix and RHS. The exact
accumulator can now round directly after a power-of-two exponent adjustment,
so an unscaled shifted RHS outside double range can still have a finite scaled
representation. For example, a fixed contribution `2^600 * 2^600` is reduced
before final conversion by a row divisor `2^600`, yielding the finite shifted
RHS `-2^600`. A separate intermediate double would overflow.

For `x=z=1`, `1<=y<=3`, and `1e200*x+y-1e200*z=2.5`, the active problem now has
one variable and unit row coefficient. It returns `y` about `2.49999999984` in
10 updates with fixed coordinates exactly one. The same mapping is tested on
coupled LPs with cancelling fixed coefficients of magnitude `1e200` and fixed
costs of magnitude `1e300`, checked against HiGHS on the reduced LP.

Added 352 Python cases cover feasible original-row activity, endpoint optima,
all backends, sparse/dense input, mixed coordinate types, primal-infeasibility
and recession certificates, coupled seeded reference LPs, and tiny movable
costs beside large fixed costs. Native tests check a known transformed matrix,
1,000 randomized transformation identities, upper-bound maps, overflow-safe
scaled RHS recovery, and 10,000 scaled-rounding comparisons with `scalbn`.

All 3,614 Python tests, 22 native tests, and native presolve address/undefined
sanitizers pass. All 400 held-out bounded LP runs and eight tight-tolerance
AFIRO/ADLITTLE backend/model runs still pass. The next section adds movable-
coordinate equilibration; general conditioning remains open work.

## Movable-coordinate equilibration and original-coordinate convergence

Standard-form construction now chooses a positive power-of-two scale for each
movable coordinate. A finite bound width supplies the preferred scale; free
and one-sided coordinates use their column norm and the largest shifted RHS
magnitude in contributing rows. Accepted matrix and cost multiplications must
be finite and reverse exactly. Bounds use an exactly accumulated difference
rounded once in scaled units. A final dyadic row pass balances the scaled
columns before unit row slacks are introduced. Unsafe scale proposals are
rejected; combined row divisors must remain representable.

For a nonnegative standard coordinate, the physical displacement is now
`column_scale * coordinate`. Primal recovery applies that map before restoring
offsets; free splits map both halves. Recession candidates are recovered in
wide arithmetic and normalized before original-model proof checks. Original
row duals retain their existing row/objective-scale recovery. Fixed coordinates
and their costs remain eliminated as described above.

A two-variable LP with base rows `[1,2]`, `[2,-1]`, normalized solution
`[0.2,0.7]`, and bounds `[0,1]` exposed the missing scaling. Reparameterizing
its variables by units `[1e-9,1e9]` or `[1e9,1e-9]` previously reached 100
updates with incorrect normalized coordinates. Both now solve in 10 updates;
the unit-scale case still takes 9. The tests also cover free and one-sided
coordinates with units from `1e-300` through `1e300`.

Before reporting `solved`, IPM now checks recovered original coordinates as
well as its internal residual/duality tests. Original row residuals are summed
exactly and evaluated in units of the largest nonfixed coefficient's binary
power. Their reference RHS removes fixed-column contributions, so large fixed
cancellations cannot hide a movable residual. Bounds use violation divided by
`1+abs(bound)`. The sparse original-row copy is cached when this check is first
needed. Failing candidates continue iteration instead of reporting success.

This catches cancellation when a very wide shifted interval cannot resolve a
small physical value. Coordinate equilibration alone could fail on `x=1`,
`-1e200<=x<=1e200` despite small transformed residuals. The exact singleton
presolve below now resolves this particular case without shifted coordinates;
coupled problems outside its eligibility conditions can still need improved
parameterizations. The recovered-coordinate convergence check is a numerical
residual criterion, not an exact optimality certificate.

Added 456 Python cases cover normalized primal/dual optima, equality and
inequality rows, finite/free/one-sided coordinates, seeded HiGHS references,
and original-unit recession proofs. Native transformation-identity tests now
include coordinate scales; additional tests reject cost-erasing scale proposals
and inaccurate recovered primals. All 4,070 Python tests, 22 native tests, and
native presolve address/undefined sanitizers pass.

`benchmark_ipm_accuracy.py` now accepts `--variable-span`, a decimal span from
0 to 600. It transforms `A/units`, `cost/units`, and upper bounds `units`, and
reports errors in the original base coordinates. Reference solves and unit
conversion are outside the timed solve call. The same 100 held-out seeds
(32 variables, 12 equality rows) were run on four backends at three unit spans:

| Unit span | Passed / total | Median / maximum updates | Worst objective error vs HiGHS |
| --- | ---: | ---: | ---: |
| 0 | 400 / 400 | 11 / 12 | 2.61e-9 |
| 24 (`1e-12` to `1e12`) | 400 / 400 | 11 / 12 | 3.82e-9 |
| 600 (`1e-300` to `1e300`) | 400 / 400 | 11 / 14 | 3.39e-9 |

All runs pass the `1e-7` base-coordinate feasibility and objective gates. These
are 1,200 transformed/backend runs of 100 base LPs, not 1,200 independent data
sets. Reproduce the strongest span with:

```bash
PYTHONPATH=/tmp/solvers-accuracy-build python examples/benchmark_ipm_accuracy.py \
  --start-seed 30 --seeds 100 --variables 32 --equalities 12 \
  --variable-span 600 --output /tmp/ipm-variable-units.json
```

AFIRO and ADLITTLE also pass all eight backend/model runs at tolerance `1e-11`
and gate `1e-9`. The stronger recovered-primal check takes 20 updates for AFIRO
and 18 for ADLITTLE (previously 15 and 17), with worst relative objective errors
`1.20e-13` and `2.75e-14`. These cases show an accuracy/iteration tradeoff;
industrial-scale reliability and general ill conditioning remain unproven.

## Exact separable-column presolve

IPM now classifies a column as unused only when every stored coefficient is
exactly zero, including columns containing explicitly stored `+0`/`-0` values.
A nonzero subnormal coefficient is not empty. Matrix data and bounds are
validated before these decisions, and single-row infeasibility proofs retain
priority.

For an unused column, any strictly positive cost selects the finite lower bound
or supplies a negative unit recession direction if that bound is infinite.
A negative cost selects the finite upper bound or a positive unit direction.
Zero cost selects a finite box anchor. These decisions use original cost signs,
without normalization or a numerical tolerance. Thus `min x - 1e-300*y`,
`x=1`, `x,y>=0` now returns `dual_infeasible` with ray `[0,1]` at zero updates;
previously it reported `solved` after nine updates with no certificate. The same
proof works for a negative smallest-subnormal cost.

Bounded unused variables are removed from standard form and recovered at their
exact optimizing endpoint. For example, an unused variable with cost `-1e-300`
and bounds `[0,5]` is returned as exactly 5, independent of its cost's magnitude
relative to constrained variables. Original-coordinate anchors accompany the
positive/negative maps, and eliminated variables have zero recession components.
If every constraint-linked variable is fixed, all remaining variables are
separable; row presolve plus these choices resolves the entire LP without
canonicalization or Newton iterations. This unifies the previous fixed-only
and zero-matrix analytic paths.

A unit recession certificate proves dual infeasibility regardless of the other
rows' feasibility. It does not alone certify primal feasibility or an unbounded
primal objective. The returned bound-compatible anchor is not claimed to satisfy
those rows. Detected single-row contradictions are returned before this ray
check; combined-row infeasibility is not globally decided first.

Added 336 Python cases cover exact tiny/subnormal cost signs, bounded endpoints,
flat free columns, dense/CSC/CSR inputs, explicitly stored zeros, smallest
nonzero coefficients, infeasibility priority, and reuse after an analytic ray.
Native tests check coordinate removal, retained nonzero columns, empty reduced
matrices, anchors, and exact decisions. All 4,406 Python tests, 22 native tests,
and native presolve address/undefined sanitizer checks pass. The 400-run
held-out benchmark at coordinate span 600 and all eight tight-tolerance
AFIRO/ADLITTLE backend/model runs still pass.

## Exact independent-singleton equality solutions

IPM can now resolve a whole LP directly when every constraint-linked, nonfixed
variable has an equality containing no other nonfixed variable. The selected
rows form independent pivots after original fixed contributions are removed;
unlinked variables retain the exact separable-column choices described above.
No original bounds or constraints are modified. If eligibility or any proof
check fails, the unchanged model proceeds to the iterative solver.

Each pivot RHS is summed exactly against original data. An exponent-scaled
quotient proposes a point, and at most four adjacent floating candidates are
checked with the exact residual `rhs - a*x`. Only exact cancellation is
accepted. This can recover a finite quotient even when RHS products overflow
or underflow double individually. The accumulator supports the additional
`-1024` exponent adjustment needed to normalize a maximum-exponent coefficient
without overflowing a finite quotient.

After all coordinates are determined, every original equality and inequality
is checked with exact product sums and every chosen point lies within its
original bounds. Hence the independent equalities fix all linked degrees of
freedom and the separable choices optimize the rest. Row duals are reconstructed
as `cost/a` on the selected pivots, with zero on other rows. Their relative
stationarity error is checked against the requested tolerance. Nonfinite or
unrepresentable nonzero multipliers cause conservative fallback.

This solves `x=1` or `x=-1` with bounds `[-1e200,1e200]` at zero updates, returning
exact primals and row duals instead of reaching 100 updates with an inaccurate
recovered point. It also resolves identity equalities `x=y=2` with costs
`[1e308,-1e308]` exactly: objective zero and no iterations. The earlier approximate
primal errors in this example were amplified into an objective around `-1.86e298`.

The presolve deliberately declines nonrepresentable quotients such as `1/3`,
conflicting duplicate equalities, violated extra coupled rows, uncovered linked
variables, and dual reconstructions that cannot meet the requested precision.
It does not turn a failed feasibility check into an unsupported infeasibility
certificate. Iteration-budget regressions use a coupled problem that remains
ineligible, while zero-budget analytic solutions are tested explicitly.

Added 508 Python cases cover wide/asymmetric bounds, dense/CSC/CSR input, all
backends, extreme coefficients and cost signs, original-unit row duals, fixed
and separable coordinates, exact full-row verification, overflow/underflowing
RHS products, conservative fallbacks, and reuse after certificates. Native tests
add 2,000 known exact quotients across random binary64 inputs, subnormal quotient
recovery, the new rounding boundary, and precision rejection. All 4,914 Python
tests, 22 native tests, and native presolve address/undefined sanitizers pass.

A controlled identity-equality LP with bounds `[-1e200,1e200]` and RHS repeating
`[-2,-1,0,1,2]` returned exact primals, unit row duals, and zero objective at
sizes 1,000, 10,000, and 50,000, all at `max_iter=0`. Three end-to-end calls per
size had medians about `0.64`, `6.43`, and `32.61` ms in this environment. The
report is `/tmp/solvers-ipm-singleton-diagonal.json`; this simple synthetic case
is not an industrial performance comparison.

The 400-run held-out benchmark at coordinate span 600 and all eight
AFIRO/ADLITTLE tight-tolerance backend/model runs still pass. Coupled wide-bound
models without the required independent pivots remain open work.

### Coupled equalities inside very wide boxes

The standard-form conversion now uses positive/negative coordinates about zero
for finite bounds crossing zero when a strictly dominant equality subsystem
determines all movable, used columns. An outward-rounded sum of the other
movable coefficients checks each candidate dominant row; fixed coefficients
do not participate. Covering every movable column with these rows gives a
nonsingular subsystem after row permutation. This sufficient condition is
conservative and does not attempt a general numerical rank computation.

Bounds on centered columns become explicit lower/upper rows with nonnegative
slacks. Original rows determine column scales before bound rows are appended.
Each bound row uses an exactly reversible power-of-two divisor, falling back
to one if scaling would lose a coefficient or bound. Primal recovery uses the
split-coordinate maps; returned row duals and candidate certificates retain
only the original rows and their original units. Original-data checks still
decide primal feasibility and every accepted infeasibility certificate.

For `A=[[1,2],[2,-1]]`, `b=[-3,4]`, `c=[1,-2]`, and bounds
`[-1e200,1e200]`, the solver previously hit 100 updates with an unusable point.
It now recovers `[1,-2]` in 10 updates. Bounds from `1e10` through `1e300`, all
four factorization backends, dense/sparse inputs, and additional original
inequalities are covered by regressions. The controlled report is
`/tmp/solvers-ipm-centered-probe.json`.

General underdetermined models keep the width-scaled formulation: centering
them can prevent convergence when the optimum is near a distant bound.
Regressions retain the optimum `[B,-B/2]` for `x+2y=0`, minimizing `-x`, with
bounds `[-B,B]`, at five widths from `1e10` to `1e300` across all backends.
Native tests also reject centering for dependent equalities and inequality-only
coverage, check exact transformation identities, and preserve tiny coefficients
in huge bound rows. An exploratory model with duplicate proportional equalities
at width `1e100` exposed a separate iteration-limit failure in the supernodal
and frontal backends. The proportional-equality presolve below addresses it.

Validation: 5,018 Python tests, 22 native tests, and address/undefined sanitizer
checks pass. The 400 held-out coordinate-span-600 LPs and eight tight-tolerance
AFIRO/ADLITTLE backend/model runs also pass. This fixes a specific conditioning
failure; general wide-box conditioning and rank-deficient models remain work.

### Exact proportional-equality elimination

The standard-form conversion removes an equality only when its entire original
coefficient row and RHS are exactly proportional to an earlier equality.
Normalized coefficient/RHS hashes propose candidates; exact binary64 product
sums verify every cross product. There is no approximate rank tolerance. The
proof works even when individual cross products overflow double or are smaller
than the smallest double subnormal. Explicit zero entries are ignored.
Inequalities, empty rows, different supports, perturbed coefficients, and
nonproportional RHS values are retained. With fewer than two equality rows,
candidate discovery skips the row-major matrix copy.

Removed equalities have no slack columns. A retained-original-row map compresses
the transformed matrix, RHS, and row divisors together while preserving any
appended bound rows. Returned duals and certificate candidates put zero on
removed rows and recover retained multipliers in original units. The primal
feasibility and certificate verifiers continue checking every original row.
The legacy unnormalized transformation remains unchanged.

For `x+2y=0`, `2x+4y=0`, minimizing `-x` in `[-1e100,1e100]^2`, the supernodal
and frontal backends previously reached 100 updates. Both now return the
optimum `[1e100,-5e99]` in 17 updates. This presolve removes proven proportional
rows; general linear dependencies involving combinations of several rows still
require further work.

The synthetic benchmark accepts `--equality-copies 1..16`, using signed powers
of two after the coordinate transformation so copies remain exactly equivalent.
With 100 held-out seeds, 32 variables, 12 independent equalities, coordinate
span 600, and four copies, all 400 backend/model runs pass the original-unit
`1e-7` primal/objective gates against HiGHS; median iterations remain 11. The
corresponding 400 runs without copies and eight tight-tolerance AFIRO/ADLITTLE
runs pass as well. Reports are `/tmp/solvers-ipm-redundant-heldout.json`,
`/tmp/solvers-ipm-redundant-original.json`, and `/tmp/solvers-real-lp-redundant.json`.

Regression coverage includes five wide-bound scales across all backends,
dense/sparse inputs, original dual/certificate recovery, fixed-column offsets,
appended bound rows, conflicting RHS values, hash collisions with overflowing
ratios, and exact products outside double's representable range. All 5,082
Python tests, 22 native tests, and native presolve address/undefined sanitizer
checks pass.

### Stalled regularization and nonnegative complementarity

The expanded published-model checks exposed ISRAEL (174 rows, 142 columns,
2,269 matrix nonzeros). With a fixed `sqrt(epsilon)` regularization floor, all
four backends reached 500 updates; relative objective errors against HiGHS
were approximately `0.0037` to `0.0046`. Reducing the floor immediately helped
ISRAEL but regressed extreme-coordinate models, so that experiment was rejected.
Refining directly against the unregularized Newton equations also failed the
existing accuracy checks and was removed.

Regularization now keeps the previous initial floor while convergence proceeds.
If the maximum primal, dual, and gap merit fails to halve for 32 updates, the
floor drops by a factor of ten, down to `1e-14`. The existing factorization
failure retries still increase regularization. This lets stalled late Newton
equations become more accurate while preserving the initially stabilizing path.

Termination now checks nonnegative complementarity in addition to the signed
objective gap. The signed gap can be small because primal/dual residual terms
cancel, even when `x.dot(s)+v.dot(w)` is still large. In homogeneous coordinates,
the additional relative gap is
`(x.dot(s)+v.dot(w))/(tau*(tau+abs(b.dot(lambda)-upper.dot(w))))`.
Products, accumulation, and the denominator use long double to retain squared
embedding scales outside double's range; invalid intermediates fail closed.
Native tests check this gap under power-of-two rescaling by `2^-900` and `2^900`
when long double has the necessary exponent range.

ISRAEL now solves in 140--144 updates across all backends, with relative
objective error at most `1.2e-9` and no measured row/bound violations. The
unmodified local fixture in `python/test_solvers/data/israel.mps` includes source
and SHA-256 provenance in that directory's README. Its offline regression
compares against HiGHS and checks original rows, bounds, finite output, and a
`1e-8` objective gate at requested solver tolerance `1e-9`. Baseline and updated
reports are `/tmp/solvers-israel-baseline.json` and
`/tmp/solvers-israel-stagnation.json`.

All 5,086 Python tests, 22 native tests, native presolve address/undefined
sanitizers, and 400 held-out coordinate-span-600 LPs with four equality copies
pass. The held-out median remains 11 updates.

The broader run covers AFIRO, ADLITTLE, E226, ETAMACRO, STAIR, SHELL, PEROLD,
and ISRAEL at tolerance `1e-9`, gate `1e-7`, and budget 250. Only 22 of 32
backend/model runs pass. ETAMACRO returns `solved` in all backends but misses
the original-row gate (relative violations `1.3e-7` to `2.9e-7`); this exposes a
remaining difference between solver and benchmark row-residual normalization.
SHELL reaches the budget in three backends and PEROLD in three others. QDLDLT
solves PEROLD but takes about 116 seconds in this environment, so correctness
alone is not evidence of competitive performance. These failures are retained
in `notes/ipm-published-2026-11-10.json`, with source URLs, SHA-256 hashes,
HiGHS references, and per-run metrics. The original ISRAEL failure report is
`notes/ipm-israel-before-2026-11-10.json`. DCMULTI in this source collection has
integer variables and was excluded from the continuous-LP benchmark; no integer
problem was silently relaxed. General accuracy and performance work remains.

### Original-row feasibility and bounded primal refinement

Recovered primals must now meet both the existing coefficient-normalized row
gate and the caller's original-row gate. The latter divides the exact row
residual by `1+min(abs(original_rhs),abs(rhs_after_fixed_columns))`. Coefficient
normalization and fixed-column offsets therefore cannot enlarge the absolute
tolerance or hide violations in zero-RHS rows. Exact products are accumulated
before rounding; overflowing intermediate shifts and cancellation are retained.
Scaled comparisons remain available when physical intermediate values overflow.

When transformed primal/dual/gap checks pass but the recovered point fails an
original constraint, bounded coordinate projections try up to eight sweeps in
original coordinates. Movable pivots are considered by decreasing coefficient
magnitude. The pivot RHS is accumulated exactly; the nearest proposal and its
adjacent floating-point values are tested against exact row residuals and box
bounds. Each accepted coordinate update reduces that row's violation. Global
acceptance still requires every original row and bound to pass, plus an exact
objective-change check against the requested relative tolerance. The objective
reference excludes fixed-variable costs, so a huge constant cannot hide a
material change. The interior iterate and input point remain untouched; a
failed refinement returns control to Newton iteration.

ETAMACRO previously returned `solved` with original relative row violations
`1.3e-7` to `2.9e-7` at requested tolerance `1e-9`. Tightening the gate alone
left three backends at the 250-update budget. With refinement, all four solve
in 67--75 updates, with measured relative row violations below `9.85e-10` and
relative objective errors below `9.6e-9` against HiGHS. The unmodified ETAMACRO
fixture and source/SHA-256 provenance are in `python/test_solvers/data`.

All 5,098 Python tests pass, including dense/CSC/CSR ETAMACRO regressions across
every backend at a `1e-9` row gate. Native tests cover all row senses, large
coefficients, exact residuals lost by scaled underflow, huge fixed offsets,
global rejection of conflicting rows, box-bound rejection, immutable inputs,
and rejection of objective changes hidden by huge fixed costs. All 22 native
tests, address/undefined sanitizer checks, and 400 held-out coordinate-span-600
LPs with four equality copies pass; held-out median iterations remain 11.

The same eight published models, four backends, tolerance `1e-9`, gate `1e-7`,
and budget 250 now pass 26 of 32 runs, up from 22. The four improvements are
ETAMACRO; no previously passing backend/model pair regressed. The six remaining
iteration-limit failures are the same SHELL/PEROLD backend pairs. The report
`notes/ipm-published-refined-2026-11-10.json` preserves original-model source
URLs/SHA-256 hashes, settings, HiGHS comparisons, all failures, and current
solver-source SHA-256 hashes. This remains a small published-model sample;
broader coverage and the outstanding convergence/performance failures remain.

### Independent stagnation signals and QDLDLT wrapper refinement

Iteration traces on PEROLD showed a nearly stationary dual residual while the
gap continued to decrease by orders of magnitude. Tracking only the maximum
merit hid that stall and delayed regularization changes. The schedule now
tracks primal, dual, and gap residuals independently, plus failed recovery of
an original-feasible primal after transformed checks pass. Each condition uses
its actual stopping threshold, including `min(adaptive_tol,tolerance)` for the
dual residual. A condition already meeting its threshold resets its history.
An unsatisfied condition that fails to halve for 32 updates lowers the shared
regularization floor by ten, down to the unchanged minimum `1e-14`.

Native schedule regressions show that shrinking large residuals cannot mask a
stuck smaller dual residual, satisfied residuals do not cause unnecessary
reductions, failed original-coordinate recovery remains visible, and the floor
stays bounded. SHELL now solves in 196 updates with simplicial LDLT and 189
with supernodal/frontal LDLT, where the latter two previously reached 250.

The IPM QDLDLT wrapper also now calls `solveWithRefinement` instead of bypassing
it with the raw solve. Its residual calculation uses the current factorized
theta and regularization vectors. The new `ipm_linear_system` native test
exercises the wrapper on a fixed eight-dimensional KKT system with an unrelated
`1e60` component: the raw solve has componentwise backward error above `1e-4`,
while the wrapper agrees with the refined standalone result below `1e-12`.
This measures equation accuracy, not a general forward-error bound.

SHELL's QDLDLT run now solves in 183 updates. All eight published models were
rerun under the same tolerance `1e-9`, gate `1e-7`, and 250-update budget,
selecting backend subsets with the benchmark's new `--backends` option. The
merged report `notes/ipm-published-schedule-2026-11-10.json` contains all 32
backend/model pairs, source and model SHA-256 hashes, and contributing run
files. Passes increase from 26 to 29 with no lost passing pair. PEROLD still
reaches the budget in simplicial, supernodal, and frontal LDLT; some residuals
of these unsuccessful runs worsen, and all metrics remain in the report.
QDLDLT solves PEROLD in 204 updates but takes about 132 seconds in this run,
leaving substantial performance work.

All 5,105 Python tests, 23 native tests, address/undefined sanitizers for native
presolve and the wrapper regression, and 400 held-out coordinate-span-600 LPs
with four equality copies pass. Held-out median iterations remain 11. Offline
SHELL regressions exercise dense/CSR input in the three non-BK backends. The
fixture's source and hash are recorded in `python/test_solvers/data/README.md`.

### BK Schur updates over sparse pivot supports

The dense Bunch--Kaufman working matrix previously visited every trailing
triangle entry for a 2x2 pivot, including zero-only contributions. Sparse inputs
now collect the exact nonzero support of the pivot column (1x1) or union of
both columns (2x2), then update only the supported triangle. Indices remain in
ascending order and affected entries retain the fused arithmetic and wide
overflow fallback. There is no numerical dropping tolerance. Pivot selection,
symmetric swaps, inertia reporting, and CSC factor extraction are unchanged.

Separate kernel instantiations preserve the original dense loops without
sparse bookkeeping. Inputs with fewer than `n*(n-1)/2` stored entries use the
sparse kernel; others use the legacy dense kernel. A sparse pivot whose support
fills its remaining rows also uses the full loop bounds. This avoids per-entry
callbacks, which were measurably expensive in size-optimized consumers.

The controlled benchmark uses deterministic banded quasi-definite matrices,
GCC 16.2.1, `-O3 -march=haswell`, one pinned CPU, one warmup per process, and
six timed samples per variant. Baseline/candidate process order is reversed
between rounds. Factorization timings exclude matrix construction, solves, and
validation; every result must pass the componentwise backward-error gate.

| Augmented size | Baseline median | Updated median | Speedup |
| ---: | ---: | ---: | ---: |
| 1,280 | 543.9 ms | 68.4 ms | 7.96x |
| 2,560 | 6,366.6 ms | 784.1 ms | 8.12x |

Factor/solution fingerprints, factor nonzero counts, pivot counts, and backward
errors match between variants. The 2,560 case has 512 two-by-two pivots and
about 694 million dense-triangle entries versus 24.1 million supported entries
in those updates. Dense controls compiled with `-Os` use 14 samples per
variant: medians change from 5.30 to 4.97 ms at size 400 and 40.24 to 40.82 ms
at size 800. These controls retain matching numerical fingerprints as well.

Reproduce the updated kernels in this x86 environment:

```bash
g++ -std=c++20 -O3 -march=haswell -DNDEBUG -I. -I/usr/include/eigen3 \
  examples/benchmark_bk_sparse.cpp -o /tmp/benchmark_bk_sparse
/tmp/benchmark_bk_sparse 256 3
/tmp/benchmark_bk_sparse 512 3
g++ -std=c++20 -Os -march=haswell -DNDEBUG -I. -I/usr/include/eigen3 \
  examples/benchmark_bk_sparse.cpp -o /tmp/benchmark_bk_dense
/tmp/benchmark_bk_dense 80 7 dense
/tmp/benchmark_bk_dense 160 7 dense
```

`notes/bk-schur-performance-2026-11-10.json` archives raw timings, compiler and
CPU metadata, memory high-water marks, fingerprints, source hashes, and the
verified pre-change header for the baseline. The workspace remains dense:
size 2,560 still allocates 50 MiB for that matrix alone. General sparse-memory
scaling requires further work.

All 32 published backend/model pairs were rerun at the previous tolerance,
gate, and iteration budget. Status, iteration count, objective, and every
reported numerical error match the previous report exactly. Passes remain
29/32, with three PEROLD failures in the non-BK backends. Recorded QDLDLT
end-to-end times improve from 74.84 to 5.77 seconds on SHELL and 131.52 to
25.04 seconds on PEROLD. These are single-run end-to-end observations; the
repeated controlled factorization measurements above quantify the kernel gain.
The full comparison is `notes/ipm-published-bk-sparse-2026-11-10.json`.

All 5,115 Python tests, 23 native tests, native linear-system/state
address/undefined sanitizer checks, and 400 held-out coordinate-span-600 LPs
pass. Added native regressions reconstruct `L*D*L^T` and check solves/inertia
under 40 permutations and full/upper/lower storage. Padded overflow/cancellation
regressions exercise the sparse kernel's 1x1 and 2x2 update paths. QDLDLT's
header documentation now describes its actual dense workspace and explicit
regularization inputs.

### IPM linear-solve validation and scalar cancellation

The IPM checks componentwise backward error against its current full KKT
matrix. A failed primary factorization or a solve above `1e-10` triggers
pivoted Eigen SparseLU on the same matrix, with monotone iterative refinement.
The fallback caches symbolic analysis for identical compressed patterns.
Failed predictor/corrector solves retry the complete direction with increased
regularization before any interior-point update is accepted.

Homogeneous gap and direction reductions use exact-product accumulation.
The scalar Schur denominator uses its positive-energy identity to avoid
subtracting large nearly equal dot products. Python results expose
`linear_fallbacks`, `linear_fallback_solves`, and `max_linear_error`; the MPS
benchmark records them. Backend labels identify the requested primary solver,
so use these counters when interpreting hybrid results.

`notes/ipm-published-linear-quality-2026-11-10.json` records 29/32 passing
published runs with unchanged tolerance, residual gates, and iteration budget.
PEROLD still fails for LDLT, supernodal, and frontal, now returning
`numerical_error`; QDLDLT solves it in 217 updates. This change does not increase
the published pass count. All 5,119 Python tests, 23 native tests, 400 held-out
coordinate-span-600 LPs, and the native linear-system address/undefined
sanitizer check pass. Native tests cover cancellation, overflow, pivoted
fallback reuse, invalid-RHS recovery, and backend replacement.

### Equilibrated KKT fallback resolves PEROLD

The pivoted LU fallback now applies a symmetric infinity-norm equilibration
sweep using powers of two: factor `D*K*D`, solve with `D*rhs`, then recover
`D*solution`. Every coefficient must survive an exact round trip; otherwise
the original matrix is factored. RHS transformations also require exact
round trips, with a common power-of-two shift to avoid overflow. Backward
errors and iterative-refinement residuals always use the original KKT matrix.

The unchanged eight-model published suite now passes **32/32** backend/model
pairs, up from 29/32. PEROLD solves in 207 updates with LDLT and 204 with
supernodal/frontal, retaining the 250-update limit and `1e-9` solver tolerance.
Its relative objective error is below `4e-10` and relative original-row
violation below `9e-10` on those three backends. These are hybrid runs: they
use the pivoted fallback, as disclosed by the result counters.

The full report, source hashes, independent HiGHS references, and before/after
statuses are in `notes/ipm-published-equilibrated-kkt-2026-11-10.json`.
All 5,122 Python tests, 23 native tests, the native linear-system
address/undefined sanitizer check, and 400 held-out coordinate-span-600 LPs
pass. The local unmodified PEROLD MPS fixture prevents dependence on network
access in regression tests. Native tests verify coefficient reversibility,
solution mappings, overflow-safe RHS transformation, and rejection of lost
subnormal coefficients. This regression suite does not establish comparative
state-of-the-art performance.

A separate public sample selected after this fix also passes 12/12 runs:
SCRS8, STANDMPS, and 25FV47 on all four backends, with unchanged tolerances
and no additional tuning. The report is
`notes/ipm-published-equilibrated-heldout-2026-11-10.json`. The largest
relative objective error in that sample is `1.34e-8` on STANDMPS, within the
benchmark's `1e-7` gate. Together the two published samples cover 11 models
and 44 backend/model pairs.

### Exact parallel-row infeasibility and certificate benchmarks

Presolve now groups exactly proportional original rows and tracks the tightest
lower and upper restrictions in each group. Normalized hashes propose matches;
exact cross products confirm proportionality and compare RHS values. A
contradiction returns a Farkas certificate built from original pivot
coefficients, so free-variable gradients cancel exactly. It does not depend on
small-integer reconstruction or a rounded division of row multipliers.

Contradictory rows with factors such as binary64 pi or sqrt(2), which previously
reached 100 updates without a certificate, are now proved infeasible with zero
updates. The verifier also uses exact RHS accumulation when all certificate
gradients vanish: this resolves positive margins as small as `2^-104` hidden
by rounded dot products. Proofs remain strict; no infeasibility tolerance was
relaxed. Nonparallel rows and overlapping intervals are retained.

`benchmark_ipm_mps.py` now accepts unambiguous optimal, infeasible, and unbounded
HiGHS reference statuses. Optimal models retain the original residual/objective
gates. Infeasible and unbounded models require a returned certificate verified
independently with Python `fractions.Fraction`, including original row senses,
variable bounds, and objective direction. Reports preserve the certificate for
rechecking. For example:

```bash
PYTHONPATH=build python examples/benchmark_ipm_mps.py \
  python/test_solvers/data/refinery.mps --max-iter 250 \
  --output /tmp/refinery-certificates.json
```

`notes/ipm-published-certificates-2026-11-10.json` records 48/48 passing runs
across 12 public LPs: the previous 44 optimal runs and four independently
verified REFINERY infeasibility certificates. Validation includes 5,642 tests
in the full Python suite plus 20 additional exact interval-oracle cases, all
23 native tests, the presolve address/undefined sanitizer check, and 400
held-out coordinate-span-600 LPs. The focused parallel-row suite contains 532
cases, covering signed scales, mixed senses, hash collisions, subnormal and
overflowing products, and feasible interval overlaps. General infeasibility
involving nonparallel row combinations still relies on iterative recovery.

### QP MPS checks and terminal OSQP polishing

`benchmark_qp_mps.py` reads continuous convex quadratic MPS models through
HiGHS, reconstructs the symmetric Hessian, and checks that conversion against
the reference objective. It checks original row/bound feasibility, objective
error, componentwise stationarity, multiplier signs, and complementarity for
both PIQP and OSQP. Equality, ranged-row and variable-bound conversions preserve
dual mappings. Maximization and objective offsets are supported. Failed or
nonfinite results stay reportable under strict JSON.

```bash
PYTHONPATH=build python examples/benchmark_qp_mps.py \
  python/test_solvers/data/atwood0.mps --output /tmp/qp-accuracy.json
```

OSQP now attempts its existing optional active-set polishing when a positive
ADMM budget is exhausted, as well as after ordinary convergence. Only an
accepted finite primal-dual pair meeting the unchanged original KKT thresholds
can change `max_iter_reached` to `solved`. Disabled polishing, zero budgets,
and rejected active sets retain their previous results. Iteration counts
continue to count ADMM updates; polishing is an additional linear solve.

On the unmodified ATWOOD0 QP at `eps_abs=eps_rel=1e-8`, this recovers an
accurate solution within the same 4,000-update budget. Relative objective
error falls from `5.00e-5` to `5.33e-14`, and the original primal/dual residuals
fall from `1.58e-5`/`1.70e-7` to about `1.4e-14`/`1.5e-14`. ATWOOD0, PRIMAL1,
and QJH now pass all six PIQP/OSQP checks at the recorded default budgets,
up from five before the change.

`notes/qp-terminal-polish-2026-11-10.json` includes before/after numerical
results, source hashes, the implementation patch, and **all failing stress
cases**. AFIRO, ADLITTLE, and ISRAEL, submitted as zero-Hessian QPs, still fail
the independent gates on both QP backends. In particular, OSQP's global
relative residual thresholds permit AFIRO original-row errors larger than
the benchmark's per-bound gate; PIQP also has unresolved convergence failures.
The combined report is therefore 6/12 passing, with the nonzero-Hessian QP
subset at 6/6. This does not establish comparative state-of-the-art behavior.

All 5,680 Python tests, 23 native tests, and the native OSQP address/undefined
sanitizer check pass. Regressions include terminal recovery, wrong active-set
rejection, disabled/zero-budget behavior, public ATWOOD0 original-data accuracy,
and quadratic MPS conversion/benchmark failure reporting.
