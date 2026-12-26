# <img src="assets/optblocks-logo.svg" alt="optBlocks Logo" width="400"/>

## optBlocks

High-performance sparse matrix solvers and optimization algorithms.

## Overview

**optBlocks** provides high-performance C++20/23 implementations of modern sparse solvers and conic optimization algorithms:

### Available Solvers

- **Linear Systems**:
  - `qdldl_ext`: QDLDL-style LDLᵀ factorization for symmetric indefinite systems
  - `ldlt_ext`: Custom simplicial LDLᵀ factorization
  - `ldlt_bk_ext`: LDLᵀ with Bunch-Kaufman pivoting + iterative refinement
  - `klu_ext`: KLU-style sparse LU factorization for circuit simulation matrices
  - `amd.h`: Approximate Minimum Degree reordering
  - `supernodes.h`: Supernode identification from symbolic analysis

- **Quadratic Programming**:
  - `osqp_ext`: OSQP solver (first-order ADMM-based QP)
  - `piqp_ext`: PIQP solver (interior-point primal-dual QP)

- **Conic Optimization**:
  - `ipm_ext`: HSDE (Homogeneous Self-Dual Embedding) interior-point method
    - Supports LP, QP, SOCP, and SDP cones
    - Exponential and power cone projections
    - Infeasibility detection via homogeneous embedding

All implementations emphasize numerical stability, cache-friendly memory layout, and SIMD optimizations.

## Features

### Linear System Solvers

- **qdldl.h**: Header-only LDLᵀ factorization for symmetric positive-definite systems
  - Cache-optimized numeric factorization
  - SIMD-accelerated solves (AVX-512, AVX2, SSE2)
  - Permutation support via orderings (e.g., AMD)
  - Iterative refinement for improved accuracy
    - Residuals accumulate in wider precision; corrections are accepted only
      when the residual infinity norm decreases
    - Python `qdldl.solve(A, b, refine_steps=2)` enables refinement by default;
      use `refine_steps=0` for factorization and solve alone
  
- **klu.h**: KLU-style sparse LU factorization for circuit simulation matrices
  - Block Triangular Form (BTF) decomposition for SPICE-like matrices
  - AMD ordering within each diagonal block
  - Sparse LU factorization with partial pivoting
  - Supernodes of 4, 8, or 16 columns share a dense update when the pivoted
    columns have matching lower-factor rows. The kernel processes eight rows
    at a time and preserves the scalar accumulation order. Short or irregular
    patterns use scalar elimination.
  - For pivot tolerances below 0.01, KLU retries with full partial pivoting
    if elimination breaks down or a multiplier exceeds 100 in magnitude.
  - Designed for unsymmetric and structurally indefinite systems
  
- **amd.h**: Approximate Minimum Degree reordering
  - Array-based implementation with SoTA micro-architecture tweaks
  - Aggressive absorption and variable coalescence
  - Bandwidth and fill reduction for sparse factorization
  
- **supernodes.h**: Supernode identification from LDLᵀ symbolic analysis
  - Relaxed structural matching for modern sparse kernels
  - Postorder traversal of elimination trees
  - Permuted column-space supernode ranges

### Quadratic Programming

- **osqp.h**: Sparse OSQP solver (first-order ADMM)
  - Fast normal-equations path with cached AᵀA
  - KKT quasi-definite path for dense constraints
  - Ruiz scaling for numerical stability
  - Adaptive penalty (rho) updates
  - Active-set polishing for feasibility
  
- **piqp.h**: PIQP solver (interior-point primal-dual method)
  - Predictor-corrector algorithm
  - Proximal-center updates for robustness
  - Pattern-reuse LLT factorizations
  - Warm-start support for iterative refinement

## Quick Start

### Python Bindings

Build the native extensions and use the Python sources directly:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
export PYTHONPATH="$PWD/python:$PWD/build:$PYTHONPATH"
```

### C++ Header-Only

Include directly for linear system solvers:

```cpp
#include "linear_system/qdldl/qdldl.h"
#include "linear_system/supernodes.h"
#include "linear_system/common/amd.h"
```

Requires C++20 or later. The core linear-system headers are Eigen-free;
Eigen adapters and optimization solvers require Eigen 3.4+. KLU additionally
links the `solvers_klu` target.

Compile solver code with IEEE floating-point semantics (for example, `-O3`
on GCC/Clang or `/fp:precise` on MSVC). Avoid `-Ofast`, `-ffast-math`, and
`/fp:fast`: infinite bounds and numerical failure checks depend on correct
NaN and infinity handling, including when using the header-only solvers.

### Example: KLU Sparse LU Factorization

```cpp
#include "linear_system/klu/klu.h"

klu::SparseCSC<int> csc;
csc.n = n; csc.Ap = std::move(Ap); csc.Ai = std::move(Ai); csc.Ax = std::move(Ax);

klu::Solver solver;
auto sym = solver.analyze(csc);
auto num = solver.factorize(csc, sym);

// Solve Ax = b
std::vector<double> x = solver.solve(num, b);
```

With the KLU extension on `PYTHONPATH`, run
`python examples/benchmark_klu_sparse.py --family blocks --refactor --repeats 9`
to time numeric refactorization of five dense diagonal blocks. The benchmark
checks the solution outside the timed interval and verifies symbolic reuse.
Omit `--refactor` for end-to-end timings or use `--reuse` for repeated solves.

### Example: LDLᵀ Factorization

```cpp
#include "linear_system/qdldl/qdldl.h"
using namespace qdldl23;

// Assemble upper-triangular CSC matrix
SparseD32 A;
A.n = n; A.Ap = std::move(Ap); A.Ai = std::move(Ai); A.Ax = std::move(Ax);
finalize_upper_inplace(A);  // coalesce dupes, check upper+diag

// Symbolic analysis
auto S = analyze_fast(A);

// Numeric factorization
auto F = refactorize(A, S);

// Solve Ax = b
std::vector<double> x(b.begin(), b.end());
solve(F, x.data());
```

### Example: AMD Reordering

```cpp
#include "linear_system/common/amd.h"

AMDReorderingArray amd(true);  // aggressive absorption
auto [perm, stats] = amd.compute_fill_reducing_permutation(A);

std::cout << "Bandwidth reduction: " << stats.bandwidth_reduction << "\n";
```

### Example: QP via OSQP

```cpp
#include "qp/osqp.h"
using namespace sosqp;

sparse_osqp_solver solver(Settings{});
auto result = solver.solve(P, q, A, l, u);

if (result.status == "solved") {
    std::cout << "Objective: " << result.obj_val << "\n";
}
```

### Example: Conic Optimization via IPM

```cpp
#include "ipm/ip_solver.h"

// Initialize solver with problem data
ip_solver solver;
solver.initialize(A, P, q, b, cones);

// Solve
if (solver.solve()) {
    auto x = solver.get_x();
    auto y = solver.get_y();
    auto obj = solver.get_objective_value();
    std::cout << "Optimal objective: " << obj << "\n";
}
```

## Repository layout and shared modules

- `linear_system/common/`: CSC storage/validation, prepared symmetric input,
  ordering, symbolic metadata, triangular solves, and dense pivoting kernels.
- `linear_system/ldlt/`, `qdldl/`, `klu/`: algorithm-specific factorization.
- `linear_system/simd/`: low-level CPU kernels; `eigen_interop/`: optional Eigen adapters.
- `ipm/`, `qp/`, `pdlp/`: optimization algorithms and their linear-system integration.
- `python/bindings/`: native bindings; `python/obp/`: Python modeling layer.
- `tests/`: C++ regression tests; `python/tests/`: Python regression tests.
- `benchmarks/`: standalone timing programs; `examples/`: usage examples.

### Matrix storage contracts

`linsys::SparseCSC<Scalar, Index>` is an owning square CSC container. Public
solver entry points validate column pointers, array lengths, and row bounds.
KLU accepts general unsymmetric matrices and retains its aggregate input type;
it shares structural validation while preserving its existing normalization rules. QDLDL requires upper-triangular input with explicit diagonal entries;
call `linsys::finalize_upper_inplace` to sort and coalesce it.

Simplicial LDLT, supernodal LDLT, and dense Bunch–Kaufman accept upper-only,
lower-only, or full symmetric storage. Duplicate values are summed within
each triangle. Full storage requires both mirrors with matching sums, within
32 scalar machine epsilons relative to `max(1, |upper sum|, |lower sum|)`.
Mixed partial triangles are rejected. Supernodal storage can also be declared
explicitly with `setSymmetricStorage`. The legacy `schur_frontal` Eigen entry
point currently delegates to simplicial elimination.

Permutations use `perm[old] = new` and `iperm[new] = old` throughout the shared
ordering interface. Bunch–Kaufman factor permutations separately describe the
original row at each pivoted factor position.

### Repeated factorizations and solves

`linsys::PreparedSymmetricCSC` caches canonical lower CSC and the input-value
scatter map after permutation. An unchanged input `Ap`/`Ai` layout updates
values without allocation or sorting. A different encoding of the same symmetric
pattern rebuilds this map. Changing the symmetric pattern requires analysis.

Simplicial LDLT prepares structural fill and contributor lists per solver
instance, retains structural zeros, and caches reciprocal pivots. Use
`refactorizeSamePattern` for numeric updates. Its warmed numeric factorization
and `solveInto` do not allocate:

```cpp
ldlt::SimplicialLDLT<> solver(A);
std::vector<double> x(A.n), workspace(A.n);
solver.refactorizeSamePattern(A);  // A.Ax may change; symmetric pattern must match
solver.solveInto(b, x, workspace);
```

The workspace must have exactly `n` elements and must not overlap input or
output. Input and output may alias. Convenience `solve` still returns an owning
vector. Supernodal `solve` and `solveMultiple` accept a `SolveWorkspace&` overload
for reusable panel/permutation scratch; each concurrent caller needs its own
workspace. Factorization and lazy factor inspection require exclusive access.

Normal-equation IPM assembly caches the product structure and rank-one
contribution destinations when `analyzePattern` receives `A`. This trades
persistent contribution storage, proportional to the sum of squared column
degrees, for cheaper repeated updates. Reanalyze when `A` changes.

Simplicial LDLT supports real floating-point scalars and signed indices; shared
symbolic ordering currently limits dimensions and input offsets to 32-bit range.
Supernodal LDLT explicitly requires `double`/`int32_t`. Standalone Bunch–Kaufman
uses sparse-aware updates where applicable, while retaining a dense working
matrix with quadratic storage.

### Building and validating the C++ core

```bash
cmake -S . -B build-core -DBUILD_PYTHON=OFF -DBUILD_IPM=OFF \
  -DBUILD_SOLVER_TESTS=ON -DBUILD_SOLVER_BENCHMARKS=ON
cmake --build build-core -j
ctest --test-dir build-core --output-on-failure
./build-core/bench_supernodal
```

`solvers_headers` contains the Eigen-free interface, `solvers_eigen` adds Eigen,
and `solvers_klu` builds the compiled LU implementation. A configuration with
`BUILD_PYTHON=OFF` and tests/benchmarks disabled needs neither Eigen nor Python.
Dependencies are fetched only when needed; installed Eigen is preferred.

Ordinary Release floating-point semantics and the existing Haswell CPU baseline
(on x86-64) are the defaults. `SOLVERS_CPU_ARCH` controls that target-scoped
baseline; set `-DSOLVERS_CPU_ARCH=` for portable code. Three incoming refinement
ratio tests are sensitive to this change in arithmetic and also fail on a clean
upstream portable build, although their monotone-error checks pass.
`SOLVERS_NATIVE_ARCH`, `SOLVERS_FAST_MATH`, and `SOLVERS_ENABLE_LTO` are explicit
opt-ins. Fast math weakens nonfinite checks and must be validated for the intended
workload. `WITH_BLAS` enables supernodal BLAS kernels only when a usable CBLAS
interface is detected. SIMD tests cover scalar and compiler-default paths;
AVX2 and AVX-512 branches are also compiled when the compiler supports them.
Execute ISA-specific binaries only on compatible CPUs.

The automatic backend heuristic combines symbolic intensity with square-front
area relative to retained panel area. Unpivoted supernodal updates compute only
the pivot columns. Tall, narrow fronts with a ratio above four still prefer
simplicial elimination; required pivoting and
explicit storage modes retain the supernodal path. This is a structural estimate,
so benchmark representative matrices and repeated-update workloads before
selecting a backend for production.

## License

MIT / Apache-2.0 (dual-licensed)

## References

- QDLDL: [github.com/oxfordcontrol/qdldl](https://github.com/oxfordcontrol/qdldl)
- KLU: Davis, T. A. et al. "Algorithm 832: KLU, a direct sparse solver for circuit simulation matrices."
- AMD: Davis, T. A. (2004). Algorithm 8xx: AMD, an approximate minimum degree ordering algorithm.
- OSQP: Stellato et al. (2020). OSQP: An Operator Splitting Solver for Quadratic Programs.
- PIQP: [github.com/PREDICT-EPFL/piqp](https://github.com/PREDICT-EPFL/piqp)
