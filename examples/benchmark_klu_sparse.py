"""Sparse LU end-to-end benchmark with planted solutions and raw residuals."""
import argparse
import json
import math
import platform
import statistics
from pathlib import Path
from time import perf_counter

import klu
import numpy as np
import scipy
import scipy.sparse as sp


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["tridiagonal", "grid", "blocks"], default="tridiagonal")
    parser.add_argument("--sizes", type=int, nargs="+")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--refine-steps", type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reuse", action="store_true", help="factor once, time repeated RHS solves")
    mode.add_argument("--refactor", action="store_true",
                      help="time numeric refactorization with cached symbolic analysis")
    args = parser.parse_args()
    if args.sizes is None:
        args.sizes = {"blocks": [320, 640, 1280, 2560], "grid": [1024, 4096, 10000],
                      "tridiagonal": [1000, 10000, 50000]}[args.family]
    if args.repeats < 1 or min(args.sizes) < 1:
        parser.error("sizes and repeats must be positive")
    if args.refine_steps < 0:
        parser.error("refine steps must be nonnegative")
    cases = []
    for n in args.sizes:
        if args.family == "tridiagonal":
            A = sp.diags([-.5*np.ones(n-1), 3*np.ones(n), np.ones(n-1)],
                         [-1, 0, 1], format="csc")
        elif args.family == "blocks":
            # Five dense blocks keep overall density below the sparse LU cutoff.
            if n % 5:
                parser.error("block matrix sizes must be multiples of five")
            block = np.random.default_rng(17).standard_normal((n // 5, n // 5))
            block += np.diag(1. + np.sum(np.abs(block), axis=1))
            A = sp.kron(sp.eye(5), block, format="csc")
        else:
            side = math.isqrt(n)
            if side * side != n:
                parser.error("grid sizes must be perfect squares")
            I = sp.eye(side, format="csc")
            T = sp.diags([-np.ones(side-1), 4*np.ones(side), -np.ones(side-1)],
                         [-1, 0, 1], format="csc")
            B = sp.diags([-np.ones(side-1), -np.ones(side-1)], [-1, 1],
                         shape=(side, side), format="csc")
            A = sp.kron(I, T, format="csc") + sp.kron(B, I, format="csc")
        matrix_norm = float(np.asarray(abs(A).sum(axis=1)).max())
        expected = np.linspace(-1., 2., n)
        rhs = A @ expected
        factor = None
        setup_sec = None
        if args.reuse or args.refactor:
            factor = klu.Factorization()
            setup_start = perf_counter()
            factor.compute(A)
            setup_sec = perf_counter() - setup_start
        samples = []
        error = backward_error = 0.
        for _ in range(args.repeats):
            start = perf_counter()
            if factor is None:
                result = klu.solve(A, rhs, refine_steps=args.refine_steps)
                x = result["x"]
            elif args.refactor:
                factor.compute(A)
            else:
                x = factor.solve(rhs, refine_steps=args.refine_steps)
            samples.append(perf_counter() - start)
            if factor is not None:
                result = factor.info()
                if args.refactor:
                    if result["symbolic_analyses"] != 1:
                        raise RuntimeError("refactorization repeated symbolic analysis")
                    x = factor.solve(rhs, refine_steps=args.refine_steps)
            error = max(error, float(np.linalg.norm(x-expected, np.inf)))
            denominator = matrix_norm*np.linalg.norm(x, np.inf) + np.linalg.norm(rhs, np.inf)
            backward_error = max(backward_error, float(np.linalg.norm(A@x-rhs, np.inf)/denominator))
            if not np.isfinite(x).all() or error > 1e-10 or backward_error > 1e-12:
                raise RuntimeError(f"LU accuracy gate failed at n={n}")
        cases.append({"n": n, "input_nnz": A.nnz,
                      "input_bytes": A.data.nbytes+A.indices.nbytes+A.indptr.nbytes,
                      "stored_factor_nnz": result["nnz_L"]+result["nnz_U"],
                      "samples_sec": samples, "setup_sec": setup_sec,
                      ("median_refactor_sec" if args.refactor else
                       "median_solve_sec" if args.reuse else "median_end_to_end_sec"): statistics.median(samples),
                      "max_solution_error": error, "max_normwise_backward_error": backward_error})
    report = {"python": platform.python_version(), "numpy": np.__version__,
              "scipy": scipy.__version__, "extension": klu.__file__,
              "platform": platform.platform(), "reuse": args.reuse, "refactor": args.refactor,
              "refine_steps": args.refine_steps, "family": args.family, "repeats": args.repeats, "cases": cases}
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(serialized)
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
