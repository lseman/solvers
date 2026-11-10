"""Sparse PIQP/OSQP baseline with planted optima and independent KKT checks.

Place the built extension on PYTHONPATH. Timings include Python conversion,
setup, and solve. All generated matrices retain sparse storage.
"""

import argparse
import importlib
import json
import platform
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import scipy.sparse as sp



def problem(n):
    p = max(1, n // 10)
    P = sp.diags([-0.5 * np.ones(n - 1), 3 * np.ones(n),
                  -0.5 * np.ones(n - 1)], [-1, 0, 1], format="csc")
    A = sp.eye(n, format="csc")[:p, :].tocsc()
    G = -sp.eye(n, format="csc")
    target = np.ones(n)
    target[:p] = 2
    y_star, z_star = np.ones(p), np.ones(n)
    z_star[:p] = 0
    q = -P @ target - A.T @ y_star - G.T @ z_star
    return P, q, A, A @ target, G, -np.ones(n), target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", choices=["piqp", "osqp"], default="piqp")
    parser.add_argument("--sizes", type=int, nargs="+", default=[1000, 10000, 50000])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--row-scales", type=float, nargs="+", default=[1.0])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or min(args.sizes) < 1:
        parser.error("sizes and repeats must be positive")
    if not np.isfinite(args.row_scales).all() or min(args.row_scales) <= 0:
        parser.error("row scales must be finite and positive")
    module = importlib.import_module(args.solver)
    settings = module.PIQPSettings() if args.solver == "piqp" else module.Settings()
    settings.eps_abs = settings.eps_rel = 1e-8
    cases = []
    for n in args.sizes:
        P, q, A, b, G, h, target = problem(n)
        for row_scale in args.row_scales:
            scaled_A, scaled_G = row_scale * A, row_scale * G
            scaled_b, scaled_h = row_scale * b, row_scale * h
            constraints = sp.vstack((scaled_A, scaled_G), format="csc")
            lower = np.concatenate((scaled_b, np.full(G.shape[0], -np.inf)))
            upper = np.concatenate((scaled_b, scaled_h))
            matrices = (P, scaled_A, scaled_G) if args.solver == "piqp" else (P, constraints)
            timings = []
            worst_error = 0.0
            worst_errors = np.zeros(6)
            iteration_samples = []
            for _ in range(args.repeats):
                start = perf_counter()
                if args.solver == "piqp":
                    result = module.solve(P, q, A=scaled_A, b=scaled_b, G=scaled_G, h=scaled_h, settings=settings)
                else:
                    result = module.solve(P, q, constraints, lower, upper, settings=settings)
                timings.append(perf_counter() - start)
                x = result["x"]
                if args.solver == "piqp":
                    y, z = result["y"], result["z"]
                else:
                    y, z = result["y"][:len(b)], result["y"][len(b):]
                y, z = row_scale * y, row_scale * z
                errors = [np.max(abs(x - target)), np.max(abs(A @ x - b)),
                          np.max(np.maximum(G @ x - h, 0)),
                          np.max(abs(P @ x + q + A.T @ y + G.T @ z)),
                          np.max(np.maximum(-z, 0)), np.max(abs(z * (G @ x - h)))]
                if result["status"] != "solved" or not np.isfinite(errors).all() or max(errors) > 1e-6:
                    raise RuntimeError(f"KKT or solution check failed: {n=}, {result['status']=}, {errors=}")
                worst_error = max(worst_error, max(errors))
                worst_errors = np.maximum(worst_errors, errors)
                iteration_samples.append(result.get("iterations", result.get("iters")))
            cases.append({"n": n, "row_scale": row_scale, "equality_rows": A.shape[0], "inequality_rows": G.shape[0],
                          "input_nnz": sum(matrix.nnz for matrix in matrices),
                          "matrix_storage_bytes": sum(matrix.data.nbytes + matrix.indices.nbytes
                                                      + matrix.indptr.nbytes for matrix in matrices),
                          "median_end_to_end_sec": statistics.median(timings),
                          "samples_sec": timings, "iterations": iteration_samples[-1],
                          "iteration_samples": iteration_samples,
                          "worst_errors": dict(zip(("solution", "equality", "inequality",
                                                    "stationarity", "dual_sign", "complementarity"),
                                                   map(float, worst_errors))),
                          "worst_absolute_kkt_or_solution_error": float(worst_error)})
    report = {"python": platform.python_version(), "numpy": np.__version__,
              "scipy": scipy.__version__, "solver": args.solver, "extension": module.__file__,
              "platform": platform.platform(), "eps_abs": settings.eps_abs,
              "eps_rel": settings.eps_rel, "accuracy_gate": 1e-6,
              "repeats": args.repeats, "row_scales": args.row_scales, "cases": cases}
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(serialized)
    else:
        print(serialized, end="")


if __name__ == "__main__":
    main()
