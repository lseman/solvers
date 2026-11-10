#!/usr/bin/env python3
"""Reproducible bounded synthetic LP checks against SciPy's HiGHS reference."""
import argparse
import json
import platform
import time

import ipm_solver as ipm
import numpy as np
import scipy
from scipy.optimize import linprog


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--start-seed", type=int, default=0)
    parser.add_argument("--variables", type=int, default=16)
    parser.add_argument("--equalities", type=int, default=6)
    parser.add_argument("--equality-copies", type=int, default=1,
                        help="1..16 copies of each equality with signed power-of-two scales")
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--variable-span", type=float, default=0.,
                        help="span of coordinate units in decimal orders, from 0 to 600")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if (args.seeds <= 0 or args.start_seed < 0 or args.variables <= args.equalities
            or args.equalities <= 0 or args.max_iter <= 0):
        parser.error("require positive counts, variables > equalities, and a nonnegative start seed")
    if not np.isfinite(args.variable_span) or not 0. <= args.variable_span <= 600.:
        parser.error("variable-span must be finite and between 0 and 600")
    if not 1 <= args.equality_copies <= 16:
        parser.error("equality-copies must be between 1 and 16")
    records = []
    kinds = [ipm.SolverType.LDLT, ipm.SolverType.SUPERNOODAL,
             ipm.SolverType.FRONTAL, ipm.SolverType.QD_LDLT]
    for seed in range(args.start_seed, args.start_seed + args.seeds):
        rng = np.random.default_rng(seed)
        matrix = rng.normal(size=(args.equalities, args.variables))
        rhs = matrix @ rng.uniform(.1, .9, args.variables)
        cost = rng.normal(size=args.variables)
        reference = linprog(cost, A_eq=matrix, b_eq=rhs,
                            bounds=[(0., 1.)] * args.variables, method="highs")
        if not reference.success:
            raise RuntimeError(f"reference failed for seed {seed}: {reference.message}")
        units = rng.permutation(np.geomspace(10.**(-args.variable_span / 2.),
                                             10.**(args.variable_span / 2.), args.variables))
        solve_matrix, solve_cost = matrix / units, cost / units
        factors = [(-1. if copy % 2 else 1.) * 2.**(copy // 2)
                   for copy in range(args.equality_copies)]
        solve_matrix = np.vstack([factor * solve_matrix for factor in factors])
        solve_rhs = np.concatenate([factor * rhs for factor in factors])
        solve_lower = np.zeros(args.variables)
        solve_senses = ["="] * len(solve_rhs)
        for kind in kinds:
            solver = ipm.ip_solver()
            solver.set_solver_type(kind)
            solver.max_iter = args.max_iter
            start = time.perf_counter()
            result = solver.solve(solve_matrix, solve_rhs, solve_cost, solve_lower,
                                  units, solve_senses, 1e-9)
            elapsed_ms = (time.perf_counter() - start) * 1000.
            x = np.asarray(result.x) / units
            finite = bool(np.isfinite(x).all())
            primal_error = (float(max(np.max(np.abs(matrix @ x - rhs)),
                                      np.max(-x), np.max(x - 1.))) if finite else None)
            objective_error = float(abs(cost @ x - reference.fun)) if finite else None
            if finite and not np.isfinite([primal_error, objective_error]).all():
                finite = False
                primal_error = objective_error = None
            passed = bool(result.status == "solved" and finite and
                          primal_error <= 1e-7 and objective_error <= 1e-7)
            records.append(dict(seed=seed, backend=str(kind), status=result.status,
                                iterations=result.iterations, solve_ms=elapsed_ms,
                                primal_error=primal_error, objective_error=objective_error,
                                passed=passed))
    report = dict(family="synthetic bounded equality LP", settings=vars(args),
                  coordinate_transform="A/units, cost/units, upper=units; errors in base units",
                  environment=dict(python=platform.python_version(), numpy=np.__version__,
                                   scipy=scipy.__version__, machine=platform.machine(),
                                   solver_module=ipm.__file__),
                  passed=sum(r["passed"] for r in records), total=len(records),
                  median_iterations=float(np.median([r["iterations"] for r in records])),
                  records=records)
    with open(args.output, "w") as destination:
        json.dump(report, destination, indent=2, allow_nan=False)
    print(json.dumps({k: report[k] for k in ("passed", "total", "median_iterations")}))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
