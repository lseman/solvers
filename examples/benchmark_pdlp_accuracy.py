"""Seeded LP accuracy comparison with HiGHS and planted primal/dual optima.

Run with the extension directory on PYTHONPATH. This is an accuracy workload,
not a performance comparison: small GPU jobs are dominated by launch overhead.
"""

import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import scipy.optimize as opt
import scipy.sparse as sp

import pdlp


def planted_lp(seed, scaled, n=40, m_ineq=30, m_eq=10):
    rng = np.random.default_rng(seed)
    lower = -np.ones(n)
    upper = np.full(n, 2.0)
    x = rng.uniform(-0.5, 1.5, n)
    x[: n // 3] = lower[: n // 3]
    x[n // 3 : 2 * (n // 3)] = upper[n // 3 : 2 * (n // 3)]
    normal = np.zeros(n)
    normal[: n // 3] = rng.uniform(0.2, 2.0, n // 3)
    normal[n // 3 : 2 * (n // 3)] = -rng.uniform(0.2, 2.0, n // 3)
    G = sp.random(m_ineq, n, density=0.2, random_state=rng,
                  data_rvs=rng.standard_normal, format="csc")
    A = sp.random(m_eq, n, density=0.3, random_state=rng,
                  data_rvs=rng.standard_normal, format="csc")
    slack = rng.uniform(0.2, 2.0, m_ineq)
    slack[: m_ineq // 2] = 0.0
    y = np.zeros(m_ineq)
    y[: m_ineq // 2] = rng.uniform(0.2, 2.0, m_ineq // 2)
    z = rng.normal(size=m_eq)
    h = G @ x - slack
    b = A @ x
    c = G.T @ y + A.T @ z + normal
    if scaled:
        # Equivalent LP under row and variable scaling, spanning four orders.
        row_g = 10.0 ** rng.uniform(-2, 2, m_ineq)
        row_a = 10.0 ** rng.uniform(-2, 2, m_eq)
        col = 10.0 ** rng.uniform(-2, 2, n)
        G = (sp.diags(row_g) @ G @ sp.diags(col)).tocsc()
        A = (sp.diags(row_a) @ A @ sp.diags(col)).tocsc()
        h, b = row_g * h, row_a * b
        c, x = col * c, x / col
        lower, upper = lower / col, upper / col
    return c, G, h, A, b, lower, upper, float(c @ x)


def quality(c, G, h, A, b, lower, upper, x, y, optimum):
    """Recompute quality using raw inputs; all benchmark bounds are finite."""
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        return {"finite": False}
    yi, ye = y[: len(h)], y[len(h) :]
    gradient = c - G.T @ yi - A.T @ ye
    primal = float(c @ x)
    # Infimum of the Lagrangian over the box. This is a rigorous dual lower
    # bound when yi >= 0, regardless of whether x is at a bound.
    dual = float(h @ yi + b @ ye + lower @ np.maximum(gradient, 0)
                 + upper @ np.minimum(gradient, 0))
    row_residual = np.concatenate((np.maximum(h - G @ x, 0), A @ x - b))
    bound_residual = np.maximum(lower - x, 0) + np.maximum(x - upper, 0)
    return {
        "finite": True,
        "primal_objective": primal,
        "dual_objective": dual,
        "relative_objective_error": abs(primal - optimum) / (1 + abs(optimum)),
        "relative_gap": abs(primal - dual) / (1 + abs(primal) + abs(dual)),
        "relative_row_residual": float(np.linalg.norm(row_residual)
                                       / (1 + np.linalg.norm(np.concatenate((h, b))))),
        "relative_bound_residual": float(np.linalg.norm(bound_residual)
                                         / (1 + np.linalg.norm(x))),
        "dual_sign_violation": float(np.max(np.maximum(-yi, 0), initial=0)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--device", choices=("cpu", "cuda", "both"), default="cpu")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.seeds <= 0:
        parser.error("--seeds must be positive")
    devices = ["cpu", "cuda"] if args.device == "both" else [args.device]
    if "cuda" in devices and not pdlp.cuda_available():
        parser.error("CUDA requested but unavailable")
    settings = {"eps_tol": 1e-7, "iteration_limit": 50000}
    acceptance = 1e-6
    records = []
    for seed in range(args.seeds):
        for scaled in (False, True):
            c, G, h, A, b, lower, upper, optimum = planted_lp(seed, scaled)
            start = perf_counter()
            reference = opt.linprog(c, A_ub=-G, b_ub=-h, A_eq=A, b_eq=b,
                                    bounds=list(zip(lower, upper)), method="highs",
                                    options={"primal_feasibility_tolerance": 1e-9,
                                             "dual_feasibility_tolerance": 1e-9})
            reference_time = perf_counter() - start
            if not reference.success or abs(reference.fun - optimum) > 1e-7 * (1 + abs(optimum)):
                raise RuntimeError(f"HiGHS did not validate planted optimum: {seed=}, {scaled=}")
            ref_y = np.concatenate((-reference.ineqlin.marginals, reference.eqlin.marginals))
            ref_quality = quality(c, G, h, A, b, lower, upper, reference.x, ref_y, optimum)
            if not ref_quality["finite"] or any(
                ref_quality[key] > acceptance for key in (
                    "relative_objective_error", "relative_gap", "relative_row_residual",
                    "relative_bound_residual", "dual_sign_violation")
            ):
                raise RuntimeError(f"HiGHS quality check failed: {seed=}, {scaled=}")
            for device in devices:
                start = perf_counter()
                x, y, status, info = pdlp.solve(c, G, h, A, b, lower, upper,
                                                device=device, **settings)
                elapsed = perf_counter() - start
                metrics = quality(c, G, h, A, b, lower, upper, x, y, optimum)
                passed = status == "optimal" and metrics["finite"] and all(
                    metrics[key] <= acceptance for key in (
                        "relative_objective_error", "relative_gap", "relative_row_residual",
                        "relative_bound_residual", "dual_sign_violation"))
                records.append({"seed": seed, "scaled": scaled, "device": device,
                                "status": status, "passed": passed,
                                "iterations": info["iterations"], "elapsed_sec": elapsed,
                                "metrics": metrics, "highs_metrics": ref_quality,
                                "highs_elapsed_sec": reference_time})
    report = {
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "platform": platform.platform(),
                        "extension": pdlp.__file__,
                        "threads": {key: os.environ.get(key) for key in (
                            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}},
        "settings": settings, "acceptance": acceptance,
        "workload": {"seeds": args.seeds, "variables": 40,
                     "inequalities": 30, "equalities": 10,
                     "scaling": "identity and independent row/column factors in [1e-2, 1e2]"},
        "passed": sum(record["passed"] for record in records), "total": len(records),
        "cases": records,
    }
    serialized = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(serialized)
    else:
        print(serialized, end="")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
