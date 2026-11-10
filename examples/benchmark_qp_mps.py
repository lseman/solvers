#!/usr/bin/env python3
"""Check public convex QPs against HiGHS and original-data KKT conditions."""
import argparse
import hashlib
import importlib
import json
import platform
from pathlib import Path
from time import perf_counter

import highspy
import numpy as np
from scipy.sparse import csc_matrix, diags, eye, vstack


def load_problem(path):
    reference = highspy.Highs()
    reference.setOptionValue("output_flag", False)
    if reference.readModel(str(path)) != highspy.HighsStatus.kOk:
        raise ValueError(f"could not read {path}")
    reference.ensureColwise()
    model, lp = reference.getModel(), reference.getLp()
    if any(t != highspy.HighsVarType.kContinuous for t in lp.integrality_):
        raise ValueError("benchmark requires continuous variables")
    n = lp.num_col_
    hessian = model.hessian_
    if len(hessian.value_):
        P = csc_matrix((hessian.value_, hessian.index_, hessian.start_), shape=(n, n))
        if hessian.format_ == highspy.HessianFormat.kTriangular:
            P = (P + P.T - diags(P.diagonal())).tocsc()
    else:
        P = csc_matrix((n, n))
    raw = lp.a_matrix_
    A = csc_matrix((raw.value_, raw.index_, raw.start_), shape=(lp.num_row_, n))
    C = vstack((A, eye(n)), format="csc")
    lower, upper = np.r_[lp.row_lower_, lp.col_lower_], np.r_[lp.row_upper_, lp.col_upper_]
    sign = 1. if lp.sense_ == highspy.ObjSense.kMinimize else -1.
    equality = np.isfinite(lower) & (lower == upper)
    up, lo = ~equality & np.isfinite(upper), ~equality & np.isfinite(lower)
    return dict(reference=reference, P=P, q=np.array(lp.col_cost_), offset=lp.offset_, sign=sign,
                C=C, lower=lower, upper=upper, equality=equality, up=up, lo=lo,
                A=C[equality, :].tocsc(), b=lower[equality],
                G=vstack((C[up, :], -C[lo, :]), format="csc"), h=np.r_[upper[up], -lower[lo]])


def check_solution(problem, result, backend, optimum):
    x = np.asarray(result["x"])
    P, q, C = problem["P"], problem["q"], problem["C"]
    if backend == "piqp":
        raw_y, raw_z = np.asarray(result["y"]), np.asarray(result["z"])
        if (raw_y.shape != (problem["A"].shape[0],) or raw_z.shape != (problem["G"].shape[0],) or
                not np.isfinite(raw_y).all() or not np.isfinite(raw_z).all()):
            return dict(finite=False)
        y = np.zeros(C.shape[0])
        y[problem["equality"]] = raw_y
        count = np.count_nonzero(problem["up"])
        y[problem["up"]] += raw_z[:count]
        y[problem["lo"]] -= raw_z[count:]
    else:
        y = np.asarray(result["y"])
    if x.shape != (P.shape[0],) or y.shape != (C.shape[0],) or not np.isfinite(x).all() or not np.isfinite(y).all():
        return dict(finite=False)
    wide_x, wide_y = x.astype(np.longdouble), y.astype(np.longdouble)
    wide_P, wide_C = P.astype(np.longdouble), C.astype(np.longdouble)
    wide_q = problem["sign"] * q.astype(np.longdouble)
    values, Px = wide_C @ wide_x, problem["sign"] * (wide_P @ wide_x)
    objective = problem["sign"] * (.5 * wide_x @ Px + wide_q @ wide_x) + problem["offset"]
    primal_error = sign_error = complementarity = np.longdouble(0.)
    for value, dual, lower, upper in zip(values, wide_y, problem["lower"], problem["upper"]):
        if np.isfinite(lower): primal_error = max(primal_error, (lower - value) / (1. + abs(lower)))
        if np.isfinite(upper): primal_error = max(primal_error, (value - upper) / (1. + abs(upper)))
        if lower == upper: continue
        bound = upper if dual > 0 else lower
        if np.isfinite(bound): complementarity += abs(dual * (value - bound))
        elif dual != 0.: sign_error = max(sign_error, abs(dual) / (1. + abs(dual)))
    stationarity = Px + wide_q + wide_C.T @ wide_y
    magnitude = 1. + abs(wide_P) @ abs(wide_x) + abs(wide_q) + abs(wide_C.T) @ abs(wide_y)
    errors = dict(objective=float(objective), relative_objective_error=float(abs(objective - optimum) / (1. + abs(optimum))),
                  primal_error=float(primal_error), stationarity_error=float(np.max(abs(stationarity) / magnitude, initial=0.)),
                  dual_sign_error=float(sign_error), complementarity_error=float(complementarity / (1. + abs(wide_x @ Px) + abs(wide_q @ wide_x))))
    return dict(finite=bool(np.isfinite(list(errors.values())).all()), **errors)


def json_safe(value):
    if isinstance(value, dict): return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, list): return [json_safe(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value): return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--backends", nargs="+", choices=["piqp", "osqp"], default=["piqp", "osqp"])
    parser.add_argument("--tolerance", type=float, default=1e-8)
    parser.add_argument("--gate", type=float, default=1e-7)
    parser.add_argument("--piqp-max-iter", type=int, default=300)
    parser.add_argument("--osqp-max-iter", type=int, default=4000)
    parser.add_argument("--source-url", action="append", default=[], metavar="NAME=URL")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (not np.isfinite([args.tolerance, args.gate]).all() or min(args.tolerance, args.gate) <= 0 or
            min(args.piqp_max_iter, args.osqp_max_iter) <= 0):
        parser.error("tolerances, gate and iteration budgets must be positive and finite")
    sources = dict(item.split("=", 1) for item in args.source_url)
    records, models = [], []
    for path in args.paths:
        problem = load_problem(path)
        reference = problem["reference"]
        reference.run()
        if reference.getModelStatus() != highspy.HighsModelStatus.kOptimal:
            raise ValueError(f"reference must be optimal: {path}")
        optimum = reference.getObjectiveValue()
        reference_x = np.array(reference.getSolution().col_value)
        converted_objective = .5 * reference_x @ (problem["P"] @ reference_x) + problem["q"] @ reference_x + problem["offset"]
        if abs(converted_objective - optimum) > 1e-10 * (1. + abs(optimum)):
            raise ValueError(f"Hessian conversion does not reproduce reference objective: {path}")
        models.append(dict(name=path.name, path=str(path.resolve()), source_url=sources.get(path.name),
                           sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           variables=problem["P"].shape[0], rows=problem["C"].shape[0],
                           hessian_nnz=problem["P"].nnz, reference_objective=optimum))
        for backend in args.backends:
            module = importlib.import_module(backend)
            cfg = module.PIQPSettings() if backend == "piqp" else module.Settings()
            cfg.eps_abs = cfg.eps_rel = args.tolerance
            cfg.max_iter = args.piqp_max_iter if backend == "piqp" else args.osqp_max_iter
            start = perf_counter()
            P, q = problem["sign"] * problem["P"], problem["sign"] * problem["q"]
            if backend == "piqp":
                result = module.solve(P, q, A=problem["A"], b=problem["b"], G=problem["G"], h=problem["h"], settings=cfg)
            else:
                result = module.solve(P, q, problem["C"], problem["lower"], problem["upper"], settings=cfg)
            elapsed = perf_counter() - start
            errors = check_solution(problem, result, backend, optimum)
            passed = bool(result["status"] == "solved" and errors["finite"] and
                          max(v for k, v in errors.items() if k.endswith("error")) <= args.gate)
            records.append(dict(model=path.name, backend=backend, status=result["status"],
                                iterations=result.get("iterations", result.get("iters")), solve_ms=1000. * elapsed,
                                reported_residuals=result["residuals"], passed=passed, **errors))
            if backend == "piqp":
                for key in ("augmented_factorizations", "augmented_solves", "max_augmented_backward_error"):
                    records[-1][key] = result[key]
            print(json.dumps(json_safe(records[-1]), allow_nan=False), flush=True)
    report = dict(environment=dict(python=platform.python_version(), numpy=np.__version__, highs=highspy.Highs().version(),
                                   modules={name: importlib.import_module(name).__file__ for name in args.backends}),
                  settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items() if k != "paths"},
                  models=models, records=records, passed=sum(r["passed"] for r in records), total=len(records))
    args.output.write_text(json.dumps(json_safe(report), indent=2, allow_nan=False) + "\n")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
