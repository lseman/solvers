#!/usr/bin/env python3
"""Check continuous MPS LPs with original-data residuals and a HiGHS reference."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
import time
from fractions import Fraction

import highspy
import ipm_solver as ipm
import numpy as np
from scipy.sparse import csc_matrix


def load_problem(path):
    reference = highspy.Highs()
    reference.setOptionValue("output_flag", False)
    if reference.readModel(str(path)) != highspy.HighsStatus.kOk:
        raise ValueError(f"could not read {path}")
    reference.ensureColwise()
    lp = reference.getLp()
    if (any(t != highspy.HighsVarType.kContinuous for t in lp.integrality_) or
            len(reference.getModel().hessian_.value_)):
        raise ValueError("benchmark supports continuous linear programs only")
    sparse = lp.a_matrix_
    matrix = csc_matrix((sparse.value_, sparse.index_, sparse.start_),
                        shape=(lp.num_row_, lp.num_col_))
    row_lo, row_hi = np.array(lp.row_lower_), np.array(lp.row_upper_)
    indices, rhs, senses = [], [], []
    for row, (lower, upper) in enumerate(zip(row_lo, row_hi)):
        if lower == upper and np.isfinite(lower):
            indices.append(row); rhs.append(lower); senses.append("=")
        else:
            if np.isfinite(lower):
                indices.append(row); rhs.append(lower); senses.append(">=")
            if np.isfinite(upper):
                indices.append(row); rhs.append(upper); senses.append("<=")
    sign = 1. if lp.sense_ == highspy.ObjSense.kMinimize else -1.
    return dict(reference=reference, matrix=matrix, row_lo=row_lo, row_hi=row_hi,
                solve_matrix=matrix[indices, :].tocsc(), rhs=np.array(rhs), senses=senses,
                cost=np.array(lp.col_cost_), lower=np.array(lp.col_lower_),
                upper=np.array(lp.col_upper_), sign=sign, offset=lp.offset_)


def bound_errors(values, lower, upper):
    """Absolute violation and violation normalized by 1+the finite bound."""
    if not np.isfinite(values).all():
        return float("inf"), float("inf")
    absolute, normalized = 0., 0.
    for bounds, residuals in ((lower, lower - values), (upper, values - upper)):
        mask = np.isfinite(bounds)
        violations = np.maximum(residuals[mask], 0.)
        if violations.size:
            absolute = max(absolute, float(np.max(violations)))
            normalized = max(normalized, float(np.max(violations / (1. + np.abs(bounds[mask])))))
    return absolute, normalized


def exact_row_products(matrix, vector):
    """Independent rational arithmetic on the original binary64 coefficients."""
    products = [Fraction(0) for _ in range(matrix.shape[0])]
    for col in range(matrix.shape[1]):
        for index in range(matrix.indptr[col], matrix.indptr[col + 1]):
            products[matrix.indices[index]] += Fraction(float(matrix.data[index])) * vector[col]
    return products


def verify_exact_box_certificate(problem, ray):
    matrix = problem["solve_matrix"]
    ray = np.asarray(ray, dtype=float)
    if ray.shape != (matrix.shape[0],) or not np.isfinite(ray).all():
        return False
    for sense, y in zip(problem["senses"], ray):
        if (sense == ">=" and y < 0) or (sense == "<=" and y > 0):
            return False
    exact_ray = [Fraction(float(y)) for y in ray]
    rhs = sum(Fraction(float(b)) * y for b, y in zip(problem["rhs"], exact_ray))
    support = Fraction(0)
    for col in range(matrix.shape[1]):
        gradient = sum(Fraction(float(matrix.data[index])) * exact_ray[matrix.indices[index]]
                       for index in range(matrix.indptr[col], matrix.indptr[col + 1]))
        if gradient == 0:
            continue
        bound = problem["upper"][col] if gradient > 0 else problem["lower"][col]
        if not np.isfinite(bound):
            return False
        support += gradient * Fraction(float(bound))
    return rhs > support


def verify_exact_recession_certificate(problem, ray):
    matrix = problem["solve_matrix"]
    ray = np.asarray(ray, dtype=float)
    if ray.shape != (matrix.shape[1],) or not np.isfinite(ray).all():
        return False
    for value, lower, upper in zip(ray, problem["lower"], problem["upper"]):
        if (np.isfinite(lower) and value < 0) or (np.isfinite(upper) and value > 0):
            return False
    exact_ray = [Fraction(float(d)) for d in ray]
    for product, sense in zip(exact_row_products(matrix, exact_ray), problem["senses"]):
        if ((sense == "=" and product != 0) or (sense == ">=" and product < 0) or
                (sense == "<=" and product > 0)):
            return False
    return sum(Fraction(float(problem["sign"] * cost)) * d
               for cost, d in zip(problem["cost"], exact_ray)) < 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-url", action="append", default=[], metavar="NAME=URL")
    parser.add_argument("--tolerance", type=float, default=1e-9)
    parser.add_argument("--gate", type=float, default=1e-7)
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument("--backends", nargs="+", default=["ldlt", "supernodal", "frontal", "qd_ldlt"],
                        choices=["ldlt", "supernodal", "frontal", "qd_ldlt"])
    args = parser.parse_args()
    if (not np.isfinite(args.tolerance) or args.tolerance <= 0. or
            not np.isfinite(args.gate) or args.gate <= 0. or args.max_iter <= 0):
        parser.error("tolerance, gate, and max-iter must be positive and finite")
    sources = dict(item.split("=", 1) for item in args.source_url)
    backend_types = dict(ldlt=ipm.SolverType.LDLT, supernodal=ipm.SolverType.SUPERNOODAL,
                         frontal=ipm.SolverType.FRONTAL, qd_ldlt=ipm.SolverType.QD_LDLT)
    kinds = [backend_types[name] for name in args.backends]
    models, records = [], []
    for path in args.paths:
        problem = load_problem(path)
        reference = problem.pop("reference")
        reference.run()
        reference_status = reference.getModelStatus()
        optimal = reference_status == highspy.HighsModelStatus.kOptimal
        infeasible = reference_status == highspy.HighsModelStatus.kInfeasible
        unbounded = reference_status == highspy.HighsModelStatus.kUnbounded
        if not (optimal or infeasible or unbounded):
            raise ValueError(f"reference status is inconclusive for this benchmark: {path}")
        optimum = reference.getObjectiveValue() if optimal else None
        matrix = problem["matrix"]
        models.append(dict(name=path.name, path=str(path.resolve()),
                           source_url=sources.get(path.name), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           rows=matrix.shape[0], columns=matrix.shape[1], nnz=matrix.nnz,
                           converted_rows=problem["solve_matrix"].shape[0], reference_objective=optimum,
                           reference_status=reference.modelStatusToString(reference_status)))
        for kind in kinds:
            solver = ipm.ip_solver()
            solver.set_solver_type(kind)
            solver.max_iter = args.max_iter
            start = time.perf_counter()
            result = solver.solve(problem["solve_matrix"], problem["rhs"],
                                  problem["sign"] * problem["cost"], problem["lower"],
                                  problem["upper"], problem["senses"], args.tolerance)
            elapsed_ms = (time.perf_counter() - start) * 1000.
            x = np.asarray(result.x)
            finite = bool(x.shape == (matrix.shape[1],) and np.isfinite(x).all())
            objective = row_error = row_relative = bound_error = bound_relative = objective_error = None
            if optimal and finite:
                objective = float(np.sum(problem["cost"].astype(np.longdouble) * x.astype(np.longdouble))
                                  + problem["offset"])
                row_error, row_relative = bound_errors(matrix @ x, problem["row_lo"], problem["row_hi"])
                bound_error, bound_relative = bound_errors(x, problem["lower"], problem["upper"])
                objective_error = abs(objective - optimum) / (1. + abs(optimum))
                finite = bool(np.isfinite([objective, row_error, row_relative, bound_error,
                                          bound_relative, objective_error]).all())
            certificate = certificate_kind = certificate_verified = None
            if optimal:
                passed = bool(result.status == "solved" and finite and
                              max(row_relative, bound_relative, objective_error) <= args.gate)
            elif infeasible:
                certificate, certificate_kind = result.y_cert, "primal_infeasibility"
                certificate_verified = verify_exact_box_certificate(problem, certificate)
                passed = bool(result.status == "primal_infeasible" and certificate_verified)
            else:
                certificate, certificate_kind = result.x_cert, "recession"
                certificate_verified = verify_exact_recession_certificate(problem, certificate)
                passed = bool(result.status == "dual_infeasible" and certificate_verified)
            records.append(dict(model=path.name, backend=str(kind), status=result.status,
                                iterations=result.iterations, solve_ms=elapsed_ms,
                                linear_fallbacks=result.linear_fallbacks,
                                linear_fallback_solves=result.linear_fallback_solves,
                                max_linear_error=result.max_linear_error,
                                certificate_kind=certificate_kind, certificate=certificate,
                                certificate_verified=certificate_verified,
                                objective=objective, relative_objective_error=objective_error,
                                absolute_row_violation=row_error, relative_row_violation=row_relative,
                                absolute_bound_violation=bound_error, relative_bound_violation=bound_relative,
                                passed=passed))
    report = dict(environment=dict(python=platform.python_version(), numpy=np.__version__,
                                   highs=highspy.Highs().version(), machine=platform.machine(),
                                   module=ipm.__file__), tolerance=args.tolerance, gate=args.gate,
                  max_iter=args.max_iter, backends=args.backends, models=models, records=records,
                  passed=sum(r["passed"] for r in records), total=len(records))
    # Invalid numerical output must remain reportable under strict JSON.
    def sanitize(value):
        if isinstance(value, dict): return {k: sanitize(v) for k, v in value.items()}
        if isinstance(value, list): return [sanitize(v) for v in value]
        if isinstance(value, float) and not np.isfinite(value): return None
        return value
    args.output.write_text(json.dumps(sanitize(report), indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: report[k] for k in ("passed", "total")}))
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
