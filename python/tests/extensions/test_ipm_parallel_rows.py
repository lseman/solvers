"""Exact original-data proofs for incompatible proportional row intervals."""
from fractions import Fraction

import numpy as np
import pytest
from scipy.sparse import csc_matrix

ipm = pytest.importorskip("ipm_solver")
KINDS = [ipm.SolverType.LDLT, ipm.SolverType.SUPERNOODAL,
         ipm.SolverType.FRONTAL, ipm.SolverType.QD_LDLT]


def check_nullspace_proof(matrix, rhs, senses, ray):
    assert len(ray) == len(rhs) and np.isfinite(ray).all()
    exact_ray = [Fraction(float(value)) for value in ray]
    for column in matrix.T:
        assert sum(Fraction(float(a)) * y for a, y in zip(column, exact_ray)) == 0
    assert sum(Fraction(float(b)) * y for b, y in zip(rhs, exact_ray)) > 0
    for sense, y in zip(senses, ray):
        if sense == ">=": assert y >= 0
        if sense == "<=": assert y <= 0


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("factor", [np.pi, np.sqrt(2.), np.nextafter(1., 2.), -np.pi])
@pytest.mark.parametrize("exponent", [-500, 0, 500])
@pytest.mark.parametrize("senses,levels", [
    (["=", "="], [0., 1.]), ([">=", "<="], [1., 0.]),
    ([">=", "="], [1., 0.]), (["=", "<="], [1., 0.]),
    (["<=", ">="], [0., 1.]),
])
@pytest.mark.parametrize("sparse", [False, True])
def test_nonintegral_parallel_row_contradiction(kind, factor, exponent, senses, levels, sparse):
    factors = np.array([np.ldexp(1., exponent), np.ldexp(factor, -exponent)])
    matrix = factors[:, None] * np.array([[1., 2.]])
    rhs = factors * levels
    senses = [({">=": "<=", "<=": ">=", "=": "="}[sense] if scale < 0 else sense)
              for sense, scale in zip(senses, factors)]
    # Reverse input order as well as testing both binding layouts.
    if sparse:
        matrix, rhs, senses = matrix[::-1].copy(), rhs[::-1].copy(), senses[::-1]
    solver = ipm.ip_solver()
    solver.set_solver_type(kind)
    solver.max_iter = 0
    result = solver.solve(csc_matrix(matrix) if sparse else matrix, rhs, np.zeros(2),
                          np.full(2, -np.inf), np.full(2, np.inf), senses, 1e-9)
    assert result.status == "primal_infeasible" and result.iterations == 0
    check_nullspace_proof(matrix, rhs, senses, result.y_cert)
    assert result.x_cert == []


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", ["close_margin", "subnormal", "overflow_products"])
def test_parallel_certificate_extreme_exact_products(kind, case):
    if case == "close_margin":
        matrix = np.array([[1.], [1. + 2.**-52]])
        rhs = np.array([1. - 2.**-52, 1.])
    elif case == "subnormal":
        tiny = np.nextafter(0., 1.)
        matrix = np.array([[tiny], [2.*tiny]])
        rhs = np.array([0., tiny])
    else:
        matrix = np.array([[1e300], [5e299]])
        rhs = np.array([1e300, 0.])
    solver = ipm.ip_solver()
    solver.set_solver_type(kind)
    solver.max_iter = 0
    result = solver.solve(matrix, rhs, np.zeros(1), np.array([-np.inf]),
                          np.array([np.inf]), ["=", "="], 1e-9)
    assert result.status == "primal_infeasible" and result.iterations == 0
    check_nullspace_proof(matrix, rhs, ["=", "="], result.y_cert)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("case", ["overlap", "touch", "nonparallel", "extreme_ratios", "hash_collision"])
def test_parallel_presolve_does_not_reject_feasible_rows(kind, case):
    senses = [">=", "<="]
    if case in ("overlap", "touch"):
        matrix = np.array([[1., 2.], [-np.pi, -2.*np.pi]])
        # Divide the second row by a negative factor: it supplies an upper bound.
        senses = [">=", ">="]
        rhs = np.array([0., -np.pi if case == "overlap" else 0.])
    elif case == "nonparallel":
        matrix = np.array([[1., 1.], [1., np.nextafter(1., 2.)]])
        rhs, senses = np.array([0., 1.]), ["=", "="]
    elif case == "extreme_ratios":
        matrix = np.array([[1e-300, 1e300], [2e-300, np.nextafter(2e300, 3e300)]])
        rhs, senses = np.array([0., 1.]), ["=", "="]
    else:
        # These quotients round identically, but cross products differ by eps^2.
        eps = 2.**-52
        matrix = np.array([[1., 1. + eps], [1. + eps, 1. + 2.*eps]])
        rhs, senses = np.array([0., 1.]), ["=", "="]
    solver = ipm.ip_solver()
    solver.set_solver_type(kind)
    solver.max_iter = 0
    result = solver.solve(matrix, rhs, np.zeros(2), np.full(2, -np.inf),
                          np.full(2, np.inf), senses, 1e-9)
    assert result.status != "primal_infeasible" and result.y_cert == []


@pytest.mark.parametrize("seed", range(20))
def test_mixed_parallel_classes_match_exact_interval_oracle(seed):
    rng = np.random.default_rng(seed)
    count = 12
    groups = rng.integers(0, 2, count)
    factors = np.ldexp(rng.uniform(.5, 2., count) * rng.choice([-1., 1.], count),
                       rng.integers(-500, 501, count))
    senses = rng.choice(["=", ">=", "<="], count).tolist()
    levels = rng.integers(-4, 5, count)
    if seed % 2 == 0:
        # Half the models have a common feasible point (zero) in both classes.
        for row, (factor, sense) in enumerate(zip(factors, senses)):
            if sense == "=": levels[row] = 0
            elif (sense == ">=") == (factor > 0): levels[row] = -abs(levels[row])
            else: levels[row] = abs(levels[row])
    matrix, rhs = np.zeros((count, 5)), factors * levels
    intervals = [[None, None], [None, None]]
    for row, (group, factor, sense) in enumerate(zip(groups, factors, senses)):
        matrix[row] = factor * (np.array([1., 2., -4., 0., 0.]) if group == 0
                               else np.array([0., 0., 0., 1., 2.]))
        value = Fraction(float(rhs[row])) / Fraction(float(factor))
        lower, upper = intervals[group]
        if sense == "=" or (sense == ">=" and factor > 0) or (sense == "<=" and factor < 0):
            lower = value if lower is None else max(lower, value)
        if sense == "=" or (sense == "<=" and factor > 0) or (sense == ">=" and factor < 0):
            upper = value if upper is None else min(upper, value)
        intervals[group] = [lower, upper]
    infeasible = any(lo is not None and hi is not None and lo > hi for lo, hi in intervals)
    solver = ipm.ip_solver()
    solver.max_iter = 0
    result = solver.solve(csc_matrix(matrix), rhs, np.zeros(5), np.full(5, -np.inf),
                          np.full(5, np.inf), senses, 1e-9)
    assert (result.status == "primal_infeasible") == infeasible
    if infeasible:
        check_nullspace_proof(matrix, rhs, senses, result.y_cert)
