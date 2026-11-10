"""Exact independent-equality presolve and conservative fallback coverage."""
from fractions import Fraction

import numpy as np
import pytest

ipm = pytest.importorskip("ipm_solver")
KINDS = [ipm.SolverType.LDLT, ipm.SolverType.SUPERNOODAL,
         ipm.SolverType.FRONTAL, ipm.SolverType.QD_LDLT]
TINY = np.nextafter(0., 1.)


def as_input(matrix, layout):
    matrix = np.asarray(matrix, dtype=float)
    if layout == "dense": return matrix
    from scipy.sparse import csc_matrix, csr_matrix
    return (csc_matrix if layout == "csc" else csr_matrix)(matrix)


WIDE_CASES = [(lo, hi, target, cost)
              for lo, hi in [(-1e20, 1e20), (-1e200, 1e200), (-np.finfo(float).max, np.finfo(float).max)]
              for target, cost in [(-2., 1.), (-1., -2.), (0., 0.), (1., 1e-300), (2., 3.)]]
WIDE_CASES += [(-1e200, 0., -2., 1.), (-1e200, 0., -1., -2.), (-1e200, 0., 0., 0.),
               (0., 1e200, 0., 0.), (0., 1e200, 1., 1e-300), (0., 1e200, 2., -2.)]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("layout", ["dense", "csc", "csr"])
@pytest.mark.parametrize("lower,upper,target,cost", WIDE_CASES)
def test_exact_singleton_bypasses_wide_shift(kind, layout, lower, upper, target, cost):
    solver = ipm.ip_solver()
    solver.set_solver_type(kind)
    solver.max_iter = 0
    result = solver.solve(as_input([[1.]], layout), np.array([target]), np.array([cost]),
                          np.array([lower]), np.array([upper]), ["="], 1e-9)
    assert result.status == "solved" and result.iterations == 0
    assert result.x == [target] and result.duals == [cost]
    assert result.objective == float(Fraction(target) * Fraction(cost))
    assert result.x_cert == [] and result.y_cert == []


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("layout", ["dense", "csc", "csr"])
@pytest.mark.parametrize("coefficient", [2.**-1022, -2.**-600, .125, 1., -3., 2.**600, np.finfo(float).max])
def test_singleton_extreme_coefficient_recovers_original_dual(kind, layout, coefficient):
    solver = ipm.ip_solver()
    solver.set_solver_type(kind)
    solver.max_iter = 0
    result = solver.solve(as_input([[coefficient]], layout), np.array([coefficient]), np.ones(1),
                          np.array([-1e308]), np.array([1e308]), ["="], 1e-9)
    assert result.status == "solved" and result.iterations == 0 and result.x == [1.]
    assert result.objective == 1. and np.isfinite(result.duals).all()
    assert coefficient * result.duals[0] == pytest.approx(1., rel=1e-9, abs=0)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("layout", ["dense", "csc", "csr"])
@pytest.mark.parametrize("case", ["nonbinary_quotient", "duplicate_conflict", "extra_coupled_row",
                                  "uncovered", "strict_dual_tolerance", "unrepresentable_dual"])
def test_singleton_does_not_claim_unproven_optimum(kind, layout, case):
    matrix, rhs, cost = [[3.]], [1.], [1.]
    tolerance = 1e-9
    if case == "duplicate_conflict": matrix, rhs = [[1.], [1.]], [1., 2.]
    if case == "extra_coupled_row": matrix, rhs, cost = [[1., 0.], [0., 1.], [1., 1.]], [1., 2., 4.], [1., 1.]
    if case == "uncovered": matrix, rhs, cost = [[1., 1.]], [2.], [1., 2.]
    if case == "strict_dual_tolerance": matrix, rhs, tolerance = [[3.]], [3.], 1e-30
    if case == "unrepresentable_dual": matrix, rhs, cost = [[2.]], [2.], [TINY]
    solver = ipm.ip_solver()
    solver.set_solver_type(kind)
    solver.max_iter = 0
    result = solver.solve(as_input(matrix, layout), np.array(rhs), np.array(cost),
                          np.full(len(cost), -10.), np.full(len(cost), 10.), ["="] * len(rhs), tolerance)
    assert result.iterations == 0 and result.x_cert == []
    if case == "duplicate_conflict":
        # Parallel-row presolve now proves this conflict independently of the
        # singleton solution path. Validate its exact original-data proof.
        assert result.status == "primal_infeasible"
        ray = [Fraction(float(y)) for y in result.y_cert]
        assert len(ray) == 2 and sum(ray) == 0
        assert sum(Fraction(b) * y for b, y in zip(rhs, ray)) > 0
    else:
        assert result.status == "max_iter" and result.y_cert == []


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("layout", ["dense", "csc", "csr"])
@pytest.mark.parametrize("extra_sense,extra_rhs", [("=", -3.), ("<=", -2.), (">=", -4.)])
@pytest.mark.parametrize("permutation", [(0, 1, 2, 3, 4), (4, 3, 2, 0, 1)])
def test_independent_pivots_validate_full_original_problem(kind, layout, extra_sense, extra_rhs, permutation):
    matrix = np.array([[1e200, 1., 0., 0., 0.], [0., 0., -2., 0., 0.], [0., 1., 1., 0., 0.]])
    cost = np.array([1e300, 3., -4., -TINY, -1e300])
    lower = np.array([1., -np.inf, -np.inf, 0., 1.])
    upper = np.array([1., np.inf, np.inf, 7., 1.])
    point = np.array([1., 0., -3., 7., 1.])
    p = np.array(permutation)
    rhs = np.array([1e200, 6., extra_rhs])
    senses = ["=", "=", extra_sense]
    solver = ipm.ip_solver()
    solver.set_solver_type(kind)
    solver.max_iter = 0
    result = solver.solve(as_input(matrix[:, p], layout), rhs, cost[p], lower[p], upper[p], senses, 1e-9)
    assert result.status == "solved" and result.iterations == 0
    np.testing.assert_array_equal(result.x, point[p])
    np.testing.assert_array_equal(result.duals, [3., 2., 0.])
    assert result.objective == 12.
    for row, bound, sense in zip(matrix[:, p], rhs, senses):
        residual = sum(Fraction(float(a)) * Fraction(float(x)) for a, x in zip(row, result.x)) - Fraction(float(bound))
        if sense == "=": assert residual == 0
        if sense == "<=": assert residual <= 0
        if sense == ">=": assert residual >= 0


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("layout", ["dense", "csc", "csr"])
@pytest.mark.parametrize("case", ["overflowing_rhs", "underflowing_rhs"])
def test_singleton_rhs_products_do_not_need_double_representation(kind, layout, case):
    if case == "overflowing_rhs":
        coefficient, target = 2.**600, 2.**600
    else:
        coefficient, target = 2.**-1022, TINY
    solver = ipm.ip_solver()
    solver.set_solver_type(kind)
    solver.max_iter = 0
    result = solver.solve(as_input([[-coefficient, coefficient]], layout), np.zeros(1),
                          np.array([0., 1.]), np.array([target, -np.inf]),
                          np.array([target, np.inf]), ["="], 1e-9)
    assert result.status == "solved" and result.iterations == 0
    assert result.x == [target, target]
    assert result.objective == target
    assert result.duals == [1. / coefficient]


@pytest.mark.parametrize("kind", KINDS)
def test_singleton_fast_path_clears_old_certificates_and_reuses_solver(kind):
    solver = ipm.ip_solver()
    solver.set_solver_type(kind)
    first = solver.solve(np.ones((1, 2)), np.array([2.]), np.array([1., 2.]), np.zeros(2),
                         np.full(2, np.inf), ["="], 1e-9)
    assert first.status == "solved" and first.iterations > 0
    ray = solver.solve(np.array([[1., 0.]]), np.ones(1), np.array([1., -TINY]), np.zeros(2),
                       np.full(2, np.inf), ["="], 1e-9)
    assert ray.status == "dual_infeasible"
    solver.max_iter = 0
    solved = solver.solve(np.ones((1, 1)), np.array([2.]), np.array([3.]), np.array([-1e200]),
                          np.array([1e200]), ["="], 1e-9)
    assert solved.status == "solved" and solved.iterations == 0
    assert solved.x == [2.] and solved.duals == [3.] and solved.objective == 6.
    assert solved.x_cert == [] and solved.y_cert == []
