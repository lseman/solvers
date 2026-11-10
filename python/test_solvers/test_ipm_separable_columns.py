"""Analytic decisions for genuinely zero columns, without numerical thresholds."""
from fractions import Fraction

import numpy as np
import pytest

ipm = pytest.importorskip("ipm_solver")
KINDS = [ipm.SolverType.LDLT, ipm.SolverType.SUPERNOODAL,
         ipm.SolverType.FRONTAL, ipm.SolverType.QD_LDLT]
TINY = np.nextafter(0., 1.)


def matrix_for(layout):
    matrix = np.array([[1., 0.]])
    if layout == "dense": return matrix
    from scipy.sparse import csc_matrix, csr_matrix
    if layout == "csc": return csc_matrix(matrix)
    if layout == "csr": return csr_matrix(matrix)
    return csc_matrix((np.array([1., 0., -0.]), np.array([0, 0, 0]), np.array([0, 1, 3])), shape=(1, 2))


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("layout", ["dense", "csc", "csr", "stored_zeros"])
@pytest.mark.parametrize("cost,lower,upper,direction", [
    (TINY, -np.inf, np.inf, -1.), (1e-300, -np.inf, 2., -1.),
    (-TINY, -np.inf, np.inf, 1.), (-1e-300, -2., np.inf, 1.),
    (1., -np.inf, -2., -1.), (-1., 2., np.inf, 1.),
])
def test_zero_column_recession_is_decided_without_iteration(kind, layout, cost, lower, upper, direction):
    A = matrix_for(layout)
    solver = ipm.ip_solver()
    solver.set_solver_type(kind)
    solver.max_iter = 0
    result = solver.solve(A, np.ones(1), np.array([1., cost]), np.array([0., lower]),
                          np.array([np.inf, upper]), ["="], 1e-9)
    assert result.status == "dual_infeasible" and result.iterations == 0
    np.testing.assert_array_equal(result.x_cert, [0., direction])
    np.testing.assert_array_equal(A @ np.array(result.x_cert), [0.])
    assert Fraction(float(cost)) * Fraction(direction) < 0
    assert result.y_cert == [] and np.isfinite(result.x).all()
    assert result.x[0] >= 0 and lower <= result.x[1] <= upper


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("layout", ["dense", "csc", "csr"])
@pytest.mark.parametrize("fixed_constrained", [False, True])
@pytest.mark.parametrize("cost,lower,upper,optimum", [
    (TINY, -3., 7., -3.), (-TINY, -3., 7., 7.),
    (1e-300, 2., np.inf, 2.), (-1e-300, -np.inf, -2., -2.),
    (0., -np.inf, np.inf, 0.), (-0., 2., np.inf, 2.),
    (0., -np.inf, -2., -2.), (1e-300, -3., -3., -3.), (-1e-300, 7., 7., 7.),
])
def test_unused_variable_is_recovered_at_exact_optimum(kind, layout, fixed_constrained, cost,
                                                      lower, upper, optimum):
    solver = ipm.ip_solver()
    solver.set_solver_type(kind)
    solver.max_iter = 0 if fixed_constrained else 100
    result = solver.solve(matrix_for(layout), np.ones(1), np.array([1., cost]),
                          np.array([1. if fixed_constrained else 0., lower]),
                          np.array([1. if fixed_constrained else np.inf, upper]), ["="], 1e-9)
    assert result.status == "solved"
    assert result.x[0] == pytest.approx(1., abs=1e-7)
    assert result.x[1] == optimum
    if fixed_constrained: assert result.iterations == 0
    assert result.x_cert == [] and result.y_cert == []
    exact_objective = Fraction(result.x[0]) + Fraction(float(cost)) * Fraction(optimum)
    assert result.objective == float(exact_objective)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("layout", ["dense", "csc", "csr"])
def test_smallest_nonzero_coefficient_is_never_an_empty_column(kind, layout):
    matrix = np.array([[1., TINY]])
    if layout != "dense":
        from scipy.sparse import csc_matrix, csr_matrix
        matrix = (csc_matrix if layout == "csc" else csr_matrix)(matrix)
    solver = ipm.ip_solver()
    solver.set_solver_type(kind)
    solver.max_iter = 0
    result = solver.solve(matrix, np.ones(1), np.array([0., -TINY]), np.zeros(2),
                          np.full(2, np.inf), ["="], 1e-9)
    assert result.status == "max_iter" and result.iterations == 0
    assert result.x_cert == [] and result.y_cert == []


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("layout", ["dense", "csc"])
def test_single_row_infeasibility_keeps_priority_over_empty_column_ray(kind, layout):
    solver = ipm.ip_solver()
    solver.set_solver_type(kind)
    result = solver.solve(matrix_for(layout), np.array([2.]), np.array([0., -TINY]),
                          np.zeros(2), np.array([1., np.inf]), [">="], 1e-9)
    assert result.status == "primal_infeasible" and result.iterations == 0
    assert result.y_cert == [1.] and result.x_cert == []


@pytest.mark.parametrize("kind", KINDS)
def test_reuse_after_analytic_recession_rebuilds_reduced_system(kind):
    solver = ipm.ip_solver()
    solver.set_solver_type(kind)
    result = solver.solve(np.ones((1, 2)), np.ones(1), np.array([1., 2.]),
                          np.zeros(2), np.full(2, np.inf), ["="], 1e-9)
    assert result.status == "solved"
    result = solver.solve(np.array([[1., 0.]]), np.ones(1), np.array([1., -TINY]),
                          np.zeros(2), np.full(2, np.inf), ["="], 1e-9)
    assert result.status == "dual_infeasible" and result.iterations == 0
    result = solver.solve(np.array([[1., 0.]]), np.ones(1), np.array([1., -TINY]),
                          np.zeros(2), np.array([np.inf, 7.]), ["="], 1e-9)
    assert result.status == "solved" and result.x_cert == []
    assert result.x[1] == 7.
