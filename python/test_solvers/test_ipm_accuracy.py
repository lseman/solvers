"""Check the main IPM's transformations against original-data constraints."""

import numpy as np
import pytest
from scipy.optimize import linprog

ipm = pytest.importorskip("ipm_solver")
SOLVER_TYPES = [ipm.SolverType.LDLT, ipm.SolverType.SUPERNOODAL,
                ipm.SolverType.FRONTAL, ipm.SolverType.QD_LDLT]


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("width", [1e10, 1e100, 1e200, 1e300])
@pytest.mark.parametrize("sparse_input", [False, True])
@pytest.mark.parametrize("extra_rows", [False, True])
def test_coupled_equalities_near_origin_in_wide_box(solver_type, width, sparse_input, extra_rows):
    A = np.array([[1., 2.], [2., -1.]])
    target = np.array([1., -2.])
    b, senses = A @ target, ["=", "="]
    if extra_rows:
        A = np.vstack([A, [1., -1.], [1., 1.]])
        b = np.r_[b, 4., -2.]
        senses += ["<=", ">="]
    original_A = A.copy()
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    cost = np.array([1., -2.])
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 100
    result = solver.solve(A, b, cost, np.full(2, -width), np.full(2, width), senses, 1e-9)
    assert result.status == "solved" and result.iterations < 100
    np.testing.assert_allclose(result.x, target, atol=1e-7, rtol=0)
    assert len(result.duals) == len(b)
    np.testing.assert_allclose(original_A.T @ result.duals, cost, atol=1e-7, rtol=0)
    assert result.objective == pytest.approx(cost @ target, abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("width", [1e10, 1e20, 1e100, 1e200, 1e300])
@pytest.mark.parametrize("sparse_input", [False, True])
@pytest.mark.parametrize("dependent_rows", [False, True])
def test_wide_box_keeps_bound_selected_optimum(solver_type, width, sparse_input, dependent_rows):
    A = np.array([[1., 2.], [2., 4.]] if dependent_rows else [[1., 2.]])
    rows = len(A)
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 100
    result = solver.solve(A, np.zeros(rows), np.array([-1., 0.]),
                          np.full(2, -width), np.full(2, width), ["="] * rows, 1e-9)
    assert result.status == "solved" and result.iterations < 100
    np.testing.assert_allclose(np.array(result.x) / width, [1., -.5], atol=1e-7, rtol=0)
    assert result.objective / width == pytest.approx(-1., abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("width", [10., 1e200])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_proportional_equalities_restore_original_duals(solver_type, width, sparse_input):
    A = np.array([[2., -1., 1.], [2., 4., -2.], [1., 2., -1.],
                  [-6., -12., 6.], [1., -1., 2.]])
    target = np.array([1., -2., 3.])
    cost = np.array([1., -2., 100.])
    b = A @ target
    b[-1] -= 1.
    original_A = A.copy()
    if sparse_input:
        from scipy.sparse import csr_matrix
        A = csr_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 100
    result = solver.solve(A, b, cost, np.array([-width, -width, 3.]),
                          np.array([width, width, 3.]), ["="] * 4 + [">="], 1e-9)
    assert result.status == "solved" and result.iterations < 100
    np.testing.assert_allclose(result.x, target, atol=1e-7, rtol=0)
    assert len(result.duals) == 5
    assert result.duals[2] == result.duals[3] == 0.
    np.testing.assert_allclose((original_A.T @ result.duals)[:2], cost[:2], atol=1e-7, rtol=0)
    assert result.objective == pytest.approx(cost @ target, abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("sparse_input", [False, True])
def test_proportional_equalities_restore_original_certificate(solver_type, sparse_input):
    from fractions import Fraction
    A = np.array([[1., 2.], [2., 4.], [3., 6.]])
    b = np.array([0., 0., 1.])
    original_A = A.copy()
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(A, b, np.array([-1., 0.]), np.full(2, -np.inf),
                          np.full(2, np.inf), ["="] * 3, 1e-9)
    assert result.status == "primal_infeasible"
    y = [Fraction(float(value)) for value in result.y_cert]
    assert len(y) == 3 and y[1] == 0
    for column in original_A.T:
        assert sum(Fraction(float(a)) * v for a, v in zip(column, y)) == 0
    assert sum(Fraction(float(rhs)) * v for rhs, v in zip(b, y)) > 0


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("lower,upper,target", [
    ([-np.inf, -np.inf], [np.inf, np.inf], [2., 3.]),
    ([-np.inf, -np.inf], [np.inf, np.inf], [-2., -3.]),
    ([-np.inf], [5.], [2.]),
    ([-np.inf], [-1.], [-2.]),
    ([1., -np.inf, -np.inf, -2.], [4., np.inf, 5., np.inf], [2., -3., 1., 3.]),
])
def test_bound_transformations(lower, upper, target, solver_type):
    target = np.asarray(target)
    n = len(target)
    A = np.eye(n)
    b = target.copy()
    c = np.linspace(1., 2., n)
    lower, upper = np.array(lower), np.array(upper)
    reference = linprog(c, A_eq=A, b_eq=b, bounds=list(zip(lower, upper)), method="highs")
    assert reference.success
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(A, b, c, lower, upper, ["="] * n, 1e-9)
    assert result.status == "solved"
    x = np.asarray(result.x)
    assert np.isfinite(x).all()
    np.testing.assert_allclose(x, reference.x, atol=1e-7, rtol=0)
    assert np.linalg.norm(A @ x - b, np.inf) < 1e-7
    assert np.all(x >= lower - 1e-7)
    assert np.all(x <= upper + 1e-7)
    assert result.objective == pytest.approx(c @ x, abs=1e-12)
    assert result.objective == pytest.approx(reference.fun, abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("lower,upper", [
    ([0., -np.inf], [np.inf, 5.]),
    ([0., 2.], [np.inf, 3.]),
    ([0., -4.], [np.inf, -2.]),
])
def test_zero_column_objective_and_shifted_upper_bound(lower, upper, solver_type):
    A = np.array([[1., 0.]])
    b = np.ones(1)
    c = np.array([1., -1.])
    lower, upper = np.asarray(lower), np.asarray(upper)
    reference = linprog(c, A_eq=A, b_eq=b, bounds=list(zip(lower, upper)), method="highs")
    assert reference.success
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(A, b, c, lower, upper, ["="], 1e-9)
    assert result.status == "solved"
    x = np.asarray(result.x)
    np.testing.assert_allclose(x, reference.x, atol=1e-7, rtol=0)
    assert np.all(x >= lower - 1e-7) and np.all(x <= upper + 1e-7)
    assert result.objective == pytest.approx(reference.fun, abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("limit", [0, 1])
def test_ipm_iteration_limit_is_not_reported_as_success(solver_type, limit):
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    # Coupled movable columns leave this LP for iteration, not singleton presolve.
    solver.max_iter = limit
    result = solver.solve(np.ones((1, 2)), np.array([2.]), np.array([1., 2.]),
                          np.zeros(2), np.full(2, np.inf), ["="], 1e-9)
    assert result.status == "max_iter"
    assert result.iterations == limit
    assert np.isfinite(result.x).all()
    # The same object can recover with an adequate iteration budget.
    solver.max_iter = 500
    result = solver.solve(np.ones((1, 2)), np.array([2.]), np.array([1., 2.]),
                          np.zeros(2), np.full(2, np.inf), ["="], 1e-9)
    assert result.status == "solved"
    assert 0 < result.iterations < 500
    np.testing.assert_allclose(result.x, [2., 0.], atol=1e-7, rtol=0)


@pytest.mark.parametrize("tol", [0., -1., np.nan, np.inf])
def test_ipm_invalid_stopping_tolerance_rejected(tol):
    with pytest.raises(ValueError, match="tolerance"):
        ipm.solve_ipm(np.ones((1, 1)), np.array([2.]), np.ones(1),
                      np.zeros(1), np.array([np.inf]), ["="], tol)


def test_ipm_negative_iteration_limit_rejected():
    solver = ipm.ip_solver()
    solver.max_iter = -1
    with pytest.raises(ValueError, match="max_iter"):
        solver.solve(np.ones((1, 1)), np.array([2.]), np.ones(1),
                     np.zeros(1), np.array([np.inf]), ["="], 1e-9)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("sense", [[">="], [">"], np.array([-1.])])
def test_greater_equal_row_preserves_inequality(solver_type, sense):
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(np.ones((1, 1)), np.array([2.]), np.array([-1.]),
                          np.array([0.]), np.array([5.]), sense, 1e-9)
    assert result.status == "solved"
    np.testing.assert_allclose(result.x, [5.], rtol=0, atol=1e-7)
    assert result.objective == pytest.approx(-5., abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
def test_mixed_row_senses_match_highs(solver_type):
    A = np.array([[1., 1.], [1., -1.], [0., 1.]])
    b = np.array([2., 2., 1.])
    c = np.array([-1., -.5])
    lower, upper = np.zeros(2), np.full(2, 4.)
    reference = linprog(c, A_ub=np.array([[-1., -1.], [1., -1.]]),
                        b_ub=np.array([-2., 2.]), A_eq=A[2:], b_eq=b[2:],
                        bounds=list(zip(lower, upper)), method="highs")
    assert reference.success
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(A, b, c, lower, upper, [">=", "<=", "="], 1e-9)
    assert result.status == "solved"
    np.testing.assert_allclose(result.x, reference.x, rtol=0, atol=1e-7)
    assert result.objective == pytest.approx(reference.fun, abs=1e-7)


@pytest.mark.parametrize("sense", [["nonsense"], np.array([2.]), np.array([np.nan])])
def test_invalid_constraint_sense_rejected(sense):
    with pytest.raises(ValueError, match="sense"):
        ipm.solve_ipm(np.ones((1, 1)), np.ones(1), np.ones(1),
                      np.zeros(1), np.full(1, np.inf), sense)


@pytest.mark.parametrize("failure", ["columns", "rhs_size", "bound_size", "matrix_nan",
                                     "objective_inf", "rhs_nan", "lower_nan", "upper_nan",
                                     "reversed_bounds", "lower_inf", "upper_minus_inf"])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_native_input_validation(failure, sparse_input):
    A, b, c, lower, upper = np.eye(2), np.ones(2), np.ones(2), np.zeros(2), np.full(2, 3.)
    if failure == "columns": A = np.ones((2, 3))
    if failure == "rhs_size": b = np.ones(1)
    if failure == "bound_size": lower = np.zeros(1)
    if failure == "matrix_nan": A[0, 0] = np.nan
    if failure == "objective_inf": c[0] = np.inf
    if failure == "rhs_nan": b[0] = np.nan
    if failure == "lower_nan": lower[0] = np.nan
    if failure == "upper_nan": upper[0] = np.nan
    if failure == "reversed_bounds": lower[0] = 4.
    if failure == "lower_inf": lower[0] = np.inf
    if failure == "upper_minus_inf": upper[0] = -np.inf
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    with pytest.raises(ValueError, match="ipm"):
        solver.solve(A, b, c, lower, upper, ["=", "="], 1e-9)


@pytest.mark.parametrize("sense,rhs,feasible", [
    ("=", 0., True), ("<=", 1., True), (">=", -1., True),
    ("=", 1e-12, False), ("=", -1e-300, False),
    ("<=", -1e-12, False), (">=", 1e-300, False),
])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_zero_variable_constant_rows_exact(sense, rhs, feasible, sparse_input):
    A = np.empty((1, 0))
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    result = ipm.solve_ipm(A, np.array([rhs]), np.empty(0), np.empty(0), np.empty(0), [sense])
    assert result.status == ("solved" if feasible else "primal_infeasible")
    assert result.iterations == 0
    assert result.x == []
    assert result.objective == 0.
    if not feasible:
        ray = np.asarray(result.y_cert)
        assert np.count_nonzero(ray) == 1 and rhs*ray[0] > 0
        if sense == "<=": assert ray[0] <= 0
        if sense == ">=": assert ray[0] >= 0


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
def test_ipm_bound_only_lp_exact_optimum(solver_type):
    c = np.array([1., -2., 0., 1e-300, -1e-300])
    lower = np.array([2., -3., -np.inf, -4., 1.])
    upper = np.array([2., 5., np.inf, 2., 7.])
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 0
    result = solver.solve(np.empty((0, 5)), np.empty(0), c, lower, upper, [])
    assert result.status == "solved" and result.iterations == 0
    np.testing.assert_array_equal(result.x, [2., 5., 0., -4., 7.])
    assert result.objective == pytest.approx(c @ np.array(result.x), abs=1e-14)


@pytest.mark.parametrize("cost,lower,upper", [(1e-300, -np.inf, 2.),
                                               (-1e-300, 1., np.inf),
                                               (1., -np.inf, np.inf)])
@pytest.mark.parametrize("zero_rows", [0, 2])
def test_ipm_bound_only_unbounded_ray(cost, lower, upper, zero_rows):
    result = ipm.solve_ipm(np.zeros((zero_rows, 1)), np.zeros(zero_rows), np.array([cost]),
                           np.array([lower]), np.array([upper]), ["="]*zero_rows)
    assert result.status == "dual_infeasible" and result.iterations == 0
    x, ray = np.asarray(result.x), np.asarray(result.x_cert)
    assert np.isfinite(x).all() and np.all(x >= lower) and np.all(x <= upper)
    assert cost*ray[0] < 0
    if np.isfinite(lower): assert ray[0] >= 0
    if np.isfinite(upper): assert ray[0] <= 0


def test_ipm_constant_row_infeasibility_precedes_unbounded_cost():
    result = ipm.solve_ipm(np.zeros((1, 1)), np.array([1e-12]), np.array([-1.]),
                           np.array([-np.inf]), np.array([np.inf]), [">="])
    assert result.status == "primal_infeasible"
    assert result.y_cert == [1.]
    assert result.x_cert == []


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("sense,rhs", [("=", 1e-12), ("=", -1e-300),
                                       ("<=", -1e-12), (">=", 1e-300)])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_constant_row_certificate_in_nonzero_model(solver_type, sense, rhs, sparse_input):
    A = np.array([[1.], [0.]])
    b = np.array([1., rhs])
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix((np.array([1., 0.]), np.array([0, 1]), np.array([0, 2])), shape=(2, 1))
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(A, b, np.ones(1), np.zeros(1), np.array([np.inf]), ["=", sense], 1e-9)
    assert result.status == "primal_infeasible" and result.iterations == 0
    certificate = np.asarray(result.y_cert)
    assert certificate.shape == b.shape and certificate[0] == 0
    assert np.linalg.norm(A.T @ certificate, np.inf) == 0
    assert b @ certificate > 0
    if sense == "<=": assert certificate[1] <= 0
    if sense == ">=": assert certificate[1] >= 0


@pytest.mark.parametrize("sense,rhs", [("=", 0.), ("<=", 1.), (">=", -1.)])
def test_ipm_feasible_constant_row_does_not_trigger_certificate(sense, rhs):
    result = ipm.solve_ipm(np.array([[1.], [0.]]), np.array([2., rhs]), np.ones(1),
                           np.zeros(1), np.array([np.inf]), ["=", sense], 1e-9)
    assert result.status == "solved" and result.y_cert == []
    np.testing.assert_allclose(result.x, [2.], atol=1e-7, rtol=0)


@pytest.mark.parametrize("coefficients,lower,upper,sense,rhs", [
    ([1., 2.], [0., 0.], [1., 1.], ">=", 4.),
    ([1., 2.], [0., 0.], [1., 1.], "<=", -1.),
    ([-1., 2.], [1., -2.], [3., 1.], ">=", 2.),
    ([-1., 2.], [1., -2.], [3., 1.], "=", -8.),
])
@pytest.mark.parametrize("row_scale", [1e-100, 1., 1e100])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_row_bound_contradiction_certificate(coefficients, lower, upper, sense, rhs, row_scale, sparse_input):
    a = np.asarray(coefficients) * row_scale
    lower, upper = np.asarray(lower), np.asarray(upper)
    b = rhs * row_scale
    A = a[None, :]
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    result = ipm.solve_ipm(A, np.array([b]), np.ones(2), lower, upper, [sense], 1e-9)
    assert result.status == "primal_infeasible" and result.iterations == 0
    multiplier = np.asarray(result.y_cert)[0]
    if sense == ">=": assert multiplier >= 0
    if sense == "<=": assert multiplier <= 0
    gradient = multiplier * a
    support = sum(value * (upper[j] if value > 0 else lower[j])
                  for j, value in enumerate(gradient) if value != 0)
    assert multiplier*b - support > 0


@pytest.mark.parametrize("sense,rhs,target", [(">=", 3., [1., 1.]),
                                              ("<=", 0., [0., 0.]),
                                              ("=", 3., [1., 1.])])
def test_ipm_attainable_bound_activity_is_not_infeasible(sense, rhs, target):
    result = ipm.solve_ipm(np.array([[1., 2.]]), np.array([rhs]), np.ones(2),
                           np.zeros(2), np.ones(2), [sense], 1e-9)
    assert result.status == "solved" and result.y_cert == []
    np.testing.assert_allclose(result.x, target, atol=1e-7, rtol=0)


@pytest.mark.parametrize("coefficient,lower,upper,rhs", [(-1., 2., np.inf, -1.),
                                                          (1., -np.inf, 2., 3.)])
def test_ipm_activity_certificate_with_one_infinite_bound(coefficient, lower, upper, rhs):
    result = ipm.solve_ipm(np.array([[coefficient]]), np.array([rhs]), np.zeros(1),
                           np.array([lower]), np.array([upper]), [">="])
    assert result.status == "primal_infeasible" and result.y_cert == [1.]
    support = coefficient * (upper if coefficient > 0 else lower)
    assert np.isfinite(support) and rhs > support


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("row_scale", [1e-100, 1e-12, 1e-3, 1., 1e3, 1e12, 1e100])
@pytest.mark.parametrize("senses,rhs", [(["=", "="], [1., 2.]),
                                      ([">=", "<="], [2., 1.]),
                                      (["<=", ">="], [1., 2.])])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_combined_row_infeasibility_certificate(solver_type, row_scale, senses, rhs, sparse_input):
    scales = np.array([row_scale, 1./row_scale])
    A = scales[:, None]
    b = scales * rhs
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 100
    result = solver.solve(A, b, np.zeros(1), np.array([-10.]), np.array([10.]), senses, 1e-9)
    assert result.status == "primal_infeasible" and result.iterations < 100
    ray = np.asarray(result.y_cert)
    assert ray.shape == (2,) and np.isfinite(ray).all()
    for i, sense in enumerate(senses):
        if sense == ">=": assert ray[i] >= 0
        if sense == "<=": assert ray[i] <= 0
    gradient = float(scales @ ray)
    support = max(-10.*gradient, 10.*gradient)
    assert b @ ray > support
    assert result.x_cert == []


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("coefficients,rhs,senses", [
    ([1., 1.], [1., 2.], ["=", "="]),
    ([3., 1.], [3., 2.], ["=", "="]),
    ([3., 1.], [6., 1.], [">=", "<="]),
    ([3., 1.], [3., 2.], ["<=", ">="]),
])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_free_variable_certificate(solver_type, coefficients, rhs, senses, sparse_input):
    A = np.array(coefficients)[:, None]
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 100
    result = solver.solve(A, np.array(rhs), np.zeros(1), np.array([-np.inf]),
                          np.array([np.inf]), senses, 1e-9)
    assert result.status == "primal_infeasible" and result.iterations < 100
    ray = np.array(result.y_cert)
    # Integer coefficients and recovered multipliers make this an exact check.
    assert np.array(coefficients) @ ray == 0
    assert np.array(rhs) @ ray > 0
    for multiplier, sense in zip(ray, senses):
        if sense == ">=": assert multiplier >= 0
        if sense == "<=": assert multiplier <= 0


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
def test_ipm_feasible_free_variable_no_certificate(solver_type):
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(np.array([[3.], [1.]]), np.array([6., 2.]), np.zeros(1),
                          np.array([-np.inf]), np.array([np.inf]), ["=", "="], 1e-9)
    assert result.status == "solved" and result.y_cert == []
    np.testing.assert_allclose(result.x, [2.], atol=1e-7, rtol=0)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("scale", [1e200, 1e300])
@pytest.mark.parametrize("component", ["matrix", "rhs", "objective", "width"])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_numerical_breakdown_preserves_finite_iterate(solver_type, scale, component, sparse_input):
    A = np.array([[scale if component == "matrix" else 1.]])
    b = np.array([scale if component == "rhs" else 1.])
    c = np.array([scale if component == "objective" else 1.])
    lower = np.array([-scale if component == "width" else 0.])
    upper = np.array([scale if component == "width" else np.inf])
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 10
    result = solver.solve(A, b, c, lower, upper, ["="], 1e-9)
    if component == "matrix":
        # Coordinate scaling resolves this former breakdown/limit case.
        assert result.status == "solved" and result.iterations < 10
        np.testing.assert_allclose(np.array(result.x) * scale, [1.], atol=1e-7, rtol=0)
        np.testing.assert_allclose(np.array(result.duals) * scale, [1.], atol=1e-7, rtol=0)
    elif component == "rhs":
        assert result.status == "solved" and result.iterations == 0
        assert result.x == [scale] and result.duals == [1.]
        assert result.objective == scale
    elif component == "width":
        # The exact singleton equality now bypasses the shifted coordinate.
        assert result.status == "solved" and result.iterations == 0
        assert result.x == [1.] and result.duals == [1.] and result.objective == 1.
    elif component == "objective":
        # Objective normalization now resolves this former breakdown case.
        assert result.status == "solved" and result.iterations < 10
        np.testing.assert_allclose(result.x, [1.], atol=1e-7, rtol=0)
        np.testing.assert_allclose(np.array(result.duals) / scale, [1.], atol=1e-7, rtol=0)
        assert result.objective / scale == pytest.approx(1., abs=1e-7)
    else:
        assert result.status == "numerical_error"
        assert result.iterations == 0  # The nonfinite direction was never committed.
    assert np.isfinite(result.x).all() and np.isfinite(result.duals).all()
    assert np.isfinite(result.objective)
    assert result.y_cert == [] and result.x_cert == []
    # A breakdown cannot poison subsequent solves on the same instance.
    result = solver.solve(np.ones((1, 1)), np.array([2.]), np.ones(1),
                          np.zeros(1), np.array([np.inf]), ["="], 1e-9)
    assert result.status == "solved"
    np.testing.assert_allclose(result.x, [2.], atol=1e-7, rtol=0)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("row_scale", [1e-300, 1e-100, 1e-12, 1e-9, 1., 1e9, 1e12, 1e100, 1e300])
@pytest.mark.parametrize("senses,multipliers", [(["=", "="], [1., -1.]),
                                               ([">=", "<="], [1., -1.]),
                                               (["<=", ">="], [-1., 1.])])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_row_units_preserve_primal_dual_optimum(solver_type, row_scale, senses, multipliers, sparse_input):
    base = np.array([[1., 2.], [2., -1.]])
    target = np.array([2., 3.])
    scales = np.array([row_scale, 1. / row_scale])
    matrix = base * scales[:, None]
    rhs = (base @ target) * scales
    cost = base.T @ multipliers
    A = matrix
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 100
    result = solver.solve(A, rhs, cost, np.zeros(2), np.full(2, 10.), senses, 1e-9)
    assert result.status == "solved" and result.iterations < 100
    np.testing.assert_allclose(result.x, target, atol=1e-7, rtol=0)
    # Check in common row units, so no small row can hide behind a large row.
    np.testing.assert_allclose(base @ result.x, base @ target, atol=1e-7, rtol=0)
    np.testing.assert_allclose(matrix.T @ result.duals, cost, atol=1e-7, rtol=0)
    np.testing.assert_allclose(np.array(result.duals) * scales, multipliers, atol=1e-7, rtol=0)
    assert result.objective == pytest.approx(cost @ target, abs=1e-7)
    assert result.y_cert == []


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_mixed_row_units_on_coupled_free_variables(solver_type, seed, sparse_input):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(8, 8)) + 8. * np.eye(8)
    target = rng.uniform(-3., 3., size=8)
    cost = rng.normal(size=8)
    scales = rng.permutation(np.geomspace(1e-12, 1e12, 8))
    A = base * scales[:, None]
    reference_dual = np.linalg.solve(base.T, cost)
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 100
    result = solver.solve(A, (base @ target) * scales, cost, np.full(8, -np.inf),
                          np.full(8, np.inf), ["="] * 8, 1e-9)
    assert result.status == "solved"
    np.testing.assert_allclose(result.x, target, atol=1e-7, rtol=0)
    np.testing.assert_allclose(base @ result.x, base @ target, atol=1e-7, rtol=0)
    np.testing.assert_allclose(np.array(result.duals) * scales, reference_dual, atol=1e-7, rtol=0)
    assert result.objective == pytest.approx(cost @ target, abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("cost_scale", [1e-300, 1e-100, 1e-12, 1., 1e12, 1e100, 1e300])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_objective_units_preserve_unique_optimum(solver_type, cost_scale, sparse_input):
    A = np.array([[1., 1.]])
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 100
    result = solver.solve(A, np.ones(1), np.array([1., 2.]) * cost_scale,
                          np.zeros(2), np.full(2, np.inf), ["="], 1e-9)
    assert result.status == "solved" and result.iterations < 100
    np.testing.assert_allclose(result.x, [1., 0.], atol=1e-7, rtol=0)
    np.testing.assert_allclose(np.array(result.duals) / cost_scale, [1.], atol=1e-7, rtol=0)
    assert result.objective / cost_scale == pytest.approx(1., abs=1e-7)
    assert result.y_cert == [] and result.x_cert == []


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("cost_scale,row_scale", [(1e-100, 1e100), (1e100, 1e-100),
                                                  (1e-12, 1e-12), (1e12, 1e12)])
def test_ipm_combined_objective_row_units_recover_free_duals(solver_type, cost_scale, row_scale):
    base = np.array([[1., 2.], [2., -1.]])
    target = np.array([-2., 3.])
    scales = np.array([row_scale, 1. / row_scale])
    cost = np.array([1., -2.])
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(base * scales[:, None], (base @ target) * scales,
                          cost * cost_scale, np.full(2, -np.inf), np.full(2, np.inf),
                          ["=", "="], 1e-9)
    assert result.status == "solved"
    np.testing.assert_allclose(result.x, target, atol=1e-7, rtol=0)
    expected = np.linalg.solve(base.T, cost)
    np.testing.assert_allclose(np.array(result.duals) * scales / cost_scale,
                               expected, atol=1e-7, rtol=0)
    assert result.objective / cost_scale == pytest.approx(cost @ target, abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
def test_ipm_objective_recovery_with_overflowing_cancelling_terms(solver_type):
    cost = np.array([1e308, -1e308])
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(np.eye(2), np.array([2., 2.]), cost,
                          np.full(2, -np.inf), np.full(2, np.inf), ["=", "="], 1e-9)
    assert result.status == "solved" and np.isfinite(result.objective)
    np.testing.assert_allclose(result.x, [2., 2.], atol=1e-7, rtol=0)
    # Evaluate the returned iterate, not the exact optimum: cancellation
    # makes the objective highly sensitive to even tiny primal errors.
    from fractions import Fraction
    reference = float(sum(Fraction(float(a)) * Fraction(float(b))
                          for a, b in zip(result.x, cost)))
    assert result.objective == reference
    np.testing.assert_allclose(np.array(result.duals) / 1e308, [1., -1.], atol=1e-7, rtol=0)


@pytest.fixture(scope="module", params=range(30))
def bounded_reference_lp(request):
    rng = np.random.default_rng(request.param)
    matrix = rng.normal(size=(6, 16))
    rhs = matrix @ rng.uniform(.1, .9, size=16)
    cost = rng.normal(size=16)
    reference = linprog(cost, A_eq=matrix, b_eq=rhs, bounds=[(0., 1.)] * 16, method="highs")
    assert reference.success
    return matrix, rhs, cost, reference.fun


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_bounded_corrections_match_highs(bounded_reference_lp, solver_type, sparse_input):
    matrix, rhs, cost, optimum = bounded_reference_lp
    A = matrix
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 100
    result = solver.solve(A, rhs, cost, np.zeros(16), np.ones(16), ["="] * 6, 1e-9)
    assert result.status == "solved" and result.iterations < 100
    x = np.array(result.x)
    np.testing.assert_allclose(matrix @ x, rhs, atol=1e-7, rtol=0)
    assert np.min(x) >= -1e-7 and np.max(x) <= 1. + 1e-7
    assert cost @ x == pytest.approx(optimum, abs=1e-7)
    assert result.objective == pytest.approx(cost @ x, abs=1e-12)
    assert result.y_cert == [] and result.x_cert == []


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("row_scale,cost_scale", [(1., 1.), (1e-100, 1e100), (1e100, 1e-100)])
@pytest.mark.parametrize("coefficients,rhs,cost,lower,upper,sense", [
    ([1., -1.], 0., [-1., -1.], [0., 0.], [np.inf, np.inf], "="),
    ([1., -1.], 1., [-1., -1.], [-np.inf, -np.inf], [np.inf, np.inf], "="),
    ([3., -1.], 2., [-1., -1.], [0., 0.], [np.inf, np.inf], "="),
    ([1., 1.], 1., [-1., -1.], [0., 0.], [np.inf, np.inf], ">="),
    ([1., 1.], -1., [1., 1.], [-np.inf, -np.inf], [0., 0.], "<="),
    ([1., -1.], 0., [-1., -1.], [0., -np.inf], [np.inf, np.inf], ">="),
])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_verified_recession_ray(solver_type, row_scale, cost_scale, coefficients, rhs,
                                    cost, lower, upper, sense, sparse_input):
    matrix = np.array(coefficients)[None, :] * row_scale
    A = matrix
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 100
    result = solver.solve(A, np.array([rhs * row_scale]), np.array(cost) * cost_scale,
                          np.array(lower), np.array(upper), [sense], 1e-9)
    assert result.status == "dual_infeasible" and result.iterations < 100
    ray = np.array(result.x_cert)
    assert ray.shape == (2,) and np.isfinite(ray).all()
    assert np.array(cost) @ ray < 0
    activity = np.array(coefficients) @ ray
    if sense == "=": assert activity == 0
    if sense == ">=": assert activity >= 0
    if sense == "<=": assert activity <= 0
    for j in range(2):
        if np.isfinite(lower[j]): assert ray[j] >= 0
        if np.isfinite(upper[j]): assert ray[j] <= 0
    assert np.isfinite(result.x).all() and np.isfinite(result.duals).all()
    assert result.y_cert == []


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
def test_ipm_recession_ray_keeps_fixed_coordinates_zero(solver_type):
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(np.array([[1., -1., 0.]]), np.ones(1), np.array([-1., -1., 10.]),
                          np.array([0., 0., 2.]), np.array([np.inf, np.inf, 2.]), ["="], 1e-9)
    assert result.status == "dual_infeasible"
    ray = np.array(result.x_cert)
    assert ray.shape == (3,) and ray[2] == 0 and ray[0] == ray[1] and ray[0] > 0


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("magnitude", [1e200, 1e308])
@pytest.mark.parametrize("sense", ["=", ">=", "<="])
@pytest.mark.parametrize("rhs", [1., np.nextafter(1., 2.), np.nextafter(1., 0.)])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_exact_fixed_row_activity(solver_type, magnitude, sense, rhs, sparse_input):
    matrix = np.array([[magnitude, 1., -magnitude]])
    A = matrix
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 0
    cost = np.array([1., -2., 3.])
    result = solver.solve(A, np.array([rhs]), cost, np.ones(3), np.ones(3), [sense], 1e-9)
    feasible = (rhs == 1. if sense == "=" else rhs <= 1. if sense == ">=" else rhs >= 1.)
    assert result.iterations == 0
    np.testing.assert_array_equal(result.x, np.ones(3))
    assert result.objective == 2.
    if feasible:
        assert result.status == "solved" and result.y_cert == []
        np.testing.assert_array_equal(result.duals, [0.])
    else:
        assert result.status == "primal_infeasible"
        ray = np.array(result.y_cert)
        assert ray.shape == (1,)
        # The exact activity is one: the two huge binary products cancel.
        assert ray[0] * (rhs - 1.) > 0
        if sense == ">=": assert ray[0] >= 0
        if sense == "<=": assert ray[0] <= 0


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
def test_ipm_exact_fixed_row_with_other_free_variables(solver_type):
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(np.array([[1e200, 1., -1e200, 0.]]),
                          np.array([np.nextafter(1., 2.)]), np.zeros(4),
                          np.array([1., 1., 1., -np.inf]), np.array([1., 1., 1., np.inf]),
                          ["="], 1e-9)
    assert result.status == "primal_infeasible" and result.iterations == 0
    assert result.y_cert == [1.]


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("magnitude", [1e20, 1e200, 1e308])
@pytest.mark.parametrize("middle_bounds", [(1., 3.), (1., np.inf), (-np.inf, 3.), (-np.inf, np.inf)])
@pytest.mark.parametrize("sense", ["=", ">=", "<="])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_cancelling_bound_offsets_preserve_original_lp(solver_type, magnitude,
                                                           middle_bounds, sense, sparse_input):
    A = np.array([[1., 1., -1.]])
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    cost_sign = -1. if sense == "<=" else 1.
    cost = np.array([0., cost_sign, 0.])
    lower = np.array([magnitude, middle_bounds[0], magnitude])
    upper = np.array([magnitude, middle_bounds[1], magnitude])
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 100
    result = solver.solve(A, np.array([2.]), cost, lower, upper, [sense], 1e-9)
    assert result.status == "solved" and result.iterations < 100
    assert result.x[0] == magnitude and result.x[2] == magnitude
    assert result.x[1] == pytest.approx(2., abs=1e-7)
    assert result.objective == pytest.approx(2. * cost_sign, abs=1e-7)
    np.testing.assert_allclose(result.duals, [cost_sign], atol=1e-7, rtol=0)
    # Evaluate the original row exactly; a floating dot can lose y again.
    from fractions import Fraction
    activity = sum(Fraction(a) * Fraction(x) for a, x in zip([1., 1., -1.], result.x))
    assert float(activity) == pytest.approx(2., abs=1e-7)
    assert result.x_cert == [] and result.y_cert == []


@pytest.mark.parametrize("permutation", [(0, 1, 2), (0, 2, 1), (1, 0, 2),
                                          (1, 2, 0), (2, 0, 1), (2, 1, 0)])
@pytest.mark.parametrize("middle_bounds", [(1., 3.), (1., np.inf), (-np.inf, 3.), (-np.inf, np.inf)])
def test_ipm_bound_shift_is_independent_of_column_order(permutation, middle_bounds):
    p = np.array(permutation)
    A = np.array([[1., 1., -1.]])[:, p]
    lower = np.array([1e200, middle_bounds[0], 1e200])[p]
    upper = np.array([1e200, middle_bounds[1], 1e200])[p]
    result = ipm.solve_ipm(A, np.array([2.]), np.array([0., 1., 0.])[p], lower, upper, ["="], 1e-9)
    assert result.status == "solved"
    assert result.x[permutation.index(1)] == pytest.approx(2., abs=1e-7)
    assert result.objective == pytest.approx(2., abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_bound_shift_survives_intermediate_overflow(solver_type, sparse_input):
    A = np.array([[1., 1., 1., -1., -1.]])
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    lower = np.array([1e308, 1e308, 1., 1e308, 1e308])
    upper = np.array([1e308, 1e308, 3., 1e308, 1e308])
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(A, np.array([2.]), np.array([0., 0., 1., 0., 0.]),
                          lower, upper, ["="], 1e-9)
    assert result.status == "solved"
    assert result.x[2] == pytest.approx(2., abs=1e-7)
    assert result.objective == pytest.approx(2., abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("coefficient", [3., 5., 7.])
@pytest.mark.parametrize("middle_coefficient", [1., .125, .75])
@pytest.mark.parametrize("exponent", [60, 600, 1018])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_row_normalization_preserves_exact_bound_cancellation(solver_type, coefficient,
                                                                 middle_coefficient, exponent, sparse_input):
    huge = 2. ** exponent
    A = np.array([[coefficient, middle_coefficient, -1.]])
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    lower = np.array([huge, 1., coefficient * huge])
    upper = np.array([huge, 3., coefficient * huge])
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 100
    result = solver.solve(A, np.array([2. * middle_coefficient]), np.array([0., 1., 0.]),
                          lower, upper, ["="], 1e-9)
    assert result.status == "solved" and result.iterations < 100
    assert result.x[0] == huge and result.x[2] == coefficient * huge
    assert result.x[1] == pytest.approx(2., abs=1e-7)
    assert result.objective == pytest.approx(2., abs=1e-7)
    assert result.duals[0] * middle_coefficient == pytest.approx(1., abs=1e-7)
    from fractions import Fraction
    activity = sum(Fraction(a) * Fraction(x)
                   for a, x in zip([coefficient, middle_coefficient, -1.], result.x))
    assert float(activity) / middle_coefficient == pytest.approx(2., abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("magnitude", [1e100, 1e200, 1e308])
@pytest.mark.parametrize("lower,upper,rhs,sense", [
    ([1., 1., 1.], [1., 3., 1.], 4., ">="),
    ([1., 1., 1.], [1., 3., 1.], np.nextafter(3., 4.), "="),
    ([0., 1., 1.], [1., 3., 2.], np.nextafter(3., 4.), ">="),
    ([1., 1., 1.], [1., 3., 1.], 0., "<="),
    ([1., 1., 0.], [2., 3., 1.], np.nextafter(1., 0.), "<="),
    ([1., 1., 0.], [2., 3., 1.], np.nextafter(1., 0.), "="),
])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_exact_box_activity_certificate(solver_type, magnitude, lower, upper, rhs, sense, sparse_input):
    from fractions import Fraction
    coefficients = np.array([magnitude, 1., -magnitude])
    A = coefficients[None, :]
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 0
    result = solver.solve(A, np.array([rhs]), np.zeros(3), np.array(lower), np.array(upper), [sense], 1e-9)
    assert result.status == "primal_infeasible" and result.iterations == 0
    multiplier = result.y_cert[0]
    assert multiplier in (-1., 1.)
    if sense == ">=": assert multiplier >= 0
    if sense == "<=": assert multiplier <= 0
    gradient = [Fraction(float(a)) * Fraction(multiplier) for a in coefficients]
    support = sum(value * Fraction(upper[j] if value > 0 else lower[j])
                  for j, value in enumerate(gradient))
    assert Fraction(rhs) * Fraction(multiplier) > support
    assert result.x_cert == [] and np.isfinite(result.x).all()


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("magnitude", [1e20, 1e200, 1e308])
@pytest.mark.parametrize("target", [1., 2.5, 3.])
@pytest.mark.parametrize("sense", ["=", ">=", "<="])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_fixed_columns_do_not_hide_movable_row(solver_type, magnitude, target, sense, sparse_input):
    A = np.array([[magnitude, 1., -magnitude]])
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    sign = -1. if sense == "<=" else 1.
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(A, np.array([target]), np.array([0., sign, 0.]),
                          np.ones(3), np.array([1., 3., 1.]), [sense], 1e-9)
    assert result.status == "solved"
    assert result.x[0] == 1. and result.x[2] == 1.
    assert result.x[1] == pytest.approx(target, abs=1e-7)
    assert result.objective == pytest.approx(sign * target, abs=1e-7)
    from fractions import Fraction
    activity = sum(Fraction(float(a)) * Fraction(x)
                   for a, x in zip([magnitude, 1., -magnitude], result.x))
    assert float(activity) == pytest.approx(target, abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("magnitude", [1e20, 1e200, 1e308])
@pytest.mark.parametrize("bounds", [([-np.inf, -np.inf], [np.inf, np.inf]),
                                    ([0., -np.inf], [np.inf, 0.]), ([0., -5.], [5., 0.])])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_fixed_elimination_recovers_interspersed_coordinates(solver_type, magnitude, bounds, sparse_input):
    base = np.array([[1., 2.], [2., -1.]])
    target = np.array([2., -3.])
    A = np.array([[magnitude, 1., -magnitude, 2.], [-magnitude, 2., magnitude, -1.]])
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    lower, upper = bounds
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(A, base @ target, np.array([1e308, 1., -1e308, -2.]),
                          np.array([1., lower[0], 1., lower[1]]),
                          np.array([1., upper[0], 1., upper[1]]), ["=", "="], 1e-9)
    assert result.status == "solved"
    assert result.x[0] == result.x[2] == 1.
    np.testing.assert_allclose(np.array(result.x)[[1, 3]], target, atol=1e-7, rtol=0)
    np.testing.assert_allclose(base.T @ result.duals, [1., -2.], atol=1e-7, rtol=0)
    assert result.objective == pytest.approx(8., abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("sparse_input", [False, True])
@pytest.mark.parametrize("infeasible", [False, True])
def test_ipm_fixed_elimination_preserves_original_certificates(solver_type, sparse_input, infeasible):
    if infeasible:
        A = np.array([[1e200, 1., -1e200, 0.], [1e200, 1., -1e200, 0.]])
        rhs, senses, cost = np.array([1., 2.]), ["=", "="], np.zeros(4)
    else:
        A = np.array([[1e200, 1., -1e200, -1.]])
        rhs, senses, cost = np.ones(1), ["="], np.array([1e200, -1., -1e200, -1.])
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(A, rhs, cost, np.array([1., -np.inf, 1., -np.inf]),
                          np.array([1., np.inf, 1., np.inf]), senses, 1e-9)
    if infeasible:
        assert result.status == "primal_infeasible"
        ray = np.array(result.y_cert)
        assert ray[0] + ray[1] == 0 and rhs @ ray > 0
    else:
        assert result.status == "dual_infeasible"
        ray = np.array(result.x_cert)
        assert ray.shape == (4,) and ray[0] == ray[2] == 0
        assert ray[1] == ray[3] and cost @ ray < 0


@pytest.fixture(scope="module", params=range(5))
def coupled_fixed_lp(request):
    rng = np.random.default_rng(200 + request.param)
    active = rng.normal(size=(6, 16))
    fixed = rng.normal(size=(6, 4)) * 1e200
    rhs = active @ rng.uniform(.1, .9, 16)
    cost = rng.normal(size=16)
    reference = linprog(cost, A_eq=active, b_eq=rhs, bounds=[(0., 1.)] * 16, method="highs")
    assert reference.success
    matrix = np.column_stack([active, fixed, -fixed])
    full_cost = np.concatenate([cost, np.full(4, 1e300), np.full(4, -1e300)])
    lower = np.concatenate([np.zeros(16), np.ones(8)])
    upper = np.ones(24)
    permutation = rng.permutation(24)
    return (active, rhs, reference.fun, matrix[:, permutation], full_cost[permutation],
            lower[permutation], upper[permutation], permutation)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_coupled_fixed_lp_matches_reduced_highs(coupled_fixed_lp, solver_type, sparse_input):
    active, rhs, optimum, matrix, cost, lower, upper, permutation = coupled_fixed_lp
    A = matrix
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 100
    result = solver.solve(A, rhs, cost, lower, upper, ["="] * 6, 1e-9)
    assert result.status == "solved" and result.iterations < 100
    original = np.empty(24)
    original[permutation] = result.x
    np.testing.assert_array_equal(original[16:], np.ones(8))
    np.testing.assert_allclose(active @ original[:16], rhs, atol=1e-7, rtol=0)
    assert np.min(original[:16]) >= -1e-7 and np.max(original[:16]) <= 1. + 1e-7
    assert result.objective == pytest.approx(optimum, abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_fixed_cost_cannot_erase_tiny_movable_cost(solver_type, sparse_input):
    A = np.array([[1e200, 0.]])
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(A, np.array([1e200]), np.array([1e300, 1e-200]),
                          np.array([1., 0.]), np.ones(2), ["="], 1e-9)
    assert result.status == "solved" and result.iterations == 0
    assert result.x[0] == 1. and abs(result.x[1]) < 1e-7
    assert result.objective == 1e300


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("unit", [1e-300, 1e-100, 1e-12, 1e-9, 1., 1e9, 1e12, 1e100, 1e300])
@pytest.mark.parametrize("layout", ["equal", "greater", "less", "free", "one_sided"])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_movable_coordinate_units_preserve_optimum(solver_type, unit, layout, sparse_input):
    base = np.array([[1., 2.], [2., -1.]])
    units = np.array([unit, 1. / unit])
    target = np.array([2., -3.] if layout in ("free", "one_sided") else [.2, .7])
    cost = np.array([1., -2.])
    senses = ["=", "="]
    lower, upper = np.zeros(2), np.ones(2)
    if layout == "free": lower, upper = np.full(2, -np.inf), np.full(2, np.inf)
    if layout == "one_sided": lower, upper = np.array([0., -np.inf]), np.array([np.inf, 0.])
    if layout == "less": senses = ["<=", ">="]
    if layout == "greater": senses, cost = [">=", "<="], -cost
    A = base / units
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    solver.max_iter = 100
    result = solver.solve(A, base @ target, cost / units, lower * units, upper * units, senses, 1e-9)
    assert result.status == "solved" and result.iterations < 100
    normalized = np.array(result.x) / units
    np.testing.assert_allclose(normalized, target, atol=1e-7, rtol=0)
    np.testing.assert_allclose(base @ normalized, base @ target, atol=1e-7, rtol=0)
    np.testing.assert_allclose(base.T @ result.duals, cost, atol=1e-7, rtol=0)
    assert result.objective == pytest.approx(cost @ target, abs=1e-7)


@pytest.fixture(scope="module", params=range(5))
def variable_units_lp(request):
    rng = np.random.default_rng(600 + request.param)
    matrix = rng.normal(size=(4, 12))
    rhs = matrix @ rng.uniform(.1, .9, 12)
    cost = rng.normal(size=12)
    units = rng.permutation(np.geomspace(1e-12, 1e12, 12))
    reference = linprog(cost, A_eq=matrix, b_eq=rhs, bounds=[(0., 1.)] * 12, method="highs")
    assert reference.success
    return matrix, rhs, cost, units, reference.fun


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_seeded_variable_units_match_highs(variable_units_lp, solver_type, sparse_input):
    matrix, rhs, cost, units, optimum = variable_units_lp
    A = matrix / units
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(A, rhs, cost / units, np.zeros(12), units, ["="] * 4, 1e-9)
    assert result.status == "solved"
    normalized = np.array(result.x) / units
    np.testing.assert_allclose(matrix @ normalized, rhs, atol=1e-7, rtol=0)
    assert np.min(normalized) >= -1e-7 and np.max(normalized) <= 1. + 1e-7
    assert result.objective == pytest.approx(optimum, abs=1e-7)


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
@pytest.mark.parametrize("unit", [1e-300, 1e-100, 1e-12, 1., 1e12, 1e100, 1e300])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ipm_coordinate_units_preserve_recession_certificate(solver_type, unit, sparse_input):
    from fractions import Fraction
    units = np.array([unit, 1. / unit])
    coefficients = np.array([1., -1.]) / units
    cost = -np.ones(2) / units
    A = coefficients[None, :]
    if sparse_input:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(A, np.ones(1), cost, np.zeros(2), np.full(2, np.inf), ["="], 1e-9)
    assert result.status == "dual_infeasible"
    ray = np.array(result.x_cert)
    assert ray.shape == (2,) and np.isfinite(ray).all() and np.min(ray) >= 0
    assert sum(Fraction(float(a)) * Fraction(float(x)) for a, x in zip(coefficients, ray)) == 0
    assert sum(Fraction(float(a)) * Fraction(float(x)) for a, x in zip(cost, ray)) < 0


@pytest.mark.parametrize("solver_type", SOLVER_TYPES)
def test_linear_quality_diagnostics_reset_for_analytical_solve(solver_type):
    solver = ipm.ip_solver()
    solver.set_solver_type(solver_type)
    result = solver.solve(np.array([[1., 2.]]), np.array([1.]), np.array([1., -1.]),
                          np.zeros(2), np.ones(2), ["="], 1e-9)
    assert result.status == "solved" and result.iterations > 0
    assert 0. <= result.max_linear_error <= 1e-10
    assert result.linear_fallbacks >= 0
    assert result.linear_fallback_solves >= result.linear_fallbacks
    # A separable box uses no KKT solve, even when reusing an iterative solver.
    result = solver.solve(np.empty((0, 2)), np.empty(0), np.array([1., -1.]),
                          np.zeros(2), np.ones(2), [], 1e-9)
    assert result.status == "solved" and result.iterations == 0
    assert result.max_linear_error == 0.
    assert result.linear_fallbacks == result.linear_fallback_solves == 0
