"""Tests for the PDLP first-order LP solver (pdlp extension)."""

import numpy as np
import pytest
import scipy.sparse as sp

pdlp = pytest.importorskip("pdlp")
linprog = pytest.importorskip("scipy.optimize").linprog


def random_feasible_lp(seed, n=20, m1=15, m2=5):
    """Random LP with a known interior feasible point (so it's always feasible)."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, 1.0, n)
    G = sp.csc_matrix(rng.normal(size=(m1, n)))
    h = G @ x0 - rng.uniform(0.1, 1.0, m1)  # G x0 >= h with margin
    A = sp.csc_matrix(rng.normal(size=(m2, n)))
    b = A @ x0
    l = np.full(n, -1.0)
    u = np.full(n, 2.0)
    c = rng.normal(size=n)
    return c, G, h, A, b, l, u


def reference_objective(c, G, h, A, b, l, u):
    res = linprog(
        c,
        A_ub=-G.toarray() if G.shape[0] else None,
        b_ub=-h if G.shape[0] else None,
        A_eq=A.toarray() if A.shape[0] else None,
        b_eq=b if A.shape[0] else None,
        bounds=list(zip(l, u)),
        method="highs",
    )
    assert res.status == 0
    return res.fun


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_optimal_matches_linprog(seed):
    c, G, h, A, b, l, u = random_feasible_lp(seed)
    x, y, status, info = pdlp.solve(
        c, G, h, A, b, l, u, eps_tol=1e-6, iteration_limit=50000
    )
    assert status == "optimal"
    obj_ref = reference_objective(c, G, h, A, b, l, u)
    assert info["primal_obj"] == pytest.approx(obj_ref, abs=1e-4, rel=1e-4)
    # returned x is feasible for the original problem
    assert np.all(G @ x >= h - 1e-4)
    assert np.allclose(A @ x, b, atol=1e-4)
    assert np.all(x >= l - 1e-6) and np.all(x <= u + 1e-6)
    # inequality duals are nonnegative
    assert np.all(y[: G.shape[0]] >= -1e-8)


def test_inequalities_only():
    # min -x1 - x2  s.t. x1 + x2 >= -inf handled via: x1 + 2 x2 <= 4, 3 x1 + x2 <= 6
    # expressed as >=: -x1 - 2 x2 >= -4, -3 x1 - x2 >= -6, x >= 0
    c = np.array([-1.0, -1.0])
    G = sp.csc_matrix(np.array([[-1.0, -2.0], [-3.0, -1.0]]))
    h = np.array([-4.0, -6.0])
    A = sp.csc_matrix((0, 2))
    b = np.zeros(0)
    l = np.zeros(2)
    u = np.full(2, np.inf)
    x, y, status, info = pdlp.solve(c, G, h, A, b, l, u, eps_tol=1e-7)
    assert status == "optimal"
    # optimum at intersection: x = (8/5, 6/5), obj = -14/5
    assert info["primal_obj"] == pytest.approx(-2.8, abs=1e-4)
    assert np.allclose(x, [1.6, 1.2], atol=1e-3)


def test_bounds_only():
    # no constraints: minimize goes to the bound in the objective's direction
    c = np.array([1.0, -2.0, 0.0])
    G = sp.csc_matrix((0, 3))
    A = sp.csc_matrix((0, 3))
    l = np.array([-1.0, -1.0, -1.0])
    u = np.array([2.0, 3.0, 4.0])
    x, y, status, info = pdlp.solve(c, G, np.zeros(0), A, np.zeros(0), l, u)
    assert status == "optimal"
    assert x[0] == -1.0 and x[1] == 3.0
    assert info["primal_obj"] == pytest.approx(-7.0)


def test_primal_infeasible():
    # x1 + x2 = 1 and x1 + x2 = 2 simultaneously
    c = np.zeros(2)
    G = sp.csc_matrix((0, 2))
    h = np.zeros(0)
    A = sp.csc_matrix(np.array([[1.0, 1.0], [1.0, 1.0]]))
    b = np.array([1.0, 2.0])
    l = np.full(2, -np.inf)
    u = np.full(2, np.inf)
    x, y, status, info = pdlp.solve(c, G, h, A, b, l, u, iteration_limit=20000)
    assert status == "primal_infeasible"
    assert "ray" in info
    ray = np.asarray(info["ray"])
    # Farkas: K^T ray ~ 0, q^T ray > 0
    assert abs(A.T @ ray).max() <= 1e-6 * max(1.0, abs(ray).max())
    assert b @ ray > 0


def test_dual_infeasible_unbounded():
    # min -x  s.t. x >= 1, x >= 0 (no upper bound) — unbounded below
    c = np.array([-1.0])
    G = sp.csc_matrix(np.array([[1.0]]))
    h = np.array([1.0])
    A = sp.csc_matrix((0, 1))
    b = np.zeros(0)
    l = np.array([0.0])
    u = np.array([np.inf])
    x, y, status, info = pdlp.solve(c, G, h, A, b, l, u, iteration_limit=20000)
    assert status == "dual_infeasible"
    ray = np.asarray(info["ray"])
    assert c @ ray < 0


def test_iteration_limit():
    c, G, h, A, b, l, u = random_feasible_lp(3)
    x, y, status, info = pdlp.solve(c, G, h, A, b, l, u, iteration_limit=3)
    assert status == "iteration_limit"
    assert info["iterations"] == 3


@pytest.mark.skipif(not pdlp.cuda_available(), reason="CUDA not available")
@pytest.mark.parametrize("seed", [0, 1])
def test_cuda_matches_cpu(seed):
    c, G, h, A, b, l, u = random_feasible_lp(seed, n=50, m1=40, m2=10)
    kwargs = dict(eps_tol=1e-6, iteration_limit=50000)
    _, _, status_cpu, info_cpu = pdlp.solve(c, G, h, A, b, l, u, **kwargs)
    x, y, status_gpu, info_gpu = pdlp.solve(c, G, h, A, b, l, u, device="cuda", **kwargs)
    assert status_cpu == "optimal"
    assert status_gpu == "optimal"
    assert info_gpu["primal_obj"] == pytest.approx(info_cpu["primal_obj"], abs=1e-4, rel=1e-4)
    assert np.all(G @ x >= h - 1e-4)
    assert np.allclose(A @ x, b, atol=1e-4)


@pytest.mark.skipif(not pdlp.cuda_available(), reason="CUDA not available")
def test_cuda_infeasible():
    c = np.zeros(2)
    G = sp.csc_matrix((0, 2))
    A = sp.csc_matrix(np.array([[1.0, 1.0], [1.0, 1.0]]))
    b = np.array([1.0, 2.0])
    l = np.full(2, -np.inf)
    u = np.full(2, np.inf)
    _, _, status, info = pdlp.solve(
        c, G, np.zeros(0), A, b, l, u, iteration_limit=20000, device="cuda"
    )
    assert status == "primal_infeasible"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("cost", [1., -1.])
def test_fixed_variable_both_cost_signs(device, cost):
    if device == "cuda" and not pdlp.cuda_available():
        pytest.skip("CUDA not available")
    c = np.array([cost, -cost])
    fixed = np.array([2., -3.])
    G = sp.eye(2, format="csc")
    h = np.array([-1., -5.])
    A, b = sp.csc_matrix((0, 2)), np.empty(0)
    x, y, status, info = pdlp.solve(c, G, h, A, b, fixed, fixed,
                                   eps_tol=1e-8, device=device)
    assert status == "optimal"
    np.testing.assert_allclose(x, fixed, atol=1e-12, rtol=0)
    assert info["primal_obj"] == pytest.approx(c @ fixed, abs=1e-10)
    assert info["dual_obj"] == pytest.approx(c @ fixed, abs=1e-8)
    assert info["dual_residual"] < 1e-8


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_fixed_and_nonfixed_variables(device):
    if device == "cuda" and not pdlp.cuda_available():
        pytest.skip("CUDA not available")
    c = np.array([-1., 1.])
    G = sp.csc_matrix([[1., 1.]])
    h = np.array([4.])
    A, b = sp.csc_matrix((0, 2)), np.empty(0)
    lower, upper = np.array([2., 0.]), np.array([2., np.inf])
    x, y, status, info = pdlp.solve(c, G, h, A, b, lower, upper,
                                   eps_tol=1e-8, device=device)
    assert status == "optimal"
    np.testing.assert_allclose(x, [2., 2.], atol=1e-6, rtol=0)
    assert np.min(G @ x - h) >= -1e-6
    assert abs(c @ x) < 1e-6
    assert info["duality_gap"] < 1e-6


@pytest.mark.parametrize("rhs", [[-1.], [1., -1.], [-1e-15], [1e308, 1e308]])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_zero_variable_farkas_certificate(rhs, device):
    if device == "cuda" and not pdlp.cuda_available():
        pytest.skip("CUDA not available")
    b = np.array(rhs)
    _, _, status, info = pdlp.solve(np.empty(0), sp.csc_matrix((0, 0)), np.empty(0),
                                   sp.csc_matrix((len(b), 0)), b, np.empty(0), np.empty(0),
                                   device=device)
    assert status == "primal_infeasible"
    ray = info["ray"]
    assert np.linalg.norm(ray, np.inf) == 1
    assert np.isfinite(b @ ray) and b @ ray > 0
    assert info["dual_ray_obj"] == b @ ray


@pytest.mark.parametrize("cost", [-1e-15, 1e-15])
@pytest.mark.parametrize("bounded", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_bounds_only_small_nonzero_cost(cost, bounded, device):
    if device == "cuda" and not pdlp.cuda_available():
        pytest.skip("CUDA not available")
    c = np.array([cost])
    lower = np.array([-1e20 if bounded else -np.inf])
    upper = np.array([1e20 if bounded else np.inf])
    empty, rhs = sp.csc_matrix((0, 1)), np.empty(0)
    x, _, status, info = pdlp.solve(c, empty, rhs, empty, rhs, lower, upper, device=device)
    if bounded:
        assert status == "optimal"
        assert x[0] == (-1e20 if cost > 0 else 1e20)
        assert info["primal_obj"] == pytest.approx(-1e5)
        assert info["dual_obj"] == pytest.approx(-1e5)
    else:
        assert status == "dual_infeasible"
        assert np.isfinite(x).all()
        assert c @ info["ray"] < 0
        assert info["primal_ray_obj"] == c @ info["ray"]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_zero_variable_mixed_rows_certificate(device):
    if device == "cuda" and not pdlp.cuda_available():
        pytest.skip("CUDA not available")
    h, b = np.array([-1., 1e-15]), np.array([-1., 1.])
    _, _, status, info = pdlp.solve(np.empty(0), sp.csc_matrix((2, 0)), h,
                                   sp.csc_matrix((2, 0)), b, np.empty(0), np.empty(0),
                                   device=device)
    assert status == "primal_infeasible"
    ray = info["ray"]
    assert np.all(ray[:2] >= 0)
    assert np.concatenate((h, b)) @ ray > 0
    assert info["dual_residual"] == 0


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("bad_input", ["cost_nan", "cost_inf", "rhs_nan", "equality_inf",
                                      "matrix_nan", "equality_matrix_inf", "lower_nan",
                                      "reversed_bounds", "lower_pos_inf", "upper_neg_inf",
                                      "dimension"])
def test_invalid_numerical_data_rejected(device, bad_input):
    if device == "cuda" and not pdlp.cuda_available():
        pytest.skip("CUDA not available")
    c, G, h = np.ones(1), sp.csc_matrix([[1.]]), np.zeros(1)
    A, b = sp.csc_matrix([[1.]]), np.ones(1)
    lower, upper = np.zeros(1), np.full(1, 2.)
    if bad_input == "cost_nan": c[0] = np.nan
    elif bad_input == "cost_inf": c[0] = np.inf
    elif bad_input == "rhs_nan": h[0] = np.nan
    elif bad_input == "equality_inf": b[0] = np.inf
    elif bad_input == "matrix_nan": G.data[0] = np.nan
    elif bad_input == "equality_matrix_inf": A.data[0] = np.inf
    elif bad_input == "lower_nan": lower[0] = np.nan
    elif bad_input == "reversed_bounds": lower[0] = 3.
    elif bad_input == "lower_pos_inf": lower[0] = upper[0] = np.inf
    elif bad_input == "upper_neg_inf": lower[0] = upper[0] = -np.inf
    elif bad_input == "dimension": b = np.ones(2)
    with pytest.raises(ValueError, match="pdlp:"):
        pdlp.solve(c, G, h, A, b, lower, upper, device=device)


@pytest.mark.parametrize("kwargs", [
    {"eps_tol": np.nan}, {"eps_tol": np.inf}, {"eps_tol": -1.},
    {"eps_primal_infeasible": np.inf}, {"eps_dual_infeasible": -1.},
    {"iteration_limit": np.nan}, {"time_sec_limit": -1.},
    {"iteration_limit": np.inf, "time_sec_limit": np.inf},
    {"ruiz_iterations": -1}, {"pock_chambolle_alpha": 3.},
    {"primal_weight_update_smoothing": np.nan},
])
def test_invalid_settings_rejected_before_analytic_shortcut(kwargs):
    empty = sp.csc_matrix((0, 1))
    with pytest.raises(ValueError, match="pdlp:"):
        pdlp.solve(np.ones(1), empty, np.empty(0), empty, np.empty(0),
                   np.zeros(1), np.ones(1), **kwargs)


def test_invalid_bounds_rejected_before_analytic_shortcut():
    empty = sp.csc_matrix((0, 1))
    with pytest.raises(ValueError, match="bounds"):
        pdlp.solve(np.ones(1), empty, np.empty(0), empty, np.empty(0),
                   np.array([2.]), np.array([1.]))
