"""QP regressions checked against analytic solutions and raw KKT residuals."""

import numpy as np
import pytest


@pytest.mark.parametrize("row_scale", [1.0, 1e4])
def test_piqp_equality_only_proximal_centers(row_scale):
    piqp = pytest.importorskip("piqp")
    P = np.eye(2)
    q = np.zeros(2)
    A = np.full((1, 2), row_scale)
    b = np.array([row_scale])
    settings = piqp.PIQPSettings()
    settings.eps_abs = settings.eps_rel = 1e-9
    result = piqp.solve(P, q, A=A, b=b, settings=settings)
    assert result["status"] == "solved"
    assert result["iterations"] < 100
    np.testing.assert_allclose(result["x"], [0.5, 0.5], atol=1e-8, rtol=0)
    assert np.linalg.norm(P @ result["x"] + q + A.T @ result["y"], np.inf) < 1e-8
    assert np.linalg.norm(A @ result["x"] - b, np.inf) < 1e-8 * row_scale
    assert result["obj_val"] == pytest.approx(0.25, abs=1e-8)


def test_piqp_unconstrained_proximal_centers():
    piqp = pytest.importorskip("piqp")
    P = np.diag([0.1, 2.0])
    q = np.array([-0.3, 4.0])
    settings = piqp.PIQPSettings()
    settings.eps_abs = settings.eps_rel = 1e-9
    result = piqp.solve(P, q, settings=settings)
    assert result["status"] == "solved"
    np.testing.assert_allclose(result["x"], [3.0, -2.0], atol=1e-5, rtol=0)
    assert np.linalg.norm(P @ result["x"] + q, np.inf) < 1e-5


@pytest.mark.parametrize("repetitions", [0, 1, 51])
def test_osqp_analytic_quadratic(repetitions):
    # 102 dense rows select the KKT path; two rows select normal equations.
    constrained = repetitions > 0
    osqp = pytest.importorskip("osqp")
    P = np.eye(2)
    q = np.array([-2.0, -4.0])
    A = np.tile(np.eye(2), (repetitions, 1))
    lower = np.zeros(A.shape[0])
    upper = np.ones(A.shape[0])
    settings = osqp.Settings()
    settings.eps_abs = settings.eps_rel = 1e-8
    result = osqp.solve(P, q, A, lower, upper, settings=settings)
    assert result["status"] == "solved"
    expected = np.ones(2) if constrained else -q
    np.testing.assert_allclose(result["x"], expected, atol=1e-4, rtol=0)
    assert np.linalg.norm(P @ result["x"] + q + A.T @ result["y"], np.inf) < 1e-4


def test_osqp_free_row_unbounded():
    osqp = pytest.importorskip("osqp")
    P = np.zeros((1, 1))
    q = np.ones(1)
    A = np.ones((1, 1))
    lower = np.array([-np.inf])
    upper = np.array([np.inf])
    result = osqp.solve(P, q, A, lower, upper)
    assert result["status"] == "dual_infeasible"
    assert q @ result["x_cert"] < 0
    assert np.linalg.norm(P @ result["x_cert"], np.inf) == 0


def test_osqp_contradictory_rows():
    osqp = pytest.importorskip("osqp")
    P = np.eye(1)
    q = np.zeros(1)
    A = np.ones((2, 1))
    lower = np.array([-np.inf, 2.0])
    upper = np.array([1.0, np.inf])
    result = osqp.solve(P, q, A, lower, upper)
    assert result["status"] == "primal_infeasible"
    ray = result["y_cert"]
    assert ray[0] >= 0 and ray[1] <= 0
    assert upper[0] * ray[0] + lower[1] * ray[1] < 0
    assert np.linalg.norm(A.T @ ray, np.inf) < 1e-4 * np.linalg.norm(ray, np.inf)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("backend", ["piqp", "osqp"])
def test_planted_mixed_qp(seed, backend):
    module = pytest.importorskip(backend)
    rng = np.random.default_rng(seed)
    n = 8
    M = rng.normal(size=(n, n))
    P = M.T @ M + np.eye(n)
    x_star = rng.normal(size=n)
    A = rng.normal(size=(2, n))
    G = rng.normal(size=(10, n))
    y_star = rng.normal(size=2)
    z_star = np.concatenate((rng.uniform(0.2, 2.0, 5), np.zeros(5)))
    slack = np.concatenate((np.zeros(5), rng.uniform(0.2, 2.0, 5)))
    b = A @ x_star
    h = G @ x_star + slack
    q = -P @ x_star - A.T @ y_star - G.T @ z_star
    if backend == "piqp":
        settings = module.PIQPSettings()
        settings.eps_abs = settings.eps_rel = 1e-8
        result = module.solve(P, q, A=A, b=b, G=G, h=h, settings=settings)
        y, z = result["y"], result["z"]
    else:
        settings = module.Settings()
        settings.eps_abs = settings.eps_rel = 1e-8
        constraints = np.vstack((A, G))
        lower = np.concatenate((b, np.full(10, -np.inf)))
        upper = np.concatenate((b, h))
        result = module.solve(P, q, constraints, lower, upper, settings=settings)
        y, z = result["y"][:2], result["y"][2:]
    assert result["status"] == "solved"
    x = result["x"]
    np.testing.assert_allclose(x, x_star, atol=1e-5, rtol=0)
    assert np.linalg.norm(A @ x - b, np.inf) < 1e-5
    assert np.max(G @ x - h) < 1e-5
    assert np.min(z) >= -1e-8
    assert np.linalg.norm(P @ x + q + A.T @ y + G.T @ z, np.inf) < 1e-5
    assert np.max(np.abs(z * (G @ x - h))) < 1e-5


@pytest.mark.parametrize("dtype", [np.float64, np.float32, np.int64])
@pytest.mark.parametrize("use_setup", [False, True])
@pytest.mark.parametrize("layout", ["contiguous", "fortran", "strided"])
def test_piqp_optional_input_conversion_owns_data(dtype, use_setup, layout):
    piqp = pytest.importorskip("piqp")
    P = np.eye(2)
    q = np.zeros(2)
    # x1 + x2 = 1 and x1 <= 0: optimum is (0, 1), multiplier z = 1.
    A = np.array([[1, 1]], dtype=dtype)
    b = np.array([1], dtype=dtype)
    G = np.array([[1, 0]], dtype=dtype)
    h = np.array([0], dtype=dtype)
    if layout == "fortran":
        # Two independent equalities give a genuinely non-C-contiguous matrix.
        A = np.array([[1, 1], [1, -1]], dtype=dtype, order="F")
        b = np.array([1, -1], dtype=dtype)
    elif layout == "strided":
        def strided(array):
            expanded = np.repeat(array, 2, axis=-1)
            return expanded[..., ::2]
        A, b, G, h = [strided(array) for array in (A, b, G, h)]
    settings = piqp.PIQPSettings()
    settings.eps_abs = settings.eps_rel = 1e-9
    if use_setup:
        solver = piqp.piqp_solver(settings)
        solver.setup(P, q, A=A, b=b, G=G, h=h)
        # setup must retain its problem even after the caller mutates inputs.
        A.fill(0)
        b.fill(0)
        G.fill(0)
        h.fill(10)
        result = solver.solve()
    else:
        result = piqp.solve(P, q, A=A, b=b, G=G, h=h, settings=settings)
    assert result["status"] == "solved"
    np.testing.assert_allclose(result["x"], [0, 1], atol=1e-5, rtol=0)
    assert result["obj_val"] == pytest.approx(0.5, abs=1e-6)
    assert result["residuals"]["eq_inf"] < 1e-7


def test_piqp_failed_factorization_preserves_finite_iterate():
    piqp = pytest.importorskip("piqp")
    # An indefinite Hessian violates the convex-QP contract. Reject the failed
    # Cholesky step before it can contaminate the iterate with NaNs.
    result = piqp.solve(-np.eye(2), np.ones(2))
    assert result["status"] == "numerical_error"
    assert result["iterations"] == 0
    np.testing.assert_array_equal(result["x"], np.zeros(2))


@pytest.mark.parametrize("inequalities", [False, True])
def test_piqp_augmented_newton_recovers_lost_reduced_pivot(inequalities):
    piqp = pytest.importorskip("piqp")
    settings = piqp.PIQPSettings()
    settings.delta_init = settings.delta_floor = 1e-20
    settings.eps_abs = settings.eps_rel = 1e-9
    # Forming A.T*A/delta loses the small positive diagonal in double
    # precision. The uneliminated Newton equations retain it.
    extra = dict(G=-np.eye(2), h=np.zeros(2)) if inequalities else {}
    result = piqp.solve(np.zeros((2, 2)), np.zeros(2), A=np.ones((1, 2)),
                        b=np.ones(1), settings=settings, **extra)
    assert result["status"] == "solved"
    np.testing.assert_allclose(result["x"], [.5, .5], atol=1e-8, rtol=0)
    assert abs(result["y"][0]) < 1e-8
    if inequalities:
        assert np.min(result["z"]) >= 0
        assert np.max(abs(result["z"])) < 1e-8
    assert result["augmented_factorizations"] > 0
    multiplier = 2 if inequalities else 1
    assert result["augmented_solves"] >= multiplier * result["augmented_factorizations"]
    assert result["max_augmented_backward_error"] <= 1e-10


@pytest.mark.parametrize("sparse_format", ["csc", "csr"])
@pytest.mark.parametrize("use_setup", [False, True])
def test_piqp_sparse_mixed_constraints(sparse_format, use_setup):
    piqp = pytest.importorskip("piqp")
    sp = pytest.importorskip("scipy.sparse")
    n = 512
    P = sp.diags(np.linspace(1., 2., n), format=sparse_format)
    A = sp.eye(n, format=sparse_format)[:8, :]
    G = -sp.eye(n, format=sparse_format)
    b, h, q = np.full(8, 2.), -np.ones(n), np.zeros(n)
    settings = piqp.PIQPSettings()
    settings.eps_abs = settings.eps_rel = 1e-9
    if use_setup:
        solver = piqp.piqp_solver(settings)
        solver.setup(P, q, A=A, b=b, G=G, h=h)
        result = solver.solve()
    else:
        result = piqp.solve(P, q, A=A, b=b, G=G, h=h, settings=settings)
    assert result["status"] == "solved"
    expected = np.ones(n)
    expected[:8] = 2.
    np.testing.assert_allclose(result["x"], expected, atol=1e-6, rtol=0)
    x, y, z = result["x"], result["y"], result["z"]
    assert np.linalg.norm(P @ x + A.T @ y + G.T @ z, np.inf) < 1e-7
    assert np.linalg.norm(A @ x - b, np.inf) < 1e-7
    assert np.max(G @ x - h) < 1e-7
    assert np.min(z) >= 0
    assert np.max(abs(z * (G @ x - h))) < 1e-7


def test_piqp_large_sparse_unconstrained():
    piqp = pytest.importorskip("piqp")
    sp = pytest.importorskip("scipy.sparse")
    n = 10000
    P = sp.eye(n, format="csc")
    q = np.linspace(-1., 1., n)
    result = piqp.solve(P, q)
    assert result["status"] == "solved"
    np.testing.assert_allclose(result["x"], -q, atol=1e-6, rtol=0)


@pytest.mark.parametrize("sparse_format", ["csc", "csr"])
@pytest.mark.parametrize("use_class", [False, True])
def test_osqp_sparse_box_qp(sparse_format, use_class):
    osqp = pytest.importorskip("osqp")
    sp = pytest.importorskip("scipy.sparse")
    n = 512
    diagonal = np.linspace(1., 2., n)
    target = np.linspace(-1., 2., n)
    P = sp.diags(diagonal, format=sparse_format)
    q = -diagonal * target
    A = sp.eye(n, format=sparse_format)
    lower, upper = np.zeros(n), np.ones(n)
    settings = osqp.Settings()
    settings.eps_abs = settings.eps_rel = 1e-8
    if use_class:
        result = osqp.sparse_osqp_solver(settings).solve(P, q, A, lower, upper)
    else:
        result = osqp.solve(P, q, A, lower, upper, settings=settings)
    assert result["status"] == "solved"
    expected = np.clip(target, lower, upper)
    x, y = result["x"], result["y"]
    np.testing.assert_allclose(x, expected, atol=1e-6, rtol=0)
    assert np.linalg.norm(P @ x + q + A.T @ y, np.inf) < 1e-6
    assert np.max(np.maximum(lower - x, 0)) < 1e-6
    assert np.max(np.maximum(x - upper, 0)) < 1e-6
    assert np.max(y[expected == 0]) <= 1e-7
    assert np.min(y[expected == 1]) >= -1e-7


def test_osqp_large_sparse_unconstrained():
    osqp = pytest.importorskip("osqp")
    sp = pytest.importorskip("scipy.sparse")
    n = 10000
    P, A = sp.eye(n, format="csc"), sp.csc_matrix((0, n))
    q = np.linspace(-1., 1., n)
    settings = osqp.Settings()
    settings.eps_abs = settings.eps_rel = 1e-8
    result = osqp.solve(P, q, A, np.empty(0), np.empty(0), settings=settings)
    assert result["status"] == "solved"
    np.testing.assert_allclose(result["x"], -q, atol=1e-6, rtol=0)


@pytest.mark.parametrize("sparse_input", [False, True])
def test_osqp_polishing_returns_consistent_primal_dual_pair(sparse_input):
    osqp = pytest.importorskip("osqp")
    P = np.eye(2)
    q = np.array([-2., -4.])
    A = np.eye(2)
    if sparse_input:
        sp = pytest.importorskip("scipy.sparse")
        P, A = sp.csc_matrix(P), sp.csc_matrix(A)
    lower, upper = np.zeros(2), np.ones(2)
    settings = osqp.Settings()
    settings.polish = False
    unpolished = osqp.solve(P, q, A, lower, upper, settings=settings)
    settings.polish = True
    polished = osqp.solve(P, q, A, lower, upper, settings=settings)
    assert polished["status"] == "solved"
    assert polished["x_polish"] is not None
    np.testing.assert_allclose(polished["x"], [1., 1.], atol=1e-10, rtol=0)
    np.testing.assert_allclose(polished["y"], [1., 3.], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(polished["x"], polished["x_polish"])
    assert np.linalg.norm(polished["x"] - 1, np.inf) < np.linalg.norm(unpolished["x"] - 1, np.inf) / 1000
    objective = 0.5 * polished["x"] @ (P @ polished["x"]) + q @ polished["x"]
    assert polished["obj_val"] == pytest.approx(objective, abs=1e-14)
    primal = np.linalg.norm(A @ polished["x"] - polished["z"], np.inf)
    dual = np.linalg.norm(P @ polished["x"] + q + A.T @ polished["y"], np.inf)
    assert polished["residuals"]["pri_inf"] == pytest.approx(primal, abs=1e-14)
    assert polished["residuals"]["dua_inf"] == pytest.approx(dual, abs=1e-14)
    assert primal < unpolished["residuals"]["pri_inf"] / 1000
    assert dual < unpolished["residuals"]["dua_inf"] / 1000


@pytest.mark.parametrize("tiny_row_first", [False, True])
def test_osqp_equilibrates_rows_beyond_initial_sample(tiny_row_first):
    osqp = pytest.importorskip("osqp")
    settings = osqp.Settings()
    settings.eps_abs = settings.eps_rel = 1e-11
    settings.polish = False  # Exercise ADMM scaling without active-set recovery.
    A = np.eye(6)
    A[-1, -1] = 1e-6
    if tiny_row_first:
        A = np.roll(A, 1, axis=0)
    upper = A @ np.ones(6)
    result = osqp.solve(np.eye(6), -2 * np.ones(6), A, np.zeros(6), upper,
                        settings=settings)
    assert result["status"] == "solved"
    # The planted optimum is x=1, with y_i=1/A_ii before row permutation.
    np.testing.assert_allclose(result["x"], np.ones(6), atol=2e-5, rtol=0)
    assert np.max(np.maximum(A @ result["x"] - upper, 0)) < 2e-11
    assert np.linalg.norm(result["x"] - 2 + A.T @ result["y"], np.inf) < 1e-9


def test_osqp_polish_ignores_dual_roundoff_on_interior_row():
    osqp = pytest.importorskip("osqp")
    settings = osqp.Settings()
    settings.enable_ruiz = False
    settings.eps_abs = settings.eps_rel = 1e-8
    A = np.array([[1., 0.], [0., 1.], [1., 1.]])
    result = osqp.solve(np.eye(2), np.array([-2., -4.]), A,
                        np.zeros(3), np.array([1., 1., 10.]), settings=settings,
                        x0=np.ones(2), y0=np.array([1., 3., -1e-17]))
    assert result["status"] == "solved"
    assert result["x_polish"] is not None
    np.testing.assert_allclose(result["x"], np.ones(2), atol=1e-10, rtol=0)
    np.testing.assert_allclose(result["y"], [1., 3., 0.], atol=1e-10, rtol=0)
    assert np.linalg.norm(result["x"] + [-2., -4.] + A.T @ result["y"], np.inf) < 1e-10


def test_osqp_polish_rejects_wrong_multiplier_sign():
    osqp = pytest.importorskip("osqp")
    P, A = np.ones((1, 1)), np.ones((1, 1))
    q, lower, upper = np.array([-1e-7]), np.zeros(1), np.full(1, np.inf)
    settings = osqp.Settings()
    settings.enable_ruiz = False
    settings.polish = False
    original = osqp.solve(P, q, A, lower, upper, settings=settings)
    settings.polish = True
    result = osqp.solve(P, q, A, lower, upper, settings=settings)
    # The optimum is interior but near the lower bound. Treating it as active
    # produces a positive lower-bound multiplier, so polishing must be rejected.
    assert result["x_polish"] is None
    for field in ["x", "y", "z"]:
        np.testing.assert_array_equal(result[field], original[field])
    assert result["obj_val"] == original["obj_val"]
    assert result["residuals"] == original["residuals"]


@pytest.mark.parametrize("sparse_input", [False, True])
@pytest.mark.parametrize("use_setup", [False, True])
@pytest.mark.parametrize("missing", ["A", "b", "G", "h"])
def test_piqp_rejects_unpaired_constraints(sparse_input, use_setup, missing):
    piqp = pytest.importorskip("piqp")
    matrix = np.ones((1, 1))
    P = np.eye(1)
    if sparse_input:
        sp = pytest.importorskip("scipy.sparse")
        matrix, P = sp.csc_matrix(matrix), sp.csc_matrix(P)
    arguments = {"A": matrix, "b": np.ones(1), "G": matrix, "h": np.ones(1)}
    arguments.pop(missing)
    with pytest.raises(ValueError, match="supplied together"):
        if use_setup:
            piqp.piqp_solver().setup(P, np.array([-2.]), **arguments)
        else:
            piqp.solve(P, np.array([-2.]), **arguments)


@pytest.mark.parametrize("sparse_input", [False, True])
@pytest.mark.parametrize("bad", ["P_shape", "A_shape", "b_shape", "q_nan", "P_inf", "h_nan"])
def test_piqp_rejects_invalid_numerical_data(sparse_input, bad):
    piqp = pytest.importorskip("piqp")
    P, q = np.eye(2), np.ones(2)
    A, b, G, h = np.ones((1, 2)), np.ones(1), np.ones((1, 2)), np.ones(1)
    if bad == "P_shape": P = np.ones((1, 2))
    elif bad == "A_shape": A = np.ones((1, 1))
    elif bad == "b_shape": b = np.ones(2)
    elif bad == "q_nan": q[0] = np.nan
    elif bad == "P_inf": P[0, 0] = np.inf
    elif bad == "h_nan": h[0] = np.nan
    if sparse_input:
        sp = pytest.importorskip("scipy.sparse")
        P, A, G = [sp.csc_matrix(matrix) for matrix in (P, A, G)]
    with pytest.raises(ValueError, match="PIQP:"):
        piqp.solve(P, q, A=A, b=b, G=G, h=h)


@pytest.mark.parametrize("use_class", [False, True])
@pytest.mark.parametrize("rho0,legacy,effective", [
    (.1, .1, .1), (10., .1, 10.), (.1, .5, .5), (10., .5, 10.),
])
def test_osqp_penalty_precedence_matches_first_admm_step(use_class, rho0, legacy, effective):
    osqp = pytest.importorskip("osqp")
    settings = osqp.Settings()
    settings.rho0, settings.rho = rho0, legacy
    settings.max_iter = 1
    settings.adaptive_rho = settings.polish = settings.enable_ruiz = False
    P, A = np.ones((1, 1)), np.ones((1, 1))
    q, lower, upper = np.array([-2.]), np.zeros(1), np.ones(1)
    if use_class:
        result = osqp.sparse_osqp_solver(settings).solve(P, q, A, lower, upper)
    else:
        result = osqp.solve(P, q, A, lower, upper, settings=settings)
    # From x0=z0=y0=0, the normal equation is
    # (1 + sigma + diag_reg + rho) x_tilde = 2; x1 = alpha*x_tilde.
    expected = settings.alpha * 2 / (1 + settings.sigma + settings.diag_reg + effective)
    assert result["x"][0] == pytest.approx(expected, abs=1e-12, rel=1e-12)


@pytest.mark.parametrize("field,value", [
    ("rho0", 0.), ("rho0", -1.), ("rho0", np.nan), ("rho0", np.inf),
    ("rho", -1.), ("rho_eq_scale", 0.), ("rho_eq_scale", np.inf),
    ("rho_min", 0.), ("rho_max", np.nan), ("rho_max", 1e-9),
])
def test_osqp_invalid_penalties_rejected(field, value):
    osqp = pytest.importorskip("osqp")
    settings = osqp.Settings()
    setattr(settings, field, value)
    with pytest.raises(ValueError, match="rho"):
        osqp.sparse_osqp_solver(settings)


def test_osqp_canonical_penalty_can_improve_convergence():
    osqp = pytest.importorskip("osqp")
    P, A = np.ones((1, 1)), np.ones((1, 1))
    q, lower, upper = np.array([-2.]), np.zeros(1), np.ones(1)
    results = []
    for rho in [.1, 1.]:
        settings = osqp.Settings()
        settings.rho0 = rho
        settings.adaptive_rho = settings.polish = settings.enable_ruiz = False
        settings.eps_abs = settings.eps_rel = 1e-8
        result = osqp.solve(P, q, A, lower, upper, settings=settings)
        assert result["status"] == "solved"
        np.testing.assert_allclose(result["x"], [1.], atol=1e-7, rtol=0)
        assert np.linalg.norm(P @ result["x"] + q + A.T @ result["y"], np.inf) < 1e-7
        results.append(result)
    assert results[1]["iters"] < results[0]["iters"] / 2


@pytest.mark.parametrize("sparse_input", [False, True])
@pytest.mark.parametrize("bad", ["q_nan", "q_inf", "P_nan", "A_inf", "lower_nan",
                                "upper_nan", "reversed", "lower_pos_inf", "upper_neg_inf"])
def test_osqp_invalid_problem_rejected(sparse_input, bad):
    osqp = pytest.importorskip("osqp")
    P, A = np.eye(1), np.eye(1)
    q, lower, upper = np.ones(1), np.zeros(1), np.ones(1)
    if bad == "q_nan": q[0] = np.nan
    elif bad == "q_inf": q[0] = np.inf
    elif bad == "P_nan": P[0, 0] = np.nan
    elif bad == "A_inf": A[0, 0] = np.inf
    elif bad == "lower_nan": lower[0] = np.nan
    elif bad == "upper_nan": upper[0] = np.nan
    elif bad == "reversed": lower[0] = 2.
    elif bad == "lower_pos_inf": lower[0] = upper[0] = np.inf
    elif bad == "upper_neg_inf": lower[0] = upper[0] = -np.inf
    if sparse_input:
        sp = pytest.importorskip("scipy.sparse")
        P, A = sp.csc_matrix(P), sp.csc_matrix(A)
    with pytest.raises(ValueError, match="OSQP:"):
        osqp.solve(P, q, A, lower, upper)


@pytest.mark.parametrize("field,value", [
    ("check_every", 0), ("check_every", -1), ("max_iter", -1),
    ("alpha", 0.), ("alpha", 2.), ("alpha", np.nan),
    ("sigma", -1.), ("diag_reg", np.inf), ("eps_abs", np.nan),
    ("eps_rel", -1.), ("eps_pinf", np.inf), ("eps_dinf", -1.),
    ("eq_tol", -1.), ("polish_delta", -1.), ("polish_refine_steps", -1),
    ("ruiz_tol", np.nan), ("ruiz_max_iter", -1),
])
def test_osqp_invalid_numerical_settings_rejected(field, value):
    osqp = pytest.importorskip("osqp")
    settings = osqp.Settings()
    setattr(settings, field, value)
    with pytest.raises(ValueError, match="numerical settings"):
        osqp.sparse_osqp_solver(settings)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("row_scale", [1e-9, 1e-6, 1e-3, 1., 1e3, 1e6, 1e9, "mixed"])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_piqp_dependent_equalities_across_row_scales(seed, row_scale, sparse_input):
    piqp = pytest.importorskip("piqp")
    rng = np.random.default_rng(seed)
    n = 12
    rows = rng.normal(size=(3, n))
    # Duplicate, proportional, and zero rows make the dual nonunique.
    A_original = np.vstack((rows, rows[:1], 2 * rows[1:2], np.zeros((1, n))))
    expected = rng.normal(size=n)
    y_original = rng.normal(size=A_original.shape[0])
    P = np.eye(n)
    q = -expected - A_original.T @ y_original
    b_original = A_original @ expected
    scales = (np.array([1e-9, 1e9, 1e-6, 1e3, 1., 1e6])
              if row_scale == "mixed" else np.full(A_original.shape[0], row_scale))
    A = scales[:, None] * A_original
    b = scales * b_original
    if sparse_input:
        from scipy.sparse import csc_matrix
        P, A = csc_matrix(P), csc_matrix(A)
    settings = piqp.PIQPSettings()
    settings.eps_abs = settings.eps_rel = 1e-10
    result = piqp.solve(P, q, A=A, b=b, settings=settings)
    assert result["status"] == "solved"
    assert result["iterations"] < 60
    x = result["x"]
    np.testing.assert_allclose(x, expected, rtol=0, atol=2e-8)
    # Check in the original row units, independently of internal residuals.
    assert np.linalg.norm(A_original @ x - b_original, np.inf) < 2e-8
    stationarity = x + q + A_original.T @ (scales * result["y"])
    assert np.linalg.norm(stationarity, np.inf) < 2e-8
    expected_objective = .5 * expected @ expected + q @ expected
    assert result["obj_val"] == pytest.approx(expected_objective, abs=2e-8)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("row_scale", [1e-9, 1e-6, 1., 1e6, 1e9, "mixed"])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_piqp_inequality_row_metric(seed, row_scale, sparse_input):
    piqp = pytest.importorskip("piqp")
    rng = np.random.default_rng(seed)
    n = 8
    M = rng.normal(size=(n, n))
    P = M.T @ M + np.eye(n)
    expected = rng.normal(size=n)
    G = rng.normal(size=(10, n))
    z_expected = np.r_[rng.uniform(.2, 2., 5), np.zeros(5)]
    slack = np.r_[np.zeros(5), rng.uniform(.2, 2., 5)]
    q = -P @ expected - G.T @ z_expected
    h = G @ expected + slack
    scales = np.geomspace(1e-9, 1e9, 10) if row_scale == "mixed" else np.full(10, row_scale)
    scaled_G = scales[:, None] * G
    scaled_h = scales * h
    if sparse_input:
        from scipy.sparse import csc_matrix
        P_input, scaled_G = csc_matrix(P), csc_matrix(scaled_G)
    else:
        P_input = P
    settings = piqp.PIQPSettings()
    settings.eps_abs = settings.eps_rel = 1e-9
    result = piqp.solve(P_input, q, G=scaled_G, h=scaled_h, settings=settings)
    assert result["status"] == "solved"
    assert result["iterations"] < 40
    x, z = result["x"], scales * result["z"]
    np.testing.assert_allclose(x, expected, rtol=0, atol=1e-7)
    original_slack = h - G @ x
    assert np.min(original_slack) > -1e-7
    assert np.min(z) >= 0
    assert np.linalg.norm(P @ x + q + G.T @ z, np.inf) < 1e-7
    assert np.max(np.abs(z * original_slack)) < 1e-7
    np.testing.assert_allclose(result["s"] / scales, original_slack, rtol=0, atol=1e-7)


@pytest.mark.parametrize("field,value", [
    ("eps_abs", -1.), ("eps_abs", np.inf), ("eps_abs", np.nan),
    ("eps_rel", -1.), ("eps_rel", np.inf), ("eps_rel", np.nan),
    ("max_iter", -1),
    ("rho_init", -1.), ("rho_init", np.inf), ("rho_init", np.nan),
    ("rho_floor", -1.), ("rho_floor", np.inf), ("rho_floor", np.nan),
    ("rho_floor", 1.),
    ("delta_init", 0.), ("delta_init", -1.), ("delta_init", np.inf),
    ("delta_init", np.nan),
    ("delta_floor", 0.), ("delta_floor", -1.), ("delta_floor", np.inf),
    ("delta_floor", np.nan), ("delta_floor", 1.), ("delta_floor", 1e-310),
    ("tau", 0.), ("tau", 1.), ("tau", -1.), ("tau", np.inf), ("tau", np.nan),
    ("reg_eps", -1.), ("reg_eps", np.inf), ("reg_eps", np.nan),
    ("min_slack", 0.), ("min_slack", -1.), ("min_slack", np.inf), ("min_slack", np.nan),
])
def test_piqp_invalid_settings_rejected(field, value):
    piqp = pytest.importorskip("piqp")
    settings = piqp.PIQPSettings()
    setattr(settings, field, value)
    with pytest.raises(ValueError, match="PIQP"):
        piqp.piqp_solver(settings)
    with pytest.raises(ValueError, match="PIQP"):
        piqp.solve(np.eye(1), np.array([-2.]), settings=settings)


def test_piqp_zero_iteration_limit_reports_unsolved():
    piqp = pytest.importorskip("piqp")
    settings = piqp.PIQPSettings()
    settings.max_iter = 0
    result = piqp.solve(np.eye(1), np.array([-2.]), settings=settings)
    assert result["status"] == "max_iter"
    assert result["iterations"] == 0
    assert np.isfinite(result["x"]).all()


@pytest.mark.parametrize("curvature", [1e-300, 1.])
def test_piqp_arithmetic_overflow_reports_numerical_error(curvature):
    piqp = pytest.importorskip("piqp")
    result = piqp.solve(np.array([[curvature]]), np.array([-1e308]))
    assert result["status"] == "numerical_error"
    assert result["iterations"] < 3
    for name in ("x", "y", "z", "s"):
        assert np.isfinite(result[name]).all()
    if curvature == 1e-300:
        # The very first Newton direction overflows; preserve the initial point.
        np.testing.assert_array_equal(result["x"], [0.])
        assert result["obj_val"] == 0.


def test_piqp_large_representable_quadratic_still_solves():
    piqp = pytest.importorskip("piqp")
    result = piqp.solve(np.array([[1e308]]), np.array([-1e308]))
    assert result["status"] == "solved"
    np.testing.assert_allclose(result["x"], [1.], rtol=0, atol=1e-6)
    assert np.isfinite(result["obj_val"])
    assert result["obj_val"] / 1e308 == pytest.approx(-.5, abs=1e-10)


@pytest.mark.parametrize("row_scale", [1e-6, 1., 1e6])
def test_osqp_feasible_sparse_qp_not_misclassified_after_row_scaling(row_scale):
    osqp = pytest.importorskip("osqp")
    from scipy.sparse import diags, eye, vstack
    n, p = 1000, 100
    P = diags([-.5 * np.ones(n-1), 3 * np.ones(n), -.5 * np.ones(n-1)],
              [-1, 0, 1], format="csc")
    A = eye(n, format="csc")[:p].tocsc()
    G = -eye(n, format="csc")
    expected = np.ones(n)
    expected[:p] = 2.
    z_expected = np.ones(n)
    z_expected[:p] = 0.
    q = -P @ expected - A.T @ np.ones(p) - G.T @ z_expected
    b, h = A @ expected, -np.ones(n)
    constraints = vstack((A, G), format="csc")
    lower = np.r_[b, np.full(n, -np.inf)] * row_scale
    upper = np.r_[b, h] * row_scale
    settings = osqp.Settings()
    settings.eps_abs = settings.eps_rel = 1e-8
    result = osqp.solve(P, q, row_scale * constraints, lower, upper, settings=settings)
    assert result["status"] == "solved"
    x = result["x"]
    y = row_scale * result["y"]
    np.testing.assert_allclose(x, expected, rtol=0, atol=1e-6)
    assert np.linalg.norm(A @ x - b, np.inf) < 1e-6
    assert np.max(G @ x - h) < 1e-6
    assert np.linalg.norm(P @ x + q + constraints.T @ y, np.inf) < 1e-6


@pytest.mark.parametrize("row_scale", [1e-6, 1., 1e6])
def test_osqp_contradiction_certificate_across_row_scales(row_scale):
    osqp = pytest.importorskip("osqp")
    settings = osqp.Settings()
    settings.eps_abs = settings.eps_rel = 1e-9
    result = osqp.solve(np.eye(1), np.zeros(1), row_scale * np.ones((2, 1)),
                        row_scale * np.array([-np.inf, 2.]),
                        row_scale * np.array([1., np.inf]), settings=settings)
    assert result["status"] == "primal_infeasible"
    ray = row_scale * result["y_cert"]
    ray /= np.linalg.norm(ray, np.inf)
    assert ray[0] >= 0 and ray[1] <= 0
    assert abs(np.sum(ray)) < 1e-4
    assert ray[0] + 2 * ray[1] < 0


@pytest.mark.parametrize("curvature", [1e-4, 1e-6, 1e-8, 1e-10])
def test_osqp_small_positive_curvature_is_bounded(curvature):
    osqp = pytest.importorskip("osqp")
    settings = osqp.Settings()
    settings.eps_abs = settings.eps_rel = 1e-8
    P, q = np.array([[curvature]]), np.array([-1.])
    A, bounds = np.empty((0, 1)), np.empty(0)
    result = osqp.solve(P, q, A, bounds, bounds, settings=settings)
    assert result["status"] == "solved"
    assert result["iters"] < 100
    np.testing.assert_allclose(result["x"], [1. / curvature], rtol=1e-6, atol=0)
    assert abs(curvature * result["x"][0] - 1.) < 3e-8
    # Certificate safety also applies when the user disables equilibration.
    settings.enable_ruiz = False
    settings.max_iter = 5
    result = osqp.solve(P, q, A, bounds, bounds, settings=settings)
    assert result["status"] == "max_iter_reached"


@pytest.mark.parametrize("curvature", [1e-8, 1., 1e8])
def test_osqp_true_null_curvature_ray_remains_detectable(curvature):
    osqp = pytest.importorskip("osqp")
    P = np.diag([curvature, 0.])
    q = np.array([0., -1.])
    result = osqp.solve(P, q, np.empty((0, 2)), np.empty(0), np.empty(0))
    assert result["status"] == "dual_infeasible"
    ray = result["x_cert"]
    ray /= np.linalg.norm(ray, np.inf)
    assert np.linalg.norm(P @ ray, np.inf) < 1e-12
    assert q @ ray < 0


@pytest.mark.parametrize("row_scale", [1e-6, 1., 1e6])
@pytest.mark.parametrize("sense", ["upper", "lower", "both"])
def test_osqp_small_constraint_row_does_not_admit_false_recession_ray(row_scale, sense):
    osqp = pytest.importorskip("osqp")
    q = np.array([1. if sense == "lower" else -1.])
    lower = -np.inf if sense == "upper" else row_scale * (0. if sense == "both" else 1.)
    upper = np.inf if sense == "lower" else row_scale
    settings = osqp.Settings()
    # Match absolute feasibility precision to the input row's units.
    settings.eps_abs = min(1e-10, row_scale * 1e-10)
    settings.eps_rel = 1e-8
    result = osqp.solve(np.zeros((1, 1)), q, np.array([[row_scale]]),
                        np.array([lower]), np.array([upper]), settings=settings)
    assert result["status"] == "solved"
    np.testing.assert_allclose(result["x"], [1.], rtol=0, atol=1e-6)
    assert abs(q[0] + row_scale * result["y"][0]) < 1e-7
    if row_scale == 1e-6:
        # Isolate certificate validation from the new scaling heuristic.
        settings.enable_ruiz = False
        settings.polish = False
        settings.max_iter = 5
        result = osqp.solve(np.zeros((1, 1)), q, np.array([[row_scale]]),
                            np.array([lower]), np.array([upper]), settings=settings)
        assert result["status"] == "max_iter_reached"


@pytest.mark.parametrize("sense", ["upper", "lower", "both"])
def test_osqp_final_polish_recovers_small_active_row(sense):
    osqp = pytest.importorskip("osqp")
    scale = 1e-6
    P, A = np.zeros((1, 1)), np.array([[scale]])
    q = np.array([1. if sense == "lower" else -1.])
    lower = np.array([-np.inf if sense == "upper" else (0. if sense == "both" else scale)])
    upper = np.array([np.inf if sense == "lower" else scale])
    settings = osqp.Settings()
    settings.enable_ruiz = settings.polish = False
    settings.max_iter = 5
    settings.eps_abs, settings.eps_rel = 1e-16, 1e-8
    original = osqp.solve(P, q, A, lower, upper, settings=settings)
    assert original["status"] == "max_iter_reached"
    settings.polish = True
    result = osqp.solve(P, q, A, lower, upper, settings=settings)
    assert result["status"] == "solved" and result["iters"] == 5
    assert result["x_polish"] is not None
    np.testing.assert_allclose(result["x"], [1.], atol=1e-8, rtol=0.)
    assert np.linalg.norm(A @ result["x"] - result["z"], np.inf) <= 1e-16
    assert np.linalg.norm(P @ result["x"] + q + A.T @ result["y"], np.inf) < 1e-8


def test_osqp_final_polish_rejects_wrong_active_set():
    osqp = pytest.importorskip("osqp")
    settings = osqp.Settings()
    settings.enable_ruiz = settings.polish = False
    settings.eps_abs = settings.eps_rel = 1e-14
    settings.max_iter = 1
    P, q, A = np.ones((1, 1)), np.array([-1e-7]), np.ones((1, 1))
    lower, upper = np.zeros(1), np.array([np.inf])
    original = osqp.solve(P, q, A, lower, upper, settings=settings)
    settings.polish = True
    result = osqp.solve(P, q, A, lower, upper, settings=settings)
    assert result["status"] == original["status"] == "max_iter_reached"
    assert result["x_polish"] is None and result["iters"] == 1
    for field in ("x", "y", "z"):
        np.testing.assert_array_equal(result[field], original[field])
    assert result["residuals"] == original["residuals"]


def test_osqp_zero_iteration_budget_does_not_polish():
    osqp = pytest.importorskip("osqp")
    settings = osqp.Settings()
    settings.max_iter = 0
    result = osqp.solve(np.eye(1), np.array([-2.]), np.eye(1), np.zeros(1),
                        np.ones(1), settings=settings)
    assert result["status"] == "max_iter_reached" and result["iters"] == 0
    assert result["x_polish"] is None


@pytest.mark.parametrize("row_scale", [1e-6, 1., 1e6])
@pytest.mark.parametrize("upper_bound", [False, True])
def test_osqp_valid_one_sided_recession_ray_across_row_scales(row_scale, upper_bound):
    osqp = pytest.importorskip("osqp")
    q = np.array([1. if upper_bound else -1.])
    lower = -np.inf if upper_bound else row_scale
    upper = row_scale if upper_bound else np.inf
    result = osqp.solve(np.zeros((1, 1)), q, np.array([[row_scale]]),
                        np.array([lower]), np.array([upper]))
    assert result["status"] == "dual_infeasible"
    ray = result["x_cert"]
    assert q @ ray < 0
    assert ray[0] < 0 if upper_bound else ray[0] > 0


@pytest.mark.parametrize("row_scale", [1e-9, 1e-6, 1., 1e6])
@pytest.mark.parametrize("sense", ["upper", "lower", "interval", "equality"])
def test_osqp_polishing_preserves_accuracy_for_tiny_active_rows(row_scale, sense):
    osqp = pytest.importorskip("osqp")
    settings = osqp.Settings()
    settings.eps_abs = settings.eps_rel = 1e-9
    q = 1. if sense == "lower" else -1.
    lower = (-np.inf if sense == "upper" else
             0. if sense == "interval" else row_scale)
    upper = np.inf if sense == "lower" else row_scale
    result = osqp.solve(np.zeros((1, 1)), np.array([q]), np.array([[row_scale]]),
                        np.array([lower]), np.array([upper]), settings=settings)
    assert result["status"] == "solved"
    assert result["x_polish"] is not None
    np.testing.assert_allclose(result["x"], [1.], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(result["x_polish"], result["x"])
    assert abs(q + row_scale * result["y"][0]) < 1e-10
    assert result["obj_val"] == pytest.approx(q, abs=1e-10)


@pytest.mark.parametrize("lower,upper,feasible", [
    ([], [], True),
    ([-np.inf, -1., 0.], [np.inf, 0., 1.], True),
    ([0.], [0.], True),
    ([1e-12], [np.inf], False),
    ([-np.inf], [-1e-12], False),
    ([1e-300], [np.inf], False),
    ([-np.inf], [-1e-300], False),
    ([1., -2.], [2., -1.], False),
])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_osqp_zero_variable_qp_exact_decision(lower, upper, feasible, sparse_input):
    osqp = pytest.importorskip("osqp")
    lower, upper = np.asarray(lower), np.asarray(upper)
    P, A = np.empty((0, 0)), np.empty((len(lower), 0))
    if sparse_input:
        from scipy.sparse import csc_matrix
        P, A = csc_matrix(P), csc_matrix(A)
    result = osqp.solve(P, np.empty(0), A, lower, upper)
    assert result["iters"] == 0
    assert result["x"].size == 0
    assert result["obj_val"] == 0.
    assert result["status"] == ("solved" if feasible else "primal_infeasible")
    np.testing.assert_array_equal(result["z"], np.clip(np.zeros(len(lower)), lower, upper))
    if not feasible:
        ray = result["y_cert"]
        assert np.count_nonzero(ray) == 1
        support = 0.
        for i, value in enumerate(ray):
            if value > 0: support += upper[i] * value
            if value < 0: support += lower[i] * value
        assert np.isfinite(support) and support < 0


@pytest.mark.parametrize("curvature", [1e-300, 1.])
@pytest.mark.parametrize("scaling", [False, True])
def test_osqp_arithmetic_overflow_returns_finite_iterate(curvature, scaling):
    osqp = pytest.importorskip("osqp")
    settings = osqp.Settings()
    settings.enable_ruiz = scaling
    settings.max_iter = 10
    result = osqp.solve(np.array([[curvature]]), np.array([-1e308]),
                        np.empty((0, 1)), np.empty(0), np.empty(0), settings=settings)
    assert result["status"] == "numerical_error"
    assert result["iters"] <= 10
    for name in ("x", "z", "y"):
        assert np.isfinite(result[name]).all()
    if curvature == 1e-300:
        np.testing.assert_array_equal(result["x"], [0.])
        assert result["obj_val"] == 0.


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("sparse", [False, True])
def test_piqp_augmented_newton_path_and_reuse(mixed, sparse):
    piqp = pytest.importorskip("piqp")
    from scipy.sparse import csc_matrix
    convert = csc_matrix if sparse else np.asarray
    settings = piqp.PIQPSettings()
    settings.eps_abs=settings.eps_rel=1e-11
    settings.rho_init=settings.rho_floor=1e-16
    settings.delta_init=settings.delta_floor=1e-12
    settings.reg_eps=0.
    P, q = convert(np.zeros((2,2))), np.zeros(2)
    A = convert([[1.,1.]])
    solver = piqp.piqp_solver(settings)
    kwargs = dict(A=A,b=np.array([1.]))
    if mixed: kwargs.update(G=convert(-np.eye(2)),h=np.zeros(2))
    for target in [1.,2.,3.]:
        kwargs["b"]=np.array([target])
        solver.setup(P,q,**kwargs)
        result=solver.solve()
        assert result["status"] == "solved"
        assert abs(sum(result["x"])-target) < 1e-10
        assert result["augmented_factorizations"] > 0
        assert result["augmented_factorizations"] <= result["iterations"]
        assert result["augmented_solves"] >= result["augmented_factorizations"]
        assert 0. <= result["max_augmented_backward_error"] <= 1e-10
        if mixed:
            assert np.min(result["x"]) >= -1e-10
            stationarity = A.T @ result["y"] - result["z"]
            assert abs(result["s"] @ result["z"]) < 1e-10
        else:
            stationarity = A.T @ result["y"]
        assert np.max(abs(stationarity)) < 1e-10


def test_piqp_augmented_statistics_reset_for_zero_budget():
    piqp = pytest.importorskip("piqp")
    settings=piqp.PIQPSettings()
    settings.max_iter=0
    result=piqp.solve(np.zeros((2,2)),np.zeros(2),A=np.ones((1,2)),b=np.ones(1),settings=settings)
    assert result["status"] == "max_iter" and result["iterations"] == 0
    assert result["augmented_factorizations"] == result["augmented_solves"] == 0
    assert result["max_augmented_backward_error"] == 0.


def test_osqp_large_representable_quadratic_still_converges():
    osqp = pytest.importorskip("osqp")
    settings = osqp.Settings()
    settings.eps_abs = settings.eps_rel = 1e-8
    result = osqp.solve(np.array([[1e308]]), np.array([-1e308]),
                        np.empty((0, 1)), np.empty(0), np.empty(0), settings=settings)
    assert result["status"] == "solved"
    np.testing.assert_allclose(result["x"], [1.], rtol=0, atol=1e-4)
    assert np.isfinite(result["obj_val"])
    assert result["obj_val"] / 1e308 == pytest.approx(-.5, abs=1e-8)


@pytest.mark.parametrize("explicit_zeros", [False, True])
def test_osqp_scaled_lp_penalty_updates(explicit_zeros):
    import scipy.sparse as sp
    osqp = pytest.importorskip("osqp")
    # Construct an optimal vertex and signed multipliers. With frequent rho
    # changes this seed exhausted the default budget on a flat objective.
    rng = np.random.default_rng(205)
    n, m = 20, 35
    A = rng.normal(size=(m, n))
    x = rng.normal(size=n)
    y = rng.uniform(-1., 1., m)
    y[n:] = 0.
    q = -A.T @ y
    lo = A @ x - np.where(y < 0., 0., 1.)
    hi = A @ x + np.where(y > 0., 0., 1.)
    scale = 10. ** rng.uniform(-1., 1., m)
    P = sp.csc_matrix((n, n))
    if explicit_zeros:
        P = sp.eye(n, format="csc")
        P.data.fill(0.)
    cfg = osqp.Settings()
    cfg.eps_abs = cfg.eps_rel = 1e-8
    result = osqp.solve(P, q, sp.csc_matrix(A * scale[:, None]),
                        lo * scale, hi * scale, settings=cfg)
    assert result["status"] == "solved"
    values = A @ result["x"]
    dual = result["y"] * scale
    assert np.max(np.maximum(lo - values, values - hi)) < 1e-7
    assert np.linalg.norm(q + A.T @ dual, np.inf) < 1e-7
    assert abs(q @ (result["x"] - x)) < 1e-7
