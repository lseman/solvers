"""
Test Simplicial LDLT solver (Eigen-backed) against scipy/numpy.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import pytest
from ldlt import LDLTSolver

from .test_matrix_generators import rand_spd, tridiag, laplacian_2d, banded_matrix, sparse_eye


def _scipy_solve(A):
    n = A.shape[0]
    b = np.random.default_rng(42).standard_normal(n)
    As = sp.csc_matrix(A)
    x_scipy = spla.spsolve(As, b)
    x_arr = np.asarray(x_scipy).ravel()
    res = A @ x_arr - b
    err = float(np.linalg.norm(res)) / max(float(np.linalg.norm(b)), 1e-300)
    return x_arr, err


class TestSimplicialLDLT:
    """Simplicial LDLT correctness tests."""

    @pytest.mark.parametrize("n,density", [(20, 0.3), (50, 0.1), (100, 0.05)])
    def test_vs_scipy(self, n: int, density: float):
        A = rand_spd(n, density=density, seed=42)
        x_scipy, err_scipy = _scipy_solve(A)

        solver = LDLTSolver()
        solver.compute_dense(A)
        info = solver.info()
        assert info["factorized"], "Should factorize successfully"
        assert info["info"] == 0, f"Info code: {info['info']}"

        b = np.random.default_rng(42).standard_normal(n)
        x_custom = solver.solve(b)
        x_arr = np.asarray(x_custom).ravel()
        res = A @ x_arr - b
        err_custom = float(np.linalg.norm(res)) / max(float(np.linalg.norm(b)), 1e-300)

        assert err_custom < 1e-6, f"LDLT residual: {err_custom}"

    @pytest.mark.parametrize("n", [15, 50, 100])
    def test_tridiag(self, n):
        """Natural and AMD orderings preserve structured SPD systems."""
        A = tridiag(n)
        solver = LDLTSolver()
        solver.compute_dense(A)
        b = np.random.default_rng(42).standard_normal(A.shape[0])
        x_custom = solver.solve(b)
        x_arr = np.asarray(x_custom).ravel()
        res = A @ x_arr - b
        err_custom = float(np.linalg.norm(res)) / max(float(np.linalg.norm(b)), 1e-300)
        assert err_custom < 1e-8, f"LDLT tridiag (n={n}) residual: {err_custom}"

    def test_dense_vs_sparse_compute(self):
        """compute_dense and solve (module-level) should give same result for dense SPD."""
        A = rand_spd(30, seed=42)
        b = np.random.default_rng(42).standard_normal(30)

        solver = LDLTSolver()
        solver.compute_dense(A)
        x_dense = np.asarray(solver.solve(b)).ravel()

        from ldlt import solve as ldlt_solve
        result = ldlt_solve(A, b)
        x_module = np.asarray(result["x"]).ravel()

        diff = float(np.linalg.norm(x_dense - x_module))
        assert diff < 1e-10, f"Dense vs module solve diff: {diff}"

    def test_info_fields(self):
        A = rand_spd(20, seed=42)
        solver = LDLTSolver()
        solver.compute_dense(A)
        info = solver.info()
        assert info["size"] == 20
        assert info["nonzeros_l"] > 0
        assert info["factorized"] == True
        assert info["info"] == 0

    def test_regularization(self):
        """Test that regularization works on ill-conditioned matrices."""
        A = rand_spd(20, cond=1e12, seed=42)
        solver = LDLTSolver()
        solver.set_regularization(1e-6)
        solver.compute_dense(A)
        b = np.random.default_rng(42).standard_normal(20)
        x = solver.solve(b)
        assert x is not None
        x_arr = np.asarray(x).ravel()
        assert not np.any(np.isnan(x_arr))
        assert not np.any(np.isinf(x_arr))


@pytest.mark.parametrize("n", [15, 21, 50, 100])
@pytest.mark.parametrize("storage", ["full", "upper", "lower"])
@pytest.mark.parametrize("input_kind", ["dense", "sparse"])
def test_structured_ordering_and_triangle_storage(n, storage, input_kind):
    # Nonconstant coefficients expose mismatched permutation directions;
    # sizes on both sides of the AMD threshold cover natural and AMD order.
    rng = np.random.default_rng(n)
    diagonal = rng.uniform(3.0, 4.0, n)
    off_diagonal = rng.uniform(-1.0, -0.2, n - 1)
    A = sp.diags([off_diagonal, diagonal, off_diagonal], [-1, 0, 1], format="csc")
    stored = {"full": A, "upper": sp.triu(A, format="csc"),
              "lower": sp.tril(A, format="csc")}[storage]
    expected = rng.normal(size=n)
    b = A @ expected
    solver = LDLTSolver()
    if input_kind == "dense":
        solver.compute_dense(stored.toarray())
    else:
        solver.compute_sparse(stored)
    x = solver.solve(b)
    np.testing.assert_allclose(x, expected, rtol=1e-12, atol=1e-12)
    assert np.linalg.norm(A @ x - b) / np.linalg.norm(b) < 1e-12


@pytest.mark.parametrize("side", [2, 5, 10])
def test_laplacian_2d_accuracy(side):
    A = laplacian_2d(side)
    b = np.random.default_rng(side).normal(size=A.shape[0])
    solver = LDLTSolver()
    solver.compute_dense(A)
    x = solver.solve(b)
    reference = spla.spsolve(sp.csc_matrix(A), b)
    np.testing.assert_allclose(x, reference, rtol=1e-11, atol=1e-12)
    assert np.linalg.norm(A @ x - b) / np.linalg.norm(b) < 1e-11


@pytest.mark.parametrize("supernodal", [False, True])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_ldlt_empty_and_failed_compute_state(supernodal, sparse_input):
    import ldlt
    cls = ldlt.SupernodalLDLT if supernodal else ldlt.LDLTSolver
    solver = cls()
    def compute(matrix):
        if sparse_input:
            solver.compute_sparse(sp.csc_matrix(matrix))
        else:
            solver.compute_dense(matrix)
    compute(np.eye(2))
    compute(np.empty((0, 0)))
    assert solver.info()["factorized"]
    assert solver.info()["size"] == 0
    assert solver.solve(np.empty(0)).size == 0
    for bad in [np.ones((2, 3)), np.diag([1., np.nan])]:
        compute(np.eye(2))
        with pytest.raises(ValueError):
            compute(bad)
        assert not solver.info()["factorized"]
        assert solver.info()["size"] == 0
        with pytest.raises((RuntimeError, ValueError)):
            solver.solve(np.ones(2))
    compute(np.eye(2))
    np.testing.assert_array_equal(solver.solve(np.ones(2)), np.ones(2))


@pytest.mark.parametrize("scale", [1e-310, 1e-200, 1e200])
def test_simplicial_subnormal_diagonal_solve(scale):
    solver = LDLTSolver()
    solver.set_regularization(0)
    unit = np.array([[4., 1.], [1., 3.]])
    solver.compute_dense(scale * unit)
    expected = np.array([1., 2.])
    result = solver.solve(scale * (unit @ expected))
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("supernodal", [False, True])
def test_ldlt_unrepresentable_solution_rejected(supernodal):
    import ldlt
    solver = ldlt.SupernodalLDLT() if supernodal else ldlt.LDLTSolver()
    solver.set_regularization(0)
    solver.compute_dense(np.array([[1e-310]]))
    with pytest.raises(RuntimeError, match="nonfinite solution"):
        solver.solve(np.ones(1))
    # The factors themselves remain usable with a representable RHS.
    np.testing.assert_array_equal(solver.solve(np.array([1e-310])), np.ones(1))


@pytest.mark.parametrize("mode", ["simplicial", "supernodal_simplicial", "frontal"])
def test_pivot_diagnostics_describe_current_factorization(mode):
    import ldlt
    solver = ldlt.LDLTSolver() if mode == "simplicial" else ldlt.SupernodalLDLT()
    if mode != "simplicial":
        solver.set_supernodal_factorization(mode == "frontal")
    solver.set_regularization(1e-4)
    for diagonal, count, minimum in [
        ([0., 2.], 1, 0.),
        ([3., 4.], 0, 3.),
        ([-1e-8, 2.], 1, 1e-8),
    ]:
        solver.compute_dense(np.diag(diagonal))
        info = solver.info()
        assert info["factorized"]
        assert info["perturbed_pivots"] == count
        assert info["min_abs_pivot"] == pytest.approx(minimum, abs=1e-20)
    # Dense rank-one storage exercises a genuine merged frontal block.
    solver.compute_dense(np.ones((2, 2)))
    assert solver.info()["perturbed_pivots"] == 1
    assert solver.info()["min_abs_pivot"] == 0
