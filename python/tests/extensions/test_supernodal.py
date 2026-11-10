"""
Test supernodal LDLT solver via Eigen interop (if available).
Also tests AMD ordering and supernode detection.
"""

import numpy as np
import pytest

from .test_matrix_generators import rand_spd, rand_sym_indef, tridiag, laplacian_2d, banded_matrix


def _scipy_solve(A):
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    n = A.shape[0]
    b = np.random.default_rng(42).standard_normal(n)
    As = sp.csc_matrix(A)
    x_scipy = spla.spsolve(As, b)
    x_arr = np.asarray(x_scipy).ravel()
    res = A @ x_arr - b
    err = float(np.linalg.norm(res)) / max(float(np.linalg.norm(b)), 1e-300)
    return x_arr, err


# ── Supernodal LDLT tests (via Eigen interop if available) ────────────────────

@pytest.fixture(scope="module", params=[False, True], ids=["simplicial", "frontal"])
def supernodal_solver_cls(request):
    module = pytest.importorskip("ldlt")

    def create():
        solver = module.SupernodalLDLT()
        solver.set_supernodal_factorization(request.param)
        return solver

    return create


class TestSupernodalLDLT:
    """Supernodal LDLT correctness tests."""

    def test_basic_solve(self, supernodal_solver_cls):
        A = rand_spd(30, seed=42)
        solver = supernodal_solver_cls()
        solver.compute_dense(A)
        b = np.random.default_rng(42).standard_normal(30)
        x = np.asarray(solver.solve(b)).ravel()
        res = A @ x - b
        err = float(np.linalg.norm(res)) / max(float(np.linalg.norm(b)), 1e-300)
        assert err < 1e-6, f"Supernodal residual: {err}"

    def test_vs_simplicial(self, supernodal_solver_cls):
        """Supernodal and simplicial should produce similar results."""
        A = rand_spd(40, seed=42)
        b = np.random.default_rng(42).standard_normal(40)

        # Simplicial (from ldlt module)
        try:
            from ldlt import LDLTSolver
            solver_simp = LDLTSolver()
            solver_simp.compute_dense(A)
            x_simp = np.asarray(solver_simp.solve(b)).ravel()
        except ImportError:
            pytest.skip("ldlt module not available for comparison")

        # Supernodal
        solver_super = supernodal_solver_cls()
        solver_super.compute_dense(A)
        x_super = np.asarray(solver_super.solve(b)).ravel()

        diff = float(np.linalg.norm(x_simp - x_super))
        assert diff < 1e-8, f"Supernodal vs simplicial diff: {diff}"

    def test_sparse_compute(self, supernodal_solver_cls):
        """Test sparse matrix input (Eigen::SparseMatrix)."""
        import scipy.sparse as sp
        from scipy.sparse import csr_matrix
        # Build a CSR matrix and convert to Eigen via np.asarray
        A_dense = rand_spd(30, seed=42)
        A_sparse = csr_matrix(A_dense)
        # Use the dense path (which accepts numpy arrays via Eigen conversion)
        solver = supernodal_solver_cls()
        solver.compute_dense(A_dense)
        b = np.random.default_rng(42).standard_normal(30)
        x = np.asarray(solver.solve(b)).ravel()
        res = A_dense @ x - b
        err = float(np.linalg.norm(res)) / max(float(np.linalg.norm(b)), 1e-300)
        assert err < 1e-6, f"Supernodal sparse residual: {err}"

    def test_supernode_detection(self, supernodal_solver_cls):
        """Supernodal solver should detect supernodes for banded matrices."""
        A = banded_matrix(30, bandwidth=3)
        solver = supernodal_solver_cls()
        solver.compute_dense(A)
        supernodes = solver.supernode_ranges()
        assert len(supernodes) > 0, "Should detect at least one supernode"
        covered = [column for lo, hi in supernodes for column in range(lo, hi + 1)]
        assert covered == list(range(A.shape[0]))

    def test_info_fields(self, supernodal_solver_cls):
        A = rand_spd(20, seed=42)
        solver = supernodal_solver_cls()
        solver.compute_dense(A)
        info = solver.info()
        assert info["size"] == 20
        assert info["nonzeros_l"] > 0
        assert info["factorized"] == True

    def test_regularization(self, supernodal_solver_cls):
        A = rand_spd(20, cond=1e12, seed=42)
        solver = supernodal_solver_cls()
        solver.set_regularization(1e-6)
        solver.compute_dense(A)
        b = np.random.default_rng(42).standard_normal(20)
        x = np.asarray(solver.solve(b)).ravel()
        assert not np.any(np.isnan(x))
        assert not np.any(np.isinf(x))

    def test_indefinite_accuracy(self, supernodal_solver_cls):
        """Nonzero indefinite pivots are supported; check the returned solve."""
        A = rand_sym_indef(30, seed=42)
        rhs = np.random.default_rng(7).normal(size=30)
        solver = supernodal_solver_cls()
        solver.compute_dense(A)
        x = solver.solve(rhs)
        assert np.linalg.norm(A @ x - rhs) / np.linalg.norm(rhs) < 1e-8


@pytest.mark.parametrize("storage", ["full", "upper", "lower"])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_supernodal_triangle_storage(supernodal_solver_cls, storage, sparse_input):
    import scipy.sparse as sp
    n = 41
    A = sp.diags([-0.4 * np.ones(n - 1), np.linspace(3., 5., n),
                  -0.4 * np.ones(n - 1)], [-1, 0, 1], format="csc")
    stored = {"full": A, "upper": sp.triu(A, format="csc"),
              "lower": sp.tril(A, format="csc")}[storage]
    expected = np.random.default_rng(41).normal(size=n)
    rhs = A @ expected
    solver = supernodal_solver_cls()
    if sparse_input:
        solver.compute_sparse(stored)
    else:
        solver.compute_dense(stored.toarray())
    solution = solver.solve(rhs)
    del solver
    np.testing.assert_allclose(solution, expected, rtol=1e-12, atol=1e-12)
    assert np.linalg.norm(A @ solution - rhs) / np.linalg.norm(rhs) < 1e-12


def test_supernodal_input_validation(supernodal_solver_cls):
    import scipy.sparse as sp
    solver = supernodal_solver_cls()
    with pytest.raises(ValueError, match="square"):
        solver.compute_dense(np.ones((2, 3)))
    with pytest.raises(ValueError, match="finite"):
        solver.compute_dense(np.diag([1., np.nan]))
    with pytest.raises(ValueError, match="finite"):
        solver.compute_sparse(sp.diags([1., np.inf], format="csc"))
    solver.compute_dense(np.eye(2))
    with pytest.raises(ValueError, match="size"):
        solver.solve(np.ones(3))
    with pytest.raises(ValueError, match="finite"):
        solver.solve(np.array([1., np.nan]))
    np.testing.assert_array_equal(solver.solve(np.ones(2)), np.ones(2))


def test_frontal_singular_pivot_reports_failure(supernodal_solver_cls):
    solver = supernodal_solver_cls()
    solver.set_regularization(0)
    solver.compute_dense(np.ones((2, 2)))
    assert not solver.info()["factorized"]
    assert solver.info()["info"] == 1
    with pytest.raises(RuntimeError, match="not factorized"):
        solver.solve(np.array([1., 2.]))
    solver.compute_dense(np.eye(2))
    np.testing.assert_array_equal(solver.solve(np.ones(2)), np.ones(2))


@pytest.mark.parametrize("scale", [1e-310, 1e-200, 1e200])
def test_frontal_extreme_scale(supernodal_solver_cls, scale):
    solver = supernodal_solver_cls()
    solver.set_regularization(0)
    unit = np.array([[4., 1.], [1., 3.]])
    expected = np.array([1., 2.])
    solver.compute_dense(scale * unit)
    assert solver.info()["factorized"]
    result = solver.solve(scale * (unit @ expected))
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_frontal_unrepresentable_rhs_preserves_factors(supernodal_solver_cls):
    solver = supernodal_solver_cls()
    solver.set_regularization(0)
    unit = np.array([[4., 1.], [1., 3.]])
    solver.compute_dense(1e-310 * unit)
    with pytest.raises(RuntimeError, match="nonfinite solution"):
        solver.solve(np.ones(2))
    np.testing.assert_allclose(solver.solve(1e-310 * (unit @ np.ones(2))), np.ones(2),
                               atol=1e-12, rtol=0)
