"""
Test Bunch-Kaufman LDLT (indefinite-capable) against scipy/numpy.
BK handles symmetric indefinite matrices where standard LDLT fails.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import pytest
from ldlt_bk import BunchKaufmanLDLT

from .test_matrix_generators import rand_sym_indef, rand_spd, tridiag


def _scipy_solve(A):
    n = A.shape[0]
    b = np.random.default_rng(42).standard_normal(n)
    As = sp.csc_matrix(A)
    x_scipy = spla.spsolve(As, b)
    x_arr = np.asarray(x_scipy).ravel()
    res = A @ x_arr - b
    err = float(np.linalg.norm(res)) / max(float(np.linalg.norm(b)), 1e-300)
    return x_arr, err


class TestBunchKaufmanLDLT:
    """Bunch-Kaufman correctness tests."""

    def test_indefinite(self):
        """BK should solve symmetric indefinite systems."""
        A = rand_sym_indef(50, seed=42)
        b = np.random.default_rng(42).standard_normal(50)

        solver = BunchKaufmanLDLT()
        solver.compute(A)
        x_custom = solver.solve(b)
        x_arr = np.asarray(x_custom).ravel()
        res = A @ x_arr - b
        err = float(np.linalg.norm(res)) / max(float(np.linalg.norm(b)), 1e-300)
        assert err < 1e-4, f"BK indefinite residual: {err}"

    def test_spd_fallback(self):
        """BK should also handle SPD matrices."""
        A = rand_spd(50, seed=42)
        x_scipy, _ = _scipy_solve(A)

        solver = BunchKaufmanLDLT()
        solver.compute(A)
        info = solver.info()
        assert info["factorized"] == True
        assert info["n"] == 50

        b = np.random.default_rng(42).standard_normal(50)
        x_custom = solver.solve(b)
        x_arr = np.asarray(x_custom).ravel()
        res = A @ x_arr - b
        err = float(np.linalg.norm(res)) / max(float(np.linalg.norm(b)), 1e-300)
        assert err < 1e-4, f"BK SPD residual: {err}"

    def test_tridiag(self):
        A = tridiag(50)
        solver = BunchKaufmanLDLT()
        solver.compute(A)
        b = np.random.default_rng(42).standard_normal(50)
        x_custom = solver.solve(b)
        x_arr = np.asarray(x_custom).ravel()
        res = A @ x_arr - b
        err = float(np.linalg.norm(res)) / max(float(np.linalg.norm(b)), 1e-300)
        assert err < 1e-8, f"BK tridiag residual: {err}"

    def test_inertia_tracking(self):
        """BK should correctly count positive/negative eigenvalues."""
        rng = np.random.default_rng(42)
        A = rng.standard_normal((30, 30))
        A = (A + A.T) / 2
        # Force known inertia: 15 pos, 15 neg
        eigvals = rng.standard_normal(30)
        Q, _ = np.linalg.qr(rng.standard_normal((30, 30)))
        A = Q @ np.diag(eigvals) @ Q.T
        A = (A + A.T) / 2

        solver = BunchKaufmanLDLT()
        solver.compute(A)
        info = solver.info()
        # Count eigenvalues of A directly
        pos_count = int(np.sum(eigvals > 0))
        neg_count = int(np.sum(eigvals < 0))
        assert info["num_pos"] == pos_count, \
            f"Expected {pos_count} pos, got {info['num_pos']}"
        assert info["num_neg"] == neg_count, \
            f"Expected {neg_count} neg, got {info['num_neg']}"

    def test_pivot_tolerance(self):
        """Test pivot tolerance setting."""
        A = rand_spd(20, seed=42)
        solver = BunchKaufmanLDLT()
        solver.set_pivot_tolerance(1e-10)
        solver.compute(A)
        b = np.random.default_rng(42).standard_normal(20)
        x = solver.solve(b)
        x_arr = np.asarray(x).ravel()
        assert not np.any(np.isnan(x_arr))
        assert not np.any(np.isinf(x_arr))

    def test_solution_vs_scipy(self):
        """Compare BK solution against scipy for SPD."""
        A = rand_spd(40, seed=42)
        x_scipy, _ = _scipy_solve(A)

        solver = BunchKaufmanLDLT()
        solver.compute(A)
        b = np.random.default_rng(42).standard_normal(40)
        x_custom = solver.solve(b)
        diff = float(np.linalg.norm(np.asarray(x_custom).ravel() - x_scipy))
        assert diff < 1e-6, f"BK vs scipy diff: {diff}"


@pytest.mark.parametrize("scale", [1e-200, 1e-100, 1., 1e100, 1e200])
def test_scaled_two_by_two_pivot(scale):
    from ldlt_bk import solve
    unit = np.array([[0., 1.], [1., 0.]])
    expected = np.array([1., 2.])
    result = solve(scale * unit, scale * (unit @ expected))
    np.testing.assert_allclose(result["x"], expected, atol=1e-14, rtol=0)
    assert tuple(result["inertia"]) == (1, 1, 0)


@pytest.mark.parametrize("scale", [1e-200, 1e-100, 1., 1e100, 1e200])
def test_scaled_two_by_two_with_schur_update(scale):
    from ldlt_bk import solve
    unit = np.array([[0., 2., .2, .1], [2., 0., .3, -.2],
                     [.2, .3, 3., .4], [.1, -.2, .4, -3.]])
    expected = np.array([1., 2., -1., .5])
    rhs = unit @ expected
    result = solve(scale * unit, scale * rhs)
    np.testing.assert_allclose(result["x"], expected, atol=1e-13, rtol=0)
    assert np.linalg.norm(unit @ result["x"] - rhs, np.inf) < 1e-13


@pytest.mark.parametrize("scale", [1e-310, 1e-200, 1e200])
def test_scaled_one_by_one_pivots(scale):
    from ldlt_bk import solve
    unit = np.array([[4., 1.], [1., 3.]])
    expected = np.array([1., 2.])
    result = solve(scale * unit, scale * (unit @ expected))
    # Subnormal input coefficients have fewer than 53 significant bits.
    np.testing.assert_allclose(result["x"], expected, atol=1e-12, rtol=0)
    assert np.linalg.norm(unit @ result["x"] - unit @ expected, np.inf) < 1e-12


@pytest.mark.parametrize("sparse_input", [False, True])
@pytest.mark.parametrize("matrix", [np.zeros((2, 2)), np.diag([1., 0.]), np.ones((2, 2))])
def test_singular_system_rejected(matrix, sparse_input):
    from ldlt_bk import solve
    if sparse_input:
        import scipy.sparse as sp
        matrix = sp.csc_matrix(matrix)
    with pytest.raises(RuntimeError, match="singular"):
        solve(matrix, np.ones(2))


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_matrix_and_rhs_rejected(bad):
    from ldlt_bk import solve
    with pytest.raises(ValueError, match="finite"):
        solve(np.diag([1., bad]), np.ones(2))
    with pytest.raises(ValueError, match="finite"):
        solve(np.eye(2), np.array([1., bad]))


def test_failed_refactor_invalidates_old_factors():
    import scipy.sparse as sp
    solver = BunchKaufmanLDLT()
    solver.compute(sp.eye(2, format="csc"))
    np.testing.assert_array_equal(solver.solve(np.ones(2)), np.ones(2))
    with pytest.raises(ValueError, match="finite"):
        solver.compute(sp.diags([1., np.nan], format="csc"))
    with pytest.raises(RuntimeError, match="not ready"):
        solver.solve(np.ones(2))


def test_unrepresentable_solution_rejected():
    from ldlt_bk import solve
    with pytest.raises(RuntimeError, match="nonfinite solution"):
        solve(np.array([[1e-310]]), np.ones(1))


@pytest.mark.parametrize("matrix,rhs", [(np.ones((2, 3)), np.ones(2)),
                                        (np.eye(2), np.ones(3))])
def test_direct_solve_shape_validation(matrix, rhs):
    from ldlt_bk import solve
    with pytest.raises(ValueError, match="square|rhs size"):
        solve(matrix, rhs)


def _pad_diagonal_problem(matrix, rhs, padding):
    size = len(rhs)
    padded = np.eye(size + padding)
    padded[:size, :size] = matrix
    return padded, np.r_[rhs, np.full(padding, .25)]


@pytest.mark.parametrize("padding", [0, 16])
@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_schur_update_avoids_intermediate_overflow(sign, sparse_input, padding):
    from ldlt_bk import solve
    # First pivot is 1x1: 1.5e308 * 1.5 overflows, but subtracting
    # that product from 1.5e308 gives the representable pivot -7.5e307.
    unit = sign * np.array([[1., 1.5], [1.5, 1.5]])
    matrix = unit * 1e308
    rhs_unit = unit @ np.array([.1, .1])
    matrix, rhs = _pad_diagonal_problem(matrix, rhs_unit * 1e308, padding)
    if sparse_input:
        matrix = sp.csc_matrix(matrix)
    result = solve(matrix, rhs)
    np.testing.assert_allclose(result["x"], np.r_[[.1, .1], np.full(padding, .25)], atol=1e-15, rtol=0)
    # Scale the residual calculation to avoid overflow in the test oracle.
    assert np.linalg.norm(unit @ result["x"][:2] - rhs_unit, np.inf) < 1e-15
    assert tuple(result["inertia"]) == (1 + padding, 1, 0)


@pytest.mark.parametrize("padding", [0, 16])
@pytest.mark.parametrize("sign", [-1., 1.])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_two_by_two_schur_sum_avoids_overflow(sign, sparse_input, padding):
    from ldlt_bk import solve
    # The first two columns form a 2x2 pivot. The two Schur products
    # sum to 1.9602e308, but the final pivot is only -9.602e307.
    unit = sign * np.array([[0., 1., .99], [1., 0., .99], [.99, .99, 1.]])
    expected = np.full(3, .1)
    rhs_unit = unit @ expected
    matrix, rhs = _pad_diagonal_problem(unit * 1e308, rhs_unit * 1e308, padding)
    if sparse_input:
        matrix = sp.csc_matrix(matrix)
    result = solve(matrix, rhs)
    np.testing.assert_allclose(result["x"], np.r_[expected, np.full(padding, .25)], atol=1e-15, rtol=0)
    assert np.linalg.norm(unit @ result["x"][:3] - rhs_unit, np.inf) < 1e-15
    assert tuple(result["inertia"]) == ((1 + padding, 2, 0) if sign > 0 else (2 + padding, 1, 0))


@pytest.mark.parametrize("padding", [0, 16])
@pytest.mark.parametrize("sign", [-1., 1.])
def test_two_by_two_schur_partial_overflow_cancels(sign, padding):
    from ldlt_bk import solve
    unit = sign * np.array([[0., 1., .99, .99],
                            [1., 0., .99, -.99],
                            [.99, .99, 1., -1.7],
                            [.99, -.99, -1.7, -1.]])
    # In the (3,2) Schur entry, a partial update exceeds double's
    # range; the other term cancels it, leaving the original -1.7e308.
    expected = np.full(4, .01)
    rhs_unit = unit @ expected
    matrix, rhs = _pad_diagonal_problem(unit * 1e308, rhs_unit * 1e308, padding)
    result = solve(matrix, rhs)
    np.testing.assert_allclose(result["x"], np.r_[expected, np.full(padding, .25)], atol=1e-15, rtol=0)
    assert np.linalg.norm(unit @ result["x"][:4] - rhs_unit, np.inf) < 1e-15
    assert tuple(result["inertia"]) == (2 + padding, 2, 0)
