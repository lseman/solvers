"""General LU pivoting regressions checked in original matrix units."""
import numpy as np
import pytest


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("scale", [1e-100, 1., 1e100])
@pytest.mark.parametrize("sparse_input", [False, True])
def test_klu_nonsymmetric_zero_diagonal(seed, scale, sparse_input):
    import klu
    rng = np.random.default_rng(seed)
    unit = rng.normal(size=(12, 12))
    np.fill_diagonal(unit, 0.)
    expected = rng.normal(size=12)
    rhs = unit @ expected
    matrix = scale * unit
    if sparse_input:
        from scipy.sparse import csc_matrix
        matrix = csc_matrix(matrix)
    result = klu.solve(matrix, scale * rhs)
    x = np.asarray(result["x"])
    np.testing.assert_allclose(x, expected, atol=1e-10, rtol=0)
    assert np.linalg.norm(unit @ x - rhs, np.inf) < 1e-10


@pytest.mark.parametrize("sparse_input", [False, True])
def test_klu_singular_error_is_not_a_conversion_error(sparse_input):
    import klu
    matrix = np.zeros((2, 2))
    if sparse_input:
        from scipy.sparse import csc_matrix
        matrix = csc_matrix(matrix)
    with pytest.raises(RuntimeError, match="singular"):
        klu.solve(matrix, np.ones(2))


@pytest.mark.parametrize("sparse_input", [False, True])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_klu_nonfinite_matrix_or_rhs_rejected(sparse_input, bad):
    import klu
    matrix = np.diag([1., bad])
    if sparse_input:
        from scipy.sparse import csc_matrix
        matrix = csc_matrix(matrix)
    with pytest.raises(ValueError, match="finite"):
        klu.solve(matrix, np.ones(2))
    matrix = np.eye(2)
    if sparse_input:
        matrix = csc_matrix(matrix)
    with pytest.raises(ValueError, match="finite"):
        klu.solve(matrix, np.array([1., bad]))


@pytest.mark.parametrize("sparse_input", [False, True])
def test_klu_upper_substitution_avoids_intermediate_overflow(sparse_input):
    import klu
    unit = np.array([[1., 1.5], [0., 1.]])
    matrix = unit
    if sparse_input:
        from scipy.sparse import csc_matrix
        matrix = csc_matrix(matrix)
    result = klu.solve(matrix, np.array([1.5e308, 1.5e308]))
    x_scaled = np.asarray(result["x"]) / 1e308
    np.testing.assert_allclose(x_scaled, [-.75, 1.5], atol=1e-14, rtol=0)
    np.testing.assert_allclose(unit @ x_scaled, [1.5, 1.5], atol=1e-14, rtol=0)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("sparse_input", [False, True])
def test_klu_equilibrates_extreme_individual_row_units(seed, sparse_input):
    import klu
    rng = np.random.default_rng(seed)
    unit = rng.normal(size=(12, 12))
    np.fill_diagonal(unit, 0.)
    expected = rng.normal(size=12)
    scales = np.geomspace(1e-100, 1e100, 12)
    matrix = scales[:, None] * unit
    rhs_unit = unit @ expected
    if sparse_input:
        from scipy.sparse import csc_matrix
        matrix = csc_matrix(matrix)
    result = klu.solve(matrix, scales * rhs_unit)
    x = np.asarray(result["x"])
    np.testing.assert_allclose(x, expected, rtol=0, atol=1e-9)
    assert np.linalg.norm(unit @ x - rhs_unit, np.inf) < 1e-9


@pytest.mark.parametrize("storage", ["csc", "csr"])
@pytest.mark.parametrize("dtype", [np.float64, np.float32])
def test_klu_sparse_binding_does_not_request_dense_conversion(storage, dtype):
    import klu
    import scipy.sparse as sp
    parent = sp.csc_matrix if storage == "csc" else sp.csr_matrix

    class SparseOnly(parent):
        def toarray(self, *args, **kwargs):
            raise AssertionError("Sparse binding requested dense conversion")

    n = 40
    matrix = SparseOnly(sp.diags([-.5*np.ones(n-1), 3*np.ones(n), np.ones(n-1)],
                                 [-1, 0, 1], dtype=dtype))
    expected = np.linspace(-1., 2., n)
    rhs = matrix @ expected
    result = klu.solve(matrix, rhs)
    np.testing.assert_allclose(result["x"], expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("sparse_input", [False, True])
def test_klu_sparse_pivoting_with_fill(seed, sparse_input):
    import klu
    rng = np.random.default_rng(seed)
    n = 40
    unit = rng.normal(scale=.05, size=(n,n)) * (rng.random((n,n)) < .08)
    unit[np.arange(n), (np.arange(n)+1) % n] += 2.
    expected = rng.normal(size=n)
    scales = np.geomspace(1e-100, 1e100, n)
    rhs = unit @ expected
    matrix = scales[:, None] * unit
    if sparse_input:
        from scipy.sparse import csc_matrix
        matrix = csc_matrix(matrix)
    result = klu.solve(matrix, scales * rhs)
    np.testing.assert_allclose(result["x"], expected, rtol=0, atol=1e-10)
    assert np.linalg.norm(unit @ result["x"] - rhs, np.inf) < 1e-10


@pytest.mark.parametrize("seed", range(10))
@pytest.mark.parametrize("storage", ["csc", "csr"])
@pytest.mark.parametrize("scaled_rows", [False, True])
def test_klu_sparse_random_pivot_fill_matches_scipy(seed, storage, scaled_rows):
    import klu
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    rng = np.random.default_rng(seed)
    n = 40
    unit = rng.normal(size=(n, n)) * (rng.random((n, n)) < .07)
    unit += np.diag(1. + np.sum(abs(unit), axis=1))
    # Permuting the rows breaks diagonal placement and requires numeric pivots.
    unit = unit[rng.permutation(n)]
    expected = rng.normal(size=n)
    rhs_unit = unit @ expected
    reference = spsolve(sp.csc_matrix(unit), rhs_unit)
    scales = np.geomspace(1e-100, 1e100, n) if scaled_rows else np.ones(n)
    constructor = sp.csc_matrix if storage == "csc" else sp.csr_matrix
    result = klu.solve(constructor(scales[:, None] * unit), scales * rhs_unit)
    x = np.asarray(result["x"])
    np.testing.assert_allclose(x, expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(x, reference, rtol=0, atol=1e-9)
    residual = np.linalg.norm(unit @ x - rhs_unit, np.inf)
    denominator = np.linalg.norm(unit, np.inf)*np.linalg.norm(x, np.inf) + np.linalg.norm(rhs_unit, np.inf)
    assert residual / denominator < 1e-12


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("storage", ["dense", "csc", "csr"])
@pytest.mark.parametrize("scaled_rows", [False, True])
def test_klu_python_transpose_solve_matches_scipy(seed, storage, scaled_rows):
    import klu
    import scipy.sparse as sp
    from scipy.sparse.linalg import spsolve
    rng = np.random.default_rng(seed)
    n = 30
    unit = rng.normal(size=(n, n))
    if seed % 2:
        unit *= rng.random((n, n)) < .08
    unit += np.diag(1. + np.sum(abs(unit), axis=1))
    unit = unit[rng.permutation(n)]
    expected_scaled = rng.normal(size=n)
    rhs = unit.T @ expected_scaled
    reference_scaled = spsolve(sp.csc_matrix(unit.T), rhs)
    scales = np.geomspace(1e-100, 1e100, n) if scaled_rows else np.ones(n)
    matrix = scales[:, None] * unit
    if storage != "dense":
        matrix = (sp.csc_matrix if storage == "csc" else sp.csr_matrix)(matrix)
    result = klu.solve(matrix, rhs, transpose=True)
    scaled_solution = scales * np.asarray(result["x"])
    np.testing.assert_allclose(scaled_solution, expected_scaled, rtol=0, atol=1e-9)
    np.testing.assert_allclose(scaled_solution, reference_scaled, rtol=0, atol=1e-9)
    assert np.linalg.norm(unit.T @ scaled_solution - rhs, np.inf) < 1e-9


def test_klu_grid_ordering_reduces_fill_without_changing_solution():
    import klu
    import scipy.sparse as sp
    side = 12
    n = side * side
    I = sp.eye(side, format="csc")
    T = sp.diags([-np.ones(side-1), 4*np.ones(side), -np.ones(side-1)],
                 [-1, 0, 1], format="csc")
    B = sp.diags([-np.ones(side-1), -np.ones(side-1)], [-1, 1],
                 shape=(side, side), format="csc")
    matrix = sp.kron(I, T, format="csc") + sp.kron(B, I, format="csc")
    expected = np.linspace(-1., 2., n)
    result = klu.solve(matrix, matrix @ expected)
    np.testing.assert_allclose(result["x"], expected, atol=1e-11, rtol=0)
    # Natural ordering stores over 3,000 entries on this grid. Keep a broad
    # structural gate to detect reversed/missing ordering without timing tests.
    assert result["nnz_L"] + result["nnz_U"] < 18*n


def _wide_componentwise_error(matrix, rhs, solution):
    wide = np.longdouble
    A, b, x = matrix.astype(wide), rhs.astype(wide), solution.astype(wide)
    residual = abs(b-A@x)
    denominator = abs(b)+abs(A)@abs(x)
    return np.max(np.divide(residual, denominator, out=np.zeros_like(residual), where=denominator!=0))


@pytest.mark.parametrize("n", [5, 6, 7, 8])
@pytest.mark.parametrize("sparse_input", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
def test_klu_refinement_retains_best_backward_error(n, sparse_input, transpose):
    import klu
    from scipy.linalg import hilbert
    A = hilbert(n)
    b = np.arange(1, n+1, dtype=float)
    matrix = A
    if sparse_input:
        from scipy.sparse import csc_matrix
        matrix = csc_matrix(A)
    basic = klu.solve(matrix, b, transpose=transpose, refine_steps=0)["x"]
    refined = klu.solve(matrix, b, transpose=transpose, refine_steps=2)["x"]
    before = _wide_componentwise_error(A.T if transpose else A, b, basic)
    after = _wide_componentwise_error(A.T if transpose else A, b, refined)
    assert after <= 1.05*before + np.longdouble(1e-20)
    if n in (5, 7) and np.finfo(np.longdouble).eps < np.finfo(float).eps:
        assert after < .5*before


@pytest.mark.parametrize("sparse_input", [False, True])
def test_klu_negative_refinement_steps_rejected(sparse_input):
    import klu
    matrix = np.eye(2)
    if sparse_input:
        from scipy.sparse import csc_matrix
        matrix = csc_matrix(matrix)
    with pytest.raises(ValueError, match="refine"):
        klu.solve(matrix, np.ones(2), refine_steps=-1)


@pytest.mark.parametrize("storage", ["dense", "csc", "csr"])
@pytest.mark.parametrize("transpose", [False, True])
def test_klu_reusable_factorization_multiple_rhs(storage, transpose):
    import klu
    import scipy.sparse as sp
    rng = np.random.default_rng(92)
    unit = rng.normal(size=(30, 30)) * (rng.random((30, 30)) < .08)
    unit += np.diag(1 + np.sum(abs(unit), axis=1))
    unit = unit[rng.permutation(30)]
    matrix = unit if storage == "dense" else (sp.csc_matrix if storage == "csc" else sp.csr_matrix)(unit)
    factor = klu.Factorization()
    with pytest.raises(RuntimeError, match="not ready"):
        factor.solve(np.ones(30))
    factor.compute(matrix)
    retained = []
    for _ in range(3):
        expected = rng.normal(size=30)
        rhs = (unit.T if transpose else unit) @ expected
        result = factor.solve(rhs, transpose=transpose)
        np.testing.assert_allclose(result, expected, atol=1e-10, rtol=0)
        retained.append((result, result.copy()))
    assert factor.info()["symbolic_analyses"] == 1
    del factor
    for result, copy in retained:
        np.testing.assert_array_equal(result, copy)


@pytest.mark.parametrize("sparse_input", [False, True])
def test_klu_refactor_reuses_only_matching_structure(sparse_input):
    import klu
    import scipy.sparse as sp
    factor = klu.Factorization()
    matrix = np.diag([2., 3., 4.])
    for update in range(4):
        matrix = matrix.copy()
        matrix[0, 0] += 1.
        if update == 2: matrix[0, 1] = .25
        if update == 3: matrix[0, 1] = 0.
        factor.compute(sp.csc_matrix(matrix) if sparse_input else matrix)
        expected = np.array([1., -2., .5])
        np.testing.assert_allclose(factor.solve(matrix @ expected), expected, atol=1e-12, rtol=0)
        assert factor.info()["symbolic_analyses"] == (1 if update < 2 else update)


def test_klu_failed_compute_invalidates_reusable_factors():
    import klu
    factor = klu.Factorization()
    for bad in (np.zeros((2, 2)), np.ones((2, 3)), np.diag([1., np.nan])):
        factor.compute(np.eye(2))
        with pytest.raises((ValueError, RuntimeError)):
            factor.compute(bad)
        assert not factor.info()["factorized"]
        with pytest.raises(RuntimeError, match="not ready"):
            factor.solve(np.ones(2))
    factor.compute(np.empty((0, 0)))
    assert factor.solve(np.empty(0)).size == 0


@pytest.mark.parametrize("storage", ["dense", "csc", "csr"])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("scaled_rows", [False, True])
def test_klu_block_triangular_components_and_solve(storage, transpose, scaled_rows):
    import klu
    import scipy.sparse as sp
    base = np.array([[4,1,.2,0,0,0], [2,3,0,0,0,0],
                     [0,0,4,.2,0,0], [0,0,0,3,.3,.1],
                     [0,0,.1,0,2,0], [0,0,0,0,0,2]], dtype=float)
    scramble = [4,1,5,0,3,2]
    unit = base[np.ix_(scramble, scramble)]
    scales = np.geomspace(1e-100, 1e100, 6) if scaled_rows else np.ones(6)
    target = np.linspace(-1., 2., 6)
    matrix = scales[:, None] * unit
    rhs = unit.T @ target if transpose else scales * (unit @ target)
    if storage != "dense":
        matrix = (sp.csc_matrix if storage == "csc" else sp.csr_matrix)(matrix)
    result = klu.solve(matrix, rhs, transpose=transpose)
    assert result["nblocks"] == 3
    actual = result["x"] * scales if transpose else result["x"]
    np.testing.assert_allclose(actual, target, rtol=0, atol=1e-11)
    factor = klu.Factorization()
    factor.compute(matrix)
    assert factor.info()["nblocks"] == 3
    np.testing.assert_allclose(factor.solve(rhs, transpose=transpose), result["x"], rtol=1e-12, atol=0)


@pytest.mark.parametrize("scaling", [0, 1, 2])
@pytest.mark.parametrize("seed", [17, 91, 313])
def test_sparse_fill_with_row_pivots_and_reuse(scaling, seed):
    import klu
    import scipy.sparse as sp

    rng = np.random.default_rng(seed)
    n = 121
    # A permuted, strictly diagonally dominant grid with nonsymmetric weights.
    line = sp.diags([1., 1.], [-1, 1], shape=(11, 11))
    grid = sp.kronsum(line, line, format="csc")
    grid.data[:] = rng.uniform(-1., 1., grid.nnz)
    matrix = (grid + 5 * sp.eye(n))[rng.permutation(n), :].tocsc()
    factor = klu.Factorization(pivot_tolerance=1., row_scaling=scaling)
    for shift in (0., 0.25):
        updated = matrix.copy()
        updated.data[np.abs(updated.data) > 4.] += shift
        factor.compute(updated)
        for transpose in (False, True):
            expected = rng.normal(size=n)
            rhs = (updated.T if transpose else updated) @ expected
            actual = factor.solve(rhs, transpose=transpose, refine_steps=0)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11)
    assert factor.info()["symbolic_analyses"] == 1


@pytest.mark.parametrize("n", [2, 130])
@pytest.mark.parametrize("tolerance", [0., 1e-25])
def test_klu_retries_unstable_diagonal_preference(n, tolerance):
    import klu
    import scipy.sparse as sp

    # The first diagonal would cause a multiplier of 1e20 and erase the
    # small term in the Schur complement. Exercise both numeric kernels.
    matrix = sp.eye(n, format="lil")
    matrix[0, 0] = 1e-20
    matrix[0, 1] = matrix[1, 0] = 1.
    matrix = matrix.tocsc()
    factor = klu.Factorization(pivot_tolerance=tolerance)
    factor.compute(matrix)
    expected = np.linspace(1., 2., n)
    for transpose in (False, True):
        rhs = (matrix.T if transpose else matrix) @ expected
        actual = factor.solve(rhs, transpose=transpose, refine_steps=0)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)
