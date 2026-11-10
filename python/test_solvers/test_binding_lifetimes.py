"""Returned arrays must survive the temporary C++ storage used by bindings."""

import gc

import numpy as np
import pytest
import scipy.sparse as sp


@pytest.mark.parametrize("n", [4, 128])
@pytest.mark.parametrize("sparse", [False, True])
def test_klu_solution_owns_values(n, sparse):
    klu = pytest.importorskip("klu")
    matrix = sp.eye(n, format="csc") if sparse else np.eye(n)
    expected = np.arange(1.0, n + 1)
    result = klu.solve(matrix, expected)
    np.testing.assert_array_equal(result["x"], expected)
    for i in range(8):
        subsequent = klu.solve(matrix, np.full(n, i + 10.0))
        np.testing.assert_array_equal(subsequent["x"], np.full(n, i + 10.0))
    del subsequent, matrix
    gc.collect()
    np.testing.assert_array_equal(result["x"], expected)
