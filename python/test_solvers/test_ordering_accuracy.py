"""AMD direction regressions: accurate solves and meaningful fill reduction."""
import numpy as np
import pytest
import scipy.sparse as sp


@pytest.mark.parametrize("side,max_l_entries", [(12, 1500), (20, 5000)])
@pytest.mark.parametrize("mode", ["simplicial", "supernodal_fallback", "frontal"])
def test_ldlt_grid_uses_amd_elimination_order(side, max_l_entries, mode):
    import ldlt
    I = sp.eye(side, format="csc")
    T = sp.diags([-np.ones(side-1), 4*np.ones(side), -np.ones(side-1)],
                 [-1, 0, 1], format="csc")
    B = sp.diags([-np.ones(side-1), -np.ones(side-1)], [-1, 1],
                 shape=(side, side), format="csc")
    A = sp.kron(I, T, format="csc") + sp.kron(B, I, format="csc")
    solver = ldlt.LDLTSolver() if mode == "simplicial" else ldlt.SupernodalLDLT()
    if mode != "simplicial":
        solver.set_supernodal_factorization(mode == "frontal")
    solver.compute_sparse(A)
    expected = np.linspace(-1., 2., A.shape[0])
    rhs = A @ expected
    x = solver.solve(rhs)
    np.testing.assert_allclose(x, expected, rtol=0, atol=1e-10)
    assert np.linalg.norm(A @ x-rhs, np.inf) < 1e-11
    assert solver.info()["nonzeros_l"] < max_l_entries
