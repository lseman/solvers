"""Auto-scaling / normalization for optimization problems.

Computes column (variable) scaling factors using Ruiz-style equilibration on
the constraint matrix.  Optionally also considers the quadratic objective P
and variable bounds.

For solvers that accept variable bounds separately (IPM), both column and row
scaling are applied.  For solvers that encode bounds as constraint rows
(OSQP), only column scaling is needed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from scipy.sparse import spmatrix


__all__ = [
    "ScaleFactors",
    "compute_col_scaling",
    "apply_col_scaling",
    "unscale_solution",
    "unscale_duals",
]


@dataclass(frozen=True)
class ScaleFactors:
    """Immutable scaling factors for variables (columns).

    Attributes:
        D: Column scale vector (length n_vars).  To scale column *j*,
            multiply entries in column *j* by ``D[j]``.  To unscale the
            primal solution, multiply ``x[j]`` by ``1 / D[j]``.
    """

    D: np.ndarray  # shape (n_vars,)


def compute_col_scaling(
    A: spmatrix | None,
    P: spmatrix | None = None,
    lb: np.ndarray | None = None,
    ub: np.ndarray | None = None,
    max_iter: int = 5,
    tol: float = 1e-4,
) -> ScaleFactors:
    """Compute column scaling factors using Ruiz equilibration.

    Uses the constraint matrix A (and optionally P and bounds) to compute
    scaling factors that equalize column norms.

    Parameters:
        A: Constraint matrix (m x n).  May be sparse or None.
        P: Quadratic objective matrix (n x n).  May be sparse or None.
        lb: Variable lower bounds (n,).  May be None.
        ub: Variable upper bounds (n,).  May be None.
        max_iter: Maximum Ruiz equilibration iterations.
        tol: Convergence tolerance.

    Returns:
        ScaleFactors with column scale vector D.
    """
    n: int
    if A is not None and A.nnz > 0:
        n = A.shape[1]
    elif P is not None and P.nnz > 0:
        n = P.shape[1]
    else:
        n = len(lb) if lb is not None else 0

    if n == 0:
        return ScaleFactors(D=np.array([], dtype=np.float64))

    # Start with identity scaling.
    D = np.ones(n, dtype=np.float64)

    # Build a "combined" matrix from A (if available).
    if A is not None and A.nnz > 0:
        A_csc = A.tocsc()

        for _ in range(max_iter):
            # Column norms (infinity norm of each column).
            col_norms = np.zeros(n, dtype=np.float64)
            for j in range(n):
                start = A_csc.indptr[j]
                end = A_csc.indptr[j + 1]
                if start < end:
                    col_norms[j] = np.max(np.abs(A_csc.data[start:end]))
                else:
                    col_norms[j] = 0.0

            # Guard against zero norms.
            col_norms = np.maximum(col_norms, 1e-16)

            # Update scaling factors.
            D_new = 1.0 / np.sqrt(col_norms)

            # Check convergence.
            D_factor = D_new / np.maximum(D, 1e-16)

            if np.max(np.abs(np.log(np.maximum(D_factor, 1e-300)))) < tol:
                D = D_new
                break

            D = D_new

        # Incorporate P matrix influence (geometric mean with A-based scaling).
        if P is not None and P.nnz > 0:
            P_csr = P.tocsr()
            p_col_norms = np.zeros(n, dtype=np.float64)
            for j in range(n):
                start = P_csr.indptr[j]
                end = P_csr.indptr[j + 1]
                if start < end:
                    p_col_norms[j] = np.max(np.abs(P_csr.data[start:end]))
                else:
                    p_col_norms[j] = 0.0
            p_col_norms = np.maximum(p_col_norms, 1e-16)
            D = np.sqrt(D * (1.0 / np.sqrt(p_col_norms)))

    # Incorporate bound width influence (if bounds are finite).
    if lb is not None and ub is not None:
        finite_lb = lb > -np.inf
        finite_ub = ub < np.inf
        if np.any(finite_lb) or np.any(finite_ub):
            lb_f = np.where(finite_lb, lb, 0.0)
            ub_f = np.where(finite_ub, ub, 0.0)
            bound_width = np.maximum(np.abs(ub_f - lb_f), 1.0)
            D = D / np.sqrt(bound_width)

    # Normalize D so that the geometric mean is 1.0 (prevents overflow).
    geo_mean = np.exp(np.mean(np.log(np.maximum(D, 1e-300))))
    D = D / geo_mean

    return ScaleFactors(D=D)


def apply_col_scaling(
    A: spmatrix | None,
    P: spmatrix | None,
    c: np.ndarray,
    factors: ScaleFactors,
) -> tuple[spmatrix | None, spmatrix | None, np.ndarray]:
    """Apply column scaling factors to problem data.

    Parameters:
        A: Constraint matrix (m x n).  May be None.
        P: Quadratic objective matrix (n x n).  May be None.
        c: Linear objective coefficients (n,).
        factors: Scaling factors.

    Returns:
        Scaled (A, P, c).  Matrices may be None if input was None.
    """
    D = factors.D
    n = len(D)

    # Scale A: A_scaled[i,j] = A[i,j] * D[j]
    A_scaled = None
    if A is not None and A.nnz > 0:
        A_coo = A.tocoo()
        A_scaled = sp.coo_matrix(
            (A_coo.data * D[A_coo.col],
             (A_coo.row, A_coo.col)),
            shape=A.shape,
        ).asformat(A.format)

    # Scale P: P_scaled[i,j] = D[i] * P[i,j] * D[j]
    P_scaled = None
    if P is not None and P.nnz > 0:
        P_coo = P.tocoo()
        P_scaled = sp.coo_matrix(
            (D[P_coo.row] * P_coo.data * D[P_coo.col],
             (P_coo.row, P_coo.col)),
            shape=P.shape,
        ).asformat(P.format)

    # Scale c: c_scaled[j] = c[j] * D[j]
    c_scaled = c * D

    return A_scaled, P_scaled, c_scaled


def unscale_solution(
    x_scaled: np.ndarray,
    factors: ScaleFactors,
) -> np.ndarray:
    """Un-scale primal solution: ``x = D * x_scaled``.

    Parameters:
        x_scaled: Solved primal solution in scaled space.
        factors: Scaling factors.

    Returns:
        Un-scaled primal solution.
    """
    return factors.D * x_scaled


def unscale_duals(
    y_scaled: np.ndarray,
    factors: ScaleFactors,
    n_constraint_rows: int,
) -> np.ndarray:
    """Un-scale dual (constraint multiplier) solution.

    For column-scaled problems, duals are unchanged (row scaling is identity).

    Parameters:
        y_scaled: Solved duals in scaled space.
        factors: Scaling factors.
        n_constraint_rows: Number of original constraint rows.

    Returns:
        Duals for original constraint rows (unchanged for column-only scaling).
    """
    return y_scaled[:n_constraint_rows]
