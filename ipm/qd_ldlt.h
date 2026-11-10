/*
 * qd_ldlt.h — Quasi-definite IPM augmented-system solver
 *
 * Wraps the Bunch-Kaufman LDL^T solver for the IPM augmented system:
 *
 *   [ -(Θ⁻¹ + R_p)   Aᵀ ] [Δx] = [r₇]
 *   [      A          R_d] [Δy]   [r₁]
 *
 * Implementation:
 *   - Bunch-Kaufman 1x1/2x2 pivots use a dense symmetric working matrix.
 *     Sparse pivot supports restrict Schur updates; final L is stored in CSC.
 *   - The supplied primal/dual regularization vectors enter the assembled
 *     matrix before factorization.
 *   - Componentwise iterative refinement accumulates residuals and denominators
 *     in long double and accepts only reductions in backward error.
 *   - The factorization reports the inertia of its computed pivot blocks.
 *     The working storage remains quadratic in the augmented-system size.
 *
 * Usage in IPM:
 *   QDLDLT solver;
 *   solver.analyzePattern(A);                  // once (sparsity invariant)
 *   solver.factorize(theta, regP, regD);       // each IPM iteration
 *   auto [x, niters] = solver.solveWithRefinement(rhs, theta, regP, regD);
 */

#pragma once

#ifndef IPM_QD_LDLT_H
#define IPM_QD_LDLT_H

#include <algorithm>
#include <cmath>
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>
#include "../linear_system/common/sparse_csc.h"
#include "../linear_system/common/trisolve.h"
#include "../linear_system/ldlt/ldlt_bk.h"

namespace ipm {

using QDReal = double;
using QDIndex = int32_t;
static const QDReal QD_STATIC_REG = 1e-11; // Legacy setting; factorize uses regP/regD.
static const int QD_MAX_REFINEMENT = 2;    // Max refinement iterations
static const QDReal QD_REFINEMENT_TOL = 1e-10;

/**
 * Quasi-definite augmented-system solver for IPM.
 *
 * The augmented system has the form:
 *   [ -(Θ⁻¹ + R_p)   Aᵀ ]   [r₇]
 *   [      A          R_d]  [r₁]
 *
 * where Θ⁻¹ is diagonal (theta values from complementarity), R_p and R_d are
 * primal/dual regularisation. The (1,1) block is negative definite, (2,2)
 * positive definite → quasi-definite matrix → strongly factorisable with BK.
 */
class QDLDLT {
  public:
    QDLDLT() : m_n(0), m_m(0), m_negCount(0) {
    }

    /**
     * Analyze pattern: build sparse structure from A.
     * Called once before the IPM loop (sparsity pattern is invariant).
     */
    void analyzePattern(const Eigen::SparseMatrix< double, Eigen::ColMajor, int >& A) {
        m_factorized = false;
        m_A = A;
        m_n = A.cols();
        m_m = A.rows();
        m_negCount = m_n; // (1,1) block = n×n

        // Build augmented system sparsity pattern:
        // [ -diag  Aᵀ ]    [ regD  A   ]
        // [  A     0  ] → [ Aᵀ  diag ]
        // (signs handled in factorize)
        buildAugmentedPattern();
    }

    /**
     * Factorize with regularisation.
     * Builds augmented system [-(Θ⁻¹+R_p)  Aᵀ; A  R_d] and factorizes with BK.
     */
    void factorize(const std::vector< QDReal >& theta, const std::vector< QDReal >& regP,
                   const std::vector< QDReal >& regD) {
        m_factorized = false;
        validateDiagonalSizes(theta, regP, regD);
        if (m_n + m_m == 0) {
            m_bk = ldlt::BunchKaufmanLDLT();
            m_factorized = true;
            return;
        }

        int N = m_n + m_m;

        // Build CSC directly
        linsys::SparseCSC<> csc;
        csc.n = static_cast< QDIndex >(N);
        csc.Ai.clear();
        csc.Ax.clear();
        std::vector< size_t > col_nnz(static_cast< size_t >(N), 0);

        // (1,1) block: -theta[i] - regP[i] on diag at (i,i)
        for (int i = 0; i < m_n; i++) {
            col_nnz[static_cast< size_t >(i)]++;
        }

        // (1,2) block: Aᵀ. A has m_m rows, m_n cols. A^T[j,i] = A[i,j]
        // A^T entry at row j, col n+i in augmented system
        for (int j = 0; j < m_A.cols(); j++) {
            for (Eigen::SparseMatrix< double, Eigen::ColMajor, int >::InnerIterator it(m_A, j); it;
                 ++it) {
                int i = it.row();
                col_nnz[static_cast< size_t >(m_n + i)]++;
            }
        }

        // (2,1) block: A. A[i,j] goes at row n+i, col j in augmented system
        for (int j = 0; j < m_A.cols(); j++) {
            for (Eigen::SparseMatrix< double, Eigen::ColMajor, int >::InnerIterator it(m_A, j); it;
                 ++it) {
                int i = it.row();
                col_nnz[static_cast< size_t >(j)]++;
            }
        }

        // (2,2) block: regD on diag at (n+i, n+i)
        for (int i = 0; i < m_m; i++) {
            col_nnz[static_cast< size_t >(m_n + i)]++;
        }

        csc.Ap.resize(static_cast< size_t >(N) + 1, 0);
        for (int j = 0; j < N; j++) {
            csc.Ap[static_cast< size_t >(j + 1)] =
                static_cast< QDIndex >(csc.Ap[static_cast< size_t >(j)] +
                                       static_cast< QDIndex >(col_nnz[static_cast< size_t >(j)]));
        }
        int total_nnz = static_cast< int >(csc.Ap[static_cast< size_t >(N)]);
        csc.Ai.resize(static_cast< size_t >(total_nnz));
        csc.Ax.resize(static_cast< size_t >(total_nnz));
        std::vector< int > col_cur(static_cast< size_t >(N), 0);

        auto emit = [&](int row, int col, QDReal val) {
            int idx = static_cast< int >(csc.Ap[static_cast< size_t >(col)]) +
                      col_cur[static_cast< size_t >(col)]++;
            csc.Ai[static_cast< size_t >(idx)] = row;
            csc.Ax[static_cast< size_t >(idx)] = val;
        };

        // (1,1) block
        for (int i = 0; i < m_n; i++) {
            emit(i, i, -(theta[static_cast< size_t >(i)] + regP[static_cast< size_t >(i)]));
        }

        // (1,2) block: Aᵀ. For A(i,j), Aᵀ(j,i) goes at (j, n+i)
        for (int j = 0; j < m_A.cols(); j++) {
            for (Eigen::SparseMatrix< double, Eigen::ColMajor, int >::InnerIterator it(m_A, j); it;
                 ++it) {
                int i = it.row();
                emit(j, m_n + i, it.value());
            }
        }

        // (2,1) block: A. For A(i,j), goes at (n+i, j)
        for (int j = 0; j < m_A.cols(); j++) {
            for (Eigen::SparseMatrix< double, Eigen::ColMajor, int >::InnerIterator it(m_A, j); it;
                 ++it) {
                int i = it.row();
                emit(m_n + i, j, it.value());
            }
        }

        // (2,2) block
        for (int i = 0; i < m_m; i++) {
            emit(m_n + i, m_n + i, regD[static_cast< size_t >(i)]);
        }

        // Factorize with BK solver
        m_bk = ldlt::BunchKaufmanLDLT(csc);
        m_factorized = m_bk.factors().factorized;
    }

    /**
     * Solve without refinement (fast, less accurate).
     */
    std::vector< QDReal > solve(const std::vector< QDReal >& rhs) const {
        if (rhs.size() != static_cast<size_t>(m_n + m_m))
            throw std::invalid_argument("QDLDLT: rhs size must equal n + m");
        if (!m_factorized)
            throw std::runtime_error("QDLDLT: factorize must succeed after analyzePattern");
        if (m_n + m_m == 0)
            return {};
        return m_bk.solve(rhs);
    }

    /**
     * Solve with iterative refinement per paper §4.5.
     *
     * Uses component-wise backward error estimation:
     *   |r|_i / (|A||x| + |rhs|)_i
     * computed with long-double residual and denominator accumulation.
     * Corrections are accepted only when this backward error decreases.
     *
     * @return pair: (refined solution, # refinement iterations performed)
     */
    std::pair< std::vector< QDReal >, int >
    solveWithRefinement(const std::vector< QDReal >& rhs, const std::vector< QDReal >& theta,
                        const std::vector< QDReal >& regP,
                        const std::vector< QDReal >& regD) const {
        validateDiagonalSizes(theta, regP, regD);
        auto x = solve(rhs);
        int niters = 0;

        std::vector<QDReal> residual(rhs.size()), candidate_residual(rhs.size());
        long double error = residualAndBackwardError(rhs, x, theta, regP, regD, residual);
        for (int iter = 0; iter < QD_MAX_REFINEMENT &&
             std::isfinite(error) && error >= QD_REFINEMENT_TOL; ++iter) {
            auto correction = solve(residual);
            auto candidate = x;
            bool finite = true;
            for (size_t i = 0; i < x.size(); ++i) {
                candidate[i] += correction[i];
                finite = finite && std::isfinite(candidate[i]);
            }
            if (!finite) break;
            const long double next_error = residualAndBackwardError(
                rhs, candidate, theta, regP, regD, candidate_residual);
            if (!(next_error < error)) break;
            x.swap(candidate);
            residual.swap(candidate_residual);
            error = next_error;
            ++niters;
        }

        return {std::move(x), niters};
    }

    // Query methods
    int n() const {
        return m_n;
    }
    int m() const {
        return m_m;
    }
    int negCount() const {
        return m_negCount;
    }
    int numPos() const {
        return m_bk.factors().num_pos;
    }
    int numNeg() const {
        return m_bk.factors().num_neg;
    }
    int numZero() const {
        return m_bk.factors().num_zero;
    }

    void setRegularisation(QDReal reg) {
        // Retained for source compatibility; matrix shifts are supplied to factorize.
        m_staticReg = reg;
    }

  private:
    int m_n;        // # primal variables (size of (1,1) block)
    int m_m;        // # constraints (size of (2,2) block)
    int m_negCount; // = m_n for standard IPM augmented system
    Eigen::SparseMatrix< double, Eigen::ColMajor, int > m_A;
    ldlt::BunchKaufmanLDLT m_bk;
    QDReal m_staticReg = QD_STATIC_REG;
    bool m_factorized = false;

    void validateDiagonalSizes(const std::vector<QDReal>& theta,
                               const std::vector<QDReal>& regP,
                               const std::vector<QDReal>& regD) const {
        if (theta.size() != static_cast<size_t>(m_n) ||
            regP.size() != static_cast<size_t>(m_n) ||
            regD.size() != static_cast<size_t>(m_m))
            throw std::invalid_argument("QDLDLT: theta/regP must have size n and regD size m");
    }

    /** Build augmented system sparsity pattern. */
    void buildAugmentedPattern() {
        // Pattern is: [ -diag  Aᵀ ]
        //              [  A    diag ]
        // Diagonal blocks are full (n+n diagonal entries), off-diagonal = A
    }

    // Compute r = rhs - K*x and max_i |r_i| / (|rhs| + |K||x|)_i.
    // A global ||x|| estimate can hide a bad row when an unrelated component
    // of x is much larger. Accumulate each row's actual products instead.
    long double residualAndBackwardError(const std::vector<QDReal>& rhs,
                                         const std::vector<QDReal>& x,
                                         const std::vector<QDReal>& theta,
                                         const std::vector<QDReal>& regP,
                                         const std::vector<QDReal>& regD,
                                         std::vector<QDReal>& residual) const {
        const size_t N = rhs.size();
        std::vector<long double> r(N), denominator(N);
        for (size_t i = 0; i < N; ++i) {
            r[i] = rhs[i];
            denominator[i] = std::abs(static_cast<long double>(rhs[i]));
        }
        auto accumulate = [&](size_t row, size_t col, long double value) {
            const long double product = value * static_cast<long double>(x[col]);
            r[row] -= product;
            denominator[row] += std::abs(product);
        };
        for (int i = 0; i < m_n; ++i)
            accumulate(i, i, -(theta[i] + regP[i]));
        for (int i = 0; i < m_m; ++i)
            accumulate(m_n + i, m_n + i, regD[i]);
        for (int j = 0; j < m_A.cols(); ++j) {
            for (Eigen::SparseMatrix<double>::InnerIterator it(m_A, j); it; ++it) {
                accumulate(it.col(), m_n + it.row(), it.value());
                accumulate(m_n + it.row(), it.col(), it.value());
            }
        }
        long double error = 0;
        for (size_t i = 0; i < N; ++i) {
            if (!std::isfinite(r[i]) || !std::isfinite(denominator[i]))
                return std::numeric_limits<long double>::infinity();
            const long double row_error = denominator[i] == 0 ?
                (r[i] == 0 ? 0 : std::numeric_limits<long double>::infinity()) :
                std::abs(r[i]) / denominator[i];
            error = std::max(error, row_error);
            residual[i] = static_cast<QDReal>(r[i]);
        }
        return error;
    }

};

} // namespace ipm

#endif // IPM_QD_LDLT_H
