/*
 * ldlt_bk.h — Bunch-Kaufman LDL^T factorization for symmetric indefinite matrices
 *
 * Pivoted LDL^T with 1x1/2x2 D blocks (Bunch-Kaufman partial pivoting,
 * alpha = (1+sqrt(17))/8).
 * Factorization: A = P^T L D L^T P  (equivalently  P A P^T = L D L^T)
 * where P is the accumulated permutation from pivoting.
 */

#pragma once

#ifndef LDLT_BK_H
#define LDLT_BK_H

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>
#include "../common/sparse_csc.h"
#include "../common/trisolve.h"
#include "../simd/ldlt_simd.h"

namespace ldlt {

using Int = int32_t;
using Real = double;

using linsys::SparseCSC;

// Scale 2x2 pivot arithmetic before forming determinants or solving. The
// unscaled determinant can overflow/underflow even for a well-conditioned block.
struct BKScaledBlock2 {
    Real scale, a, b, c, determinant;
    BKScaledBlock2(Real d11, Real d21, Real d22)
        : scale(std::max({std::abs(d11), std::abs(d21), std::abs(d22)})),
          a(scale ? d11 / scale : 0), b(scale ? d21 / scale : 0),
          c(scale ? d22 / scale : 0), determinant(std::fma(a, c, -b * b)) {}

    std::pair<Real, Real> solve(Real rhs0, Real rhs1) const {
        if (determinant == 0)
            throw std::runtime_error("BK: singular 2x2 pivot");
        const long double u = static_cast<long double>(rhs0) / scale;
        const long double v = static_cast<long double>(rhs1) / scale;
        return {static_cast<Real>((c * u - b * v) / determinant),
                static_cast<Real>((a * v - b * u) / determinant)};
    }
};

struct BunchKaufmanFactors {
    std::vector< Int > perm; // perm[i] = original row now at position i
    std::vector< Real > Lx;  // L column values, grouped by column
    std::vector< Int > Li;   // L column indices (permuted space)
    std::vector< Int > Lp;   // column pointers for L (size n+1)
    // D blocks, interleaved: 1x1 block -> 1 value [d];
    // 2x2 block -> 3 values [d11, d21, d22] (symmetric block, d21 = off-diagonal)
    std::vector< Real > D;
    std::vector< Int > block_info; // block_info[k]: 1=1x1, 2=start of 2x2, 0=second col of 2x2
    Int n = 0;
    Int num_pos = 0;
    Int num_neg = 0;
    Int num_zero = 0;
    bool factorized = false;
    Real pivot_tolerance = 1e-12;
};

class BunchKaufmanLDLT {
  public:
    using MatrixType = SparseCSC< Real, Int >;

    BunchKaufmanLDLT() : m_size(0), m_pivot_tolerance(1e-12) {
    }
    explicit BunchKaufmanLDLT(const MatrixType& A) : m_size(0), m_pivot_tolerance(1e-12) {
        compute(A);
    }

    void compute(const MatrixType& A) {
        m_factors.factorized = false;
        linsys::validate_csc_structure(A);
        if (A.n == 0) {
            m_factors = BunchKaufmanFactors{};
            m_factors.factorized = true;
            m_size = 0;
            return;
        }
        m_size = A.n;
        factorize(A);
    }

    std::vector< Real > solve(const std::vector< Real >& b) const {
        if (!m_factors.factorized || static_cast< Int >(b.size()) != m_size)
            throw std::runtime_error("Factorization not ready or size mismatch");
        if (!std::all_of(b.begin(), b.end(), [](Real v) { return std::isfinite(v); }))
            throw std::invalid_argument("BK: rhs must be finite");
        auto x = solveImpl(b);
        if (!std::all_of(x.begin(), x.end(), [](Real v) { return std::isfinite(v); }))
            throw std::runtime_error("BK: nonfinite solution");
        return x;
    }

    const BunchKaufmanFactors& factors() const {
        return m_factors;
    }
    Int size() const {
        return m_size;
    }
    bool isFactorized() const {
        return m_factors.factorized;
    }
    Int numPos() const {
        return m_factors.num_pos;
    }
    Int numNeg() const {
        return m_factors.num_neg;
    }
    Int numZero() const {
        return m_factors.num_zero;
    }
    void setPivotTolerance(Real tol) {
        m_pivot_tolerance = std::max(tol, Real(0));
    }

  private:
    Int m_size;
    Real m_pivot_tolerance;
    BunchKaufmanFactors m_factors;

    void factorize(const MatrixType& A);
    template <bool SparseUpdates> void factorizeImpl(const MatrixType& A);
    std::vector< Real > solveImpl(const std::vector< Real >& b) const;
};

// ── Factorization ────────────────────────────────────────────────────────────
inline void BunchKaufmanLDLT::factorize(const MatrixType& A) {
    // Separate instantiations keep dense inputs free of sparse bookkeeping.
    const size_t n = static_cast< size_t >(A.n);
    if (n > 1 && A.Ax.size() < n*(n-1)/2) factorizeImpl<true>(A);
    else factorizeImpl<false>(A);
}

template <bool SparseUpdates>
inline void BunchKaufmanLDLT::factorizeImpl(const MatrixType& A) {
    const Int n = A.n;
    m_factors = BunchKaufmanFactors{};
    m_factors.n = n;
    m_factors.pivot_tolerance = m_pivot_tolerance;
    if (n <= 0) {
        m_factors.factorized = true;
        return;
    }

    const size_t N = static_cast< size_t >(n);

    // Dense symmetric working copy of A (row-major, both triangles kept in sync)
    std::vector< Real > w(N * N, 0.0);
    auto W = [&w, N](Int i, Int j) -> Real& {
        return w[static_cast< size_t >(i) * N + static_cast< size_t >(j)];
    };
    // Select one original triangle before mirroring. This accepts full,
    // upper-only and lower-only storage without doubling symmetric entries.
    // Duplicate coordinates within the selected triangle contribute their sum.
    bool use_upper = false;
    for (Int j = 0; j < n && !use_upper; ++j)
        for (Int p = A.Ap[static_cast<size_t>(j)];
             p < A.Ap[static_cast<size_t>(j) + 1]; ++p)
            if (A.Ai[static_cast<size_t>(p)] < j) {
                use_upper = true;
                break;
            }
    for (Int j = 0; j < n; ++j) {
        for (Int p = static_cast< Int >(A.Ap[static_cast< size_t >(j)]);
             p < static_cast< Int >(A.Ap[static_cast< size_t >(j + 1)]); ++p) {
            const Int i = A.Ai[static_cast< size_t >(p)];
            const Real v = A.Ax[static_cast< size_t >(p)];
            if (!std::isfinite(v))
                throw std::invalid_argument("BK: matrix entries must be finite");
            if ((use_upper && i > j) || (!use_upper && i < j))
                continue;
            W(i, j) += v;
            if (!std::isfinite(W(i, j)))
                throw std::runtime_error("BK: matrix entry sum overflow");
            W(j, i) = W(i, j);
        }
    }

    // Permutation: perm[i] = original row index now at position i
    std::vector< Int > perm(N);
    std::iota(perm.begin(), perm.end(), 0);

    // Symmetric row+col swap in w, tracked in perm. Swapping full rows also
    // permutes the rows of already-computed L multipliers stored in the strict
    // lower triangle of factored columns (LAPACK-style), keeping L consistent
    // with the final permutation.
    auto symswap = [&](Int a, Int b) {
        if (a == b)
            return;
        for (Int j = 0; j < n; ++j)
            std::swap(W(a, j), W(b, j));
        for (Int i = 0; i < n; ++i)
            std::swap(W(i, a), W(i, b));
        std::swap(perm[static_cast< size_t >(a)], perm[static_cast< size_t >(b)]);
    };

    m_factors.D.clear();
    m_factors.block_info.assign(N, 0);

    const Real alpha = (1.0 + std::sqrt(17.0)) / 8.0; // Bunch-Kaufman constant
    const Real tol = m_pivot_tolerance;

    // Scratch: saved pivot column(s) and 2x2 multipliers
    std::vector< Real > c0(N), c1(N), mx(N), my(N);
    std::vector< Int > active;
    if constexpr (SparseUpdates) active.reserve(N);

    Int k = 0;
    while (k < n) {
        // lambda = max |W(i,k)| below the diagonal, r = its row
        Real lambda = 0.0;
        Int r = k;
        for (Int i = k + 1; i < n; ++i) {
            const Real v = std::abs(W(i, k));
            if (v > lambda) {
                lambda = v;
                r = i;
            }
        }
        const Real absakk = std::abs(W(k, k));

        // Bunch-Kaufman pivot selection
        bool two_by_two = false;
        Int swap_row = k;
        if (lambda > 0.0 && absakk < alpha * lambda) {
            // sigma = max off-diagonal magnitude in column r of the trailing submatrix
            Real sigma = 0.0;
            for (Int i = k; i < n; ++i) {
                if (i != r)
                    sigma = std::max(sigma, std::abs(W(i, r)));
            }
            if (absakk / lambda >= alpha * (lambda / sigma)) {
                // 1x1 pivot with W(k,k)
            } else if (std::abs(W(r, r)) >= alpha * sigma) {
                swap_row = r; // 1x1 pivot with W(r,r)
            } else {
                two_by_two = true; // 2x2 pivot with rows k and r
            }
        }

        if (!two_by_two) {
            // ─── 1x1 pivot ──────────────────────────────────────────────────────
            symswap(k, swap_row);

            const Real d = W(k, k);
            if (!std::isfinite(d))
                throw std::runtime_error("BK: nonfinite pivot");
            m_factors.D.push_back(d);
            m_factors.block_info[static_cast< size_t >(k)] = 1;
            if (d > tol)
                ++m_factors.num_pos;
            else if (d < -tol)
                ++m_factors.num_neg;
            else
                ++m_factors.num_zero;

            // Save pivot column, overwrite it with multipliers L(i,k) = W(i,k) / d
            if constexpr (SparseUpdates) active.clear();
            for (Int i = k + 1; i < n; ++i) {
                c0[static_cast< size_t >(i)] = W(i, k);
                W(i, k) = d != Real(0) ? c0[static_cast<size_t>(i)] / d : Real(0);
                if constexpr (SparseUpdates)
                    if (c0[static_cast< size_t >(i)] != Real(0)) active.push_back(i);
            }

            // Schur complement: W(i,j) -= c0[i] * c0[j] / d, both triangles
            bool dense_update = true;
            if constexpr (SparseUpdates)
                dense_update = active.size() == static_cast< size_t >(n-k-1);
            if (dense_update) {
                for (Int j = k + 1; j < n; ++j) {
                    const Real s = W(j, k);
                    if (s == Real(0))
                        continue;
                    for (Int i = j; i < n; ++i) {
                        // Fuse subtraction with multiplication: the product can
                        // overflow even when the Schur entry remains representable.
                        W(i, j) = std::fma(-c0[static_cast< size_t >(i)], s, W(i, j));
                        if (i != j)
                            W(j, i) = W(i, j);
                    }
                }
            } else {
                for (size_t column = 0; column < active.size(); ++column) {
                    const Int j = active[column];
                    const Real multiplier = W(j,k);
                    if (multiplier == Real(0)) continue;
                    Real* const mirror = w.data()+static_cast< size_t >(j)*N;
                    for (size_t row = column; row < active.size(); ++row) {
                        const Int i = active[row];
                        Real& entry = w[static_cast< size_t >(i)*N+j];
                        entry = std::fma(-c0[static_cast< size_t >(i)], multiplier, entry);
                        if (i != j) mirror[i] = entry;
                    }
                }
            }

            ++k;
        } else {
            // ─── 2x2 pivot ──────────────────────────────────────────────────────
            symswap(k + 1, r);

            const Real d11 = W(k, k);
            const Real d21 = W(k + 1, k);
            const Real d22 = W(k + 1, k + 1);
            const BKScaledBlock2 block(d11, d21, d22);
            const Real det = block.determinant;
            if (!std::isfinite(det))
                throw std::runtime_error("BK: nonfinite 2x2 pivot");

            m_factors.D.push_back(d11);
            m_factors.D.push_back(d21);
            m_factors.D.push_back(d22);
            m_factors.block_info[static_cast< size_t >(k)] = 2;
            m_factors.block_info[static_cast< size_t >(k + 1)] = 0;

            // Inertia of the 2x2 block (BK 2x2 pivots have det < 0 by construction)
            if (det < 0) {
                ++m_factors.num_pos;
                ++m_factors.num_neg;
            } else if (det > 0) {
                if (block.a + block.c > 0)
                    m_factors.num_pos += 2;
                else
                    m_factors.num_neg += 2;
            } else {
                const Real trace = block.a + block.c;
                if (trace > tol) {
                    ++m_factors.num_pos;
                    ++m_factors.num_zero;
                } else if (trace < -tol) {
                    ++m_factors.num_neg;
                    ++m_factors.num_zero;
                } else {
                    m_factors.num_zero += 2;
                }
            }

            // Save pivot columns, overwrite them with multipliers
            // [mx;my] = inv([d11 d21; d21 d22]) * [c0; c1]
            if constexpr (SparseUpdates) active.clear();
            for (Int i = k + 2; i < n; ++i) {
                const Real b0 = W(i, k);
                const Real b1 = W(i, k + 1);
                c0[static_cast< size_t >(i)] = b0;
                c1[static_cast< size_t >(i)] = b1;
                const auto [x, y] = block.solve(b0, b1);
                mx[static_cast< size_t >(i)] = x;
                my[static_cast< size_t >(i)] = y;
                W(i, k) = x;
                W(i, k + 1) = y;
                if constexpr (SparseUpdates)
                    if (b0 != Real(0) || b1 != Real(0)) active.push_back(i);
            }

            // Schur complement: W(i,j) -= [mx_i my_i] * B * [mx_j; my_j]
            //                          = mx_i * c0[j] + my_i * c1[j]   (B * m_j = c_j)
            // Keep both hot loops local: outlining an entry update prevents
            // inlining in size-optimized consumers and penalizes dense inputs.
            bool dense_update = true;
            if constexpr (SparseUpdates)
                dense_update = active.size() == static_cast< size_t >(n-k-2);
            if (dense_update) {
                for (Int j = k + 2; j < n; ++j) {
                    for (Int i = j; i < n; ++i) {
                        const Real x = mx[static_cast<size_t>(i)];
                        const Real y = my[static_cast<size_t>(i)];
                        const Real a = c0[static_cast<size_t>(j)];
                        const Real b = c1[static_cast<size_t>(j)];
                        const Real original = W(i, j);
                        Real updated = std::fma(-x, a, std::fma(-y, b, original));
                        // A partial update may overflow before the other term
                        // cancels it. Retry exceptional cases with wider range.
                        if (!std::isfinite(updated))
                            updated = static_cast<Real>(
                                static_cast<long double>(original) -
                                static_cast<long double>(x) * a -
                                static_cast<long double>(y) * b);
                        W(i, j) = updated;
                        if (i != j)
                            W(j, i) = updated;
                    }
                }
            } else {
                for (size_t column = 0; column < active.size(); ++column) {
                    const Int j = active[column];
                    const Real a = c0[static_cast<size_t>(j)], b = c1[static_cast<size_t>(j)];
                    Real* const mirror = w.data()+static_cast< size_t >(j)*N;
                    for (size_t row = column; row < active.size(); ++row) {
                        const Int i = active[row];
                        const Real x = mx[static_cast<size_t>(i)];
                        const Real y = my[static_cast<size_t>(i)];
                        Real& entry = w[static_cast< size_t >(i)*N+j];
                        const Real original = entry;
                        Real updated = std::fma(-x, a, std::fma(-y, b, original));
                        if (!std::isfinite(updated))
                            updated = static_cast<Real>(
                                static_cast<long double>(original) -
                                static_cast<long double>(x) * a -
                                static_cast<long double>(y) * b);
                        entry = updated;
                        if (i != j) mirror[i] = updated;
                    }
                }
            }

            k += 2;
        }
    }

    // Extract L (strict lower triangle of w, multipliers) into CSC format.
    // For a 2x2 block starting at column k, L(k+1,k) = 0 (the pivot-block
    // entry left in w there is d21, not a multiplier), so start at k+2.
    m_factors.Lp.assign(N + 1, 0);
    m_factors.Li.clear();
    m_factors.Lx.clear();
    for (Int j = 0; j < n; ++j) {
        const Int first = (m_factors.block_info[static_cast< size_t >(j)] == 2) ? j + 2 : j + 1;
        for (Int i = first; i < n; ++i) {
            const Real v = W(i, j);
            if (v != Real(0)) {
                m_factors.Li.push_back(i);
                m_factors.Lx.push_back(v);
            }
        }
        m_factors.Lp[static_cast< size_t >(j + 1)] = static_cast< Int >(m_factors.Li.size());
    }

    m_factors.perm = std::move(perm);
    m_factors.factorized = true;
}

// ── Solve ────────────────────────────────────────────────────────────────────
inline std::vector< Real > BunchKaufmanLDLT::solveImpl(const std::vector< Real >& b) const {
    const Int n = m_factors.n;
    if (n == 0)
        return {};

    // Permute rhs: solve (P A P^T) y = P b, with (P b)[i] = b[perm[i]]
    std::vector< Real > x(static_cast< size_t >(n));
    linsys::permute_gather(n, m_factors.perm.data(), b.data(), x.data());

    // Forward substitution: L y = P b  (plain column sweep; L is unit lower
    // and 2x2 blocks contribute no entry at (k+1,k), so blocks need no special case)
    linsys::lsolve_unit(n, m_factors.Lp.data(), m_factors.Li.data(), m_factors.Lx.data(), x.data());

    // Block-diagonal solve: D z = y
    Int ptr = 0;
    for (Int k = 0; k < n;) {
        if (m_factors.block_info[static_cast< size_t >(k)] == 1) {
            const Real d = m_factors.D[static_cast< size_t >(ptr)];
            if (d == Real(0))
                throw std::runtime_error("BK: singular 1x1 pivot");
            x[static_cast<size_t>(k)] /= d;
            ptr += 1;
            k += 1;
        } else {
            // 2x2 block [d11 d21; d21 d22]
            const Real d11 = m_factors.D[static_cast< size_t >(ptr)];
            const Real d21 = m_factors.D[static_cast< size_t >(ptr + 1)];
            const Real d22 = m_factors.D[static_cast< size_t >(ptr + 2)];
            const BKScaledBlock2 block(d11, d21, d22);
            const Real b0 = x[static_cast< size_t >(k)];
            const Real b1 = x[static_cast< size_t >(k + 1)];
            const auto [solution0, solution1] = block.solve(b0, b1);
            x[static_cast<size_t>(k)] = solution0;
            x[static_cast<size_t>(k + 1)] = solution1;
            ptr += 3;
            k += 2;
        }
    }

    // Backward substitution: L^T x = z
    linsys::ltsolve_unit(n, m_factors.Lp.data(), m_factors.Li.data(), m_factors.Lx.data(),
                         x.data());

    // Un-permute: y = P x_true  →  x_true[perm[i]] = y[i]
    std::vector< Real > res(static_cast< size_t >(n));
    linsys::permute_scatter(n, m_factors.perm.data(), x.data(), res.data());
    return res;
}

} // namespace ldlt

#endif // LDLT_BK_H
