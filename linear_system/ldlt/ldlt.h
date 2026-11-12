/*
 * ldlt_standalone.h — Eigen-free sparse simplicial LDLᵀ factorization
 *
 * A custom sparse LDL^T solver using only std::vector + std algorithms.
 * Same algorithm as the Eigen-backed CustomSimplicialLDLT, but with zero
 * external dependencies.
 *
 * API mirrors the Eigen version for drop-in replacement:
 *   SparseCSC<Scalar,Index>  — compressed sparse column (upper, lower, or full symmetric)
 *   Ordering<int>            — perm/iperm
 *   SimplicialLDLT<Scalar,Index> — solver class
 *
 * Supports:
 *   - Left-looking sparse LDL^T factorization
 *   - AMD or natural ordering
 *   - Diagonal regularization for near-singular pivots
 *   - Diagonal shifting for indefinite systems
 */

#ifndef LDLT_STANDALONE_H
#define LDLT_STANDALONE_H

// GCC 16 <cstring> bug fix: <string.h> must be the very first include so
// that ::memchr, ::memcpy etc. are in the global namespace before <cstring>
// does 'using ::memchr;'.
#include <string.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "../common/ordering.h"
#include "../common/sparse_csc.h"
#include "../common/symbolic_ldlt.h"
#include "../common/symmetric_csc.h"
#include "../common/trisolve.h"
#include "../simd/ldlt_simd.h"

namespace ldlt {

// Shared components (see linear_system/common/):
//   SparseCSC — column-compressed sparse storage
//   Ordering  — perm/iperm pair; linsys::amd_ordering for AMD
using linsys::Ordering;
using linsys::SparseCSC;

// ===== SimplicialLDLT solver =============================================

template < typename Scalar = double, typename Index = int32_t > struct LDLFactors {
    std::vector< Index > Lp;  // size n+1
    std::vector< Index > Li;  // size nnz(L)
    std::vector< Scalar > Lx; // size nnz(L)
    std::vector< Scalar > Dinv; // cached reciprocal pivots
    std::vector< Scalar > D;  // size n
    Index n = 0;
    Index perturbed_pivots = 0;
    Scalar min_abs_pivot = Scalar{0};
    bool factorized = false;
    enum Info { Success = 0, NumericalIssue = 1, NotInitialized = 2 };
    Info info_val = NotInitialized;
};

/// Left-looking sparse simplicial LDL^T with AMD or natural ordering.
///
/// Usage:
///   SimplicialLDLT<double,int> solver;
///   solver.compute(A_csc);
///   auto x = solver.solve(b);
template < typename Scalar = double, typename Index = int32_t > class SimplicialLDLT {
  public:
    using MatrixType = SparseCSC< Scalar, Index >;
    using RealScalar = Scalar;
    static_assert(std::floating_point< Scalar > && std::signed_integral< Index >,
                  "SimplicialLDLT requires real floating-point values and signed indices");

    SimplicialLDLT() : m_size(0), m_info(LDLFactors< Scalar, Index >::NotInitialized) {
        m_regularization = RealScalar(1e-12);
    }

    /// Construct and compute immediately.
    explicit SimplicialLDLT(const MatrixType& a)
        : m_size(0), m_info(LDLFactors< Scalar, Index >::NotInitialized) {
        m_regularization = RealScalar(1e-12);
        compute(a);
    }

    void reset() {
        clearFactorization();
        m_regularization = RealScalar(1e-12);
        m_shiftOffset = Scalar(0);
        m_shiftScale = Scalar(1);
    }

    // Preserve numerical configuration when bindings invalidate old factors.
    void clearFactorization() {
        m_size = 0;
        m_factors = {};
        m_prepared = {};
        m_layoutReady = false;
        m_ordering = {};
        m_symbolic.reset();
        m_info = LDLFactors< Scalar, Index >::NotInitialized;
        m_numPerturbedPivots = 0;
        m_minAbsPivot = Scalar(0);
        m_factorized = false;
        m_patternAnalyzed = false;
    }

    void compute(const MatrixType& a) {
        analyzePattern(a);
        factorize(a);
    }

    std::shared_ptr< const linsys::SymbolicLDLT >
    analyzeSymbolic(const MatrixType& a) {
        analyzePattern(a);
        return m_symbolic;
    }

    void factorizeMatrix(const MatrixType& a) {
        m_factorized = false;
        m_factors.factorized = false;
        m_info = LDLFactors< Scalar, Index >::NumericalIssue;
        m_factors.info_val = LDLFactors< Scalar, Index >::NumericalIssue;
        linsys::validate_csc(a);
        if (!m_patternAnalyzed || m_size != static_cast< Index >(a.n) || !m_symbolic ||
            (!m_prepared.matches(a) &&
             linsys::symmetric_pattern_hash(a) != m_symbolic->m_pattern_hash)) {
            analyzePattern(a);
        }
        factorize(a);
    }

    void refactorizeSamePattern(const MatrixType& a) {
        m_factorized = false;
        m_factors.factorized = false;
        m_info = LDLFactors< Scalar, Index >::NumericalIssue;
        m_factors.info_val = LDLFactors< Scalar, Index >::NumericalIssue;
        linsys::validate_csc(a);
        if (m_patternAnalyzed && m_size == 0 && a.n == 0) {
            factorize(a);
            return;
        }
        if (!m_patternAnalyzed || !m_symbolic || m_size != static_cast< Index >(a.n) ||
            (!m_prepared.matches(a) &&
             linsys::symmetric_pattern_hash(a) != m_symbolic->m_pattern_hash))
            throw std::invalid_argument("ldlt: refactorization pattern mismatch");
        factorize(a);
    }

    std::shared_ptr< const linsys::SymbolicLDLT > symbolic() const {
        return m_symbolic;
    }

    void setSymbolic(std::shared_ptr< const linsys::SymbolicLDLT > symbolic) {
        if (!symbolic || symbolic->m_n <= 0)
            throw std::invalid_argument("ldlt: invalid symbolic analysis");
        if (symbolic->m_backend != linsys::SymbolicLDLT::Backend::Simplicial)
            throw std::invalid_argument("ldlt: symbolic backend is not simplicial");
        m_prepared = {};
        m_layoutReady = false;
        m_symbolic = std::move(symbolic);
        m_size = static_cast< Index >(m_symbolic->m_n);
        m_ordering = Ordering< Index >::from_perm(
            std::vector< Index >(m_symbolic->m_perm.begin(),
                                 m_symbolic->m_perm.end()));
        m_patternAnalyzed = true;
        m_factorized = false;
        m_factors = LDLFactors< Scalar, Index >{};
        m_info = LDLFactors< Scalar, Index >::Success;
    }

    void factorizeWithSymbolic(
        const MatrixType& a,
        std::shared_ptr< const linsys::SymbolicLDLT > symbolic) {
        m_factorized = false;
        m_factors.factorized = false;
        m_info = LDLFactors< Scalar, Index >::NumericalIssue;
        m_factors.info_val = LDLFactors< Scalar, Index >::NumericalIssue;
        linsys::validate_csc(a);
        if (!symbolic || a.n != static_cast< Index >(symbolic->m_n) ||
            (!(symbolic == m_symbolic && m_prepared.matches(a)) &&
             linsys::symmetric_pattern_hash(a) != symbolic->m_pattern_hash))
            throw std::invalid_argument("ldlt: symbolic pattern mismatch");
        if (symbolic != m_symbolic)
            setSymbolic(std::move(symbolic));
        factorize(a);
    }

    /// Solve Ax = b given already computed factorization.
    std::vector< Scalar > solve(const std::vector< Scalar >& b) const {
        if (!m_factorized) {
            throw std::runtime_error("ldlt: solver is not factorized");
        }
        if (static_cast< Index >(b.size()) != m_size) {
            throw std::invalid_argument("ldlt: rhs size mismatch");
        }
        return solveImpl(b);
    }

    /// Allocation-free solve. Workspace must contain n elements and must not
    /// overlap rhs or output. rhs and output may alias (in-place solve).
    void solveInto(std::span< const Scalar > rhs, std::span< Scalar > output,
                   std::span< Scalar > workspace) const {
        if (!m_factorized)
            throw std::runtime_error("ldlt: solver is not factorized");
        const size_t n = static_cast< size_t >(m_size);
        if (rhs.size() != n || output.size() != n || workspace.size() != n)
            throw std::invalid_argument("ldlt: solve buffer size mismatch");
        for (Scalar value : rhs)
            if (!std::isfinite(value))
                throw std::invalid_argument("ldlt: rhs must be finite");
        if (n == 0)
            return;
        linsys::permute_gather(m_size, m_ordering.iperm.data(), rhs.data(), workspace.data());
        linsys::lsolve_unit(m_size, m_factors.Lp.data(), m_factors.Li.data(), m_factors.Lx.data(),
                            workspace.data());
        for (size_t k = 0; k < n; ++k)
            workspace[k] = m_factors.Dinv[k] != Scalar(0) ? workspace[k] * m_factors.Dinv[k]
                                                          : workspace[k] / m_factors.D[k];
        linsys::ltsolve_unit(m_size, m_factors.Lp.data(), m_factors.Li.data(), m_factors.Lx.data(),
                             workspace.data());
        linsys::permute_scatter(m_size, m_ordering.iperm.data(), workspace.data(), output.data());
        for (Scalar value : output)
            if (!std::isfinite(value))
                throw std::runtime_error("ldlt: nonfinite solution");
    }

    const LDLFactors< Scalar, Index >& factors() const {
        return m_factors;
    }
    Index size() const {
        return m_size;
    }
    Index info() const {
        return m_info;
    }
    bool isFactorized() const {
        return m_factorized;
    }
    Index nonZerosL() const {
        return static_cast< Index >(m_factors.Li.size());
    }
    Index perturbedPivots() const {
        return m_factors.perturbed_pivots;
    }
    Index numPerturbedPivots() const {
        return perturbedPivots();
    }
    RealScalar minAbsPivot() const {
        return m_factors.min_abs_pivot;
    }

    void setRegularization(RealScalar eps) {
        m_regularization = std::max(eps, RealScalar(0));
    }

    void setShift(Scalar offset, Scalar scale = Scalar(1)) {
        m_shiftOffset = offset;
        m_shiftScale = scale;
    }

    const Ordering< Index >& permutation() const {
        return m_ordering;
    }

  private:
    // ===== Pattern analysis: compute ordering =====

    void analyzePattern(const MatrixType& a) {
        clearFactorization();
        linsys::validate_csc(a);
        for (Scalar value : a.Ax)
            if (!std::isfinite(value))
                throw std::invalid_argument("ldlt: matrix entries must be finite");
        if (a.n == 0) {
            m_patternAnalyzed = true;
            m_info = LDLFactors< Scalar, Index >::Success;
            m_factors.info_val = LDLFactors< Scalar, Index >::Success;
            return;
        }
        m_size = static_cast< Index >(a.n);
        m_symbolic = linsys::SymbolicLDLTBuilder::analyzeSimplicial(a);
        m_ordering = Ordering< Index >::from_perm(
            std::vector< Index >(m_symbolic->m_perm.begin(),
                                 m_symbolic->m_perm.end()));

        m_patternAnalyzed = true;
        m_factorized = false;
        m_info = LDLFactors< Scalar, Index >::Success;
    }

    // ===== Numeric factorization: left-looking sparse LDL^T =

    void factorize(const MatrixType& a) {
        if (!m_patternAnalyzed || m_size != static_cast< Index >(a.n)) {
            analyzePattern(a);
        }
        if (!m_patternAnalyzed)
            return;
        if (m_size == 0) {
            m_factorized = m_factors.factorized = true;
            m_info = m_factors.info_val = LDLFactors< Scalar, Index >::Success;
            return;
        }

        m_factorized = false;
        m_factors.factorized = false;
        m_info = LDLFactors< Scalar, Index >::NumericalIssue;
        m_factors.info_val = LDLFactors<Scalar, Index>::NumericalIssue;
        if (!m_prepared.matches(a))
            m_prepared.prepare(a, m_ordering.perm);
        else
            m_prepared.updateValues(a);
        if (!m_layoutReady)
            prepareFactorLayout();

        const auto& matrix = m_prepared.matrix();
        std::fill(m_numericWorkspace.begin(), m_numericWorkspace.end(), Scalar(0));
        m_numPerturbedPivots = 0;
        m_minAbsPivot = std::numeric_limits< Scalar >::infinity();
        m_factors.perturbed_pivots = 0;
        m_factors.min_abs_pivot = m_minAbsPivot;
        m_factors.n = m_size;
        m_factors.info_val = LDLFactors< Scalar, Index >::NumericalIssue;
        for (Index k = 0; k < m_size; ++k) {
            for (Index p = matrix.Ap[k]; p < matrix.Ap[k + 1]; ++p)
                m_numericWorkspace[matrix.Ai[p]] = matrix.Ax[p];
            for (const auto& [j, offset] : m_contributors[k]) {
                const Scalar alpha = m_factors.D[j] * m_factors.Lx[offset];
                for (Index p = offset; p < m_factors.Lp[j + 1]; ++p)
                    m_numericWorkspace[m_factors.Li[p]] -= m_factors.Lx[p] * alpha;
            }
            Scalar d = m_numericWorkspace[k] * m_shiftScale + m_shiftOffset;
            if (!std::isfinite(d))
                return;
            d = regularizedPivot(d);
            m_factors.min_abs_pivot = m_minAbsPivot;
            m_factors.perturbed_pivots = m_numPerturbedPivots;
            m_numericWorkspace[k] = Scalar(0);
            m_factors.D[k] = d;
            if (d == Scalar(0) || !std::isfinite(d))
                return;
            const Scalar reciprocal = Scalar(1) / d;
            m_factors.Dinv[k] = std::isfinite(reciprocal) ? reciprocal : Scalar(0);
            for (Index p = m_factors.Lp[k]; p < m_factors.Lp[k + 1]; ++p) {
                const Index row = m_factors.Li[p];
                m_factors.Lx[p] = m_numericWorkspace[row] / d;
                m_numericWorkspace[row] = Scalar(0);
                if (!std::isfinite(m_factors.Lx[p]))
                    return;
            }
        }
        m_factors.perturbed_pivots = m_numPerturbedPivots;
        m_factors.min_abs_pivot = m_minAbsPivot;
        m_factors.info_val = LDLFactors< Scalar, Index >::Success;
        m_info = m_factors.info_val;
        m_factors.factorized = true;
        m_factorized = true;
    }

    // Symbolic fill is discovered once. Structural zeros remain in L so a
    // later numeric update can turn a cancelled entry into a nonzero.
    void prepareFactorLayout() {
        const auto& a = m_prepared.matrix();
        std::vector< std::vector< Index > > columns(static_cast< size_t >(m_size));
        std::vector< std::vector< Index > > previous(static_cast< size_t >(m_size));
        std::vector< Index > merged;
        for (Index k = 0; k < m_size; ++k) {
            auto& rows = columns[k];
            for (Index p = a.Ap[k]; p < a.Ap[k + 1]; ++p)
                if (a.Ai[p] > k)
                    rows.push_back(a.Ai[p]);
            for (Index j : previous[k]) {
                const auto& source = columns[j];
                const auto begin = std::upper_bound(source.begin(), source.end(), k);
                merged.clear();
                std::set_union(rows.begin(), rows.end(), begin, source.end(),
                               std::back_inserter(merged));
                rows.swap(merged);
            }
            for (Index row : rows)
                previous[row].push_back(k);
        }
        m_factors.Lp.assign(static_cast< size_t >(m_size) + 1, 0);
        m_factors.Li.clear();
        m_contributors.clear();
        m_contributors.resize(static_cast< size_t >(m_size));
        for (Index j = 0; j < m_size; ++j) {
            if (columns[j].size() >
                static_cast< size_t >(std::numeric_limits< Index >::max()) - m_factors.Li.size())
                throw std::overflow_error("ldlt: factor exceeds index capacity");
            for (Index row : columns[j]) {
                const Index offset = static_cast< Index >(m_factors.Li.size());
                m_factors.Li.push_back(row);
                m_contributors[row].emplace_back(j, offset);
            }
            m_factors.Lp[j + 1] = static_cast< Index >(m_factors.Li.size());
        }
        m_factors.Lx.resize(m_factors.Li.size());
        m_factors.D.resize(static_cast< size_t >(m_size));
        m_factors.Dinv.resize(static_cast< size_t >(m_size));
        m_numericWorkspace.resize(static_cast< size_t >(m_size));
        m_layoutReady = true;
    }

    std::vector< Scalar > solveImpl(const std::vector< Scalar >& b) const {
        std::vector< Scalar > result(b.size()), workspace(b.size());
        solveInto(b, result, workspace);
        return result;
    }

    // ===== Helpers =======================================================

    Scalar regularizedPivot(Scalar d) {
        RealScalar absd = std::abs(d);
        m_minAbsPivot = std::min(m_minAbsPivot, absd);
        if (absd >= m_regularization || m_regularization == RealScalar(0)) {
            return d;
        }
        m_numPerturbedPivots++;
        if (d < RealScalar(0)) {
            return Scalar(-m_regularization);
        }
        return Scalar(m_regularization);
    }

    // ===== State ========================================================

    Index m_size = 0;
    LDLFactors< Scalar, Index > m_factors;
    Ordering< Index > m_ordering;
    std::shared_ptr< const linsys::SymbolicLDLT > m_symbolic;
    linsys::PreparedSymmetricCSC< Scalar, Index > m_prepared;
    std::vector< std::vector< std::pair< Index, Index > > > m_contributors;
    std::vector< Scalar > m_numericWorkspace;
    bool m_layoutReady = false;
    bool m_patternAnalyzed = false;
    bool m_factorized = false;
    Index m_info = LDLFactors< Scalar, Index >::NotInitialized;

    Index m_numPerturbedPivots = 0;
    RealScalar m_minAbsPivot = RealScalar(0);
    RealScalar m_regularization = RealScalar(1e-12);
    Scalar m_shiftOffset = Scalar(0);
    Scalar m_shiftScale = Scalar(1);
};

} // namespace ldlt

#endif // LDLT_STANDALONE_H
