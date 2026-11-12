#pragma once

#include <cmath>
#include <numeric>
#include <span>
#include "sparse_csc.h"

namespace linsys {

/// Prepared canonical lower CSC in permuted coordinates. Duplicates are summed
/// within each triangle; full storage requires matching mirrored sums. The
/// cached scatter map is valid only for the exact input Ap/Ai layout.
template < std::floating_point Scalar, std::signed_integral Index > class PreparedSymmetricCSC {
  public:
    bool matches(const SparseCSC< Scalar, Index >& a) const {
        return m_ready && a.n == m_matrix.n && a.Ap == m_inputAp && a.Ai == m_inputAi &&
               a.Ax.size() == m_inputAi.size();
    }

    void prepare(const SparseCSC< Scalar, Index >& a, std::span< const Index > old_to_new = {},
                 SymmetricStorage storage = SymmetricStorage::AutoDetect) {
        m_ready = false;
        validate_csc(a);
        if (!old_to_new.empty()) {
            if (old_to_new.size() != static_cast< size_t >(a.n))
                throw std::invalid_argument("linsys: permutation size mismatch");
            std::vector< bool > seen(static_cast< size_t >(a.n), false);
            for (Index p : old_to_new) {
                if (p < 0 || p >= a.n || seen[static_cast< size_t >(p)])
                    throw std::invalid_argument("linsys: invalid permutation");
                seen[static_cast< size_t >(p)] = true;
            }
        }
        struct Entry {
            Index col, row, source;
            int8_t triangle;
        };
        std::vector< Entry > entries;
        entries.reserve(a.Ai.size());
        bool upper = false, lower = false;
        m_triangle.resize(a.Ai.size());
        for (Index j = 0; j < a.n; ++j) {
            const Index pj = old_to_new.empty() ? j : old_to_new[j];
            for (Index p = a.Ap[j]; p < a.Ap[j + 1]; ++p) {
                const Index i = a.Ai[p];
                const Index pi = old_to_new.empty() ? i : old_to_new[i];
                const int8_t triangle = i < j ? -1 : (i > j ? 1 : 0);
                upper |= triangle < 0;
                lower |= triangle > 0;
                m_triangle[p] = triangle;
                entries.push_back({std::min(pi, pj), std::max(pi, pj), p, triangle});
            }
        }
        if (storage == SymmetricStorage::AutoDetect)
            storage = upper && lower ? SymmetricStorage::FullSymmetric
                                     : (lower ? SymmetricStorage::Lower : SymmetricStorage::Upper);
        if ((storage == SymmetricStorage::Upper && lower) ||
            (storage == SymmetricStorage::Lower && upper))
            throw std::invalid_argument("linsys: entry outside declared triangle");
        std::sort(entries.begin(), entries.end(), [](const Entry& x, const Entry& y) {
            return std::pair{x.col, x.row} < std::pair{y.col, y.row};
        });
        m_matrix = {};
        m_matrix.n = a.n;
        m_matrix.Ap.assign(static_cast< size_t >(a.n) + 1, 0);
        m_destination.resize(a.Ai.size());
        for (size_t pos = 0; pos < entries.size();) {
            const auto first = entries[pos];
            const Index dest = static_cast< Index >(m_matrix.Ai.size());
            bool has_upper = false, has_lower = false;
            do {
                const auto e = entries[pos++];
                m_destination[e.source] = dest;
                has_upper |= e.triangle < 0;
                has_lower |= e.triangle > 0;
            } while (pos < entries.size() && entries[pos].col == first.col &&
                     entries[pos].row == first.row);
            if (storage == SymmetricStorage::FullSymmetric && first.row != first.col &&
                (!has_upper || !has_lower))
                throw std::invalid_argument("linsys: full storage is missing a mirror");
            m_matrix.Ai.push_back(first.row);
            ++m_matrix.Ap[static_cast< size_t >(first.col) + 1];
        }
        for (Index j = 0; j < a.n; ++j)
            m_matrix.Ap[j + 1] += m_matrix.Ap[j];
        m_matrix.Ax.resize(m_matrix.Ai.size());
        m_upper.resize(m_matrix.Ai.size());
        m_lower.resize(m_matrix.Ai.size());
        m_storage = storage;
        m_inputAp = a.Ap;
        m_inputAi = a.Ai;
        m_ready = true;
        updateValues(a);
    }

    /// No allocation or sorting for an unchanged encoding of the input pattern.
    void updateValues(const SparseCSC< Scalar, Index >& a) {
        if (!matches(a))
            throw std::invalid_argument("linsys: prepared CSC pattern mismatch");
        std::fill(m_matrix.Ax.begin(), m_matrix.Ax.end(), Scalar(0));
        std::fill(m_upper.begin(), m_upper.end(), Scalar(0));
        std::fill(m_lower.begin(), m_lower.end(), Scalar(0));
        for (size_t p = 0; p < a.Ax.size(); ++p) {
            const auto dest = static_cast< size_t >(m_destination[p]);
            if (!std::isfinite(a.Ax[p]))
                throw std::invalid_argument("linsys: nonfinite matrix value");
            if (m_triangle[p] < 0)
                m_upper[dest] += a.Ax[p];
            else if (m_triangle[p] > 0)
                m_lower[dest] += a.Ax[p];
            else
                m_matrix.Ax[dest] += a.Ax[p];
        }
        for (Index j = 0; j < a.n; ++j) {
            for (Index p = m_matrix.Ap[j]; p < m_matrix.Ap[j + 1]; ++p) {
                if (!std::isfinite(m_matrix.Ax[p]) || !std::isfinite(m_upper[p]) ||
                    !std::isfinite(m_lower[p]))
                    throw std::invalid_argument("linsys: duplicate sum overflow");
                if (m_matrix.Ai[p] == j)
                    continue;
                if (m_storage == SymmetricStorage::FullSymmetric) {
                    const Scalar scale =
                        std::max({Scalar(1), std::abs(m_upper[p]), std::abs(m_lower[p])});
                    if (std::abs(m_upper[p] - m_lower[p]) >
                        Scalar(32) * std::numeric_limits< Scalar >::epsilon() * scale)
                        throw std::invalid_argument("linsys: inconsistent mirrored sums");
                    m_matrix.Ax[p] = std::midpoint(m_upper[p], m_lower[p]);
                } else {
                    m_matrix.Ax[p] = m_storage == SymmetricStorage::Upper ? m_upper[p] : m_lower[p];
                }
            }
        }
    }

    const SparseCSC< Scalar, Index >& matrix() const {
        return m_matrix;
    }

  private:
    bool m_ready = false;
    SymmetricStorage m_storage = SymmetricStorage::Upper;
    SparseCSC< Scalar, Index > m_matrix;
    std::vector< Index > m_inputAp, m_inputAi, m_destination;
    std::vector< int8_t > m_triangle;
    std::vector< Scalar > m_upper, m_lower;
};

} // namespace linsys
