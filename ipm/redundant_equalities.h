#pragma once
#include <Eigen/Sparse>
#include <functional>
#include <unordered_map>
#include <vector>
#include "exact_product_sum.h"

namespace ipm_presolve {
// Hashes only propose matches. Exact binary64 cross products prove that the
// complete original rows (including RHS) differ by one nonzero scalar.
inline Eigen::VectorXi equality_representatives(const Eigen::SparseMatrix< double >& A,
                                               const Eigen::VectorXd& b,
                                               const Eigen::VectorXd& sense) {
    Eigen::VectorXi representative(A.rows());
    for (int i = 0; i < A.rows(); ++i) representative[i] = i;
    if ((sense.array() == 1.).count() < 2) return representative;
    const Eigen::SparseMatrix< double, Eigen::RowMajor > rows = A;
    using Iterator = Eigen::SparseMatrix< double, Eigen::RowMajor >::InnerIterator;
    std::unordered_map< size_t, std::vector< int > > buckets;
    auto advance = [](Iterator& it) { while (it && it.value() == 0.) ++it; };
    auto equal_product = [](double a, double b, double c, double d) {
        detail::ExactProductSum difference;
        difference.add_product(a, b);
        difference.add_product(-c, d);
        return difference.is_zero();
    };
    for (int i = 0; i < A.rows(); ++i) {
        representative[i] = i;
        if (sense[i] != 1.) continue;
        Iterator first(rows, i); advance(first);
        if (!first) continue; // Empty rows are handled by row-activity presolve.
        const double pivot = first.value();
        size_t hash = 0;
        auto mix = [&](size_t value) {
            hash ^= value + size_t(0x9e3779b9) + (hash << 6) + (hash >> 2);
        };
        for (Iterator it(rows, i); it; ++it)
            if (it.value() != 0.) {
                mix(std::hash< int >{}(it.col()));
                mix(std::hash< double >{}(it.value() / pivot));
            }
        mix(std::hash< double >{}(b[i] / pivot));
        auto& candidates = buckets[hash];
        for (int other : candidates) {
            Iterator left(rows, i), right(rows, other);
            advance(left); advance(right);
            const double other_pivot = right.value();
            bool same = equal_product(b[i], other_pivot, b[other], pivot);
            while (same && left && right) {
                same = left.col() == right.col() &&
                       equal_product(left.value(), other_pivot, right.value(), pivot);
                ++left; ++right; advance(left); advance(right);
            }
            if (same && !left && !right) {
                representative[i] = other;
                break;
            }
        }
        if (representative[i] == i) candidates.push_back(i);
    }
    return representative;
}
} // namespace ipm_presolve
