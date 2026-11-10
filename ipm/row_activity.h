#pragma once
#include <cmath>
#include <Eigen/Sparse>
#include <limits>
#include <vector>
#include "exact_product_sum.h"

namespace ipm_presolve {
struct RowContradiction {
    int row = -1;
    double multiplier = 0.;
};

// Inputs have been validated: finite A/b, valid bounds, senses -1/0/1.
// Outward rounding encloses the exact box activity, avoiding false proofs
// caused by rounded products or cancellation at an attainable boundary.
inline RowContradiction row_bound_contradiction(const Eigen::SparseMatrix< double >& A,
                                                const Eigen::VectorXd& b,
                                                const Eigen::VectorXd& lower,
                                                const Eigen::VectorXd& upper,
                                                const Eigen::VectorXd& sense) {
    const long double infinity = std::numeric_limits< long double >::infinity();
    std::vector< long double > minimum(A.rows(), 0.), maximum(A.rows(), 0.);
    std::vector< long double > minimum_upper(A.rows(), 0.), maximum_lower(A.rows(), 0.);
    for (int j = 0; j < A.outerSize(); ++j)
        for (Eigen::SparseMatrix< double >::InnerIterator it(A, j); it; ++it) {
            if (it.value() == 0.)
                continue;
            const long double a = it.value();
            const long double lo = a > 0. ? lower[j] : upper[j];
            const long double hi = a > 0. ? upper[j] : lower[j];
            const long double low_product = a * lo, high_product = a * hi;
            minimum[it.row()] = std::nextafter(
                minimum[it.row()] + std::nextafter(low_product, -infinity), -infinity);
            minimum_upper[it.row()] = std::nextafter(
                minimum_upper[it.row()] + std::nextafter(low_product, infinity), infinity);
            maximum_lower[it.row()] = std::nextafter(
                maximum_lower[it.row()] + std::nextafter(high_product, -infinity), -infinity);
            maximum[it.row()] = std::nextafter(
                maximum[it.row()] + std::nextafter(high_product, infinity), infinity);
        }
    for (int i = 0; i < A.rows(); ++i) {
        const long double rhs = b[i];
        if (sense[i] != -1. && minimum[i] > rhs)
            return {i, -1.};
        if (sense[i] != 0. && maximum[i] < rhs)
            return {i, 1.};
    }
    // Only an endpoint interval overlapping the RHS can hide a contradiction.
    // Negated comparisons include indeterminate floating overflow/cancellation;
    // exact signs are still accepted only when every selected bound is finite.
    auto ambiguous_minimum = [&](int i) { return sense[i] != -1. && !(minimum_upper[i] <= b[i]); };
    auto ambiguous_maximum = [&](int i) { return sense[i] != 0. && !(maximum_lower[i] >= b[i]); };
    bool need_exact = false;
    for (int i = 0; i < A.rows(); ++i)
        if (ambiguous_minimum(i) || ambiguous_maximum(i))
            need_exact = true;
    if (need_exact) {
        const Eigen::SparseMatrix< double, Eigen::RowMajor > rows = A;
        for (int i = 0; i < A.rows(); ++i) {
            const bool check_min = ambiguous_minimum(i), check_max = ambiguous_maximum(i);
            if (!check_min && !check_max)
                continue;
            detail::ExactProductSum min_residual, max_residual;
            for (Eigen::SparseMatrix< double, Eigen::RowMajor >::InnerIterator it(rows, i); it;
                 ++it) {
                if (it.value() == 0.)
                    continue;
                const int j = it.col();
                const double low = it.value() > 0. ? lower[j] : upper[j];
                const double high = it.value() > 0. ? upper[j] : lower[j];
                if (check_min)
                    min_residual.add_product(it.value(), low);
                if (check_max)
                    max_residual.add_product(it.value(), high);
            }
            if (check_min) {
                min_residual.add_product(-b[i], 1.);
                if (min_residual.sign() == 1)
                    return {i, -1.};
            }
            if (check_max) {
                max_residual.add_product(-b[i], 1.);
                if (max_residual.sign() == -1)
                    return {i, 1.};
            }
        }
    }
    return {};
}
} // namespace ipm_presolve
