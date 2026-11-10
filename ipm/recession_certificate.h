#pragma once
#include <cmath>
#include <Eigen/Sparse>
#include <limits>
#include "exact_product_sum.h"

namespace ipm_presolve {
// A recession certificate proves dual infeasibility: c^T d < 0, admissible
// bound directions, and A*d in the recession cone of the original rows.
// It does not by itself establish primal feasibility.
inline bool verify_recession_certificate(const Eigen::SparseMatrix< double, Eigen::RowMajor >& A,
                                         const Eigen::VectorXd& c, const Eigen::VectorXd& lower,
                                         const Eigen::VectorXd& upper, const Eigen::VectorXd& sense,
                                         const Eigen::VectorXd& direction) {
    if (direction.size() != A.cols() || c.size() != A.cols() || lower.size() != A.cols() ||
        upper.size() != A.cols() || sense.size() != A.rows() || !direction.allFinite() ||
        !c.allFinite())
        return false;
    const long double infinity = std::numeric_limits< long double >::infinity();
    long double cost_upper = 0.;
    for (int j = 0; j < A.cols(); ++j) {
        if (std::isnan(lower[j]) || std::isnan(upper[j]) || lower[j] > upper[j] ||
            lower[j] == infinity || upper[j] == -infinity ||
            (std::isfinite(lower[j]) && direction[j] < 0.) ||
            (std::isfinite(upper[j]) && direction[j] > 0.))
            return false;
        if (c[j] != 0. && direction[j] != 0.) {
            const long double product = static_cast< long double >(c[j]) * direction[j];
            cost_upper = std::nextafter(cost_upper + std::nextafter(product, infinity), infinity);
        }
    }
    if (!std::isfinite(cost_upper) || cost_upper >= 0.)
        return false;
    for (int i = 0; i < A.rows(); ++i) {
        if (sense[i] != -1. && sense[i] != 0. && sense[i] != 1.)
            return false;
        long double row_lower = 0., row_upper = 0.;
        for (Eigen::SparseMatrix< double, Eigen::RowMajor >::InnerIterator it(A, i); it; ++it) {
            if (!std::isfinite(it.value()))
                return false;
            if (it.value() == 0. || direction[it.col()] == 0.)
                continue;
            const long double product =
                static_cast< long double >(it.value()) * direction[it.col()];
            row_lower = std::nextafter(row_lower + std::nextafter(product, -infinity), -infinity);
            row_upper = std::nextafter(row_upper + std::nextafter(product, infinity), infinity);
        }
        if ((sense[i] == -1. && row_lower >= 0.) || (sense[i] == 0. && row_upper <= 0.) ||
            (sense[i] == 1. && row_lower == 0. && row_upper == 0.))
            continue;
        detail::ExactProductSum exact;
        for (Eigen::SparseMatrix< double, Eigen::RowMajor >::InnerIterator it(A, i); it; ++it)
            exact.add_product(it.value(), direction[it.col()]);
        if (!exact.is_zero())
            return false;
    }
    return true;
}

inline Eigen::VectorXd
recover_recession_certificate(const Eigen::SparseMatrix< double >& A, const Eigen::VectorXd& c,
                              const Eigen::VectorXd& lower, const Eigen::VectorXd& upper,
                              const Eigen::VectorXd& sense, const Eigen::VectorXd& candidate) {
    if (candidate.size() != A.cols() || !candidate.allFinite())
        return {};
    // Skip sparse row conversion and reconstruction when no descent is visible.
    if (c.size() != candidate.size() ||
        !(c.cast< long double >().dot(candidate.cast< long double >()) < 0.))
        return {};
    const Eigen::SparseMatrix< double, Eigen::RowMajor > rows = A;
    if (verify_recession_certificate(rows, c, lower, upper, sense, candidate))
        return candidate;
    for (int denominator = 1; denominator <= 32; ++denominator) {
        const Eigen::VectorXd rounded =
            candidate.unaryExpr([&](double value) { return std::round(value * denominator); });
        if (verify_recession_certificate(rows, c, lower, upper, sense, rounded))
            return rounded;
    }
    // A two-entry row has an exact dyadic null direction [a1, -a0].
    // Unlike division by a pivot, this preserves exact cancellation even
    // when the stored coefficients' ratio is not a small rational number.
    // Bound the number of proposals to avoid quadratic work on large models.
    int proposals = 0;
    for (int i = 0; i < rows.rows() && proposals < 32; ++i) {
        int first = -1, second = -1;
        double a0 = 0., a1 = 0.;
        bool more = false;
        for (Eigen::SparseMatrix< double, Eigen::RowMajor >::InnerIterator it(rows, i); it; ++it) {
            if (it.value() == 0.)
                continue;
            if (first < 0) {
                first = it.col();
                a0 = it.value();
            } else if (second < 0) {
                second = it.col();
                a1 = it.value();
            } else {
                more = true;
                break;
            }
        }
        if (second < 0 || more)
            continue;
        ++proposals;
        Eigen::VectorXd pair = Eigen::VectorXd::Zero(A.cols());
        pair[first] = a1;
        pair[second] = -a0;
        if (verify_recession_certificate(rows, c, lower, upper, sense, pair))
            return pair;
        pair = -pair;
        if (verify_recession_certificate(rows, c, lower, upper, sense, pair))
            return pair;
    }
    return {};
}
} // namespace ipm_presolve
