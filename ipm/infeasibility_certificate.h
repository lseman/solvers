#pragma once
#include <algorithm>
#include <cmath>
#include <Eigen/Sparse>
#include <limits>
#include <vector>
#include "exact_product_sum.h"

namespace ipm_presolve {
// Verify b^T y > support_[lower,upper](A^T y), with admissible row signs.
// Products and sums are enclosed outward; exact integer accumulation proves
// nullspace cancellation where infinite bounds require it.
inline bool verify_box_certificate(const Eigen::SparseMatrix< double >& A, const Eigen::VectorXd& b,
                                   const Eigen::VectorXd& lower, const Eigen::VectorXd& upper,
                                   const Eigen::VectorXd& sense, const Eigen::VectorXd& y) {
    if (y.size() != A.rows() || b.size() != A.rows() || sense.size() != A.rows() ||
        lower.size() != A.cols() || upper.size() != A.cols() || !y.allFinite())
        return false;
    const long double infinity = std::numeric_limits< long double >::infinity();
    long double rhs_lower = 0.;
    for (int i = 0; i < A.rows(); ++i) {
        if ((sense[i] == -1. && y[i] < 0.) || (sense[i] == 0. && y[i] > 0.))
            return false;
        if (y[i] != 0. && b[i] != 0.) {
            const long double product =
                std::nextafter(static_cast< long double >(b[i]) * y[i], -infinity);
            rhs_lower = std::nextafter(rhs_lower + product, -infinity);
        }
    }
    long double support_upper = 0.;
    bool nullspace = true;
    for (int j = 0; j < A.cols(); ++j) {
        long double g_lower = 0., g_upper = 0.;
        for (Eigen::SparseMatrix< double >::InnerIterator it(A, j); it; ++it) {
            if (it.value() == 0. || y[it.row()] == 0.)
                continue;
            const long double product = static_cast< long double >(it.value()) * y[it.row()];
            g_lower = std::nextafter(g_lower + std::nextafter(product, -infinity), -infinity);
            g_upper = std::nextafter(g_upper + std::nextafter(product, infinity), infinity);
        }
        if (g_lower == 0. && g_upper == 0.)
            continue;
        const bool needs_zero = !std::isfinite(g_lower) || !std::isfinite(g_upper) ||
                                (!std::isfinite(lower[j]) && g_lower < 0.) ||
                                (!std::isfinite(upper[j]) && g_upper > 0.);
        if (needs_zero || (g_lower <= 0. && g_upper >= 0.)) {
            detail::ExactProductSum exact;
            for (Eigen::SparseMatrix< double >::InnerIterator it(A, j); it; ++it)
                exact.add_product(it.value(), y[it.row()]);
            if (exact.is_zero())
                continue;
            if (needs_zero)
                return false;
        }
        nullspace = false;
        long double contribution = (g_lower <= 0. && g_upper >= 0.) ? 0. : -infinity;
        for (double bound : {lower[j], upper[j]}) {
            if (!std::isfinite(bound))
                continue;
            contribution = std::max(contribution, std::nextafter(g_lower * bound, infinity));
            contribution = std::max(contribution, std::nextafter(g_upper * bound, infinity));
        }
        if (!std::isfinite(contribution))
            return false;
        support_upper = std::nextafter(support_upper + contribution, infinity);
    }
    if (std::isfinite(rhs_lower) && std::isfinite(support_upper) && rhs_lower > support_upper)
        return true;
    // A zero gradient has zero box support, even with infinite bounds. Exact
    // RHS accumulation can prove a positive margin hidden by interval widths.
    if (nullspace) {
        detail::ExactProductSum exact_rhs;
        for (int i=0;i<b.size();++i) exact_rhs.add_product(b[i],y[i]);
        return exact_rhs.sign()==1;
    }
    return false;
}
// Try small integral multiplier reconstructions only when the candidate is
// already near the sign/nullspace restrictions imposed by infinite bounds.
// Approximate checks filter work; acceptance always uses the proof above.
inline Eigen::VectorXd
recover_box_certificate(const Eigen::SparseMatrix< double >& A, const Eigen::VectorXd& b,
                        const Eigen::VectorXd& lower, const Eigen::VectorXd& upper,
                        const Eigen::VectorXd& sense, const Eigen::VectorXd& candidate) {
    if (candidate.size() != A.rows() || b.size() != A.rows() || sense.size() != A.rows() ||
        lower.size() != A.cols() || upper.size() != A.cols() || !candidate.allFinite())
        return {};
    if (verify_box_certificate(A, b, lower, upper, sense, candidate))
        return candidate;
    bool has_infinite = false;
    for (int j = 0; j < A.cols(); ++j) {
        if (std::isfinite(lower[j]) && std::isfinite(upper[j]))
            continue;
        has_infinite = true;
        long double sum = 0., magnitude = 0.;
        for (Eigen::SparseMatrix< double >::InnerIterator it(A, j); it; ++it) {
            const long double term = static_cast< long double >(it.value()) * candidate[it.row()];
            sum += term;
            magnitude += std::abs(term);
        }
        if (!std::isfinite(sum) || !std::isfinite(magnitude))
            return {};
        const long double margin = 1e-5L * magnitude;
        if ((!std::isfinite(lower[j]) && sum < -margin) ||
            (!std::isfinite(upper[j]) && sum > margin))
            return {};
    }
    if (!has_infinite)
        return {};
    for (int denominator = 1; denominator <= 32; ++denominator) {
        Eigen::VectorXd rounded =
            candidate.unaryExpr([&](double value) { return std::round(value * denominator); });
        if (verify_box_certificate(A, b, lower, upper, sense, rounded))
            return rounded;
    }
    return {};
}

} // namespace ipm_presolve
