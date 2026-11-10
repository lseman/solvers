#pragma once
#include <algorithm>
#include <cmath>
#include <Eigen/Sparse>
#include "exact_product_sum.h"

namespace ipm_presolve {
inline bool original_row_feasible(const Eigen::SparseMatrix< double, Eigen::RowMajor >& A,
                                  int i, const Eigen::VectorXd& b, const Eigen::VectorXd& lower,
                                  const Eigen::VectorXd& upper, const Eigen::VectorXd& sense,
                                  const Eigen::VectorXd& x, double tolerance) {
    detail::ExactProductSum residual, effective_rhs;
    residual.add_product(-b[i], 1.);
    effective_rhs.add_product(b[i], 1.);
    double active_norm = 0.;
    for (Eigen::SparseMatrix< double, Eigen::RowMajor >::InnerIterator it(A, i); it; ++it) {
        residual.add_product(it.value(), x[it.col()]);
        if (lower[it.col()] == upper[it.col()])
            effective_rhs.add_product(-it.value(), lower[it.col()]);
        else
            active_norm = std::max(active_norm, std::abs(it.value()));
    }
    const auto sign = residual.sign();
    if (sign == 0 || (sense[i] == -1. && sign == 1) || (sense[i] == 0. && sign == -1))
        return true;
    const int exponent = active_norm > 0. ? std::ilogb(active_norm) : 0;
    const double violation = std::abs(residual.rounded(-exponent));
    const double rhs = std::abs(effective_rhs.rounded(-exponent));
    if (!std::isfinite(violation) || !std::isfinite(rhs) ||
        violation / (1.L + static_cast< long double >(rhs)) > tolerance)
        return false;
    // Coefficient normalization must not enlarge the absolute tolerance in
    // the caller's row units. Retain the stricter normalized check above
    // for small coefficients, and enforce the original-unit check as well.
    const double original_violation = std::abs(residual.rounded());
    const double original_rhs = std::min(std::abs(b[i]), std::abs(effective_rhs.rounded()));
    const long double relative = std::isfinite(original_violation) && std::isfinite(original_rhs)
        ? original_violation / (1.L + static_cast< long double >(original_rhs))
        : violation / (std::scalbn(1.L, -exponent) +
                       std::scalbn(static_cast< long double >(original_rhs), -exponent));
    if (!std::isfinite(relative) || relative > tolerance)
        return false;
    return true;
}

// Validate recovered coordinates in original row units. Fixed contributions
// are removed from the residual's reference scale so they cannot hide errors.
inline bool original_primal_feasible(const Eigen::SparseMatrix< double, Eigen::RowMajor >& A,
                                     const Eigen::VectorXd& b, const Eigen::VectorXd& lower,
                                     const Eigen::VectorXd& upper, const Eigen::VectorXd& sense,
                                     const Eigen::VectorXd& x, double tolerance) {
    if (!x.allFinite())
        return false;
    for (int j = 0; j < x.size(); ++j) {
        if (std::isfinite(lower[j]) &&
            (static_cast< long double >(lower[j]) - x[j]) /
                    (1.L + std::abs(static_cast< long double >(lower[j]))) >
                tolerance)
            return false;
        if (std::isfinite(upper[j]) &&
            (static_cast< long double >(x[j]) - upper[j]) /
                    (1.L + std::abs(static_cast< long double >(upper[j]))) >
                tolerance)
            return false;
    }
    for (int i = 0; i < A.rows(); ++i)
        if (!original_row_feasible(A, i, b, lower, upper, sense, x, tolerance))
            return false;
    return true;
}
} // namespace ipm_presolve
