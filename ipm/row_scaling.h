#pragma once
#include <algorithm>
#include <cmath>
#include <Eigen/Sparse>

namespace ipm_presolve {
// Inputs are finite. Return positive dyadic row divisors that preserve every
// binary64 coefficient and RHS exactly, retaining original units if needed.
inline Eigen::VectorXd exact_row_divisors(const Eigen::SparseMatrix< double >& A,
                                          const Eigen::VectorXd& b) {
    Eigen::VectorXd row_divisor = Eigen::VectorXd::Zero(A.rows());
    for (int j = 0; j < A.outerSize(); ++j)
        for (Eigen::SparseMatrix< double >::InnerIterator it(A, j); it; ++it)
            row_divisor[it.row()] = std::max(row_divisor[it.row()], std::abs(it.value()));
    for (int i = 0; i < row_divisor.size(); ++i) {
        // Dyadic scaling changes exponents without rounding significands.
        // The row maximum lies in [divisor, 2*divisor) for nonzero rows.
        row_divisor[i] = row_divisor[i] == 0. ? 1. : std::scalbn(1., std::ilogb(row_divisor[i]));
        const double scaled_rhs = b[i] / row_divisor[i];
        if (!std::isfinite(scaled_rhs) || scaled_rhs * row_divisor[i] != b[i])
            row_divisor[i] = 1.;
    }
    // Reject even partial subnormal rounding: every division must be exact,
    // so a later bound shift cannot amplify coefficient rounding errors.
    for (int j = 0; j < A.outerSize(); ++j)
        for (Eigen::SparseMatrix< double >::InnerIterator it(A, j); it; ++it) {
            const double value = it.value() / row_divisor[it.row()];
            if (!std::isfinite(value) || value * row_divisor[it.row()] != it.value())
                row_divisor[it.row()] = 1.;
        }
    return row_divisor;
}
} // namespace ipm_presolve
