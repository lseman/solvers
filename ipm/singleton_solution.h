#pragma once
#include <cmath>
#include <Eigen/Sparse>
#include <optional>
#include <vector>
#include "exact_product_sum.h"
#include "separable_columns.h"

namespace ipm_presolve {
struct SingletonSolution {
    Eigen::VectorXd point, dual;
};

// Return only an exactly representable solution of a*x = rhs. Nearby floating
// proposals guide the search; exact binary-product comparisons decide it.
inline std::optional< double > exact_quotient(const detail::ExactProductSum& rhs, double a) {
    if (!std::isfinite(a) || a == 0.)
        return std::nullopt;
    const int exponent = std::ilogb(std::abs(a)) + 1;
    const double scaled_a = std::scalbn(a, -exponent);
    double candidate = rhs.rounded(-exponent) / scaled_a;
    for (int attempt = 0; attempt < 4 && std::isfinite(candidate); ++attempt) {
        auto residual = rhs;
        residual.add_product(-a, candidate);
        const auto sign = residual.sign();
        if (!sign)
            return std::nullopt;
        if (*sign == 0)
            return candidate;
        const bool increase = (*sign > 0) == (a > 0.);
        candidate =
            std::nextafter(candidate, increase ? std::numeric_limits< double >::infinity()
                                               : -std::numeric_limits< double >::infinity());
    }
    return std::nullopt;
}

// Validated inputs. No bounds or rows are modified: failure to prove the full
// solution simply leaves the original problem for the iterative solver.
// Each chosen equality contains only its own movable variable plus originally
// fixed columns, so the row-dual reconstruction is independent per variable.
inline std::optional< SingletonSolution >
exact_singleton_solution(const Eigen::SparseMatrix< double >& A, const Eigen::VectorXd& b,
                         const Eigen::VectorXd& c, const Eigen::VectorXd& lower,
                         const Eigen::VectorXd& upper, const Eigen::VectorXd& sense,
                         const std::vector< unsigned char >& used, double tolerance) {
    int active = 0;
    for (int j = 0; j < A.cols(); ++j)
        active += used[j] && lower[j] != upper[j];
    if (active > (sense.array() == 1.).count())
        return std::nullopt;
    std::vector< unsigned char > count(A.rows(), 0);
    Eigen::VectorXi variable = Eigen::VectorXi::Constant(A.rows(), -1);
    for (int j = 0; j < A.cols(); ++j) {
        if (!used[j] || lower[j] == upper[j])
            continue;
        for (Eigen::SparseMatrix< double >::InnerIterator it(A, j); it; ++it) {
            if (it.value() == 0. || sense[it.row()] != 1.)
                continue;
            if (!count[it.row()]) {
                variable[it.row()] = j;
                count[it.row()] = 1;
            } else if (variable[it.row()] != j)
                count[it.row()] = 2;
        }
    }
    Eigen::VectorXi pivot = Eigen::VectorXi::Constant(A.cols(), -1);
    for (int i = 0; i < A.rows(); ++i)
        if (count[i] == 1 && pivot[variable[i]] < 0)
            pivot[variable[i]] = i;
    for (int j = 0; j < A.cols(); ++j)
        if (used[j] && lower[j] != upper[j] && pivot[j] < 0)
            return std::nullopt;
    const Eigen::SparseMatrix< double, Eigen::RowMajor > rows = A;
    SingletonSolution result{Eigen::VectorXd(A.cols()), Eigen::VectorXd::Zero(A.rows())};
    for (int j = 0; j < A.cols(); ++j) {
        if (lower[j] == upper[j]) {
            result.point[j] = lower[j];
            continue;
        }
        if (!used[j]) {
            const auto choice = separable_column(c[j], lower[j], upper[j]);
            if (choice.recession != 0.)
                return std::nullopt;
            result.point[j] = choice.value;
            continue;
        }
        const int row = pivot[j];
        detail::ExactProductSum rhs;
        rhs.add_product(b[row], 1.);
        double coefficient = 0.;
        for (Eigen::SparseMatrix< double, Eigen::RowMajor >::InnerIterator it(rows, row); it;
             ++it) {
            if (it.value() == 0.)
                continue;
            if (it.col() == j) {
                if (coefficient != 0.)
                    return std::nullopt;
                coefficient = it.value();
            } else {
                if (lower[it.col()] != upper[it.col()])
                    return std::nullopt;
                rhs.add_product(-it.value(), lower[it.col()]);
            }
        }
        const auto value = exact_quotient(rhs, coefficient);
        if (!value || *value < lower[j] || *value > upper[j])
            return std::nullopt;
        result.point[j] = *value;
        const double multiplier =
            static_cast< double >(static_cast< long double >(c[j]) / coefficient);
        if (!std::isfinite(multiplier) || (c[j] != 0. && multiplier == 0.))
            return std::nullopt;
        detail::ExactProductSum stationarity;
        stationarity.add_product(c[j], 1.);
        stationarity.add_product(-coefficient, multiplier);
        if (c[j] != 0.) {
            const int cost_exponent = std::ilogb(std::abs(c[j]));
            const double error = std::abs(stationarity.rounded(-cost_exponent));
            const double scale = std::abs(std::scalbn(c[j], -cost_exponent));
            if (!std::isfinite(error) || error / scale > tolerance)
                return std::nullopt;
        }
        result.dual[row] = multiplier;
    }
    for (int i = 0; i < A.rows(); ++i) {
        detail::ExactProductSum residual;
        residual.add_product(-b[i], 1.);
        for (Eigen::SparseMatrix< double, Eigen::RowMajor >::InnerIterator it(rows, i); it; ++it)
            residual.add_product(it.value(), result.point[it.col()]);
        const auto sign = residual.sign();
        if (!sign || (sense[i] == 1. && *sign != 0) || (sense[i] == -1. && *sign < 0) ||
            (sense[i] == 0. && *sign > 0))
            return std::nullopt;
    }
    return result;
}
} // namespace ipm_presolve
