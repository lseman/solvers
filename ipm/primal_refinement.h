#pragma once
#include <optional>
#include <utility>
#include <vector>
#include "primal_validation.h"

namespace ipm_presolve {
// Repair recovery roundoff with bounded coordinate projections in original
// rows. This never changes the interior iterate. A candidate is returned only
// after all original constraints pass and its movable objective changes by at
// most the requested relative tolerance. Failure leaves the input untouched.
inline std::optional< Eigen::VectorXd > refine_primal(
    const Eigen::SparseMatrix< double, Eigen::RowMajor >& A, const Eigen::VectorXd& b,
    const Eigen::VectorXd& c, const Eigen::VectorXd& lower, const Eigen::VectorXd& upper,
    const Eigen::VectorXd& sense, const Eigen::VectorXd& input, double tolerance,
    int sweeps = 8) {
    if (!input.allFinite()) return std::nullopt;
    Eigen::VectorXd point = input;
    detail::ExactProductSum objective;
    for (int j = 0; j < point.size(); ++j) {
        if (lower[j] == upper[j] && point[j] != lower[j]) return std::nullopt;
        if (lower[j] != upper[j]) objective.add_product(c[j], input[j]);
        point[j] = std::clamp(point[j], lower[j], upper[j]);
    }
    const double reference = std::abs(objective.rounded());
    if (!std::isfinite(reference)) return std::nullopt;
    auto accepted = [&]() {
        if (!original_primal_feasible(A,b,lower,upper,sense,point,tolerance)) return false;
        detail::ExactProductSum change;
        for (int j = 0; j < point.size(); ++j) {
            change.add_product(c[j], point[j]);
            change.add_product(-c[j], input[j]);
        }
        const double difference = std::abs(change.rounded());
        return std::isfinite(difference) && difference / (1.L + reference) <= tolerance;
    };
    if (accepted()) return point;
    using Entry = std::pair< double, int >;
    std::vector< std::vector< Entry > > pivots(A.rows());
    for (int i = 0; i < A.rows(); ++i) {
        for (Eigen::SparseMatrix< double, Eigen::RowMajor >::InnerIterator it(A,i); it; ++it)
            if (it.value() != 0. && lower[it.col()] != upper[it.col()])
                pivots[i].emplace_back(it.value(),it.col());
        std::stable_sort(pivots[i].begin(),pivots[i].end(),[](const Entry& a, const Entry& b) {
            return std::abs(a.first) > std::abs(b.first);
        });
    }
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        bool changed = false;
        for (int i = 0; i < A.rows(); ++i) {
            if (original_row_feasible(A,i,b,lower,upper,sense,point,tolerance)) continue;
            detail::ExactProductSum residual;
            residual.add_product(-b[i],1.);
            for (Eigen::SparseMatrix< double, Eigen::RowMajor >::InnerIterator it(A,i); it; ++it)
                residual.add_product(it.value(),point[it.col()]);
            const int row_exponent = pivots[i].empty() ? 0 : std::ilogb(std::abs(pivots[i][0].first));
            const double original_error = std::abs(residual.rounded());
            const int metric_exponent = std::isfinite(original_error) && original_error > 0.
                                            ? 0 : row_exponent;
            auto violation = [&](const detail::ExactProductSum& value) {
                const auto sign = value.sign();
                if (!sign) return std::numeric_limits< double >::infinity();
                if (*sign == 0 || (sense[i] == -1. && *sign > 0) ||
                    (sense[i] == 0. && *sign < 0)) return 0.;
                return std::abs(value.rounded(-metric_exponent));
            };
            const double old_error = violation(residual);
            for (const auto& [coefficient,column] : pivots[i]) {
                auto remainder = residual;
                remainder.add_product(-coefficient,point[column]);
                const int exponent = std::ilogb(std::abs(coefficient)) + 1;
                const double proposal = -remainder.rounded(-exponent) /
                                         std::scalbn(coefficient,-exponent);
                if (!std::isfinite(proposal)) continue;
                double best = point[column], best_error = old_error;
                for (double value : {proposal,
                     std::nextafter(proposal,-std::numeric_limits< double >::infinity()),
                     std::nextafter(proposal,std::numeric_limits< double >::infinity())}) {
                    value = std::clamp(value,lower[column],upper[column]);
                    if (!std::isfinite(value) || value == point[column]) continue;
                    auto trial = remainder;
                    trial.add_product(coefficient,value);
                    const double error = violation(trial);
                    if (error < best_error) { best = value; best_error = error; }
                }
                if (best != point[column]) {
                    point[column] = best;
                    changed = true;
                    break;
                }
            }
        }
        if (accepted()) return point;
        if (!changed) break;
    }
    return std::nullopt;
}
} // namespace ipm_presolve
