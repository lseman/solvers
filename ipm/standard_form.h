#pragma once
#include <cmath>
#include <Eigen/Sparse>
#include <stdexcept>
#include <vector>
#include "exact_product_sum.h"
#include "row_scaling.h"
#include "separable_columns.h"
#include "redundant_equalities.h"

namespace ipm_presolve {
struct StandardForm {
    Eigen::SparseMatrix< double > A;
    Eigen::VectorXd b, c, row_divisor, upper_values, column_scale, anchor;
    Eigen::VectorXi positive, negative, upper_indices, original_rows;
    int core_columns = 0;
};

// A strict dominant equality for every movable column implies a nonsingular
// equality subsystem (after permuting its rows). Only then can wide bounds not
// select an optimum far from the equality solution. Keep width-scaled coordinates
// for other models, where they are needed to reach bound-dependent optima.
inline bool equality_determined(const Eigen::SparseMatrix< double >& A,
                                const Eigen::VectorXd& lower, const Eigen::VectorXd& upper,
                                const Eigen::VectorXd& sense) {
    std::vector< unsigned char > movable(A.cols(), 0), covered(A.cols(), 0);
    int active = 0;
    bool crossing = false;
    for (int j = 0; j < A.cols(); ++j) {
        if (lower[j] == upper[j])
            continue;
        for (Eigen::SparseMatrix< double >::InnerIterator it(A, j); it; ++it)
            movable[j] |= it.value() != 0.;
        active += movable[j];
        crossing |= movable[j] && std::isfinite(lower[j]) && std::isfinite(upper[j]) &&
                    lower[j] < 0. && upper[j] > 0.;
    }
    if (!crossing || active == 0 || (sense.array() == 1.).count() < active)
        return false;
    Eigen::VectorXd largest = Eigen::VectorXd::Zero(A.rows());
    Eigen::VectorXi pivot = Eigen::VectorXi::Constant(A.rows(), -1);
    for (int j = 0; j < A.cols(); ++j)
        if (movable[j])
            for (Eigen::SparseMatrix< double >::InnerIterator it(A, j); it; ++it)
                if (sense[it.row()] == 1. && std::abs(it.value()) > largest[it.row()]) {
                    largest[it.row()] = std::abs(it.value());
                    pivot[it.row()] = j;
                }
    std::vector< long double > others(A.rows(), 0.L);
    for (int j = 0; j < A.cols(); ++j)
        if (movable[j])
            for (Eigen::SparseMatrix< double >::InnerIterator it(A, j); it; ++it)
                if (pivot[it.row()] >= 0 && pivot[it.row()] != j && it.value() != 0.)
                    others[it.row()] = std::nextafter(
                        others[it.row()] + std::abs(static_cast< long double >(it.value())),
                        std::numeric_limits< long double >::infinity());
    int determined = 0;
    for (int i = 0; i < A.rows(); ++i)
        if (pivot[i] >= 0 && largest[i] > others[i] && !covered[pivot[i]]) {
            covered[pivot[i]] = 1;
            ++determined;
        }
    return determined == active;
}

// Construct nonnegative coordinates, eliminating fixed and bounded separable
// columns. Offsets are
// accumulated against original data before scaling, and row scaling sees only
// movable columns. Maps retain original coordinates for primal/ray recovery.
inline StandardForm make_standard_form(const Eigen::SparseMatrix< double >& A,
                                       const Eigen::VectorXd& b, const Eigen::VectorXd& c,
                                       const Eigen::VectorXd& lower, const Eigen::VectorXd& upper,
                                       const Eigen::VectorXd& sense, bool normalize_rows = true) {
    if (b.size() != A.rows() || c.size() != A.cols() || lower.size() != A.cols() ||
        upper.size() != A.cols() || sense.size() != A.rows())
        throw std::invalid_argument("ipm: inconsistent standard-form dimensions");
    StandardForm result;
    result.positive = Eigen::VectorXi::Constant(A.cols(), -1);
    result.negative = Eigen::VectorXi::Constant(A.cols(), -1);
    Eigen::VectorXd offset = Eigen::VectorXd::Zero(A.cols());
    result.anchor = Eigen::VectorXd::Zero(A.cols());
    std::vector< unsigned char > centered(A.cols(), 0);
    const bool center_bounds = normalize_rows && equality_determined(A, lower, upper, sense);
    int active = 0, free_count = 0, upper_count = 0, centered_count = 0;
    bool has_shift = false;
    for (int j = 0; j < A.cols(); ++j) {
        offset[j] = std::isfinite(lower[j]) ? lower[j] : std::isfinite(upper[j]) ? upper[j] : 0.;
        result.anchor[j] = offset[j];
        bool used = false;
        for (Eigen::SparseMatrix< double >::InnerIterator it(A, j); it; ++it)
            if (it.value() != 0.) {
                used = true;
                break;
            }
        if (lower[j] == upper[j]) {
            has_shift |= offset[j] != 0. && used;
            continue;
        }
        if (!used) {
            const auto decision = separable_column(c[j], lower[j], upper[j]);
            if (decision.recession == 0.) {
                result.anchor[j] = offset[j] = decision.value;
                continue;
            }
        }
        centered[j] = center_bounds && std::isfinite(lower[j]) && std::isfinite(upper[j]) &&
                      lower[j] < 0. && upper[j] > 0.;
        if (centered[j]) {
            offset[j] = result.anchor[j] = 0.;
            ++centered_count;
        }
        has_shift |= offset[j] != 0. && used;
        result.positive[j] = active++;
        if (centered[j] || (!std::isfinite(lower[j]) && !std::isfinite(upper[j])))
            ++free_count;
        if (!centered[j] && std::isfinite(lower[j]) && std::isfinite(upper[j]))
            ++upper_count;
    }
    const int slacks = (sense.array() != 1.).count();
    result.c = Eigen::VectorXd::Zero(active + free_count + slacks);
    result.upper_indices.resize(upper_count);
    result.upper_values.resize(upper_count);
    std::vector< Eigen::Triplet< double > > entries;
    entries.reserve(A.nonZeros());
    Eigen::VectorXi upper_slot = Eigen::VectorXi::Constant(active + free_count, -1);
    Eigen::VectorXi upper_original(upper_count);
    int free_column = active, upper_column = 0;
    for (int j = 0; j < A.cols(); ++j) {
        const int column = result.positive[j];
        if (column < 0)
            continue;
        const bool free = centered[j] || (!std::isfinite(lower[j]) && !std::isfinite(upper[j]));
        const double sign = !std::isfinite(lower[j]) && !free ? -1. : 1.;
        result.c[column] = sign * c[j];
        if (free) {
            result.negative[j] = free_column++;
            result.c[result.negative[j]] = -c[j];
        }
        if (!centered[j] && std::isfinite(lower[j]) && std::isfinite(upper[j])) {
            result.upper_indices[upper_column] = column;
            upper_slot[column] = upper_column;
            upper_original[upper_column] = j;
            result.upper_values[upper_column++] = upper[j] - lower[j];
        }
        for (Eigen::SparseMatrix< double >::InnerIterator it(A, j); it; ++it) {
            entries.emplace_back(it.row(), column, sign * it.value());
            if (free)
                entries.emplace_back(it.row(), result.negative[j], -it.value());
        }
    }
    Eigen::SparseMatrix< double > core(A.rows(), active + free_count);
    core.setFromTriplets(entries.begin(), entries.end());
    result.row_divisor =
        normalize_rows ? exact_row_divisors(core, b) : Eigen::VectorXd::Ones(A.rows());
    Eigen::SparseMatrix< double, Eigen::RowMajor > original_rows;
    if (has_shift)
        original_rows = A;
    auto shifted_rhs = [&](const Eigen::VectorXd& divisors) {
        Eigen::VectorXd values = b.cwiseQuotient(divisors);
        if (has_shift)
            for (int i = 0; i < A.rows(); ++i) {
                detail::ExactProductSum shifted;
                shifted.add_product(b[i], 1.);
                for (Eigen::SparseMatrix< double, Eigen::RowMajor >::InnerIterator it(original_rows,
                                                                                      i);
                     it; ++it)
                    if (offset[it.col()] != 0.)
                        shifted.add_product(-it.value(), offset[it.col()]);
                values[i] = shifted.rounded(-std::ilogb(divisors[i]));
            }
        return values;
    };
    const Eigen::VectorXd reference_rhs = shifted_rhs(result.row_divisor);
    for (int j = 0; j < core.outerSize(); ++j)
        for (Eigen::SparseMatrix< double >::InnerIterator it(core, j); it; ++it)
            it.valueRef() /= result.row_divisor[it.row()];
    result.column_scale = Eigen::VectorXd::Ones(result.c.size());
    if (normalize_rows) {
        for (int j = 0; j < core.outerSize(); ++j) {
            double norm = 0., rhs_magnitude = 0.;
            for (Eigen::SparseMatrix< double >::InnerIterator it(core, j); it; ++it) {
                norm = std::max(norm, std::abs(it.value()));
                if (it.value() != 0.)
                    rhs_magnitude = std::max(rhs_magnitude, std::abs(reference_rhs[it.row()]));
            }
            const int slot = upper_slot[j];
            const int rhs_exponent = rhs_magnitude == 0.            ? 0
                                     : std::isfinite(rhs_magnitude) ? std::ilogb(rhs_magnitude)
                                                                    : 1023;
            int exponent = norm > 0. ? std::clamp(rhs_exponent - std::ilogb(norm), -1074, 1023) : 0;
            if (slot >= 0)
                exponent = std::isfinite(result.upper_values[slot])
                               ? std::ilogb(result.upper_values[slot])
                               : 1023;
            const double scale = std::scalbn(1., exponent);
            bool exact = std::isfinite(scale) && scale > 0. && std::isfinite(result.c[j] * scale) &&
                         result.c[j] * scale / scale == result.c[j];
            for (Eigen::SparseMatrix< double >::InnerIterator it(core, j); it && exact; ++it) {
                const double value = it.value() * scale;
                exact = std::isfinite(value) && value / scale == it.value();
            }
            double width = 0.;
            if (slot >= 0) {
                detail::ExactProductSum difference;
                const int original = upper_original[slot];
                difference.add_product(upper[original], 1.);
                difference.add_product(-lower[original], 1.);
                width = difference.rounded(-exponent);
                exact &= std::isfinite(width) && width > 0.;
            }
            if (!exact)
                continue;
            result.column_scale[j] = scale;
            result.c[j] *= scale;
            for (Eigen::SparseMatrix< double >::InnerIterator it(core, j); it; ++it)
                it.valueRef() *= scale;
            if (slot >= 0)
                result.upper_values[slot] = width;
        }
        auto extra = exact_row_divisors(core, Eigen::VectorXd::Zero(A.rows()));
        for (int i = 0; i < A.rows(); ++i) {
            const double combined = result.row_divisor[i] * extra[i];
            if (!std::isfinite(combined) || combined <= 0. ||
                combined / extra[i] != result.row_divisor[i])
                extra[i] = 1.;
            else if (!has_shift) {
                const double rhs = b[i] / combined;
                if (!std::isfinite(rhs) || rhs * combined != b[i])
                    extra[i] = 1.;
            }
            result.row_divisor[i] *= extra[i];
        }
        for (int j = 0; j < core.outerSize(); ++j)
            for (Eigen::SparseMatrix< double >::InnerIterator it(core, j); it; ++it)
                it.valueRef() /= extra[it.row()];
    }
    result.b = normalize_rows ? shifted_rhs(result.row_divisor) : reference_rhs;
    entries.clear();
    entries.reserve(core.nonZeros() + slacks);
    for (int j = 0; j < core.outerSize(); ++j)
        for (Eigen::SparseMatrix< double >::InnerIterator it(core, j); it; ++it)
            entries.emplace_back(it.row(), j, it.value());
    int slack_column = active + free_count;
    for (int i = 0; i < A.rows(); ++i)
        if (sense[i] != 1.)
            entries.emplace_back(i, slack_column++, sense[i] == -1. ? -1. : 1.);
    result.core_columns = active + free_count;
    const int bound_rows = 2 * centered_count;
    const int old_columns = result.c.size();
    result.c.conservativeResize(old_columns + bound_rows);
    result.c.tail(bound_rows).setZero();
    result.column_scale.conservativeResize(old_columns + bound_rows);
    result.column_scale.tail(bound_rows).setOnes();
    result.b.conservativeResize(A.rows() + bound_rows);
    result.row_divisor.conservativeResize(A.rows() + bound_rows);
    int bound_row = A.rows();
    for (int j = 0; j < A.cols(); ++j) {
        if (!centered[j])
            continue;
        const int positive = result.positive[j], negative = result.negative[j];
        const double pos_scale = result.column_scale[positive],
                     neg_scale = result.column_scale[negative];
        for (int side = 0; side < 2; ++side) {
            const double bound = side == 0 ? lower[j] : upper[j];
            const double magnitude = std::max({std::abs(bound), pos_scale, neg_scale});
            double divisor = std::scalbn(1., std::ilogb(magnitude));
            if ((pos_scale / divisor) * divisor != pos_scale ||
                (neg_scale / divisor) * divisor != neg_scale ||
                (bound / divisor) * divisor != bound)
                divisor = 1.;
            entries.emplace_back(bound_row, positive, pos_scale / divisor);
            entries.emplace_back(bound_row, negative, -neg_scale / divisor);
            entries.emplace_back(bound_row, slack_column++, side == 0 ? -1. : 1.);
            result.b[bound_row] = bound / divisor;
            result.row_divisor[bound_row++] = divisor;
        }
    }
    result.A.resize(A.rows() + bound_rows, result.c.size());
    result.A.setFromTriplets(entries.begin(), entries.end());
    result.A.makeCompressed();
    result.original_rows.resize(A.rows());
    for (int i = 0; i < A.rows(); ++i) result.original_rows[i] = i;
    if (normalize_rows) {
        const auto representatives = equality_representatives(A, b, sense);
        Eigen::VectorXi row_map = Eigen::VectorXi::Constant(result.A.rows(), -1);
        int retained = 0;
        for (int i = 0; i < A.rows(); ++i)
            if (representatives[i] == i) {
                row_map[i] = retained;
                result.original_rows[retained++] = i;
            }
        result.original_rows.conservativeResize(retained);
        if (retained != A.rows()) {
            for (int i = A.rows(); i < result.A.rows(); ++i) row_map[i] = retained++;
            Eigen::VectorXd reduced_b(retained), reduced_divisor(retained);
            for (int i = 0; i < row_map.size(); ++i)
                if (row_map[i] >= 0) {
                    reduced_b[row_map[i]] = result.b[i];
                    reduced_divisor[row_map[i]] = result.row_divisor[i];
                }
            entries.clear();
            for (int j = 0; j < result.A.outerSize(); ++j)
                for (Eigen::SparseMatrix< double >::InnerIterator it(result.A, j); it; ++it)
                    if (row_map[it.row()] >= 0)
                        entries.emplace_back(row_map[it.row()], j, it.value());
            result.A.resize(retained, result.A.cols());
            result.A.setFromTriplets(entries.begin(), entries.end());
            result.A.makeCompressed();
            result.b.swap(reduced_b);
            result.row_divisor.swap(reduced_divisor);
        }
    }
    return result;
}
} // namespace ipm_presolve
