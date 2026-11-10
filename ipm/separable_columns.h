#pragma once
#include <algorithm>
#include <cmath>

namespace ipm_presolve {
struct SeparableColumn {
    double value = 0.;
    double recession = 0.;
};
// Valid finite cost and valid bounds; this variable has no nonzero row entry.
// Cost signs are exact, including subnormals. No iterative tolerance applies.
inline SeparableColumn separable_column(double cost, double lower, double upper) {
    const double anchor = std::max(lower, std::min(0., upper));
    if (cost > 0.)
        return std::isfinite(lower) ? SeparableColumn{lower, 0.} : SeparableColumn{anchor, -1.};
    if (cost < 0.)
        return std::isfinite(upper) ? SeparableColumn{upper, 0.} : SeparableColumn{anchor, 1.};
    return {anchor, 0.};
}
} // namespace ipm_presolve
