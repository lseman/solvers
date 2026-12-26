#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace ipm {
// Track each unsatisfied stopping condition independently. Progress in a large
// residual must not hide stagnation in another equation or in primal recovery.
class RegularizationSchedule {
  public:
    double floor() const { return floor_; }
    double observe(const std::array< double, 4 >& merit,
                   const std::array< double, 4 >& required) {
        bool stalled = false;
        for (int i = 0; i < 4; ++i) {
            if (merit[i] <= required[i]) {
                best_[i] = std::numeric_limits< double >::infinity();
                age_[i] = 0;
            } else if (merit[i] < 0.5 * best_[i]) {
                best_[i] = merit[i];
                age_[i] = 0;
            } else if (++age_[i] >= stall_window) {
                stalled = true;
            }
        }
        if (stalled) {
            floor_ = std::max(1e-14, 0.1 * floor_);
            best_ = merit;
            age_.fill(0);
        }
        return floor_;
    }
  private:
    // Require a factor-of-two improvement within four Newton updates.
    // Longer plateaus can leave the dual residual dominated by the floor.
    static constexpr int stall_window = 4;
    double floor_ = std::sqrt(std::numeric_limits< double >::epsilon());
    std::array< double, 4 > best_{std::numeric_limits< double >::infinity(),
                                std::numeric_limits< double >::infinity(),
                                std::numeric_limits< double >::infinity(),
                                std::numeric_limits< double >::infinity()};
    std::array< int, 4 > age_{};
};
} // namespace ipm
