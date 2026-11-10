#pragma once
#include <Eigen/Core>
#include <cmath>
#include <limits>

namespace ipm {
// x,s,v,w and tau are homogeneous embedding coordinates. Divide the positive
// complementarity sum by tau^2*(1+|dual objective|); wide intermediates preserve
// its value when the squared embedding scale is outside double's range.
inline double relative_complementarity_gap(const Eigen::VectorXd& x, const Eigen::VectorXd& s,
                                          const Eigen::VectorXd& v, const Eigen::VectorXd& w,
                                          double tau, double dual_value) {
    long double complementarity = 0.;
    for (int i = 0; i < x.size(); ++i)
        complementarity += static_cast< long double >(x[i]) * s[i];
    for (int i = 0; i < v.size(); ++i)
        complementarity += static_cast< long double >(v[i]) * w[i];
    const long double denominator = static_cast< long double >(tau) *
                                   (static_cast< long double >(tau) + std::abs(dual_value));
    if (!(denominator > 0.) || !std::isfinite(denominator) || !std::isfinite(complementarity))
        return std::numeric_limits< double >::infinity();
    return static_cast< double >(complementarity / denominator);
}
} // namespace ipm
