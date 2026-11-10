#pragma once
#include <Eigen/Core>
#include <cmath>
#include <limits>
#include "exact_product_sum.h"

namespace ipm {
inline void add_gap_products(ipm_presolve::detail::ExactProductSum& sum,
                             const Eigen::VectorXd& cost, const Eigen::VectorXd& primal,
                             const Eigen::VectorXd& rhs, const Eigen::VectorXd& dual,
                             const Eigen::VectorXd& upper, const Eigen::VectorXd& multiplier) {
    for (int i=0;i<cost.size();++i) sum.add_product(cost[i],primal[i]);
    for (int i=0;i<rhs.size();++i) sum.add_product(-rhs[i],dual[i]);
    for (int i=0;i<upper.size();++i) sum.add_product(upper[i],multiplier[i]);
}

inline double homogeneous_gap(const Eigen::VectorXd& cost, const Eigen::VectorXd& primal,
                               const Eigen::VectorXd& rhs, const Eigen::VectorXd& dual,
                               const Eigen::VectorXd& upper, const Eigen::VectorXd& multiplier,
                               double offset=0.) {
    ipm_presolve::detail::ExactProductSum sum;
    sum.add_product(offset,1.);
    add_gap_products(sum,cost,primal,rhs,dual,upper,multiplier);
    return sum.rounded();
}

inline double homogeneous_dual_objective(const Eigen::VectorXd& rhs, const Eigen::VectorXd& dual,
                                        const Eigen::VectorXd& upper,
                                        const Eigen::VectorXd& multiplier) {
    ipm_presolve::detail::ExactProductSum sum;
    for (int i=0;i<rhs.size();++i) sum.add_product(rhs[i],dual[i]);
    for (int i=0;i<upper.size();++i) sum.add_product(-upper[i],multiplier[i]);
    return sum.rounded();
}

// The affine scalar Schur complement is a positive energy. Computing it as
// b'*dy-c'*dx-upper'*dz subtracts large nearly equal quantities and also
// amplifies errors in the affine linear solve.
inline double homogeneous_schur_energy(
    const Eigen::VectorXd& x, const Eigen::VectorXd& s, const Eigen::VectorXd& regP,
    const Eigen::VectorXd& regD, const Eigen::VectorXd& basis_x, const Eigen::VectorXd& basis_y,
    const Eigen::VectorXd& theta_upper, const Eigen::VectorXi& indices,
    const Eigen::VectorXd& upper, double regG, double kappa, double tau) {
    long double value=0., correction=0.;
    auto add=[&](long double term) {
        const long double adjusted=term-correction, next=value+adjusted;
        correction=(next-value)-adjusted; value=next;
    };
    add(regG); add(static_cast<long double>(kappa)/tau);
    for (int i=0;i<x.size();++i) {
        const long double weight=static_cast<long double>(s[i])/x[i]+regP[i];
        add((weight*basis_x[i])*basis_x[i]);
    }
    for (int i=0;i<regD.size();++i)
        add((static_cast<long double>(regD[i])*basis_y[i])*basis_y[i]);
    for (int i=0;i<upper.size();++i) {
        const long double gap=static_cast<long double>(basis_x[indices[i]])-upper[i];
        add((static_cast<long double>(theta_upper[i])*gap)*gap);
    }
    return static_cast<double>(value);
}

inline double homogeneous_tau_direction(
    const Eigen::VectorXd& cost, const Eigen::VectorXd& direction_x,
    const Eigen::VectorXd& rhs, const Eigen::VectorXd& direction_y,
    const Eigen::VectorXd& upper, const Eigen::VectorXd& direction_w,
    double gap_rhs, double complementarity_rhs, double inverse_tau, double schur) {
    if (!std::isfinite(schur) || schur<=0.) return std::numeric_limits<double>::quiet_NaN();
    ipm_presolve::detail::ExactProductSum sum;
    sum.add_product(gap_rhs,1.);
    sum.add_product(complementarity_rhs,inverse_tau);
    add_gap_products(sum,cost,direction_x,rhs,direction_y,upper,direction_w);
    const int exponent=std::ilogb(schur)+1;
    return sum.rounded(-exponent)/std::scalbn(schur,-exponent);
}
} // namespace ipm
